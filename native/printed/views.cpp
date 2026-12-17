// Runs the selected printed-interpoint views and restores each prediction to the same physical frame.
#include "reader.hpp"

namespace printed {
static std::vector<int> tileOrigins(int n, int overlap) {
    int end = std::max(0, ((n - DB_TILE_RGB_SIZE + 3) / 4) * 4);
    std::vector<int> out;
    for (int i = 0; i < end; i += DB_TILE_RGB_SIZE - overlap) {
        out.push_back(i);
    }
    out.push_back(end);
    return out;
}
Maps tiled(const cv::Mat &rgb, const Predict &predict, int overlap) {
    int w = (rgb.cols + 3) / 4, h = (rgb.rows + 3) / 4;
    Maps out;
    for (auto &ch : out) {
        ch.create(h, w, CV_32F);
    }
    auto xs = tileOrigins(rgb.cols, overlap), ys = tileOrigins(rgb.rows, overlap);
    auto cuts = [](const std::vector<int> &origins, int end) {
        std::vector<int> edges{0};
        for (size_t i = 1; i < origins.size(); i++) {
            edges.push_back((origins[i] + origins[i - 1] + DB_TILE_RGB_SIZE) / 8);
        }
        edges.push_back(end);
        return edges;
    };
    auto xx = cuts(xs, w), yy = cuts(ys, h);
    for (size_t j = 0; j < ys.size(); j++) {
        for (size_t i = 0; i < xs.size(); i++) {
            int x = xs[i], y = ys[j];
            auto crop = rgb(cv::Rect(x, y, std::min<int>(DB_TILE_RGB_SIZE, rgb.cols - x),
                                     std::min<int>(DB_TILE_RGB_SIZE, rgb.rows - y)));
            cv::Mat tile;
            cv::copyMakeBorder(crop, tile, 0, DB_TILE_RGB_SIZE - crop.rows, 0, DB_TILE_RGB_SIZE - crop.cols,
                               cv::BORDER_REPLICATE | cv::BORDER_ISOLATED);
            Maps m = predict(tile);
            cv::Rect dest(xx[i], yy[j], xx[i + 1] - xx[i], yy[j + 1] - yy[j]);
            cv::Rect source = dest - cv::Point(x / 4, y / 4);
            for (int ch = 0; ch < 9; ch++) {
                m[ch](source).copyTo(out[ch](dest));
            }
        }
    }
    return out;
}
cv::Mat resizePage(const cv::Mat &rgb, double pitch, int maxEdge) {
    double ratio = std::min(16 / pitch, double(maxEdge) / std::max(rgb.rows, rgb.cols));
    cv::Mat m;
    int width = std::max(9, rounded(rgb.cols * ratio)),
        height = std::max(9, 4 * rounded((rgb.rows * ratio - 1) / 4) + 1);
    if (width * height > maxEdge * maxEdge) {
        height -= 4;
    }
    cv::resize(rgb, m, {width, height}, 0, 0, ratio < 1 ? cv::INTER_AREA : cv::INTER_LINEAR);
    return m;
}
static cv::Mat reversed(const cv::Mat &image, int axis) {
    cv::Mat out;
    cv::flip(image, out, axis);
    return out;
}
static Maps restore(const Maps &maps) {
    Maps out;
    const int heads[] = {0, 1, 2, 5, 4, 3, 8, 7, 6};
    for (int i = 0; i < 9; i++) {
        out[i] = reversed(maps[heads[i]], 0);
    }
    return out;
}
static bool preferReflection(const Maps &base, const Maps &other, const Field &field, int side,
                             const Document::Relief &r) {
    auto a = cellsAt(base, r.center_floor), b = cellsAt(other, r.center_floor);
    if (int(b.xy.size()) < r.reflect_centers) {
        return false;
    }
    if (field.above < r.below_minority && field.coherence >= r.below_coherence &&
        (side == DB_SIDE_SINGLE ||
         b.xy.size() >= std::max(double(r.reflect_centers), r.below_coverage * a.xy.size())) &&
        quantile(b.quality) > r.below_quality) {
        return true;
    }
    if (a.xy.empty()) {
        return false;
    }
    Tree tree(a.xy);
    int near = 0;
    for (auto p : b.xy) {
        near += tree.nearest(p).distance <= r.match_radius;
    }
    return near >= r.match_fraction * std::min(a.xy.size(), b.xy.size()) &&
           b.xy.size() >= r.reflect_coverage * a.xy.size() &&
           quantile(b.quality) - quantile(a.quality) > r.reflect_gain;
}
static std::optional<double> handedness(const Maps &m, const PatternOdds &odds, const Document::Relief &r) {
    auto p = cellsAt(m, r.center_floor);
    if (int(p.codes.size()) < r.min_patterns) {
        return {};
    }
    double sum = 0;
    for (int c : p.codes) {
        sum += odds[c];
    }
    return sum / p.codes.size();
}
static void strongest(View &view, const cv::Mat &rgb, const Predict &forward, const Document &doc) {
    const auto &cfg = doc.fusion;
    std::vector<Maps> views{view.maps};
    std::vector<cv::Size> sizes{view.frame.size};
    for (double scale : {cfg.medium_scale, cfg.small_scale}) {
        auto image = resizePage(rgb, view.frame.pitch / scale, doc.reader.max_edge_px);
        if (std::find(sizes.begin(), sizes.end(), image.size()) != sizes.end()) {
            continue;
        }
        auto m = forward(view.reflected ? reversed(image, 0) : image);
        views.push_back(view.reflected ? restore(m) : m);
        sizes.push_back(image.size());
    }
    std::vector<Peaks> sites;
    std::vector<Tree> trees;
    for (size_t i = 0; i < views.size(); i++) {
        sites.push_back(cellsAt(views[i], cfg.center_floor));
        Frame f{rgb.size(), sizes[i], view.frame.pitch};
        for (auto &p : sites.back().xy) {
            p = f.image(p);
        }
        trees.emplace_back(sites.back().xy);
    }
    std::vector<double> scores(views.size());
    for (size_t i = 0; i < views.size(); i++) {
        for (size_t k = 0; k < sites[i].xy.size(); k++) {
            bool supported = false;
            for (size_t j = 0; j < sites.size(); j++) {
                if (j != i && !sites[j].xy.empty()) {
                    auto n = trees[j].nearest(sites[i].xy[k]);
                    supported |= n.distance <= cfg.match_distance * view.frame.pitch &&
                                 __builtin_popcount(unsigned(sites[j].codes[n.index] ^ sites[i].codes[k])) <=
                                     cfg.max_bit_errors &&
                                 sites[j].quality[n.index] > cfg.support_quality;
                }
            }
            double q = sites[i].quality[k];
            scores[i] += q * std::max(q - cfg.mass_floor, 0.) * (supported ? 1 : -cfg.unsupported_penalty);
        }
    }
    int i = int(std::max_element(scores.begin(), scores.end()) - scores.begin());
    if (scores[i] >= std::max(cfg.min_score, scores[0] * cfg.gain_ratio)) {
        view.maps = views[i];
        view.frame.size = sizes[i];
    }
}
// A cubic mean retains sparse dot peaks. Bit probabilities use confidence from the cell-center head.
static Maps combine(const Maps &base, const cv::Mat &image, const Predict &forward, const Document &doc) {
    Maps total;
    cv::Mat weights = base[2].mul(base[2]);
    for (int ch = 0; ch < 9; ch++) {
        if (ch < 3) {
            cv::pow(base[ch], 3, total[ch]);
        } else {
            total[ch] = base[ch].mul(weights);
        }
    }
    for (auto [scale, mirror] : std::array<std::pair<double, bool>, 4>{{{doc.fusion.medium_scale, false},
                                                                        {doc.fusion.small_scale, true},
                                                                        {1., true},
                                                                        {doc.fusion.large_scale, false}}}) {
        double ratio = std::min(scale, double(doc.reader.max_edge_px) / std::max(image.rows, image.cols));
        cv::Mat pixels;
        cv::resize(image, pixels,
                   {std::max(9, rounded(image.cols * ratio)), std::max(9, rounded(image.rows * ratio))}, 0, 0,
                   ratio < 1 ? cv::INTER_AREA : cv::INTER_LINEAR);
        auto maps = forward(mirror ? reversed(pixels, 1) : pixels);
        cv::Mat gx(base[0].size(), CV_32F), gy(gx.size(), CV_32F);
        for (int y = 0; y < gx.rows; y++) {
            for (int x = 0; x < gx.cols; x++) {
                float u = (x * 4 + .5f) * pixels.cols / image.cols - .5f;
                gx.at<float>(y, x) = (mirror ? pixels.cols - 1 - u : u) / 4;
                gy.at<float>(y, x) = ((y * 4 + .5f) * pixels.rows / image.rows - .5f) / 4;
            }
        }
        cv::Mat weight;
        for (int ch = 0; ch < 9; ch++) {
            int src = mirror && ch >= 3 ? 3 + (ch - 3 + 3) % 6 : ch;
            cv::Mat aligned;
            cv::remap(maps[src], aligned, gx, gy, cv::INTER_LINEAR, cv::BORDER_REPLICATE);
            if (ch < 3) {
                if (ch == 2) {
                    weight = aligned.mul(aligned);
                    weights += weight;
                }
                total[ch] += aligned.mul(aligned).mul(aligned);
            } else {
                total[ch] += aligned.mul(weight);
            }
        }
    }
    cv::max(weights, 1e-10, weights);
    for (int ch = 0; ch < 9; ch++) {
        if (ch < 3) {
            cv::pow(total[ch] / 5, 1. / 3, total[ch]);
        } else {
            cv::divide(total[ch], weights, total[ch]);
        }
        // Saturated FP16 bits can round to 1 + one Float ULP during weighted
        // fusion on arm64. Rust validates all nine probability planes strictly.
        cv::min(total[ch], 1., total[ch]);
    }
    return total;
}
Page readViews(const cv::Mat &rgb, double initial, PitchChoice choice, int side, const Document &doc,
               const PatternOdds &odds, const Predict &forward, const Progress &progress) {
    const auto &cfg = doc.probe;
    const auto &r = doc.relief;
    double pitch = choice.pitch;
    auto native = resizePage(rgb, pitch, doc.reader.max_edge_px);
    auto maps = forward(native);
    bool rejected = false;
    if (pitch != initial && choice.regions == 1) {
        auto quality = geometryScore(maps, cfg);
        if (quality && *quality <= cfg.page_quality) {
            rejected = true;
            pitch = initial;
            native = resizePage(rgb, pitch, doc.reader.max_edge_px);
            maps = forward(native);
        }
    }
    if (int(cellsAt(maps, r.center_floor).xy.size()) < cfg.sparse_centers) {
        std::set<uchar> colors;
        for (int y = 0; y < native.rows && int(colors.size()) <= cfg.texture_levels;
             y += cfg.texture_stride_px) {
            for (int x = 0; x < native.cols; x += cfg.texture_stride_px) {
                colors.insert(native.at<cv::Vec3b>(y, x)[0]);
            }
        }
        if (int(colors.size()) > cfg.texture_levels) {
            double best = geometryScore(maps, cfg).value_or(0), selected = pitch;
            for (double f : {1., .5, 2.}) {
                double p = initial * f;
                if (p == pitch || (rejected && p == choice.pitch)) {
                    continue;
                }
                auto image = resizePage(rgb, p, doc.reader.max_edge_px);
                if (image.size() == native.size()) {
                    continue;
                }
                auto m = forward(image);
                double q = geometryScore(m, cfg).value_or(0);
                if (q > std::max(cfg.page_quality, best + cfg.page_gain)) {
                    best = q;
                    native = image;
                    maps = m;
                    selected = p;
                }
            }
            pitch = selected;
        }
    }
    View view{maps, {rgb.size(), native.size(), pitch}};
    auto scale = view.frame.scale();
    double canonical = pitch * (scale.x + scale.y) / 2;
    progress(.4);
    auto field = lightField(native, maps, canonical, doc, side != DB_SIDE_DOUBLE);
    if (field && field->source) {
        auto opposite = restore(forward(reversed(native, 0)));
        progress(.83);
        auto blended = blendRadial(maps, opposite, *field->source, doc.radial.blend_band);
        auto page = decode(blended, view.frame, false, doc);
        page.radial = true;
        page.rejectedPitch = rejected;
        return page;
    }
    cv::Mat reading = native;
    int sign = 1;
    if (field) {
        auto f = *field;
        bool mixed = f.above > r.mixed_minority && f.above < 1 - r.mixed_minority;
        if (mixed && std::abs(f.axis.y) < r.oblique_max_y && f.coherence > r.mixed_coherence &&
            f.sites >= r.oblique_sites && std::abs(f.axis.y) > 1e-5 && side != DB_SIDE_SINGLE) {
            auto plus = normalizeRelief(native, maps, canonical, f.axis, r),
                 minus = normalizeRelief(native, maps, canonical, -f.axis, r);
            auto positive = forward(plus), negative = forward(minus);
            auto a = handedness(positive, odds, r), b = handedness(negative, odds, r);
            if (a && b && *b > *a + r.handedness_gain) {
                sign = -1;
            }
            view.maps = sign > 0 ? positive : negative;
            reading = sign > 0 ? plus : minus;
        } else if (side != DB_SIDE_DOUBLE &&
                   (f.above < 1 - r.mixed_minority || f.coherence < r.reflect_coherence)) {
            auto alt = restore(forward(reversed(native, 0)));
            if (preferReflection(maps, alt, f, side, r)) {
                view.reflected = true;
                sign = -1; // Field axis was measured before reflection.
                view.maps = alt;
            }
        }
        view.singleFace = f.sites >= r.adaptive_sites &&
                          (f.above > 1 - r.single_minority || f.above < r.single_minority) &&
                          (f.coherence > r.single_coherence ||
                           (f.sites >= r.dense_sites && std::abs(f.above - .5) > r.dense_bias));
    }
    progress(.55);
    bool magnified = view.singleFace && side != DB_SIDE_DOUBLE;
    if (magnified) {
        strongest(view, rgb, forward, doc);
    } else if (view.reflected) {
        reading = reversed(native, 0);
        view.maps = restore(combine(restore(view.maps), reading, forward, doc));
    } else {
        view.maps = combine(view.maps, reading, forward, doc);
    }
    progress(.83);
    bool mixed = side != DB_SIDE_SINGLE && field && field->sites >= r.adaptive_sites && !view.singleFace &&
                 field->above > r.mixed_minority && field->above < 1 - r.mixed_minority &&
                 field->coherence > r.mixed_coherence;
    if (mixed) {
        verifySites(view.maps, maps, native, canonical, field->axis * sign, doc);
    }
    progress(.92);
    auto page = decode(view.maps, view.frame, magnified, doc);
    if (mixed && std::abs(field->axis.x) >= r.registration_min_x && field->sites >= r.registration_sites) {
        page.registered =
            registerPage(page, maps, view.maps, native, view.frame, canonical, field->axis * sign, doc);
        if (!page.registered) {
            if (auto extra = bindingView(page, view.frame, reading, forward, doc)) {
                if (view.reflected)
                    *extra = restore(*extra);
                verifySites(*extra, maps, native, canonical, field->axis * sign, doc);
                mergeBinding(view.maps, *extra);
                page = decode(view.maps, view.frame, false, doc);
                page.expandedBinding = true;
            }
        }
    }
    page.rejectedPitch = rejected;
    page.verificationSign = mixed ? sign : 0;
    return page;
}
} // namespace printed
