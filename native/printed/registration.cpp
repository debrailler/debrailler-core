// Separates the staggered front and rear dot grids. All registration distances are in dot pitches.
#include "reader.hpp"

namespace printed {
namespace {
using Terms = std::array<double, 18>;
Terms terms(Point p) {
    double x = p.x, y = p.y;
    Terms t = {1, x, y, x * y, x * x, y * y, x * x * y, x * y * y, x * x * x, y * y * y};
    int i = 10;
    for (double k : {-.65, -.33, 0., .33, .65}) {
        t[i++] = std::pow(std::max(0., x - k), 3);
    }
    for (double k : {-.5, 0., .5}) {
        t[i++] = std::pow(std::max(0., y - k), 3);
    }
    return t;
}
Point applyFit(const Terms &t, const cv::Mat &c) {
    Point p;
    for (int j = 0; j < 18; j++) {
        auto row = c.ptr<double>(j);
        p.x += row[0] * t[j];
        p.y += row[1] * t[j];
    }
    return p;
}
struct Samples {
    std::vector<Terms> design;
    Points residual;
    std::vector<double> weight;
    void add(Terms t, Point p, double w) {
        design.push_back(t);
        residual.push_back(p);
        weight.push_back(w);
    }
};
// Ridge-regularized IRLS limits extrapolation at the page margins and downweights mismatched dots.
cv::Mat robust(const Samples &s, double cutoff = .19) {
    auto weights = s.weight;
    cv::Mat coeff;
    for (int pass = 0; pass < 7; pass++) {
        cv::Mat normal = cv::Mat::eye(18, 18, CV_64F) * .0008, target = cv::Mat::zeros(18, 2, CV_64F);
        for (size_t i = 0; i < s.design.size(); i++) {
            auto &t = s.design[i];
            for (int a = 0; a < 18; a++) {
                double value = t[a] * weights[i];
                auto row = normal.ptr<double>(a);
                for (int b = 0; b <= a; b++) {
                    row[b] += value * t[b];
                }
                target.at<double>(a, 0) += value * s.residual[i].x;
                target.at<double>(a, 1) += value * s.residual[i].y;
            }
        }
        cv::completeSymm(normal, true);
        if (!cv::solve(normal, target, coeff, cv::DECOMP_CHOLESKY)) {
            throw std::runtime_error("Singular registration system.");
        }
        for (size_t i = 0; i < weights.size(); i++) {
            weights[i] =
                s.weight[i] /
                std::max(1., std::pow(norm(s.residual[i] - applyFit(s.design[i], coeff)) / cutoff, 2));
        }
    }
    return coeff;
}
struct Register {
    std::vector<Slot> slots;
    Points centers;
    std::vector<Sites> sites;
    std::vector<Terms> design;
    Point col, row;
};
std::optional<Register> fitFront(const Page &page, const Points &points, const Observations &obs,
                                 const Tree &tree, const Document &doc) {
    const auto &cfg = doc.registration;
    std::vector<double> scores;
    for (auto c : page.cells) {
        scores.push_back(c.score);
    }
    auto grid = fitGrid(points, scores, doc);
    if (!grid) {
        return {};
    }
    int x0 = INT_MAX, y0 = INT_MAX, x1 = INT_MIN, y1 = INT_MIN;
    Points indices;
    for (auto p : points) {
        auto [x, y] = grid->index(p);
        indices.emplace_back(x, y);
        x0 = std::min(x0, x);
        y0 = std::min(y0, y);
        x1 = std::max(x1, x);
        y1 = std::max(y1, y);
    }
    if (y1 - y0 < 2) {
        return {};
    }
    x0 -= cfg.margin_slots;
    x1 += cfg.margin_slots;
    y0 -= cfg.margin_slots;
    y1 += cfg.margin_slots;
    if (double(x1 - x0 + 1) * (y1 - y0 + 1) > cfg.max_slots) {
        return {};
    }
    Point mid((x0 + x1) * .5, (y0 + y1) * .5), span((x1 - x0) * .5, (y1 - y0) * .5);
    auto basis = [&](Point s) { return terms(div(s - mid, span)); };
    Register reg;
    reg.col = grid->axis * (grid->period.x / doc.geometry.nominal_cell_period);
    reg.row = Point(-grid->axis.y, grid->axis.x) * (grid->period.y / doc.geometry.nominal_row_period);
    Samples input;
    for (size_t i = 0; i < points.size(); i++) {
        int hits = 0;
        double sign = 0;
        for (int b = 0; b < 6; b++) {
            if (page.cells[i].pattern & (1 << b)) {
                auto n = tree.nearest(points[i] + reg.col * dots[b].x + reg.row * dots[b].y);
                if (n.distance < .40) {
                    hits++;
                    sign += std::tanh(obs.polarity[n.index] / .22);
                }
            }
        }
        sign /= std::max(1, hits);
        input.add(basis(indices[i]), points[i] - grid->position(indices[i]),
                  scores[i] * scores[i] * (.01 + std::pow(clip((sign + .1) / 1.1), 3)));
    }
    auto coeff = robust(input);
    for (int y = y0; y <= y1; y++) {
        for (int x = x0; x <= x1; x++) {
            reg.slots.emplace_back(x, y);
            reg.design.push_back(basis({double(x), double(y)}));
        }
    }
    reg.centers.resize(reg.slots.size());
    reg.sites.resize(reg.slots.size());
    auto fitted = [&](Point s) { return grid->position(s) + applyFit(basis(s), coeff); };
    for (int iteration = 0; iteration < 5; iteration++) {
        Samples adjustment;
        for (size_t i = 0; i < reg.slots.size(); i++) {
            auto [x, y] = reg.slots[i];
            Point s(x, y), center = fitted(s);
            reg.centers[i] = center;
            auto col = (fitted(s + Point(.2, 0)) - fitted(s - Point(.2, 0))) /
                       (.4 * doc.geometry.nominal_cell_period),
                 row = (fitted(s + Point(0, .2)) - fitted(s - Point(0, .2))) /
                       (.4 * doc.geometry.nominal_row_period);
            double mass = 0;
            Point residual;
            for (int b = 0; b < 6; b++) {
                auto p = center + col * dots[b].x + row * dots[b].y;
                reg.sites[i][b] = p;
                if (iteration == 4) {
                    continue;
                }
                auto n = tree.nearest(p);
                double w = std::pow(std::exp(-std::pow(n.distance / .31, 2)) * obs.strength[n.index] *
                                        clip(.12 + obs.polarity[n.index] / .42, .01, 1),
                                    1.5);
                mass += w;
                residual += (obs.xy[n.index] - p) * w;
            }
            if (mass > .10) {
                adjustment.add(reg.design[i], residual / mass, mass);
            }
        }
        if (iteration < 4) {
            if (adjustment.weight.size() < size_t(cfg.min_fit_slots)) {
                return {};
            }
            coeff += .8 * robust(adjustment, .20);
        }
    }
    return reg;
}
struct Rear {
    std::vector<Sites> sites;
    Points frontExamples, rearExamples;
    std::vector<double> distance;
};
// Search the stagger of the rear lattice independently; both faces must explain observed optical dots.
std::optional<Rear> fitRear(const Register &reg, const Observations &dots, const std::vector<int> &positive,
                            const std::vector<int> &negative, const Document::Registration &cfg) {
    Points sites;
    for (auto &cell : reg.sites) {
        sites.insert(sites.end(), cell.begin(), cell.end());
    }
    Tree tree(sites);
    std::vector<double> front;
    for (auto p : dots.xy) {
        front.push_back(tree.nearest(p).distance);
    }
    double supported = 0;
    for (int i : positive) {
        supported += front[i] < cfg.support_radius;
    }
    if (supported / positive.size() < cfg.front_support) {
        return {};
    }
    double best = -1;
    Point shift;
    size_t stride = (negative.size() + cfg.back_search_sites - 1) / cfg.back_search_sites;
    for (int y = 0; y < 25; y++) {
        for (int x = 0; x < 17; x++) {
            Point offset = reg.col * (-1.16 + x * 2.32 / 16) + reg.row * (-1.9 + y * 3.8 / 24);
            double value = 0;
            for (size_t j = 0; j < negative.size(); j += stride) {
                value += std::exp(-std::pow(tree.nearest(dots.xy[negative[j]] - offset).distance / .22, 2));
            }
            if (value > best) {
                best = value;
                shift = offset;
            }
        }
    }
    Rear rear;
    Samples residual;
    double backSupport = 0, frontSupport = 0;
    for (auto p : dots.xy) {
        rear.distance.push_back(tree.nearest(p - shift).distance);
    }
    for (int i : negative) {
        backSupport += rear.distance[i] < cfg.support_radius;
        frontSupport += front[i] < cfg.support_radius;
        if (rear.distance[i] >= cfg.back_radius) {
            continue;
        }
        int n = tree.nearest(dots.xy[i] - shift).index;
        residual.add(reg.design[n / 6], dots.xy[i] - sites[n] - shift, 1.);
        if (dots.strength[i] > cfg.example_floor) {
            rear.rearExamples.push_back(dots.xy[i]);
        }
    }
    if (backSupport / negative.size() < cfg.back_support ||
        (backSupport - frontSupport) / negative.size() < cfg.back_gain ||
        residual.weight.size() < size_t(cfg.min_examples)) {
        return {};
    }
    for (int i : positive) {
        if (front[i] < cfg.front_radius && dots.strength[i] > cfg.example_floor) {
            rear.frontExamples.push_back(dots.xy[i]);
        }
    }
    if (std::min(rear.frontExamples.size(), rear.rearExamples.size()) < size_t(cfg.min_examples)) {
        return {};
    }
    auto warp = robust(residual);
    rear.sites = reg.sites;
    for (size_t i = 0; i < rear.sites.size(); i++) {
        for (auto &p : rear.sites[i]) {
            p += shift + applyFit(reg.design[i], warp);
        }
    }
    return rear;
}
// Build the normalized optical template from matched examples on this face of this sheet.
cv::Mat profile(const cv::Mat &detail, const Points &examples, double pitch,
                const Document::Registration &cfg) {
    int r = rounded(cfg.profile_radius * pitch), w = 2 * r + 1,
        stride = int((examples.size() + cfg.max_examples - 1) / cfg.max_examples);
    std::vector<std::vector<double>> samples(w * w);
    for (size_t i = 0; i < examples.size(); i += stride) {
        Point center = examples[i] * pitch;
        std::vector<double> patch;
        double mean = 0, ss = 0;
        for (int y = -r; y <= r; y++) {
            for (int x = -r; x <= r; x++) {
                double v = sample(detail, center + Point(x, y));
                patch.push_back(v);
                mean += v;
            }
        }
        mean /= patch.size();
        for (auto &v : patch) {
            v -= mean;
            ss += v * v;
        }
        double scale = std::max(1., std::sqrt(ss / patch.size()));
        for (size_t j = 0; j < patch.size(); j++) {
            samples[j].push_back(patch[j] / scale);
        }
    }
    cv::Mat kernel(w, w, CV_32F);
    for (int j = 0; j < w * w; j++) {
        kernel.ptr<float>()[j] = quantile(std::move(samples[j]));
    }
    cv::Mat corr, amplitude;
    cv::matchTemplate(detail, kernel, corr, cv::TM_CCOEFF_NORMED);
    cv::copyMakeBorder(corr, corr, r, r, r, r, cv::BORDER_CONSTANT);
    cv::filter2D(detail, amplitude, -1, kernel);
    amplitude /= std::max(1e-6, kernel.dot(kernel)) * 2;
    cv::max(amplitude, 0, amplitude);
    cv::min(amplitude, 1, amplitude);
    return corr.mul(amplitude);
}
struct Peak {
    Point pos;
    double value = -INFINITY;
};
Peak peak(const cv::Mat &response, Point site, double pitch, const Document::Registration &cfg) {
    Peak best;
    for (int y = -2; y <= 2; y++) {
        for (int x = -2; x <= 2; x++) {
            Point offset = Point(x, y) * (cfg.peak_radius / 2);
            double value = sample(response, (site + offset) * pitch) - cfg.peak_penalty * norm(offset);
            if (value > best.value) {
                best = {site + offset, value};
            }
        }
    }
    return best;
}
std::pair<double, Bits> neuralBits(const Maps &m, Point c, double pitch, const Document::Registration &cfg) {
    double best = -INFINITY, heat = 0;
    Point at;
    for (int y = -2; y <= 2; y++) {
        for (int x = -2; x <= 2; x++) {
            Point offset = Point(x, y) * (cfg.center_radius / 2), p = (c + offset) * (pitch / 4);
            double v = sample(m[2], p), score = v - cfg.center_penalty * offset.dot(offset);
            if (score > best) {
                best = score;
                at = p;
                heat = v;
            }
        }
    }
    Bits bits;
    for (int j = 0; j < 6; j++) {
        bits[j] = sample(m[3 + j], at);
    }
    return {heat, bits};
}
// A separately aligned header or curved edge can fall outside an otherwise good registration.
bool preserve(const Page &original, const Points &points, const Observations &obs, const Tree &tree,
              const Register &reg, Page &kept, const Points &centers, const Document &doc) {
    const auto &accept = doc.acceptance;
    Tree fitted(centers);
    std::vector<Neighbor> nearest;
    std::vector<bool> confirmed;
    std::vector<double> lostConfidence;
    bool all = true;
    std::map<int, std::vector<int>> byRow;
    for (size_t i = 0; i < points.size(); i++) {
        auto c = original.cells[i];
        auto n = fitted.nearest(points[i]);
        nearest.push_back(n);
        int pos = 0, neg = 0;
        for (int b = 0; b < 6; b++) {
            if (c.pattern & (1 << b)) {
                auto d = tree.nearest(points[i] + reg.col * dots[b].x + reg.row * dots[b].y);
                if (d.distance < accept.confirmed_distance) {
                    pos += obs.polarity[d.index] > accept.confirmed_polarity;
                    neg += obs.polarity[d.index] < -accept.confirmed_polarity;
                }
            }
        }
        bool good = !neg && pos >= accept.confirmed_fraction * __builtin_popcount(unsigned(c.pattern));
        if (n.distance > accept.lost_distance) {
            lostConfidence.push_back(c.score);
            all &= good;
        }
        confirmed.push_back(good && c.score >= accept.confirmed_score);
        byRow[c.slot.second].push_back(int(i));
    }
    if (lostConfidence.empty()) {
        return true;
    }
    if (all && quantile(lostConfidence) >= accept.confirmed_score) {
        return false;
    }
    std::set<Slot> occupied;
    for (auto c : kept.cells) {
        occupied.insert(c.slot);
    }
    Point step = reg.col * doc.geometry.nominal_cell_period;
    for (auto &[r, ids] : byRow) {
        Points anchors;
        std::vector<int> indices, missing;
        std::set<int> lines;
        bool allConfirmed = true;
        for (int i : ids) {
            allConfirmed &= confirmed[i];
            if (nearest[i].distance > accept.lost_distance) {
                if (confirmed[i]) {
                    missing.push_back(i);
                }
            } else {
                anchors.push_back(points[i]);
                indices.push_back(i);
                lines.insert(kept.cells[nearest[i].index].slot.second);
            }
        }
        if (missing.empty()) {
            continue;
        }
        if (anchors.empty()) {
            if (allConfirmed) {
                return false;
            }
            continue;
        }
        if (lines.size() != 1) {
            return false;
        }
        Tree nearby(anchors);
        for (int i : missing) {
            int j = indices[nearby.nearest(points[i]).index];
            double disp = (points[i] - points[j]).dot(step) / step.dot(step);
            Slot key = kept.cells[nearest[j].index].slot;
            key.first += rounded(disp);
            if (std::abs(disp - rounded(disp)) > accept.max_slot_error || !occupied.insert(key).second) {
                continue;
            }
            auto c = original.cells[i];
            c.slot = key;
            kept.cells.push_back(c);
        }
    }
    return true;
}
} // namespace
bool registerPage(Page &page, const Maps &raw, const Maps &maps, const cv::Mat &image, const Frame &frame,
                  double pitch, Point axis, const Document &doc) {
    const auto &cfg = doc.registration;
    const auto &accept = doc.acceptance;
    if (page.cells.size() < size_t(cfg.min_cells) || page.cells.size() > size_t(cfg.max_cells) ||
        pitch < cfg.min_pitch_px || pitch > cfg.max_pitch_px ||
        std::min(image.cols, image.rows) <= 2 * rounded(cfg.profile_radius * pitch)) {
        return false;
    }
    auto gray = grayFloat(image);
    auto obs = opticalDots(raw, maps, gray, pitch, axis, cfg.dot_floor, false, doc);
    std::vector<double> strongAbs;
    for (size_t i = 0; i < obs.xy.size(); i++) {
        obs.xy[i] /= pitch;
        if (obs.strength[i] > cfg.strong_floor) {
            strongAbs.push_back(std::abs(obs.polarity[i]));
        }
    }
    if (strongAbs.size() < size_t(2 * cfg.min_face_sites)) {
        return false;
    }
    // Normalize polarity by typical strong-dot contrast (same 1.5 / 0.24 noise floor as verifySites).
    double polScale = std::max(doc.verification.noise_floor / doc.verification.median_fraction,
                               quantile(std::move(strongAbs)));
    std::vector<int> positive, negative;
    for (size_t i = 0; i < obs.xy.size(); i++) {
        obs.polarity[i] /= polScale;
        if (obs.strength[i] > cfg.strong_floor) {
            if (obs.polarity[i] > cfg.polarity_floor) {
                positive.push_back(int(i));
            } else if (obs.polarity[i] < -cfg.polarity_floor) {
                negative.push_back(int(i));
            }
        }
    }
    if (std::min(positive.size(), negative.size()) < size_t(cfg.min_face_sites)) {
        return false;
    }
    Points points;
    for (auto c : page.cells) {
        points.push_back(frame.map(c.p) * (4 / pitch));
    }
    Tree tree(obs.xy), old(points);
    auto reg = fitFront(page, points, obs, tree, doc);
    if (!reg) {
        return false;
    }
    auto rear = fitRear(*reg, obs, positive, negative, cfg);
    if (!rear) {
        return false;
    }
    cv::Mat detail = gray - blur(gray, cfg.detail_blur * pitch);
    auto response = profile(detail, rear->rearExamples, pitch, cfg);
    Points rearPositions;
    std::vector<double> opposite;
    for (auto &sites : rear->sites) {
        for (auto site : sites) {
            auto p = peak(response, site, pitch, cfg);
            rearPositions.push_back(p.pos);
            opposite.push_back(p.value);
        }
    }
    response = profile(detail, rear->frontExamples, pitch, cfg);
    Tree reverse(rearPositions);
    struct Vote {
        Cell cell;
        bool anchor, known, neighbor, extend;
        double peak;
    };
    std::vector<Vote> votes;
    std::map<int, std::vector<int>> anchors;
    for (size_t i = 0; i < reg->slots.size(); i++) {
        Point c = reg->centers[i], at = c * (pitch / 4);
        auto n = old.nearest(c);
        auto orig = page.cells[n.index];
        bool known = n.distance < cfg.known_radius;
        auto [f, fb] = neuralBits(maps, c, pitch, cfg);
        auto [r, rb] = neuralBits(raw, c, pitch, cfg);
        Bits probability;
        double highest = 0, support = 0, count = 0;
        for (int b = 0; b < 6; b++) {
            auto site = reg->sites[i][b];
            auto p = peak(response, site, pitch, cfg);
            auto o = reverse.nearest(p.pos);
            double overlap =
                std::exp(-.5 * std::pow(o.distance / cfg.overlap_sigma, 2)) * clip(opposite[o.index]);
            double optical =
                clip((p.value - cfg.optical_floor - cfg.overlap_cost * overlap) / cfg.optical_range);
            auto dot = tree.nearest(site);
            int j = dot.index;
            double strength = std::exp(-std::pow(dot.distance / cfg.vote_sigma, 2)) *
                              clip(obs.strength[j] / cfg.vote_strength);
            double separation = clip((rear->distance[j] - dot.distance + cfg.separation_offset) /
                                     cfg.separation_range),
                   sign = clip(cfg.sign_bias + obs.polarity[j] / cfg.sign_range);
            double physical =
                cfg.geometry_weight * clip(cfg.geometry_gain * strength *
                                           (1 - cfg.separation_weight + cfg.separation_weight * separation) *
                                           (1 - cfg.polarity_weight + cfg.polarity_weight * sign)) +
                (1 - cfg.geometry_weight) * optical;
            bool previous =
                n.distance < cfg.bits_radius ? bool(orig.pattern & (1 << b)) : sample(maps[3 + b], at) > .5;
            highest = std::max(highest, physical);
            if (previous) {
                support += physical;
                count++;
            }
            double neural = (f * f * fb[b] + r * r * rb[b]) / std::max(1e-6, f * f + r * r);
            probability[b] =
                (physical + (known ? cfg.old_weight * previous + (1 - cfg.old_weight) * neural : neural)) / 2;
        }
        support /= std::max(1., count);
        bool anchor = (known && support > accept.anchor_support) ||
                      (highest > accept.anchor_peak && sample(maps[2], at) > accept.anchor_center);
        auto slot = reg->slots[i];
        if (anchor) {
            anchors[slot.second].push_back(int(i));
        }
        Cell cell{frame.image(at), pattern(probability),
                  *std::max_element(probability.begin(), probability.end()), slot};
        votes.push_back({cell, anchor, known && orig.score > accept.known_confidence,
                         (known && support > accept.known_support) ||
                             (f > accept.fused_center && highest > accept.neighbor_peak &&
                              support > accept.fused_support),
                         r > accept.raw_center && highest > accept.neighbor_peak, highest});
    }
    Page kept;
    Points surviving;
    for (size_t i = 0; i < votes.size(); i++) {
        auto v = votes[i];
        auto c = v.cell;
        auto it = anchors.find(c.slot.second);
        if (it == anchors.end()) {
            continue;
        }
        auto &ids = it->second;
        int gap = INT_MAX;
        double sum = 0;
        for (int j : ids) {
            gap = std::min(gap, std::abs(votes[j].cell.slot.first - c.slot.first));
            sum += votes[j].peak;
        }
        if (ids.size() < size_t(accept.long_row_anchors) && sum / ids.size() < accept.short_row_peak) {
            continue;
        }
        if (!(v.anchor || v.known || (gap <= accept.neighbor_slots && v.neighbor) ||
              (gap <= accept.raw_slots && v.extend))) {
            continue;
        }
        if (!c.pattern || c.p.x < 0 || c.p.y < 0 || c.p.x >= frame.source.width ||
            c.p.y >= frame.source.height) {
            continue;
        }
        kept.cells.push_back(c);
        surviving.push_back(reg->centers[i]);
    }
    if (kept.cells.size() < accept.min_retained * points.size() ||
        !preserve(page, points, obs, tree, *reg, kept, surviving, doc)) {
        return false;
    }
    page.cells = std::move(kept.cells);
    compactRows(page);
    return true;
}
} // namespace printed
