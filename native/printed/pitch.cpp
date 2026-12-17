// Estimates native dot spacing by autocorrelation, then probes competing scales on sampled patches.
#include "reader.hpp"

namespace printed {
static std::vector<int> origins(int length, int patch, int budget) {
    int hop = patch / 2, count = std::min(budget, 1 + (length - patch + hop - 1) / hop);
    if (count == 1) {
        return {(length - patch) / 2};
    }
    std::vector<int> out;
    for (int i = 0; i < count; i++) {
        out.push_back(i * (length - patch) / (count - 1));
    }
    return out;
}

double estimatePitch(const cv::Mat &gray, bool full, const cv::FileNode &cfg) {
    auto get = [&](const char *key) {
        auto node = cfg[key];
        if (node.empty()) {
            throw std::invalid_argument(std::string("Missing pitch setting ") + key);
        }
        return double(node);
    };
    double scale = std::min(1., get("long_edge_px") / std::max(gray.rows, gray.cols));
    cv::Mat small;
    cv::resize(gray, small,
               {std::max(1, rounded(gray.cols * scale)), std::max(1, rounded(gray.rows * scale))}, 0, 0,
               cv::INTER_AREA);
    int s = std::min({int(get("patch_px")), small.rows, small.cols});
    double flank = get("flank_fraction"), upper = get("max_cell_period"), lower = get("min_cell_period");
    double minPitch = get("min_spacing_px"), step = get("pitch_step_px"), tilt = get("max_tilt_deg"),
           da = get("tilt_step_deg");
    int nperiod = get("cell_period_samples"), budget = get("patches_per_axis");
    if (step <= 0 || da <= 0 || minPitch <= 0 || tilt < 0 || budget < 1 || nperiod < 2 || s < 1 ||
        upper < lower || lower <= 0 || flank <= 0 || flank >= 1) {
        throw std::invalid_argument("Invalid pitch settings.");
    }
    double limit = ((s - 1) / 2) / (std::max(2., upper) * (1 + flank)),
           fallback = std::max(1., gray.cols / 98.);
    if (minPitch + step >= limit) {
        return fallback;
    }
    cv::Mat lum;
    small.convertTo(lum, CV_32F);
    std::vector<double> residuals;
    residuals.reserve((small.rows / 2) * (small.cols / 2));
    for (int y = 0; y + 1 < small.rows; y += 2) {
        for (int x = 0; x + 1 < small.cols; x += 2) {
            residuals.push_back(std::abs(lum.at<float>(y, x) - lum.at<float>(y, x + 1) -
                                         lum.at<float>(y + 1, x) + lum.at<float>(y + 1, x + 1)));
        }
    }
    double sigma = quantile(std::move(residuals)) / (2 * .67448975),
           variance = std::max(sigma * sigma, 1. / 12);
    double prior = std::max(1., small.cols / 98.);
    cv::Mat detail = lum - blur(lum, full ? prior / (std::sqrt(2.) * CV_PI) : get("background_sigma_px"));
    cv::Mat energy = blur(detail.mul(detail), full ? prior / 2 : get("contrast_sigma_px")), denom;
    cv::sqrt(energy + std::max(variance, get("min_contrast_variance")), denom);
    cv::Mat signal = detail / denom, window(s, s, CV_32F);
    for (int y = 0; y < s; y++) {
        for (int x = 0; x < s; x++) {
            window.at<float>(y, x) =
                .25 * (1 - std::cos(2 * CV_PI * y / (s - 1))) * (1 - std::cos(2 * CV_PI * x / (s - 1)));
        }
    }
    double noisePower = variance * window.dot(window);
    int angles = std::ceil(tilt / da);
    double repeat = get("second_repeat_weight"), column = get("column_weight"), cell = get("cell_weight");
    int count = std::ceil((limit - minPitch) / step);
    std::vector<double> votes(count);
    for (int y : origins(small.rows, s, budget)) {
        for (int x : origins(small.cols, s, budget)) {
            cv::Rect box(x, y, s, s);
            cv::Mat raw = detail(box).mul(window);
            if (raw.dot(raw) <= noisePower) {
                continue;
            }
            cv::Mat fft, ac;
            cv::dft(signal(box).mul(window), fft, cv::DFT_COMPLEX_OUTPUT);
            cv::mulSpectrums(fft, fft, fft, 0, true);
            cv::idft(fft, ac, cv::DFT_REAL_OUTPUT | cv::DFT_SCALE);
            ac /= ac.at<float>(0, 0);
            // Match the desktop float remap at the fftshifted origin. Reducing
            // lags to 1/32 px can change the winning pitch on close votes.
            auto lag = [&](float dx, float dy) {
                float x = dx + s / 2, y = dy + s / 2;
                int col = int(std::floor(x)), row = int(std::floor(y));
                float u = x - col, v = y - row;
                int gx = (col + s - s / 2) % s, gy = (row + s - s / 2) % s;
                return (1 - v) * ((1 - u) * ac.at<float>(gy, gx) + u * ac.at<float>(gy, (gx + 1) % s)) +
                       v * ((1 - u) * ac.at<float>((gy + 1) % s, gx) +
                            u * ac.at<float>((gy + 1) % s, (gx + 1) % s));
            };
            auto peak = [&](float dx, float dy) {
                float inner = 1 - flank, outer = 1 + flank;
                return lag(dx, dy) - .5 * (lag(inner * dx, inner * dy) + lag(outer * dx, outer * dy));
            };
            for (int i = 0; i < count; i++) {
                double p = minPitch + i * step, best = 0;
                for (int a = -angles; a <= angles; a++) {
                    double theta = tilt * a / std::max(1, angles) * CV_PI / 180;
                    float dx = p * std::sin(theta), dy = p * std::cos(theta);
                    double horizontal = -INFINITY;
                    for (int k = 0; k < nperiod; k++) {
                        float ratio = lower + (upper - lower) * k / (nperiod - 1);
                        horizontal = std::max(horizontal, peak(ratio * dy, -ratio * dx));
                    }
                    best = std::max(best, peak(dx, dy) + repeat * peak(2 * dx, 2 * dy) +
                                              column * peak(dy, -dx) + cell * horizontal);
                }
                votes[i] += best;
            }
        }
    }
    auto best = std::max_element(votes.begin(), votes.end());
    return *best > 0 ? (minPitch + (best - votes.begin()) * step) / scale : fallback;
}

struct Evidence {
    int centers = 0, measured = 0, matched = 0;
    double quality = 0;
};
static Evidence evidence(const Maps &m, const Document::Probe &cfg) {
    Evidence e;
    auto peaks = cellsAt(m, cfg.center_floor);
    e.centers = int(peaks.xy.size());
    e.quality = quantile(std::move(peaks.quality));
    for (int h = 0; h < 2; h++) {
        auto found = maxima(m[h], cfg.dot_floor);
        if (found.size() < 2) {
            continue;
        }
        Points pts(found.begin(), found.end());
        Tree tree(pts);
        for (Point p : pts) {
            auto near = tree.query(p, 2)[1];
            Point d = p - pts[near.index];
            e.matched += near.distance >= cfg.min_distance && near.distance <= cfg.max_distance &&
                         std::min(std::abs(d.x), std::abs(d.y)) <= 1;
        }
        e.measured += pts.size();
    }
    return e;
}
std::optional<double> geometryScore(const Maps &m, const Document::Probe &cfg) {
    auto e = evidence(m, cfg);
    if (e.centers < cfg.page_centers || e.measured < cfg.page_sites)
        return {};
    return e.quality * e.matched / e.measured;
}
static Points sampleCenters(const cv::Mat &gray, double pitch, const Document::Probe &cfg) {
    double scale = std::min(1., double(cfg.max_edge_px) / std::max(gray.rows, gray.cols));
    cv::Mat small;
    cv::resize(gray, small,
               {std::max(1, rounded(gray.cols * scale)), std::max(1, rounded(gray.rows * scale))}, 0, 0,
               cv::INTER_AREA);
    small.convertTo(small, CV_32F);
    cv::Mat detail, energy;
    cv::absdiff(small, blur(small, std::max(cfg.blur_px, cfg.blur_pitch * pitch * scale)), detail);
    cv::min(detail, cfg.contrast_clip, detail);
    int k = std::max(3, rounded(cfg.energy_pitch * pitch * scale));
    cv::boxFilter(detail, energy, -1, {k, k});
    auto split = [](int n, int parts, int i) { return (n / parts) * i + std::min(i, n % parts); };
    Points centers;
    for (int row = 0; row < cfg.region_rows; row++) {
        for (int col = 0; col < cfg.region_columns; col++) {
            int x = split(small.cols, cfg.region_columns, col), y = split(small.rows, cfg.region_rows, row),
                w = split(small.cols, cfg.region_columns, col + 1) - x,
                h = split(small.rows, cfg.region_rows, row + 1) - y;
            if (!w || !h) {
                continue;
            }
            float best = -1;
            Point center;
            for (double a : {.12, .3, .5, .7, .88}) {
                for (double b : {.12, .3, .5, .7, .88}) {
                    int i = y + int(a * (h - 1)), j = x + int(b * (w - 1));
                    float value = energy.at<float>(i, j);
                    if (value > best) {
                        best = value;
                        center = {j / scale, i / scale};
                    }
                }
            }
            centers.push_back(center);
        }
    }
    return centers;
}
PitchChoice probePitch(const cv::Mat &rgb, const cv::Mat &gray, double initial, int side,
                       const Predict &predict, const Document::Probe &cfg) {
    std::array<int, 3> regions{};
    auto centers = sampleCenters(gray, initial, cfg);
    std::array<double, 3> factors = {1, .5, 2}, scores{};
    for (int f = 0; f < 3; f++) {
        for (int flip = 0; flip <= (side != DB_SIDE_DOUBLE); flip++) {
            int inner = rounded(224 / factors[f]), k = inner + 64, grid = DB_TILE_RGB_SIZE / k;
            double scale = initial * factors[f] / 16, ys = flip ? -scale : scale;
            std::vector<double> quality, spacing;
            for (size_t start = 0; start < centers.size(); start += grid * grid) {
                cv::Mat tile(DB_TILE_RGB_SIZE, DB_TILE_RGB_SIZE, CV_8UC3, cv::Scalar::all(114));
                int n = std::min(grid * grid, int(centers.size() - start));
                for (int j = 0; j < n; j++) {
                    auto p = centers[start + j];
                    cv::Matx23f affine(scale, 0, p.x - scale * (k - 1) / 2, 0, ys, p.y - ys * (k - 1) / 2);
                    cv::Mat roi = tile(cv::Rect(j % grid * k, j / grid * k, k, k));
                    cv::warpAffine(rgb, roi, affine, {k, k}, cv::INTER_LINEAR | cv::WARP_INVERSE_MAP,
                                   cv::BORDER_REPLICATE);
                }
                auto m = predict(tile);
                for (int j = 0; j < n; j++) {
                    Maps patch;
                    cv::Rect box((j % grid * k + 32) / 4, (j / grid * k + 32) / 4, inner / 4, inner / 4);
                    for (int ch = 0; ch < 9; ch++) {
                        patch[ch] = m[ch](box);
                    }
                    auto e = evidence(patch, cfg);
                    if (e.measured >= cfg.patch_sites) {
                        spacing.push_back(double(e.matched) / e.measured);
                    }
                    if (e.centers >= cfg.patch_centers) {
                        quality.push_back(e.quality);
                    }
                }
            }
            regions[f] = std::max(regions[f], int(spacing.size()));
            if (!quality.empty() && !spacing.empty()) {
                scores[f] = std::max(scores[f], quantile(spacing) * (.5 + .5 * quantile(quality)));
            }
        }
    }
    auto best = std::max_element(scores.begin(), scores.end());
    auto i = *best < cfg.min_score || *best - scores[0] < cfg.min_gain ? 0 : best - scores.begin();
    return {initial * factors[i], regions[i]};
}
} // namespace printed
