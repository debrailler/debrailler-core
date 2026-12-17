// Estimates illumination direction and verifies model bit predictions against local optical polarity.
#include "reader.hpp"
#include <opencv2/geometry.hpp>

namespace printed {
static Points observed(const Maps &m, double floor) {
    cv::Mat density;
    cv::max(m[0], m[1], density);
    Points out;
    for (auto p : maxima(density, floor)) {
        out.push_back(Point(p) * 4);
    }
    return out;
}
std::optional<Field> lightField(const cv::Mat &rgb, const Maps &m, double pitch, const Document &doc,
                                bool allowRadial) {
    const auto &cfg = doc.relief;
    auto soft = blur(grayFloat(rgb), std::max(1., pitch * cfg.blur_pitch));
    int half = std::max(1, rounded(pitch * cfg.offset_pitch));
    Points gradients, sites, selected;
    std::vector<double> lengths;
    for (Point p : observed(m, cfg.dot_floor)) {
        if (p.x < pitch || p.y < pitch || p.x >= rgb.cols - pitch || p.y >= rgb.rows - pitch) {
            continue;
        }
        int x = p.x, y = p.y;
        Point v{soft.at<float>(y, x + half) - soft.at<float>(y, x - half),
                soft.at<float>(y + half, x) - soft.at<float>(y - half, x)};
        sites.push_back(p);
        gradients.push_back(v);
        lengths.push_back(norm(v));
    }
    if (int(gradients.size()) < cfg.min_sites) {
        return {};
    }
    double cutoff = std::max(cfg.contrast_floor, quantile(lengths, cfg.contrast_quantile)), xx = 0, xy = 0,
           yy = 0;
    Points units;
    for (size_t i = 0; i < lengths.size(); i++) {
        if (lengths[i] > cutoff) {
            Point u = gradients[i] / lengths[i];
            selected.push_back(sites[i]);
            units.push_back(u);
            xx += u.x * u.x;
            xy += u.x * u.y;
            yy += u.y * u.y;
        }
    }
    if (int(units.size()) < cfg.min_vectors) {
        return {};
    }
    double angle = .5 * std::atan2(2 * xy, xx - yy);
    Point axis(std::cos(angle), std::sin(angle));
    if (axis.y > 0) {
        axis = -axis;
    }
    int above = 0;
    for (auto u : units) {
        above += u.dot(axis) > 0;
    }
    return Field{axis, double(above) / units.size(), .5 * (1 + std::hypot(xx - yy, 2 * xy) / (xx + yy)),
                 int(lengths.size()),
                 allowRadial ? radialSource(selected, units, rgb.size(), doc.radial) : std::nullopt};
}
cv::Mat normalizeRelief(const cv::Mat &rgb, const Maps &m, double pitch, Point axis,
                        const Document::Relief &cfg) {
    auto gray = grayFloat(rgb), smooth = blur(gray, std::max(1., pitch * cfg.derivative_blur));
    cv::Mat sx, sy, strength;
    cv::Sobel(smooth, sx, CV_32F, 1, 0);
    cv::Sobel(smooth, sy, CV_32F, 0, 1);
    cv::absdiff((sx * axis.x + sy * axis.y) / 8, cv::Scalar(0), strength);
    int radius = std::max(3, 2 * int(cfg.peak_radius * pitch) + 1);
    cv::Mat high;
    cv::dilate(strength, high, cv::Mat::ones(radius, radius, CV_8U));
    cv::Mat support = cv::Mat::zeros(gray.size(), CV_8U);
    for (Point p : observed(m, cfg.dot_floor)) {
        support.at<uchar>(p) = 1;
    }
    int size = 2 * rounded(pitch) + 1;
    cv::dilate(support, support, cv::getStructuringElement(cv::MORPH_ELLIPSE, {size, size}));
    cv::Mat mask = (strength == high) & (strength >= cfg.derivative_floor) & (support != 0);
    std::vector<cv::Point> peaks;
    cv::findNonZero(mask, peaks);
    if (peaks.empty()) {
        return rgb;
    }
    cv::Mat distance, labels;
    cv::distanceTransform(~mask, distance, labels, cv::DIST_L2, 5, cv::DIST_LABEL_PIXEL);
    std::vector<cv::Point> centers(peaks.size() + 1);
    for (auto p : peaks) {
        centers.at(labels.at<int>(p)) = p;
    }
    double angle = -CV_PI / 2 - std::atan2(axis.y, axis.x);
    float co = std::cos(angle), si = std::sin(angle);
    cv::Mat gx(gray.size(), CV_32F), gy(gray.size(), CV_32F);
    for (int y = 0; y < gray.rows; y++) {
        for (int x = 0; x < gray.cols; x++) {
            auto c = centers[labels.at<int>(y, x)];
            float dx = x - c.x, dy = y - c.y;
            gx.at<float>(y, x) = c.x + co * dx + si * dy;
            gy.at<float>(y, x) = c.y - si * dx + co * dy;
        }
    }
    cv::Mat detail = gray - blur(gray, std::max(1., pitch * cfg.background_blur)), rotated;
    cv::remap(detail, rotated, gx, gy, cv::INTER_LINEAR, cv::BORDER_REPLICATE);
    cv::Mat image = rgb.clone();
    for (int y = 0; y < gray.rows; y++) {
        for (int x = 0; x < gray.cols; x++) {
            float weight =
                clip((cfg.rotation_radius * pitch - distance.at<float>(y, x)) / (cfg.feather * pitch));
            float delta = weight * (rotated.at<float>(y, x) - detail.at<float>(y, x));
            auto &pixel = image.at<cv::Vec3b>(y, x);
            for (int c = 0; c < 3; c++) {
                pixel[c] = std::clamp(pixel[c] + delta, 0.f, 255.f);
            }
        }
    }
    return image;
}

Observations opticalDots(const Maps &raw, const Maps &m, const cv::Mat &gray, double pitch, Point axis,
                         float threshold, bool quantized, const Document &doc) {
    cv::Mat density;
    cv::max(raw[0], raw[1], density);
    cv::max(density, m[0], density);
    cv::max(density, m[1], density);
    cv::Mat soft =
        blur(gray, quantized ? std::max(1., doc.relief.blur_pitch * pitch) : doc.relief.blur_pitch * pitch);
    Observations out;
    for (auto p : maxima(density, threshold)) {
        if (p.x <= 1 || p.y <= 1 || p.x >= density.cols - 2 || p.y >= density.rows - 2 ||
            density.at<float>(p) <= threshold) {
            continue;
        }
        Point offset;
        double mass = 0;
        for (int y = -1; y <= 1; y++) {
            for (int x = -1; x <= 1; x++) {
                float v = density.at<float>(p.y + y, p.x + x);
                double w = v * v;
                mass += w;
                offset += Point(x, y) * w;
            }
        }
        Point xy = (Point(p) + offset / mass) * 4;
        Point delta = axis * (doc.verification.sample_offset * pitch);
        auto get = [&](Point q) {
            if (quantized) {
                q.x = clip(cvRound(float(q.x) * 32) / 32., 0, gray.cols - 1);
                q.y = clip(cvRound(float(q.y) * 32) / 32., 0, gray.rows - 1);
            }
            return sample(soft, q);
        };
        out.xy.push_back(xy);
        out.strength.push_back(density.at<float>(p));
        out.polarity.push_back(get(xy + delta) - get(xy - delta));
    }
    return out;
}
void verifySites(Maps &m, const Maps &raw, const cv::Mat &pixels, double pitch, Point axis,
                 const Document &doc) {
    const auto &v = doc.verification;
    auto centers = maxima(m[2], v.center_floor);
    if (centers.size() < size_t(v.min_centers)) {
        return;
    }
    auto obs = opticalDots(raw, m, grayFloat(pixels), pitch, axis, v.dot_floor, true, doc);
    if (obs.xy.size() < size_t(v.min_sites)) {
        return;
    }
    Tree tree(obs.xy);
    auto abs = obs.polarity;
    for (double &v : abs) {
        v = std::abs(v);
    }
    double cutoff = std::max(v.noise_floor, v.median_fraction * quantile(std::move(abs)));
    // Read bits before updating any overlapping neighborhoods.
    std::vector<Bits> original;
    for (auto p : centers) {
        original.push_back(bitsAt(m, p));
    }
    for (size_t i = 0; i < centers.size(); i++) {
        auto p = centers[i];
        Bits vote{};
        int pos = 0, neg = 0, active = 0;
        for (int b = 0; b < 6; b++) {
            auto n = tree.query(Point(p) * 4 + dots[b] * pitch, 2);
            if (n[0].distance < v.match_distance * pitch &&
                n[1].distance - n[0].distance > v.separation * pitch) {
                double v = obs.polarity[n[0].index];
                vote[b] = (v > cutoff) - (v < -cutoff);
            }
            if (original[i][b] > .5) {
                active++;
                pos += vote[b] > 0;
                neg += vote[b] < 0;
            }
        }
        auto box = [&](int r) {
            return cv::Rect(p.x - r, p.y - r, 2 * r + 1, 2 * r + 1) & cv::Rect({}, m[0].size());
        };
        if (neg >= std::max(1., v.veto_fraction * active) && pos == 0) {
            m[2](box(2)) *= v.center_decay;
            continue;
        }
        if (!pos) {
            continue;
        }
        for (int b = 0; b < 6; b++) {
            auto patch = m[b + 3](box(1));
            if (vote[b] < 0 && original[i][b] < v.negative_ceiling) {
                patch *= v.negative_decay;
            } else if (vote[b] > 0 && original[i][b] > v.positive_floor) {
                patch = 1 - (1 - patch) * v.positive_decay;
            }
        }
    }
}
} // namespace printed
