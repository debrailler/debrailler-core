// Recover both sides of a point light on a single embossed surface.
#include "reader.hpp"

namespace printed {
std::optional<Point> radialSource(const Points &sites, const Points &unit, cv::Size size,
                                  const Document::Radial &cfg) {
    if (sites.size() != unit.size() || int(sites.size()) < cfg.min_vectors)
        return {};
    Point sum = std::accumulate(unit.begin(), unit.end(), Point{});
    double resultant = norm(sum) / unit.size();
    if (resultant >= cfg.max_resultant)
        return {};

    // Robustly intersect the rays along the local bright lobes. The weak
    // center prior also regularizes nearly parallel rays.
    Point center(size.width * .5, size.height * .5), t = center;
    for (int pass = 0; pass < 5; ++pass) {
        cv::Matx22d a = cv::Matx22d::eye() * .01;
        Point b = center * .01;
        for (size_t i = 0; i < sites.size(); ++i) {
            Point n(-unit[i].y, unit[i].x), d = t - sites[i];
            double error = n.dot(d) / std::max(1., norm(d)) / .25;
            double weight = pass ? 1. / std::max(1., error * error) : 1.;
            a(0, 0) += weight * n.x * n.x;
            a(0, 1) += weight * n.x * n.y;
            a(1, 1) += weight * n.y * n.y;
            b += n * (weight * n.dot(sites[i]));
        }
        a(1, 0) = a(0, 1);
        auto solution = a.solve(cv::Vec2d(b.x, b.y));
        t = {solution(0), solution(1)};
    }
    t.x = clip(t.x, -center.x, 3 * center.x);
    t.y = clip(t.y, -center.y, 3 * center.y);
    double alignment = 0;
    for (size_t i = 0; i < sites.size(); ++i) {
        Point d = t - sites[i];
        alignment += unit[i].dot(d) / std::max(1., norm(d));
    }
    alignment /= sites.size();
    if (alignment < cfg.min_alignment || alignment - resultant < cfg.min_gain)
        return {};
    return t;
}

Maps blendRadial(const Maps &up, const Maps &down, Point source, double band) {
    Maps out;
    for (auto &plane : out)
        plane.create(up[0].size(), CV_32F);
    for (int y = 0; y < up[0].rows; ++y) {
        float dy = float(source.y) - (4 * y + 1.5f);
        for (int x = 0; x < up[0].cols; ++x) {
            float dx = float(source.x) - (4 * x + 1.5f);
            float ry = dy / std::max(1.f, std::hypot(dx, dy));
            float t = clip((ry + band) / (2 * band));
            float b = t * t * (3 - 2 * t), a = 1 - b;
            for (int k = 0; k < 3; ++k)
                out[k].at<float>(y, x) = a * up[k].at<float>(y, x) + b * down[k].at<float>(y, x);
            float u = up[2].at<float>(y, x), v = down[2].at<float>(y, x);
            a *= u * u + 1e-6f;
            b *= v * v + 1e-6f;
            for (int k = 3; k < 9; ++k)
                out[k].at<float>(y, x) =
                    (a * up[k].at<float>(y, x) + b * down[k].at<float>(y, x)) / std::max(a + b, 1e-10f);
        }
    }
    return out;
}
} // namespace printed
