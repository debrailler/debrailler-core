// Undo nonuniform horizontal compression only when the two-face fit abstained.
#include "reader.hpp"

namespace printed {
std::optional<Maps> bindingView(const Page &page, const Frame &frame, const cv::Mat &image,
                                const Predict &forward, const Document &doc) {
    const auto &b = doc.binding;
    const auto &g = doc.geometry;
    std::vector<std::vector<double>> strips(b.strips);
    for (size_t i = 1; i < page.cells.size(); ++i) {
        const auto &left = page.cells[i - 1], &right = page.cells[i];
        if (left.slot.second != right.slot.second)
            continue;
        Point d = (right.p - left.p) / frame.pitch;
        double mid = (left.p.x + right.p.x) / 2;
        if (d.x > .5 * g.adjacent_period && d.x < 1.5 * g.adjacent_period && std::abs(d.y) < g.max_pair_dy &&
            mid >= 0 && mid < frame.source.width)
            strips[int(mid * b.strips / frame.source.width)].push_back(d.x);
    }
    Points centers;
    bool ordinary = false, compressed = false;
    for (int i = 0; i < b.strips; ++i) {
        if (int(strips[i].size()) < b.min_pairs)
            continue;
        double step = quantile(strips[i]);
        ordinary |= step >= g.min_cell_period && step <= g.max_cell_period;
        compressed |= step < (1 - g.max_local_deformation) * g.nominal_cell_period;
        centers.emplace_back((i + .5) * image.cols / b.strips, step);
    }
    if (int(centers.size()) < b.min_populated_strips || !ordinary || !compressed)
        return {};

    // Integrate local scale. Interpolate only between measured strips and
    // extend the nearest measured value over unprinted margins.
    std::vector<double> warp(image.cols);
    size_t i = 1;
    for (int x = 1; x < image.cols; ++x) {
        while (i + 1 < centers.size() && x > centers[i].x)
            ++i;
        auto a = centers[i - 1], z = centers[i];
        double step = a.y + (z.y - a.y) * clip((x - a.x) / (z.x - a.x));
        warp[x] = warp[x - 1] + clip(g.nominal_cell_period / step, 1, b.max_expansion);
    }
    int width = rounded(warp.back()) + 1;
    if (width > doc.reader.max_edge_px || image.cols < 2)
        return {};
    cv::Mat pixels;
    {
        cv::Mat source(1, width, CV_32F), gx, gy(image.rows, width, CV_32F);
        size_t j = 1;
        for (int x = 0; x < width; ++x) {
            while (j + 1 < warp.size() && warp[j] < x)
                ++j;
            source.at<float>(0, x) = j - 1 + clip((x - warp[j - 1]) / (warp[j] - warp[j - 1]));
        }
        cv::repeat(source, image.rows, 1, gx);
        for (int y = 0; y < image.rows; ++y)
            gy.row(y).setTo(float(y));
        cv::remap(image, pixels, gx, gy, cv::INTER_LINEAR);
    }
    Maps enlarged = forward(pixels), out;
    cv::Mat gx((image.rows + 3) / 4, (image.cols + 3) / 4, CV_32F), gy(gx.size(), CV_32F);
    for (int y = 0; y < gx.rows; ++y) {
        gy.row(y).setTo(float(y));
        for (int x = 0; x < gx.cols; ++x)
            gx.at<float>(y, x) = warp[x * 4] / 4;
    }
    for (size_t k = 0; k < out.size(); ++k)
        cv::remap(enlarged[k], out[k], gx, gy, cv::INTER_LINEAR, cv::BORDER_REPLICATE);
    return out;
}

void mergeBinding(Maps &base, const Maps &extra) {
    cv::Mat a = base[2].mul(base[2]), b = extra[2].mul(extra[2]), denom;
    cv::max(a + b, 1e-10, denom);
    for (int k = 0; k < 3; ++k) {
        const auto &u = base[k], &v = extra[k];
        cv::pow((u.mul(u).mul(u) + v.mul(v).mul(v)) * .5, 1. / 3, base[k]);
        cv::min(base[k], 1., base[k]);
    }
    for (int k = 3; k < 9; ++k) {
        cv::divide(base[k].mul(a) + extra[k].mul(b), denom, base[k]);
        cv::min(base[k], 1., base[k]);
    }
}
} // namespace printed
