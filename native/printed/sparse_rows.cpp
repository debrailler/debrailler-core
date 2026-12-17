// Uses observed dots to recover missing cells along sparse rows with a consistent two-slot period.
#include "reader.hpp"
namespace printed {
namespace {
using Row = std::vector<Cell>;
struct Fit {
    Points sites;
    Point step;
};
std::optional<Fit> regular(Row row, double pitch, const Document::Sparse &cfg) {
    if (row.size() <= size_t(cfg.min_steps)) {
        return {};
    }
    std::stable_sort(row.begin(), row.end(), [](auto a, auto b) { return a.p.x < b.p.x; });
    Points steps;
    for (size_t i = 1; i < row.size(); i++) {
        auto d = row[i].p - row[i - 1].p;
        if (d.x > cfg.min_step * pitch && d.x < cfg.max_step * pitch && std::abs(d.y) < cfg.max_dy * pitch) {
            steps.push_back(d);
        }
    }
    if (steps.size() < size_t(cfg.min_steps)) {
        return {};
    }
    std::pair<int, double> best{0, -INFINITY};
    std::vector<int> indices;
    Points points;
    for (size_t j = 0; j < steps.size(); j += std::max(size_t(1), steps.size() / cfg.fit_samples)) {
        for (size_t k = 0; k < row.size(); k += std::max(size_t(1), row.size() / cfg.fit_samples)) {
            auto step = steps[j], origin = row[k].p;
            std::set<int> unique;
            std::vector<int> slots;
            std::vector<double> errors;
            Points inliers;
            for (auto c : row) {
                int s = rounded((c.p.x - origin.x) / step.x);
                double e = norm(c.p - origin - step * s) / pitch;
                if (e < cfg.inlier_radius) {
                    slots.push_back(s);
                    unique.insert(s);
                    errors.push_back(e);
                    inliers.push_back(c.p);
                }
            }
            if (unique.size() < std::max(cfg.min_steps + 1., cfg.min_fraction * row.size())) {
                continue;
            }
            auto rank = std::make_pair(int(unique.size()), -quantile(errors));
            if (rank > best) {
                best = rank;
                indices = std::move(slots);
                points = std::move(inliers);
            }
        }
    }
    if (points.empty()) {
        return {};
    }
    double mean = std::accumulate(indices.begin(), indices.end(), 0.) / indices.size();
    Point center;
    for (auto p : points) {
        center += p;
    }
    center /= double(points.size());
    double variance = 0;
    Fit fit;
    for (size_t i = 0; i < points.size(); i++) {
        double x = indices[i] - mean;
        variance += x * x;
        fit.step += (points[i] - center) * x;
    }
    fit.step /= variance;
    for (int i = *std::min_element(indices.begin(), indices.end()) - 1;
         i <= *std::max_element(indices.begin(), indices.end()) + 1; i++) {
        fit.sites.push_back(center + fit.step * (i - mean));
    }
    return fit;
}
} // namespace
void recoverSpaced(Page &page, const Maps &maps, const Frame &f, bool single, const Document &doc) {
    const auto &cfg = doc.sparse;
    std::map<int, Row> rows;
    for (auto c : page.cells) {
        rows[c.slot.second].push_back(c);
    }
    std::map<int, Fit> fits;
    for (auto &[r, row] : rows) {
        if (auto fit = regular(row, f.pitch, cfg)) {
            fits[r] = *fit;
        }
    }
    if (fits.empty()) {
        return;
    }
    cv::Mat density;
    if (single) {
        cv::max(maps[0], maps[1], density);
    } else {
        density = cv::Mat::zeros(maps[0].size(), CV_32F);
        maps[0].copyTo(density, maps[0] > cfg.recto_ratio * maps[1]);
    }
    Points dotsXY;
    std::vector<double> strength;
    for (auto p : maxima(density, cfg.dot_floor)) {
        dotsXY.push_back(div(Point(p) * 4, f.scale()));
        strength.push_back(density.at<float>(p));
    }
    if (dotsXY.size() < size_t(cfg.min_dots)) {
        return;
    }
    Tree tree(dotsXY);
    using Owners = std::set<int>;
    std::map<int, std::vector<Owners>> owners;
    std::set<int> explained;
    std::map<int, Row> extras;
    for (auto &[r, row] : rows) {
        for (auto c : row) {
            Owners ids;
            for (int b = 0; b < 6; b++) {
                if (c.pattern & (1 << b)) {
                    auto n = tree.nearest(c.p + dots[b] * f.pitch);
                    if (n.distance <= cfg.owner_radius * f.pitch) {
                        ids.insert(n.index);
                    }
                }
            }
            owners[r].push_back(ids);
            if (fits.count(r)) {
                explained.insert(ids.begin(), ids.end());
            }
        }
    }
    for (auto &[r, fit] : fits) {
        Points xy;
        for (auto c : rows[r]) {
            xy.push_back(c.p);
        }
        Tree occupied(xy);
        double len = norm(fit.step), spacing = clip(len / (2 * doc.geometry.adjacent_period),
                                                    cfg.min_scale * f.pitch, cfg.max_scale * f.pitch);
        auto unit = fit.step / len;
        Point normal(-unit.y, unit.x);
        for (auto p : fit.sites) {
            if (occupied.nearest(p).distance < cfg.vacancy_radius * f.pitch || p.x < 0 || p.y < 0 ||
                p.x >= f.source.width || p.y >= f.source.height) {
                continue;
            }
            double best = 0;
            int code = 0;
            Owners support;
            for (int b = 0; b < 6; b++) {
                auto n = tree.nearest(p + (unit * dots[b].x + normal * dots[b].y) * spacing);
                double v = n.distance < cfg.match_radius * spacing
                               ? strength[n.index] * (1 - std::pow(n.distance / spacing, 2))
                               : 0;
                best = std::max(best, v);
                if (v >= cfg.bit_floor) {
                    code |= 1 << b;
                    support.insert(n.index);
                }
            }
            if (best < cfg.peak_floor) {
                continue;
            }
            extras[r].push_back({p, code, best, {-1, r}});
            explained.insert(support.begin(), support.end());
        }
    }
    page.cells.clear();
    for (const auto &entry : rows) {
        int r = entry.first;
        const auto &row = entry.second;
        auto &ids = owners[r];
        auto complete = [&](int i) {
            return int(ids[i].size()) == __builtin_popcount(unsigned(row[i].pattern));
        };
        auto subset = [](auto &a, auto &b) { return std::includes(b.begin(), b.end(), a.begin(), a.end()); };
        bool redundant = row.size() <= size_t(cfg.max_duplicate_cells);
        for (int i = 0; i < int(row.size()); i++) {
            redundant = redundant && !ids[i].empty() && complete(i) && subset(ids[i], explained);
        }
        if (redundant) {
            continue;
        }
        std::set<int> ignored;
        for (int a = 0; a < int(row.size()); a++) {
            for (int b = a + 1; b < int(row.size()); b++) {
                if (norm(row[a].p - row[b].p) > cfg.duplicate_radius * f.pitch) {
                    continue;
                }
                int low = row[a].score < row[b].score ? a : b, high = a + b - low;
                if (row[high].score > row[low].score + cfg.score_margin && complete(low) &&
                    subset(ids[low], ids[high])) {
                    ignored.insert(low);
                }
            }
        }
        auto &add = extras[r];
        if (ignored.empty() && add.empty()) {
            page.cells.insert(page.cells.end(), row.begin(), row.end());
            continue;
        }
        std::set<int> gaps;
        for (size_t j = 1; j < row.size(); j++) {
            if (row[j].slot.first > row[j - 1].slot.first + 1) {
                gaps.insert(row[j].slot.first - 1);
            }
        }
        Row kept;
        for (int i = 0; i < int(row.size()); i++) {
            if (!ignored.count(i)) {
                kept.push_back(row[i]);
            }
        }
        if (!add.empty()) {
            kept.insert(kept.end(), add.begin(), add.end());
            std::stable_sort(kept.begin(), kept.end(), [](auto a, auto b) { return a.p.x < b.p.x; });
        }
        int col = 0;
        for (size_t i = 0; i < kept.size(); i++) {
            auto c = kept[i];
            if (i) {
                auto prev = kept[i - 1];
                auto gap = gaps.upper_bound(prev.slot.first);
                bool space = c.slot.first < 0 || prev.slot.first < 0
                                 ? norm(c.p - prev.p) > cfg.space_ratio * norm(fits.at(r).step)
                                 : (gap != gaps.end() && *gap < c.slot.first);
                col += 1 + space;
            }
            c.slot = {col, r};
            page.cells.push_back(c);
        }
    }
    compactRows(page);
}
} // namespace printed
