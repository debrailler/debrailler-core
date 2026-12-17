// Shared-dot ownership and two-state row phase decoding for ordinary (non-spaced) rows.
#include "reader.hpp"
#include <complex>

namespace printed {
namespace {
using Row = std::vector<Cell>;
using Phase = Document::Phase;
int side(int code) {
    return int(bool(code & 56)) - int(bool(code & 7));
}
struct Anchor {
    double origin = 0, coherence = 0;
};
Anchor anchor(const Row &cells, Point axis, double step, int required, double cutoff) {
    std::complex<double> sum{};
    int n = 0;
    for (auto &c : cells) {
        if (c.pattern && !side(c.pattern)) {
            sum += std::polar(1., 2 * CV_PI * c.p.dot(axis) / step);
            ++n;
        }
    }
    if (n < required || std::abs(sum) / n < cutoff)
        return {};
    return {std::arg(sum) * step / (2 * CV_PI), std::abs(sum) / n};
}
double phaseError(double x, Anchor a, double step) {
    return std::abs(std::remainder((x - a.origin) / step, 1.));
}
struct RowGrid {
    Point axis;
    double step;
    Anchor origin;
};
// Estimate a divider's local period from the actual columns of dots. Their
// positions are invariant under a one-pitch shift and a left/right swap.
std::optional<RowGrid> dividerGrid(const Row &row, double pitch, double step, RowGrid page,
                                   const Document &doc) {
    const auto &cfg = doc.phase;
    if (int(row.size()) <= cfg.min_gaps)
        return {};
    auto shape = [](int code) { return (code & 7) | (code >> 3); };
    std::vector<double> x, slots;
    double sumX = 0, sumSlots = 0;
    for (const auto &cell : row) {
        int col = side(cell.pattern);
        if (!col || shape(cell.pattern) != shape(row.front().pattern))
            return {};
        double p = cell.p.dot(page.axis) + col * pitch / 2;
        if (!x.empty() && p - x.back() <= cfg.min_gap * pitch)
            return {};
        double slot = x.empty() ? 0 : slots.back() + std::max(1, rounded((p - x.back()) / step));
        x.push_back(p);
        slots.push_back(slot);
        sumX += p;
        sumSlots += slot;
    }
    double mean = sumSlots / row.size(), meanX = sumX / row.size(), xx = 0, xy = 0;
    for (size_t i = 0; i < row.size(); ++i) {
        double d = slots[i] - mean;
        xx += d * d;
        xy += d * (x[i] - meanX);
    }
    double period = xy / xx, first = meanX - period * mean;
    if (period <= cfg.min_gap * pitch || period >= cfg.max_gap * pitch)
        return {};
    for (size_t i = 0; i < row.size(); ++i)
        if (std::abs(x[i] - (first + slots[i] * period)) > cfg.gap_error * period)
            return {};
    // Use the page phase only at the start of the row. A tighter row can
    // drift a full slot away from the page grid by its last column.
    double a = first - pitch / 2, b = first + pitch / 2;
    double ea = phaseError(a, page.origin, page.step), eb = phaseError(b, page.origin, page.step);
    if (std::abs(ea - eb) <= doc.dedup.phase_margin)
        return {};
    return RowGrid{page.axis, period, {ea < eb ? a : b, page.origin.coherence}};
}

RowGrid rowGrid(const Row &cells, double pitch, RowGrid page, const Document &doc) {
    const auto &cfg = doc.phase;
    std::vector<double> gaps;
    for (size_t i = 1; i < cells.size(); ++i) {
        double d = norm(cells[i].p - cells[i - 1].p);
        if (d > pitch * cfg.min_gap && d < pitch * cfg.max_gap)
            gaps.push_back(d);
    }
    double step = int(gaps.size()) >= cfg.min_gaps ? quantile(gaps) : page.step;
    auto a = anchor(cells, page.axis, step, cfg.row_anchors, cfg.row_coherence);
    // A circular origin is defined modulo its own step. Keep them paired
    // across the +/- half-period wrap, even when the row spacing differs.
    if (!a.coherence && page.origin.coherence >= cfg.grid_coherence)
        return dividerGrid(cells, pitch, step, page, doc).value_or(page);
    return {page.axis, step, a};
}

bool removeShared(Row &row, const Tree &tree, double pitch, RowGrid grid, const Document &doc) {
    const auto &cfg = doc.dedup;
    std::vector<std::set<int>> owners(row.size());
    std::vector<std::tuple<double, size_t, size_t>> pairs;
    for (size_t i = 0; i < row.size(); ++i) {
        for (int bit = 0; bit < 6; ++bit) {
            if (!(row[i].pattern & (1 << bit)))
                continue;
            auto hit = tree.nearest(row[i].p + dots[bit] * pitch);
            if (hit.distance <= cfg.dot_distance * pitch)
                owners[i].insert(hit.index);
        }
        for (size_t j = i + 1; j < std::min(row.size(), i + 3); ++j) {
            auto d = row[j].p - row[i].p;
            double distance = norm(d);
            if (distance < cfg.pair_distance * pitch && std::abs(d.y) < cfg.max_dy * pitch)
                pairs.emplace_back(distance, i, j);
        }
    }
    std::sort(pairs.begin(), pairs.end());
    std::vector<bool> dropped(row.size());
    for (const auto &[distance, i, j] : pairs) {
        if (dropped[i] || dropped[j] || owners[i].empty() || owners[j].empty())
            continue;
        auto sub = owners[i].size() < owners[j].size() ? i : j;
        auto sup = sub == i ? j : i;
        if (!std::includes(owners[sup].begin(), owners[sup].end(), owners[sub].begin(), owners[sub].end()))
            continue;
        if (owners[i].size() != owners[j].size()) {
            if (owners[sub].size() >= 2 && distance < cfg.subset_distance * pitch &&
                row[sub].score <= row[sup].score)
                dropped[sub] = true;
            continue;
        }
        if (owners[i].size() < 2 && side(row[i].pattern) != -side(row[j].pattern))
            continue;
        if (grid.origin.coherence >= doc.phase.row_coherence) {
            double a = phaseError(row[i].p.dot(grid.axis), grid.origin, grid.step);
            double b = phaseError(row[j].p.dot(grid.axis), grid.origin, grid.step);
            if (std::abs(a - b) > cfg.phase_margin) {
                dropped[a > b ? i : j] = true;
                continue;
            }
        }
        dropped[row[i].score < row[j].score ? i : j] = true;
    }
    size_t kept = 0;
    for (size_t i = 0; i < row.size(); ++i)
        if (!dropped[i])
            row[kept++] = row[i];
    bool changed = kept != row.size();
    row.resize(kept);
    return changed;
}

bool resolvePhase(Row &row, double pitch, RowGrid g, const Phase &cfg) {
    if (row.size() < 3)
        return false;
    using Costs = std::array<double, 2>;
    std::vector<Costs> x;
    bool anomaly = false;
    int anchors = 0;
    for (size_t i = 0; i < row.size(); ++i) {
        int col = side(row[i].pattern);
        double p = row[i].p.dot(g.axis);
        x.push_back({p, p + pitch * col});
        anchors += col == 0;
        if (col && g.origin.coherence >= cfg.anomaly_coherence &&
            phaseError(p, g.origin, g.step) > cfg.phase_error)
            anomaly = true;
        if (i && (col || side(row[i - 1].pattern))) {
            double ratio = (p - x[i - 1][0]) / g.step;
            if (ratio < cfg.short_gap || std::abs(ratio - std::max(1, rounded(ratio))) > cfg.gap_error)
                anomaly = true;
        }
    }
    if (!anomaly || (!g.origin.coherence && anchors < 2))
        return false;
    auto unary = [&](size_t i, int s) {
        if (s && !side(row[i].pattern))
            return std::numeric_limits<double>::infinity();
        double cost = s ? cfg.flip_penalty : 0.;
        if (g.origin.coherence >= cfg.grid_coherence) {
            double e = 2 * g.origin.coherence * phaseError(x[i][s], g.origin, g.step);
            cost += cfg.grid_weight * e * e;
        }
        return cost;
    };
    auto transition = [&](double distance) {
        double ratio = distance / g.step;
        if (ratio < cfg.overlap_gap) {
            double d = cfg.overlap_gap - ratio;
            return cfg.overlap_penalty + cfg.overlap_weight * d * d;
        }
        int slots = std::max(1, rounded(ratio));
        double w = slots <= cfg.full_weight_slots ? 1. : cfg.wide_weight;
        return w * cfg.transition_weight * (ratio - slots) * (ratio - slots);
    };
    Costs cost{unary(0, 0), unary(0, 1)};
    double unchanged = cost[0];
    std::vector<std::array<int, 2>> back(row.size());
    for (size_t i = 1; i < row.size(); ++i) {
        Costs next;
        for (int s : {0, 1}) {
            double a = cost[0] + transition(x[i][s] - x[i - 1][0]);
            double b = cost[1] + transition(x[i][s] - x[i - 1][1]);
            back[i][s] = b < a;
            next[s] = std::min(a, b) + unary(i, s);
        }
        cost = next;
        unchanged += unary(i, 0) + transition(x[i][0] - x[i - 1][0]);
    }
    int state = cost[1] < cost[0];
    if (unchanged - cost[state] < cfg.min_gain)
        return false;
    for (size_t i = row.size(); i-- > 0;) {
        if (state) {
            auto &c = row[i];
            int col = side(c.pattern);
            auto p = c.p + g.axis * (pitch * col);
            c.p = {std::nearbyint(p.x * 100) / 100, std::nearbyint(p.y * 100) / 100};
            c.pattern = col < 0 ? c.pattern << 3 : c.pattern >> 3;
        }
        state = back[i][state];
    }
    return true;
}
} // namespace

void deduplicateAndAlign(Page &page, const Maps &maps, const Frame &frame, bool single, const Document &doc) {
    const auto &d = doc.dedup;
    const auto &p = doc.phase;
    double pitch = frame.pitch;
    if (page.cells.size() < 3 || pitch < d.min_pitch_px || pitch > d.max_pitch_px)
        return;
    std::map<int, Row> rows;
    for (auto &c : page.cells)
        rows[c.slot.second].push_back(c);
    std::vector<double> angles, gaps;
    for (auto &entry : rows) {
        auto &row = entry.second;
        std::stable_sort(row.begin(), row.end(), [](auto &a, auto &b) { return a.p.x < b.p.x; });
        for (size_t i = 1; i < row.size(); ++i) {
            auto delta = row[i].p - row[i - 1].p;
            double gap = norm(delta);
            if (gap > p.min_gap * pitch && gap < p.max_gap * pitch && std::abs(delta.y) < p.max_dy * pitch) {
                angles.push_back(std::atan2(delta.y, delta.x));
                gaps.push_back(gap);
            }
        }
    }
    double angle = quantile(angles);
    Point axis(std::cos(angle), std::sin(angle));
    double step = gaps.empty() ? doc.geometry.nominal_cell_period * pitch : quantile(gaps);
    RowGrid pageGrid{axis, step, anchor(page.cells, axis, step, p.page_anchors, p.page_coherence)};
    cv::Mat density;
    double high = 0;
    if (!single) {
        maps[0].copyTo(density, maps[0] > maps[1] * d.recto_ratio);
        cv::minMaxLoc(density, nullptr, &high);
    }
    if (single || high < d.dot_floor)
        cv::max(maps[0], maps[1], density);
    Points seen;
    for (auto pt : maxima(density, d.dot_floor))
        seen.push_back(div(Point(pt) * 4, frame.scale()));
    std::optional<Tree> tree;
    if (int(seen.size()) >= d.min_dots)
        tree.emplace(seen);
    Row output;
    bool changed = false;
    for (auto &entry : rows) {
        auto &row = entry.second;
        auto grid = rowGrid(row, pitch, pageGrid, doc);
        bool removed = tree && removeShared(row, *tree, pitch, grid, doc);
        if (removed)
            grid = rowGrid(row, pitch, pageGrid, doc);
        if (resolvePhase(row, pitch, grid, p) || removed) {
            changed = true;
            row.front().slot.first = 0;
            for (size_t i = 1; i < row.size(); ++i) {
                int jump = rounded((row[i].p - row[i - 1].p).dot(axis) / grid.step);
                row[i].slot.first = row[i - 1].slot.first + (jump > 1 ? 2 : 1);
            }
        }
        output.insert(output.end(), row.begin(), row.end());
    }
    if (changed)
        page.cells = std::move(output);
}
} // namespace printed
