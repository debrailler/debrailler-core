// Recovers skipped physical slots on sparse sheets from the cell-center and dot probability maps.
#include "reader.hpp"
#include <opencv2/geometry.hpp>

namespace printed {
namespace {
using Cells = std::vector<Cell>;
struct Observation {
    Cell cell;
    bool supported = false, onGrid = false;
};
using Evidence = std::vector<Observation>;
Points positions(const Cells &cells, double scale = 1) {
    Points xy;
    for (auto c : cells) {
        xy.push_back(c.p * scale);
    }
    return xy;
}
Point asPoint(Slot s) {
    return {double(s.first), double(s.second)};
}
Sites oriented(Point tangent) {
    Sites sites;
    for (int i = 0; i < 6; i++) {
        sites[i] = tangent * dots[i].x + Point(-tangent.y, tangent.x) * dots[i].y;
    }
    return sites;
}
bool inside(Point p, const Frame &f) {
    return p.x >= 0 && p.y >= 0 && 4 * p.x < f.size.width && 4 * p.y < f.size.height;
}
std::pair<float, cv::Point> window(const cv::Mat &heat, Point center, Point radius) {
    float best = -1;
    cv::Point at;
    for (int y = std::max(0, int(std::ceil(center.y - radius.y)));
         y <= std::min(heat.rows - 1, int(std::floor(center.y + radius.y))); y++) {
        for (int x = std::max(0, int(std::ceil(center.x - radius.x)));
             x <= std::min(heat.cols - 1, int(std::floor(center.x + radius.x))); x++) {
            if (float v = heat.at<float>(y, x); v > best) {
                best = v;
                at = {x, y};
            }
        }
    }
    return {std::max(best, 0.f), at};
}
Bits energy(const cv::Mat &heat, Point center, const Sites &offsets, Point unit,
            const Document::Lattice &cfg) {
    Bits out;
    for (int i = 0; i < 6; i++) {
        out[i] = window(heat, center + mul(offsets[i], unit), unit * cfg.snap_radius).first;
    }
    return out;
}
Observation probe(const Maps &m, const Frame &f, Slot slot, Point p, const Sites &offsets,
                  const Document::Lattice &cfg) {
    Point unit = f.scale() * (f.pitch / 4);
    auto [score, at] = window(m[2], p, cfg.snap_radius * unit);
    auto bits = bitsAt(m, at, true);
    auto front = energy(m[0], at, offsets, unit, cfg);
    bool supported = *std::max_element(bits.begin(), bits.end()) > cfg.bit_floor;
    for (int b = 0; b < 6; b++) {
        if (bits[b] > .5 && front[b] <= cfg.dot_floor) {
            supported = false;
        }
    }
    return {{f.image(at), pattern(bits), score, slot}, supported, true};
}
Cells observed(const Maps &m, const Frame &f, const Document::Lattice &cfg) {
    Cells cells;
    const auto &heat = m[2];
    auto candidates = maxima(heat, float(cfg.high));
    cv::Mat seen = cv::Mat::zeros(heat.size(), CV_8U);
    for (auto at : candidates) {
        bool earlier = false;
        for (int dy = -1; dy <= 0; dy++) {
            for (int dx = -1; dx <= 1; dx++) {
                cv::Point q = at + cv::Point(dx, dy);
                if (q.x >= 0 && q.y >= 0 && q.x < heat.cols && seen.at<uchar>(q)) {
                    earlier = true;
                }
            }
        }
        seen.at<uchar>(at) = 1;
        if (earlier) {
            continue;
        }
        Point sum;
        double mass = 0;
        for (int y = std::max(0, at.y - 1); y <= std::min(heat.rows - 1, at.y + 1); y++) {
            for (int x = std::max(0, at.x - 1); x <= std::min(heat.cols - 1, at.x + 1); x++) {
                double v = heat.at<float>(y, x);
                sum += Point(x, y) * v;
                mass += v;
            }
        }
        Point p = sum / mass;
        if (inside(p, f)) {
            cells.push_back(
                {f.image(p), pattern(bitsAt(m, {rounded(p.x), rounded(p.y)}, true)), heat.at<float>(at)});
        }
    }
    return cells;
}
double assignRows(Cells &cells, double pitch) {
    if (cells.empty()) {
        return 0;
    }
    std::vector<double> xy;
    for (auto c : cells) {
        xy.push_back(c.p.x / pitch);
        xy.push_back(c.p.y / pitch);
    }
    std::vector<int32_t> rows(cells.size()), cols(cells.size());
    double step = db_link_printed_rows(xy.data(), cells.size(), rows.data(), cols.data());
    if (!std::isfinite(step)) {
        throw std::runtime_error("Unable to link printed rows.");
    }
    for (size_t i = 0; i < cells.size(); i++) {
        cells[i].slot = {cols[i], rows[i]};
    }
    return step;
}
Page decodeEvidence(const Evidence &evidence, const Document &doc) {
    const auto &cfg = doc.lattice;
    Page page;
    std::set<Slot> anchors;
    for (auto o : evidence) {
        if (o.onGrid && o.cell.score >= float(cfg.anchor)) {
            anchors.insert(o.cell.slot);
        }
    }
    for (auto o : evidence) {
        auto c = o.cell;
        bool near = false;
        for (int dc : {-2, -1, 1, 2}) {
            near |= anchors.count({c.slot.first + dc, c.slot.second}) > 0;
        }
        if (c.score < float(cfg.high) && !(c.score >= float(cfg.weak_center) && o.supported && near)) {
            continue;
        }
        c.p = {std::nearbyint(c.p.x * 100) / 100, std::nearbyint(c.p.y * 100) / 100};
        c.score = std::nearbyint(c.score * 1000) / 1000;
        page.cells.push_back(c);
    }
    compactRows(page, &doc.reader);
    return page;
}
Cells distinct(Cells cells, double radius) {
    std::vector<size_t> order(cells.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(),
                     [&](auto a, auto b) { return cells[a].score > cells[b].score; });
    std::vector<bool> suppressed(cells.size());
    Cells result;
    for (auto i : order) {
        if (!suppressed[i]) {
            for (auto j : order) {
                if (i != j && norm(cells[i].p - cells[j].p) <= radius) {
                    suppressed[j] = true;
                }
            }
        }
    }
    for (size_t i = 0; i < cells.size(); i++) {
        if (!suppressed[i]) {
            result.push_back(cells[i]);
        }
    }
    return result;
}
struct Local {
    Evidence evidence;
    std::map<int, Cells> rows;
    double step;
};
Local localRows(const Maps &maps, const Frame &f, const Cells &nonblank, const Document::Lattice &cfg) {
    auto cells = distinct(nonblank, cfg.duplicate_radius * f.pitch);
    Tree observed(positions(cells));
    Local local;
    local.step = assignRows(cells, f.pitch) * f.pitch;
    for (auto c : cells) {
        local.rows[c.slot.second].push_back(c);
        local.evidence.push_back({c, false, true});
    }
    Cells extras;
    for (auto &entry : local.rows) {
        auto &row = entry.second;
        std::sort(row.begin(), row.end(), [](auto a, auto b) { return a.slot.first < b.slot.first; });
        for (size_t i = 1; i < row.size(); i++) {
            auto a = row[i - 1], b = row[i];
            Point diff = b.p - a.p;
            double len = norm(diff);
            if (!len) {
                continue;
            }
            auto tangent = diff / len;
            int jump = b.slot.first - a.slot.first;
            auto propose = [&](int col, Point p) {
                Point target = f.map(p);
                if (!inside(target, f)) {
                    return;
                }
                auto o = probe(maps, f, {col, entry.first}, target, oriented(tangent), cfg);
                if (o.cell.score >= float(cfg.weak_center) && o.cell.score < float(cfg.high) && o.supported &&
                    observed.nearest(o.cell.p).distance > cfg.duplicate_radius * f.pitch) {
                    extras.push_back(o.cell);
                }
            };
            for (int k : std::set<int>{1, 2, jump - 2, jump - 1}) {
                if (k > 0 && k < jump &&
                    ((k <= 2 && a.score >= float(cfg.anchor)) ||
                     (jump - k <= 2 && b.score >= float(cfg.anchor)))) {
                    propose(a.slot.first + k, a.p + diff * (double(k) / jump));
                }
            }
            if (i == 1 && a.score >= float(cfg.anchor)) {
                propose(a.slot.first - 1, a.p - tangent * local.step);
            }
            if (i + 1 == row.size() && b.score >= float(cfg.anchor)) {
                propose(b.slot.first + 1, b.p + tangent * local.step);
            }
        }
    }
    for (auto c : distinct(extras, cfg.duplicate_radius * f.pitch)) {
        local.evidence.push_back({c, true, false});
    }
    return local;
}
// A row-local insertion needs independent recto support and an unambiguous mapping to an old row.
Page moderate(const Maps &m, const Frame &f, Page before, const Local &local, const Document &doc) {
    const auto &cfg = doc.lattice;
    auto after = decodeEvidence(local.evidence, doc);
    Tree old(positions(before.cells)), updated(positions(after.cells));
    std::map<int, Cells> witnesses;
    Point unit = f.scale() * (f.pitch / 4);
    for (auto &[r, row] : local.rows) {
        if (std::count_if(row.begin(), row.end(), [&](auto c) { return c.score >= float(cfg.off_grid); }) <
            2) {
            continue;
        }
        for (int i = 0; i < int(row.size()); i++) {
            auto c = row[i];
            auto n = updated.nearest(c.p);
            if (c.score >= float(cfg.off_grid) ||
                old.nearest(c.p).distance <= cfg.duplicate_radius * f.pitch || n.distance >= .01) {
                continue;
            }
            bool anchor = false;
            for (int j = std::max(0, i - 2); j <= std::min(int(row.size()) - 1, i + 2); j++) {
                if (i != j && std::abs(c.slot.first - row[j].slot.first) <= 2 &&
                    row[j].score >= float(cfg.anchor)) {
                    anchor = true;
                }
            }
            if (!anchor) {
                continue;
            }
            Point delta = row[std::min(i + 1, int(row.size()) - 1)].p - row[std::max(0, i - 1)].p;
            if (!norm(delta)) {
                continue;
            }
            auto offsets = oriented(delta / norm(delta));
            auto target = f.map(c.p);
            auto bits = bitsAt(m, {rounded(target.x), rounded(target.y)}, true);
            auto front = energy(m[0], target, offsets, unit, cfg),
                 back = energy(m[1], target, offsets, unit, cfg);
            double a = 0, b = 0, count = 0;
            for (int k = 0; k < 6; k++) {
                if (bits[k] > .5) {
                    a += front[k];
                    b += back[k];
                    count++;
                }
            }
            if (*std::max_element(bits.begin(), bits.end()) > cfg.bit_floor && a > cfg.dot_floor * count &&
                a > b) {
                auto kept = after.cells[n.index];
                witnesses[kept.slot.second].push_back(kept);
            }
        }
    }
    if (witnesses.empty()) {
        return before;
    }
    if (std::count_if(witnesses.begin(), witnesses.end(), [](auto &v) { return v.second.size() >= 2; }) >=
        2) {
        return after;
    }
    std::map<int, std::set<int>> forward, inverse;
    for (auto c : after.cells) {
        auto n = old.nearest(c.p);
        if (n.distance <= cfg.duplicate_radius * f.pitch) {
            int base = before.cells[n.index].slot.second;
            forward[c.slot.second].insert(base);
            inverse[base].insert(c.slot.second);
        }
    }
    int last = -1;
    std::map<int, Cells> splices;
    for (auto &[r, extra] : witnesses) {
        if (forward[r].size() != 1) {
            return after;
        }
        int base = *forward[r].begin();
        if (base <= last || inverse[base].size() != 1) {
            return after;
        }
        last = base;
        auto &row = splices[base];
        for (auto c : before.cells) {
            if (c.slot.second == base) {
                row.push_back(c);
            }
        }
        for (auto c : extra) {
            c.slot = {-1, base};
            row.push_back(c);
        }
        std::stable_sort(row.begin(), row.end(), [](auto a, auto b) { return a.p.x < b.p.x; });
        int prevOld = -1, col = 0;
        for (size_t i = 0; i < row.size(); i++) {
            int s = row[i].slot.first;
            if (s >= 0) {
                if (s <= prevOld) {
                    return after;
                }
                prevOld = s;
            }
            bool gap =
                i && (s < 0 || row[i - 1].slot.first < 0 ? norm(row[i].p - row[i - 1].p) > 1.5 * local.step
                                                         : s - row[i - 1].slot.first > 1);
            if (i) {
                col += 1 + gap;
            }
            row[i].slot.second = col;
        }
        for (auto &c : row) {
            c.slot = {c.slot.second, base};
        }
    }
    Page out;
    for (auto c : before.cells) {
        if (!splices.count(c.slot.second)) {
            out.cells.push_back(c);
        }
    }
    for (auto &[r, row] : splices) {
        out.cells.insert(out.cells.end(), row.begin(), row.end());
    }
    compactRows(out);
    return out;
}
} // namespace
Page latticePage(const Maps &maps, const Frame &f, const Document &doc) {
    const auto &cfg = doc.lattice;
    auto peaks = observed(maps, f, cfg);
    Cells strong, nonblank;
    Points anchors;
    std::vector<double> scores;
    for (auto c : peaks) {
        if (c.score >= float(cfg.anchor)) {
            anchors.push_back(c.p / f.pitch);
            scores.push_back(c.score);
        }
        if (c.pattern) {
            nonblank.push_back(c);
            if (c.score >= float(cfg.off_grid)) {
                strong.push_back(c);
            }
        }
    }
    auto fallback = [&]() {
        assignRows(strong, f.pitch);
        Evidence e;
        for (auto c : strong) {
            e.push_back({c});
        }
        return decodeEvidence(e, doc);
    };
    if (anchors.size() < size_t(cfg.min_anchors)) {
        return fallback();
    }
    auto grid = fitGrid(anchors, scores, doc);
    if (!grid) {
        return fallback();
    }
    std::set<Slot> occupied;
    for (auto p : anchors) {
        auto s = grid->index(p);
        if (norm(grid->position(asPoint(s)) - p) <= cfg.inlier_radius) {
            occupied.insert(s);
        }
    }
    if (occupied.size() < size_t(cfg.min_anchors)) {
        return fallback();
    }
    double front = 0, back = 0;
    Point unit = f.scale() * (f.pitch / 4);
    std::vector<cv::Point> expanded;
    for (auto s : occupied) {
        auto p = asPoint(s), target = f.map(grid->position(p) * f.pitch);
        auto offsets = grid->offsets(p);
        for (auto v : energy(maps[0], target, offsets, unit, cfg)) {
            front += v;
        }
        for (auto v : energy(maps[1], target, offsets, unit, cfg)) {
            back += v;
        }
        for (int dx : {-1, 1}) {
            for (int dy : {-1, 1}) {
                expanded.emplace_back(s.first + dx, s.second + dy);
            }
        }
    }
    if (front <= back) {
        return fallback();
    }
    std::vector<cv::Point> hull;
    cv::convexHull(expanded, hull);
    // Search only the convex hull of fitted anchors, extended by one slot at the edges.
    std::map<Slot, Observation> slots;
    auto box = cv::boundingRect(hull);
    for (int y = box.y; y < box.y + box.height; y++) {
        for (int x = box.x; x < box.x + box.width; x++) {
            if (cv::pointPolygonTest(hull, cv::Point2f(x, y), false) < 0) {
                continue;
            }
            Point s(x, y), p = f.map(grid->position(s) * f.pitch);
            if (!inside(p, f)) {
                continue;
            }
            auto o = probe(maps, f, {x, y}, p, grid->offsets(s), cfg);
            if (o.cell.score >= .12f && o.cell.pattern) {
                slots[{x, y}] = o;
            }
        }
    }
    // Separated strong peaks at one global slot indicate a row that needs local linking.
    std::map<Slot, Cell> winners;
    std::stable_sort(strong.begin(), strong.end(), [](auto a, auto b) { return a.score > b.score; });
    bool collision = false;
    for (auto c : strong) {
        c.slot = grid->index(c.p / f.pitch);
        auto [it, inserted] = winners.emplace(c.slot, c);
        if (!inserted && norm(c.p - it->second.p) >= .5 * doc.geometry.min_cell_period * f.pitch) {
            collision = true;
        }
        auto &old = slots[c.slot];
        if (c.score > old.cell.score) {
            old = {c, false, false};
        }
    }
    if (collision) {
        return decodeEvidence(localRows(maps, f, nonblank, cfg).evidence, doc);
    }
    Evidence evidence;
    for (auto &[s, o] : slots) {
        evidence.push_back(o);
    }
    auto page = decodeEvidence(evidence, doc);
    Tree tree(positions(page.cells));
    for (auto c : nonblank) {
        if (c.score < float(cfg.off_grid) && tree.nearest(c.p).distance > cfg.duplicate_radius * f.pitch) {
            auto local = localRows(maps, f, nonblank, cfg);
            // This branch is reached only on spaced sheets. A local linker that
            // measured multiple grid columns as one step would erase word gaps.
            if (local.step >= 1.5 * grid->period.x * f.pitch)
                return page;
            return moderate(maps, f, page, local, doc);
        }
    }
    return page;
}
} // namespace printed
