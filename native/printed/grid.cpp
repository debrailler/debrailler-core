// Fits lattice geometry in dot-pitch units. Shared by sparse recovery and the two-face optical fit.
#include "reader.hpp"
#include <complex>
namespace printed {
namespace {
using Complex = std::complex<double>;
struct Pair {
    int a, b;
    Point delta;
    double weight;
};
Point snap(Point p) {
    return {double(rounded(p.x)), double(rounded(p.y))};
}
Point bounded(Point p, Point lo, Point hi) {
    return {clip(p.x, lo.x, hi.x), clip(p.y, lo.y, hi.y)};
}
using Terms = std::array<double, 6>;
Terms terms(Point p) {
    return {1, p.x, p.y, p.x * p.x, p.x * p.y, p.y * p.y};
}
Point coefficient(const cv::Mat &m, int row) {
    return {m.at<double>(row, 0), m.at<double>(row, 1)};
}
double period(const std::vector<Pair> &pairs, const Points &xy, bool horizontal, const Document &doc) {
    const auto &g = doc.geometry;
    const auto &l = doc.lattice;
    double lo = horizontal ? g.min_cell_period : g.min_row_period;
    double hi = horizontal ? g.max_cell_period : g.max_row_period;
    double best = -1, result = 0;
    for (int i = 0; i < l.period_samples; i++) {
        double trial = lo + (hi - lo) * i / (l.period_samples - 1), mass = 0, vote = 0;
        for (auto &p : pairs) {
            double gap = std::abs(horizontal ? p.delta.x : p.delta.y);
            if (gap < l.min_gap_ratio * lo || (horizontal && std::abs(p.delta.y) >= g.max_pair_dy)) {
                continue;
            }
            double err = (gap - std::max(1, rounded(gap / trial)) * trial) / l.period_sigma;
            vote += p.weight * std::exp(-.5 * err * err);
            mass += p.weight;
        }
        if (!mass) {
            return 0;
        }
        Complex mean{};
        for (auto p : xy) {
            mean += std::polar(1., 2 * CV_PI * (horizontal ? p.x : p.y) / trial);
        }
        double score = vote / mass + l.coherence_weight * std::abs(mean) / xy.size();
        if (score > best) {
            best = score;
            result = trial;
        }
    }
    return result;
}
// Unwrap periodic indices along reliable local steps before fitting curvature across the page.
Points unwrap(const Points &planar, const std::vector<Pair> &pairs) {
    struct Edge {
        double cost;
        int a, b;
    };
    std::vector<Edge> edges;
    for (auto p : pairs) {
        Point delta = planar[p.b] - planar[p.a], step = snap(delta);
        double e = norm(delta - step);
        if (e < .35 && norm(step) > 0) {
            edges.push_back({e + .05 * norm(step), p.a, p.b});
        }
    }
    std::sort(edges.begin(), edges.end(),
              [](auto a, auto b) { return std::tie(a.cost, a.a, a.b) < std::tie(b.cost, b.a, b.b); });
    std::vector<int> parent(planar.size());
    std::iota(parent.begin(), parent.end(), 0);
    auto root = [&](int i) {
        while (parent[i] != i) {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        return i;
    };
    std::vector<std::vector<int>> graph(planar.size());
    for (auto edge : edges) {
        int a = root(edge.a), b = root(edge.b);
        if (a == b) {
            continue;
        }
        parent[b] = a;
        graph[edge.a].push_back(edge.b);
        graph[edge.b].push_back(edge.a);
    }
    Points slots(planar.size());
    std::vector<bool> seen(planar.size());
    for (int i = 0; i < int(planar.size()); i++) {
        if (seen[i]) {
            continue;
        }
        std::vector<int> connected{i};
        seen[i] = true;
        for (size_t k = 0; k < connected.size(); k++) {
            int a = connected[k];
            for (int b : graph[a]) {
                if (!seen[b]) {
                    slots[b] = slots[a] + snap(planar[b] - planar[a]);
                    seen[b] = true;
                    connected.push_back(b);
                }
            }
        }
        std::vector<double> x, y;
        for (int j : connected) {
            Point p = planar[j] - slots[j];
            x.push_back(p.x);
            y.push_back(p.y);
        }
        Point shift = snap({quantile(x), quantile(y)});
        for (int j : connected) {
            slots[j] += shift;
        }
    }
    return slots;
}
// Limit the quadratic displacement at all four corners so no local basis reverses or stretches.
void boundWarp(Grid &g, double limit) {
    auto valid = [&](double s) {
        for (double x : {g.lo.x, g.hi.x}) {
            for (double y : {g.lo.y, g.hi.y}) {
                Point a = Point(1, 0) + (coefficient(g.coeff, 1) + 2 * x * coefficient(g.coeff, 3) +
                                         y * coefficient(g.coeff, 4)) *
                                            (s / g.period.x);
                Point b = Point(0, 1) + (coefficient(g.coeff, 2) + x * coefficient(g.coeff, 4) +
                                         2 * y * coefficient(g.coeff, 5)) *
                                            (s / g.period.y);
                if (norm(a) > 1 + limit || norm(b) > 1 + limit || a.x < 1 - limit || b.y < 1 - limit) {
                    return false;
                }
            }
        }
        return true;
    };
    if (valid(1)) {
        return;
    }
    double low = 0, high = 1;
    for (int i = 0; i < 20; i++) {
        double mid = (low + high) / 2;
        if (valid(mid)) {
            low = mid;
        } else {
            high = mid;
        }
    }
    g.coeff.rowRange(1, 6) *= low;
}
bool fullRank(const cv::Mat &d) {
    cv::Mat w;
    cv::SVD::compute(d, w);
    return w.rows == d.cols && w.at<double>(w.rows - 1) > w.at<double>(0) * std::max(d.rows, d.cols) *
                                                              std::numeric_limits<double>::epsilon();
}
} // namespace
Point Grid::correction(Point s) const {
    auto t = terms(bounded(s - origin, lo, hi));
    Point v;
    for (int j = 0; j < 6; j++) {
        v += coefficient(coeff, j) * t[j];
    }
    return v;
}
Point Grid::position(Point s) const {
    return unproject(phase + mul(s, period) + correction(s));
}
Slot Grid::index(Point p) const {
    Point projected = project(p) - phase, s = div(projected, period);
    for (int i = 0; i < 5; i++) {
        s = div(projected - correction(s), period);
    }
    return {rounded(s.x), rounded(s.y)};
}
Sites Grid::offsets(Point s) const {
    Point a = (position(s + Point(.5, 0)) - position(s - Point(.5, 0))) / period.x;
    Point b = (position(s + Point(0, .5)) - position(s - Point(0, .5))) / period.y;
    Sites out;
    for (int i = 0; i < 6; i++) {
        out[i] = a * dots[i].x + b * dots[i].y;
    }
    return out;
}
std::optional<Grid> fitGrid(const Points &points, const std::vector<double> &scores, const Document &doc) {
    const auto &l = doc.lattice;
    if (points.size() < 3) {
        return {};
    }
    Grid g;
    std::vector<Pair> pairs;
    std::array<double, 32> hist{};
    for (int a = 0; a < int(points.size()); a++) {
        for (int b = a + 1; b < int(points.size()); b++) {
            Point d = points[b] - points[a];
            if (d.dot(d) > l.pair_radius * l.pair_radius) {
                continue;
            }
            if (d.x < 0) {
                d = -d;
            }
            double w = scores[a] * scores[b];
            pairs.push_back({a, b, d, w});
            if (d.x > l.min_dx && std::abs(d.y) < l.skew_heights * l.box_height) {
                double angle = std::atan2(d.y, d.x) * 180 / CV_PI;
                int bin = int(std::floor((angle + 32) / 2));
                if (bin >= 0 && bin < 32) {
                    hist[bin] += w;
                }
            }
        }
    }
    auto best = std::max_element(hist.begin(), hist.end());
    if (*best == 0) {
        return {};
    }
    double mode = (-31 + 2 * (best - hist.begin())) * CV_PI / 180;
    Complex mean{};
    for (auto &p : pairs) {
        auto d = p.delta;
        double a = std::atan2(d.y, d.x);
        if (d.x > l.min_dx && std::abs(d.y) < l.skew_heights * l.box_height &&
            std::abs(a - mode) <= 4 * CV_PI / 180) {
            mean += std::polar(p.weight, a);
        }
    }
    g.axis = {std::cos(std::arg(mean)), std::sin(std::arg(mean))};
    Points xy, planar;
    for (auto p : points) {
        xy.push_back(g.project(p));
    }
    for (auto &p : pairs) {
        p.delta = g.project(p.delta);
    }
    g.period = {period(pairs, xy, true, doc), period(pairs, xy, false, doc)};
    if (!g.period.x || !g.period.y) {
        return {};
    }
    Complex mx{}, my{};
    for (auto p : xy) {
        mx += std::polar(1., 2 * CV_PI * p.x / g.period.x);
        my += std::polar(1., 2 * CV_PI * p.y / g.period.y);
    }
    g.phase = mul({std::arg(mx) / (2 * CV_PI), std::arg(my) / (2 * CV_PI)}, g.period);
    std::vector<double> x, y;
    for (auto p : xy) {
        Point s = div(p - g.phase, g.period);
        planar.push_back(s);
        x.push_back(s.x);
        y.push_back(s.y);
    }
    g.origin = snap({quantile(x), quantile(y)});
    g.lo = Point(std::floor(*std::min_element(x.begin(), x.end())) - 2,
                 std::floor(*std::min_element(y.begin(), y.end())) - 2) -
           g.origin;
    g.hi = Point(std::ceil(*std::max_element(x.begin(), x.end())) + 2,
                 std::ceil(*std::max_element(y.begin(), y.end())) + 2) -
           g.origin;
    g.coeff = cv::Mat::zeros(6, 2, CV_64F);
    auto slots = unwrap(planar, pairs);
    int n = int(points.size());
    // The spanning forest seeds the fit. Reassign slots only after the first robust iterations.
    for (int iteration = 0; iteration < 10; iteration++) {
        cv::Mat design(n, 6, CV_64F), target(n, 2, CV_64F);
        std::vector<double> weights(n);
        for (int i = 0; i < n; i++) {
            if (iteration >= 4) {
                auto s = g.index(points[i]);
                slots[i] = {double(s.first), double(s.second)};
            }
            auto t = terms(bounded(slots[i] - g.origin, g.lo, g.hi));
            std::copy(t.begin(), t.end(), design.ptr<double>(i));
            weights[i] = std::sqrt(
                scores[i] * std::min(1., .30 / std::max(1e-9, norm(points[i] - g.position(slots[i])))));
            Point v = (xy[i] - g.phase - mul(slots[i], g.period)) * weights[i];
            target.at<double>(i, 0) = v.x;
            target.at<double>(i, 1) = v.y;
        }
        int count = fullRank(design) ? 6 : 3;
        cv::Mat d = design.colRange(0, count);
        if (count == 3 && !fullRank(d)) {
            break;
        }
        for (int i = 0; i < n; i++) {
            d.row(i) *= weights[i];
        }
        cv::Mat result;
        cv::solve(d, target, result, cv::DECOMP_SVD);
        g.coeff.setTo(0);
        result.copyTo(g.coeff.rowRange(0, count));
        boundWarp(g, doc.geometry.max_local_deformation);
    }
    return g;
}
} // namespace printed
