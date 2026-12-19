// C boundary, coordinate conversions and sparse base decode for the printed-interpoint reader.
#include "reader.hpp"
#include <cstdlib>
#include <cstring>

namespace printed {
double quantile(std::vector<double> v, double q) {
    if (v.empty()) {
        return 0;
    }
    double pos = (v.size() - 1) * q;
    size_t k = static_cast<size_t>(pos);
    std::nth_element(v.begin(), v.begin() + k, v.end());
    double low = v[k];
    return k + 1 < v.size() && pos > k
               ? low + (pos - k) * (*std::min_element(v.begin() + k + 1, v.end()) - low)
               : low;
}
Tree::Tree(const Points &p) : points(p) {
    std::vector<int> ids(p.size());
    std::iota(ids.begin(), ids.end(), 0);
    nodes.reserve(p.size());
    build(ids, 0, int(ids.size()), 0);
}
int Tree::build(std::vector<int> &ids, int lo, int hi, int axis) {
    if (lo == hi) {
        return -1;
    }
    int mid = (lo + hi) / 2;
    auto value = [&](int i) { return axis ? points[i].y : points[i].x; };
    std::nth_element(ids.begin() + lo, ids.begin() + mid, ids.begin() + hi,
                     [&](int a, int b) { return std::make_pair(value(a), a) < std::make_pair(value(b), b); });
    int idx = int(nodes.size());
    nodes.push_back({ids[mid], -1, -1});
    nodes[idx].left = build(ids, lo, mid, !axis);
    nodes[idx].right = build(ids, mid + 1, hi, !axis);
    return idx;
}
void Tree::visit(int node, Point p, int axis, std::array<Neighbor, 2> &best, int k) const {
    if (node < 0) {
        return;
    }
    auto n = nodes[node];
    Point delta = p - points[n.point];
    double dist = delta.dot(delta);
    if (dist < best[0].distance) {
        best[1] = best[0];
        best[0] = {dist, n.point};
    } else if (dist < best[1].distance) {
        best[1] = {dist, n.point};
    }
    double split = axis ? delta.y : delta.x;
    visit(split < 0 ? n.left : n.right, p, !axis, best, k);
    if (split * split <= best[k - 1].distance) {
        visit(split < 0 ? n.right : n.left, p, !axis, best, k);
    }
}
std::array<Neighbor, 2> Tree::query(Point p, int k) const {
    std::array<Neighbor, 2> result{};
    if (!nodes.empty()) {
        visit(0, p, 0, result, k);
    }
    for (auto &n : result) {
        n.distance = std::sqrt(n.distance);
    }
    return result;
}
cv::Mat grayFloat(const cv::Mat &rgb) {
    cv::Mat gray;
    cv::cvtColor(rgb, gray, cv::COLOR_RGB2GRAY);
    gray.convertTo(gray, CV_32F);
    return gray;
}
cv::Mat blur(const cv::Mat &m, double sigma) {
    cv::Mat result;
    cv::GaussianBlur(m, result, {}, sigma);
    return result;
}
std::vector<cv::Point> maxima(const cv::Mat &heat, float threshold) {
    cv::Mat high, mask;
    cv::dilate(heat, high, cv::Mat());
    mask = (heat >= threshold) & (heat == high);
    std::vector<cv::Point> points;
    cv::findNonZero(mask, points);
    return points;
}
float sample(const cv::Mat &m, Point p) {
    if (p.x < 0 || p.y < 0 || p.x > m.cols - 1 || p.y > m.rows - 1) {
        return 0;
    }
    int x = p.x, y = p.y, xx = std::min(x + 1, m.cols - 1), yy = std::min(y + 1, m.rows - 1);
    double u = p.x - x, v = p.y - y;
    return (1 - v) * ((1 - u) * m.at<float>(y, x) + u * m.at<float>(y, xx)) +
           v * ((1 - u) * m.at<float>(yy, x) + u * m.at<float>(yy, xx));
}
Bits bitsAt(const Maps &maps, cv::Point p, bool average) {
    Bits b{};
    for (int h = 0; h < 6; h++) {
        if (!average) {
            b[h] = maps[h + 3].at<float>(p);
            continue;
        }
        int x = std::clamp(p.x, 1, maps[0].cols - 2), y = std::clamp(p.y, 1, maps[0].rows - 2);
        float sum = 0;
        for (int dy = -1; dy <= 1; dy++) {
            for (int dx = -1; dx <= 1; dx++) {
                sum += maps[h + 3].at<float>(y + dy, x + dx);
            }
        }
        b[h] = sum / 9.f;
    }
    return b;
}
int pattern(const Bits &bits) {
    int code = 0;
    for (int b = 0; b < 6; b++) {
        if (bits[b] > .5) {
            code |= 1 << b;
        }
    }
    return code;
}
Peaks cellsAt(const Maps &maps, float cutoff) {
    Peaks result;
    for (auto p : maxima(maps[2], cutoff)) {
        auto b = bitsAt(maps, p);
        double certainty = 0;
        for (double v : b) {
            certainty += std::max(v, 1 - v);
        }
        result.xy.emplace_back(p);
        result.quality.push_back(maps[2].at<float>(p) * certainty / 6);
        result.codes.push_back(pattern(b));
    }
    return result;
}

Page sparseBase(const Maps &maps, const Frame &frame) {
    size_t area = maps[0].total();
    std::vector<float> buffer(9 * area);
    for (int i = 0; i < 9; i++) {
        cv::Mat out(maps[i].size(), CV_32F, buffer.data() + i * area);
        maps[i].copyTo(out);
    }
    auto response = db_decode_printed_base(buffer.data(), buffer.size(), frame.size.width, frame.size.height,
                                           frame.source.width, frame.source.height, frame.pitch);
    std::string text = response.text ? response.text : "Native base decoder returned no page";
    db_text_free(response.text);
    if (response.status) {
        throw std::runtime_error(text);
    }
    cv::FileStorage data(text,
                         cv::FileStorage::READ | cv::FileStorage::MEMORY | cv::FileStorage::FORMAT_JSON);
    std::vector<std::vector<int>> slots;
    for (auto line : data["lines"]) {
        slots.emplace_back();
        int col = 0;
        for (unsigned char ch : std::string(line)) {
            if (ch == ' ') {
                col++;
            } else if ((ch & 0xc0) != 0x80) {
                slots.back().push_back(col++);
            }
        }
    }
    Page page;
    for (auto c : data["cells"]) {
        auto xy = c["center"];
        int r = c["line"], i = c["col"];
        page.cells.push_back(
            {{double(xy[0]), double(xy[1])}, int(c["dots"]), double(c["score"]), {slots.at(r).at(i), r}});
    }
    for (auto d : data["dots"]) {
        auto p = d["xy"];
        page.dotPoints.push_back({{double(p[0]), double(p[1])}, std::string(d["side"])});
    }
    return page;
}
void compactRows(Page &page, const Document::Reader *filter) {
    std::stable_sort(page.cells.begin(), page.cells.end(), [](const Cell &a, const Cell &b) {
        return std::tie(a.slot.second, a.slot.first) < std::tie(b.slot.second, b.slot.first);
    });
    std::vector<Cell> kept;
    for (size_t i = 0; i < page.cells.size();) {
        size_t end = i + 1;
        while (end < page.cells.size() && page.cells[end].slot.second == page.cells[i].slot.second) {
            end++;
        }
        int row = kept.empty() ? 0 : kept.back().slot.second + 1;
        bool pendingGap = false, first = true;
        int col = 0;
        for (size_t j = i; j < end; j++) {
            auto c = page.cells[j];
            if (j > i && c.slot.first - page.cells[j - 1].slot.first > 1) {
                pendingGap = true;
            }
            if (filter && end - i < size_t(filter->short_line_cells) && c.score < filter->short_line_score) {
                continue;
            }
            if (!first) {
                col += pendingGap ? 2 : 1;
            }
            c.slot = {col, row};
            kept.push_back(c);
            pendingGap = false;
            first = false;
        }
        i = end;
    }
    page.cells = std::move(kept);
}
Page decode(const Maps &maps, const Frame &frame, bool single, const Document &doc) {
    Page page = sparseBase(maps, frame);
    std::map<int, Points> rows;
    for (auto c : page.cells) {
        rows[c.slot.second].push_back(c.p);
    }
    for (auto &item : rows) {
        auto &points = item.second;
        if (int(points.size()) < doc.reader.spaced_min_gaps + 1) {
            continue;
        }
        std::sort(points.begin(), points.end(),
                  [](Point a, Point b) { return std::tie(a.x, a.y) < std::tie(b.x, b.y); });
        int wide = 0;
        for (size_t j = 1; j < points.size(); j++) {
            wide += norm(points[j] - points[j - 1]) > 1.5 * doc.geometry.adjacent_period * frame.pitch;
        }
        if (wide >=
            std::max(double(doc.reader.spaced_min_gaps), doc.reader.spaced_fraction * (points.size() - 1))) {
            page = latticePage(maps, frame, doc);
            recoverSpaced(page, maps, frame, single, doc);
            return page;
        }
    }
    deduplicateAndAlign(page, maps, frame, single, doc);
    return page;
}
static int halfTurnMask(int mask) {
    // A physical half-turn exchanges dots 1<->6, 2<->5 and 3<->4.
    int turned = 0;
    for (int bit = 0; bit < 6; ++bit)
        turned |= ((mask >> bit) & 1) << (5 - bit);
    return turned;
}

static bool isDigitPattern(int mask) {
    // Standard six-dot digits a-j (1-9, 0): ⠁⠃⠉⠙⠑⠋⠛⠓⠊⠚.
    switch (mask) {
    case 1:
    case 3:
    case 9:
    case 10:
    case 11:
    case 17:
    case 19:
    case 25:
    case 26:
    case 27:
        return true;
    default:
        return false;
    }
}

PatternOdds halfTurnOdds(const cv::FileNode &counts) {
    // The column mirror used for lighting selection has a different permutation.
    PatternOdds odds;
    for (int mask = 0; mask < 64; ++mask) {
        int turned = halfTurnMask(mask);
        odds[mask] = std::log((double(counts[mask]) + 1) / (double(counts[turned]) + 1));
    }
    return odds;
}

// Antisymmetric bigram weight for the universal numeric prefix (⠼ + digit) vs.
// its 180-degree rotated twin (turned digit + ⠏). Prevents lower-cell math
// indicators from fooling the prose unigram prior into inverting math pages.
static constexpr int numericSignMask = 60;
static constexpr int turnedNumericSignMask = 15;
static constexpr double numericPrefixOdds = 3.5;

static double orientationEvidence(const Page &page, const PatternOdds &odds) {
    double sum = 0;
    struct SlotCell {
        int row, col, pattern;
    };
    std::vector<SlotCell> ordered;
    ordered.reserve(page.cells.size());
    for (const auto &cell : page.cells) {
        sum += odds.at(cell.pattern);
        ordered.push_back({cell.slot.second, cell.slot.first, cell.pattern});
    }
    std::sort(ordered.begin(), ordered.end(), [](const SlotCell &a, const SlotCell &b) {
        return std::tie(a.row, a.col) < std::tie(b.row, b.col);
    });
    for (size_t i = 1; i < ordered.size(); ++i) {
        const auto &a = ordered[i - 1];
        const auto &b = ordered[i];
        if (a.row != b.row || b.col != a.col + 1)
            continue;
        if (a.pattern == numericSignMask && isDigitPattern(b.pattern))
            sum += numericPrefixOdds;
        else if (b.pattern == turnedNumericSignMask && isDigitPattern(halfTurnMask(a.pattern)))
            sum -= numericPrefixOdds;
    }
    return sum;
}

// These are evidence ratios from smoothed training counts, not calibrated
// probabilities. Keep them separate from the lighting and page-side priors.
static constexpr size_t minOrientationCells = 16;
static constexpr int minOrientationPatterns = 4;
static constexpr double confidentUpright = 4., minUpright = 1.25, minOrientationGain = 1.5;

static bool diverse(const Page &page) {
    std::array<bool, 64> seen{};
    for (const auto &cell : page.cells)
        seen.at(cell.pattern) = true;
    return std::count(seen.begin(), seen.end(), true) >= minOrientationPatterns;
}

static bool preferHalfTurn(const Page &page, const Page &other, const PatternOdds &odds, double initial) {
    const double margin = std::log(minOrientationGain) * std::max(page.cells.size(), other.cells.size());
    // If the supplied view looks strongly inverted and its opposite finds
    // no Braille, abstain instead of emitting the inverted detections.
    if (other.cells.empty())
        return initial < -margin && diverse(page);
    if (other.cells.size() < minOrientationCells || !diverse(other))
        return false;
    double score = orientationEvidence(other, odds);
    return score > std::log(minUpright) * other.cells.size() && score - initial > margin;
}

OrientedPage readOriented(cv::Mat &rgb, int orientation, const PatternOdds &odds, const ReadPage &read,
                          const Progress &progress) {
    if (orientation < DB_ORIENTATION_AUTO || orientation > 3)
        throw std::invalid_argument("Invalid page orientation.");
    const auto source = rgb.size();
    bool automatic = orientation == DB_ORIENTATION_AUTO, retried = false;
    int turns = automatic ? 0 : orientation;
    if (turns)
        cv::rotate(rgb, rgb, turns == 1 ? cv::ROTATE_90_CLOCKWISE
                                       : turns == 2 ? cv::ROTATE_180 : cv::ROTATE_90_COUNTERCLOCKWISE);
    auto page = read(rgb, [&](double f) { progress(automatic ? f * .5 : f); });
    if (automatic && page.cells.size() >= minOrientationCells) {
        double initial = orientationEvidence(page, odds);
        // Skip a second pass for clear upright prose. Otherwise read the actual
        // rotated pixels so pitch, face selection and row layout can all recover.
        if (initial < std::log(confidentUpright) * page.cells.size()) {
            retried = true;
            cv::flip(rgb, rgb, -1);
            auto other = read(rgb, [&](double f) { progress(.5 + f * .5); });
            if (preferHalfTurn(page, other, odds, initial)) {
                turns = 2;
                page = std::move(other);
            }
        }
    }
    // Pixel centers run from zero through size-1. Undo the turn before
    // Swift maps the page back through the perspective transform.
    auto undo = [&](Point p) {
        switch (turns) {
        case 1: return Point(p.y, source.height - 1 - p.x);
        case 2: return Point(source.width - 1 - p.x, source.height - 1 - p.y);
        case 3: return Point(source.width - 1 - p.y, p.x);
        default: return p;
        }
    };
    for (auto &cell : page.cells)
        cell.p = undo(cell.p);
    for (auto &dot : page.dotPoints)
        dot.first = undo(dot.first);
    return {std::move(page), turns, retried};
}

static std::string serialize(OrientedPage result, cv::Size size) {
    auto &page = result.page;
    compactRows(page);
    cv::FileStorage out("", cv::FileStorage::WRITE | cv::FileStorage::MEMORY | cv::FileStorage::FORMAT_JSON);
    out << "width" << size.width << "height" << size.height << "policy" << "printed-interpoint"
        << "quarterTurns" << result.turns << "orientationRetried" << int(result.retried)
        << "registered" << int(page.registered) << "radial" << int(page.radial) << "binding"
        << int(page.expandedBinding) << "rejectedPitch" << int(page.rejectedPitch) << "verificationSign"
        << page.verificationSign << "cells" << "[";
    std::vector<std::string> lines;
    int previous = -1, ordinal = 0;
    for (auto c : page.cells) {
        if (c.slot.second == int(lines.size())) {
            lines.emplace_back();
            previous = -1;
            ordinal = 0;
        }
        if (previous >= 0 && c.slot.first > previous + 1) {
            lines.back() += ' ';
        }
        lines.back() += "\xe2\xa0";
        lines.back() += char(0x80 + c.pattern);
        previous = c.slot.first;
        out << "{:" << "center" << "[:" << c.p.x << c.p.y << "]" << "dots" << c.pattern << "score" << c.score
            << "line" << c.slot.second << "col" << ordinal++ << "side" << "recto" << "}";
    }
    out << "]" << "lines" << "[";
    for (auto &line : lines) {
        out << line;
    }
    out << "]" << "dots" << "[";
    for (auto &d : page.dotPoints) {
        out << "{:" << "xy" << "[:" << d.first.x << d.first.y << "]" << "side" << d.second << "}";
    }
    out << "]";
    return out.releaseAndGetString();
}
} // namespace printed

extern "C" DBResult db_read_printed(const uint8_t *rgba, size_t count, int32_t w, int32_t h, int32_t side,
                                    int32_t full, const char *settings, DBTileProvider callback,
                                    DBReadProgress onProgress, void *context) {
    return db_read_printed_oriented(rgba, count, w, h, side, full, 0, settings, callback, onProgress, context);
}

extern "C" DBResult db_read_printed_oriented(const uint8_t *rgba, size_t count, int32_t w, int32_t h,
                                             int32_t side, int32_t full, int32_t orientation,
                                             const char *settings, DBTileProvider callback,
                                             DBReadProgress onProgress, void *context) {
    using namespace printed;
    try {
        if (!rgba || !settings || !callback || w < 1 || h < 1 || !db_valid_source_size(w, h) ||
            count != size_t(w) * h * 4 || side < DB_SIDE_UNKNOWN || side > DB_SIDE_DOUBLE) {
            throw std::invalid_argument("Invalid printed reader input.");
        }
        if (!db_printed_settings_match(settings))
            throw std::invalid_argument("Printed settings differ from the native decoder.");
        cv::FileStorage config(settings, cv::FileStorage::MEMORY | cv::FileStorage::READ |
                                             cv::FileStorage::FORMAT_JSON);
        const Document doc(config["document"]);
        auto counts = config["printed_model"]["recto_pattern_counts"];
        PatternOdds odds;
        if (!counts.isSeq() || counts.size() != odds.size()) {
            throw std::invalid_argument("Expected 64 training pattern counts.");
        }
        for (int i = 0; i < 64; i++) {
            double count = counts[i], mirrored = counts[(i >> 3) | ((i & 7) << 3)];
            if (count < 0 || !std::isfinite(count)) {
                throw std::invalid_argument("Invalid training pattern count.");
            }
            odds[i] = std::log((count + 1) / (mirrored + 1));
        }
        auto progress = [&](double fraction) {
            if (onProgress) {
                onProgress(context, fraction);
            }
        };
        cv::Mat rgb;
        cv::cvtColor(cv::Mat(h, w, CV_8UC4, const_cast<uint8_t *>(rgba)), rgb, cv::COLOR_RGBA2RGB);
        // One contiguous tensor per call. Core ML and the Linux checkpoint provider use the same contract.
        Predict tile = [&](const cv::Mat &input) {
            cv::Mat pixels = input.isContinuous() ? input : input.clone();
            // A successful callback must overwrite every entry, even when the allocator reuses memory.
            cv::Mat data(DB_MAP_HEADS * DB_TILE_MAP_SIZE, DB_TILE_MAP_SIZE, CV_32F,
                         cv::Scalar::all(std::numeric_limits<float>::quiet_NaN()));
            if (callback(context, pixels.ptr<uint8_t>(), data.ptr<float>()) != 0) {
                throw std::runtime_error("Tile prediction interrupted.");
            }
            if (!cv::checkRange(data, true, nullptr, 0, 1.0000001)) {
                throw std::runtime_error("Invalid tile probabilities.");
            }
            Maps maps;
            for (int k = 0; k < 9; k++) {
                maps[k] = data.rowRange(k * DB_TILE_MAP_SIZE, (k + 1) * DB_TILE_MAP_SIZE);
            }
            return maps;
        };
        auto read = [&](const cv::Mat &image, const Progress &report) {
            cv::Mat gray;
            cv::cvtColor(image, gray, cv::COLOR_RGB2GRAY);
            double initial = estimatePitch(gray, full, config["pitch"]);
            auto choice = probePitch(image, gray, initial, side, tile, doc.probe);
            gray.release();
            report(.25);
            return readViews(image, initial, choice, side, doc, odds,
                             [&](const cv::Mat &v) { return tiled(v, tile, doc.reader.tile_overlap_px); },
                             report);
        };
        auto result = readOriented(rgb, orientation, halfTurnOdds(counts), read, progress);
        return {DB_OK, strdup(serialize(std::move(result), {w, h}).c_str())};
    } catch (const std::invalid_argument &e) {
        return {DB_INVALID_INPUT, strdup(e.what())};
    } catch (const std::exception &e) {
        return {DB_DECODE_ERROR, strdup(e.what())};
    } catch (...) {
        return {DB_INTERNAL_ERROR, strdup("Printed reader failed internally.")};
    }
}
extern "C" void db_printed_text_free(char *text) {
    free(text);
}
