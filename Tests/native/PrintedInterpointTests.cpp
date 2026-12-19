// Regression checks for native stages that run on the phone.
#include "reader.hpp"
#include <cassert>
#include <fstream>
#include <iterator>

using namespace printed;

static void tileOwnership(int overlap) {
    cv::Mat image(1027, 1793, CV_8UC3);
    cv::randu(image, 0, 256);
    int calls = 0;
    auto maps = tiled(
        image,
        [&](const cv::Mat &tile) {
            assert(tile.size() == cv::Size(1024, 1024));
            Maps output;
            // A sample's RGB channel and source coordinate expose padding and overlap mistakes.
            for (int head = 0; head < 9; ++head) {
                auto &m = output[head];
                m.create(256, 256, CV_32F);
                for (int y = 0; y < m.rows; ++y) {
                    for (int x = 0; x < m.cols; ++x) {
                        m.at<float>(y, x) = tile.at<cv::Vec3b>(y * 4, x * 4)[head % 3];
                    }
                }
            }
            if (calls == 5) {
                assert(tile.at<cv::Vec3b>(1023, 1023) == image.at<cv::Vec3b>(image.rows - 1, image.cols - 1));
            }
            ++calls;
            return output;
        },
        overlap);
    assert(calls == 6);
    for (int head = 0; head < 9; ++head) {
        assert(maps[head].size() == cv::Size(449, 257));
        for (int y = 0; y < maps[head].rows; ++y) {
            for (int x = 0; x < maps[head].cols; ++x) {
                assert(maps[head].at<float>(y, x) == image.at<cv::Vec3b>(4 * y, 4 * x)[head % 3]);
            }
        }
    }
}

static void pitchFromImage(const cv::FileNode &config) {
    cv::Mat gray(256, 256, CV_8U, cv::Scalar(180));
    assert(std::abs(estimatePitch(gray, false, config) - 256. / 98) < .001);
    for (int cy = 20; cy < 224; cy += 50) {
        for (int cx = 14; cx < 238; cx += 30) {
            for (int dy : {0, 12, 24}) {
                for (int dx : {0, 12}) {
                    for (int y = -2; y <= 2; y++) {
                        for (int x = -2; x <= 2; x++) {
                            gray.at<uchar>(cy + dy + y, cx + dx + x) = 130 + y * 22;
                        }
                    }
                }
            }
        }
    }
    assert(std::abs(estimatePitch(gray, false, config) - 12) <= .75);
}

static void missingSpacedCell(const Document &doc) {
    Frame frame{{360, 80}, {360, 80}, 8};
    Maps maps;
    for (auto &m : maps) {
        m = cv::Mat::zeros(20, 90, CV_32F);
    }
    Page page;
    for (int i = 0; i < 8; i++) {
        Point center(32 + 40 * i, 36);
        if (i != 3) {
            page.cells.push_back({center, 63, .95, {2 * i, 0}});
        }
        for (auto offset : dots) {
            cv::Point p = (center + offset * frame.pitch) / 4;
            maps[0].at<float>(p) = .9f;
        }
    }
    auto stricter = doc;
    stricter.sparse.min_steps = 8;
    auto untouched = page;
    recoverSpaced(untouched, maps, frame, false, stricter);
    assert(untouched.cells.size() == 7);
    recoverSpaced(page, maps, frame, false, doc);
    assert(page.cells.size() == 8);
    assert(norm(page.cells[3].p - Point(152, 36)) < .001 && page.cells[3].pattern == 63);
    for (size_t i = 1; i < page.cells.size(); i++) {
        assert(page.cells[i].slot.first == page.cells[i - 1].slot.first + 2);
    }
}

static Maps blankMaps(int w, int h) {
    Maps maps;
    for (auto &ch : maps)
        ch = cv::Mat::zeros(h, w, CV_32F);
    return maps;
}

static void saturatedBits(const Document &doc) {
    // FP16 sigmoid outputs can round to exactly one. Vary center weights
    // independently so that fusion exercises nontrivial divisions on arm64.
    cv::RNG rng(42);
    auto predict = [&](const cv::Mat &pixels) {
        auto maps = blankMaps((pixels.cols + 3) / 4, (pixels.rows + 3) / 4);
        rng.fill(maps[2], cv::RNG::UNIFORM, .01, .1);
        for (int k = 3; k < 9; ++k)
            maps[k].setTo(1.f);
        return maps;
    };
    cv::Mat image(513, 512, CV_8UC3, cv::Scalar::all(100));
    auto page = readViews(image, 16, {16, 2}, DB_SIDE_DOUBLE, doc, {}, predict, [](double) {});
    assert(page.cells.empty()); // Rust has validated every fused probability.
    auto base = predict(image);
    mergeBinding(base, predict(image));
    for (int k = 3; k < 9; ++k) {
        double low, high;
        cv::minMaxLoc(base[k], &low, &high);
        assert(low > .99999 && high <= 1.);
    }
}

static void phaseAndDedup(const Document &doc) {
    Frame frame{{1024, 256}, {1024, 256}, 16};
    auto maps = blankMaps(256, 64);
    Page page;
    auto put = [&](double x, int pattern, double score) {
        page.cells.push_back({{x, 100}, pattern, score, {int(page.cells.size()), 0}});
        for (int bit = 0; bit < 6; ++bit)
            if (pattern & (1 << bit)) {
                cv::Point p = (Point(x, 100) + dots[bit] * 16) / 4;
                maps[0].at<float>(p) = .9f;
            }
    };
    for (int i = 0; i < 5; ++i)
        put(60 + 38.4 * i, 27, .9);
    for (int i = 6; i <= 10; ++i) {
        double x = 60 + 38.4 * i;
        if (i == 6)
            put(x, 56, .52);
        if (i <= 8)
            put(x + 16, 7, .75);
        else
            put(x, 56, .8);
    }
    deduplicateAndAlign(page, maps, frame, true, doc);
    assert(page.cells.size() == 10);
    for (int i = 0; i < 10; ++i) {
        int col = i < 5 ? i : i + 1;
        assert(page.cells[i].pattern == (i < 5 ? 27 : 56));
        assert(page.cells[i].slot.first == col);
        assert(std::abs(page.cells[i].p.x - (60 + 38.4 * col)) < .01);
    }
    // Moving an unrelated trailing cell cannot change a subset decision.
    // Single-dot subsets are protected even with a very close neighbour.
    for (int sub : {2, 3}) {
        for (int lastGap : {16, 40}) {
            maps = blankMaps(256, 64);
            page.cells.clear();
            put(60, sub, .4);
            put(61, 63, .95);
            put(61 + lastGap, 27, .95);
            deduplicateAndAlign(page, maps, frame, false, doc);
            assert(page.cells.size() == (sub == 3 ? 2 : 3));
        }
    }
    // A compact divider can accumulate a full column of drift. The last
    // five detections are centered one pitch to the right of their true slots.
    maps = blankMaps(256, 64);
    page.cells.clear();
    for (int i = 0; i < 16; ++i)
        page.cells.push_back({{double(100 + 40 * i), 40}, 63, .9, {i, 0}});
    for (int i = 0; i < 10; ++i)
        page.cells.push_back({{double(100 + 37 * i + (i >= 5 ? 16 : 0)), 110},
                              i >= 5 ? 3 : 24, .9, {i, 1}});
    deduplicateAndAlign(page, maps, frame, true, doc);
    for (int i = 0; i < 10; ++i) {
        assert(page.cells.at(16 + i).pattern == 24);
        assert(page.cells.at(16 + i).p.x == 100 + 37 * i);
    }
    // Page period 40, row period 38. A two-pixel shift wraps the page
    // origin from +19 to -19 without changing the physical dot columns.
    maps = blankMaps(256, 64);
    for (int dx : {0, 2}) {
        page.cells.clear();
        for (int i = 0; i < 16; ++i)
            page.cells.push_back({{double(99 + 40 * i + dx), 40}, 63, .9, {i, 0}});
        for (int i = 0; i < 8; ++i)
            page.cells.push_back({{double(187 + 38 * i + dx), 110}, 24, .9, {i, 1}});
        deduplicateAndAlign(page, maps, frame, true, doc);
        assert(page.cells.size() == 24);
        for (int i = 0; i < 8; ++i) {
            assert(page.cells[16 + i].pattern == 24);
            assert(page.cells[16 + i].p.x == 187 + 38 * i + dx);
        }
    }
}

static void torch(const Document &doc) {
    Points points, rays;
    Point center(152, 108);
    for (int y = 12; y < 230; y += 24)
        for (int x = 16; x < 304; x += 32) {
            points.emplace_back(x, y);
            auto d = center - points.back();
            rays.push_back(d / norm(d));
        }
    auto t = radialSource(points, rays, {320, 240}, doc.radial);
    assert(t && norm(*t - center) < .01);
    for (size_t i = 0; i < rays.size(); i += 2)
        rays[i] = -rays[i];
    assert(!radialSource(points, rays, {320, 240}, doc.radial));
    assert(!radialSource(points, Points(points.size(), Point(0, -1)), {320, 240}, doc.radial));
    auto up = blankMaps(3, 5), down = blankMaps(3, 5);
    up[2].setTo(.5f);
    down[2].setTo(1.f);
    down[0].setTo(1.f);
    down[3].setTo(1.f);
    auto blend = blendRadial(up, down, {5.5, 9.5}, doc.radial.blend_band);
    assert(blend[0].at<float>(0, 1) == 1 && blend[0].at<float>(4, 1) == 0);
    assert(blend[0].at<float>(2, 1) == .5f);
    assert(std::abs(blend[3].at<float>(2, 1) - .8) < 1e-5);
}

static void binding(const Document &doc) {
    Frame frame{{323, 169}, {323, 169}, 6};
    auto makePage = [](int start, int end) {
        Page page;
        for (int line = 0; line < 7; ++line) {
            int x = 4;
            for (int col = 0; col < 23; ++col) {
                page.cells.push_back({Point(x, 12 + 24 * line), 1, .8, {col, line}});
                x += col < 13 ? start : end;
            }
        }
        return page;
    };
    cv::Mat pixels(frame.size, CV_8UC3, cv::Scalar::all(0));
    pixels.colRange(273, 280).setTo(cv::Scalar::all(255));
    int calls = 0;
    auto forward = [&](const cv::Mat &img) {
        ++calls;
        assert(img.cols > 323);
        auto m = blankMaps((img.cols + 3) / 4, (img.rows + 3) / 4);
        for (int k = 0; k < 9; ++k)
            for (int x = 0; x < m[k].cols; ++x)
                m[k].at<float>(0, x) = img.at<cv::Vec3b>(0, x * 4)[0] / 255.f * (k + 1) / 9;
        return m;
    };
    assert(!bindingView(makePage(15, 15), frame, pixels, forward, doc));
    assert(!bindingView(makePage(12, 12), frame, pixels, forward, doc));
    auto extra = bindingView(makePage(15, 12), frame, pixels, forward, doc);
    assert(extra && calls == 1);
    auto base = blankMaps(81, 43);
    mergeBinding(base, *extra);
    for (int k = 0; k < 9; ++k) {
        cv::Point peak;
        cv::minMaxLoc((*extra)[k], nullptr, nullptr, nullptr, &peak);
        assert(std::abs(peak.x * 4 - 276) <= 4 && base[k].size() == cv::Size(81, 43));
        assert(cv::checkRange(base[k]));
        if (k >= 3)
            assert(cv::norm(base[k], (*extra)[k], cv::NORM_INF) < 1e-6);
    }
}

static void lonePitch(const Document &doc) {
    auto empty = blankMaps(64, 65);
    assert(!geometryScore(empty, doc.probe));
    for (int i = 0; i < 12; ++i) {
        int x = 3 + (i % 4) * 7, y = 3 + (i / 4) * 7;
        empty[0].at<float>(y, x) = empty[2].at<float>(y, x) = 1;
    }
    auto score = geometryScore(empty, doc.probe);
    assert(score && *score == 0);
    cv::Mat image(129, 128, CV_8UC3, cv::Scalar::all(100));
    for (int regions : {1, 2}) {
        std::vector<int> sizes;
        auto page = readViews(
            image, 16, {8, regions}, DB_SIDE_DOUBLE, doc, {},
            [&](const cv::Mat &v) {
                sizes.push_back(v.cols);
                if (sizes.size() == 1)
                    return empty;
                return blankMaps((v.cols + 3) / 4, (v.rows + 3) / 4);
            },
            [](double) {});
        assert(page.rejectedPitch == (regions == 1));
        assert(sizes[0] == 256 && sizes[1] == (regions == 1 ? 128 : 205));
    }
}

static void orientation(const cv::FileNode &counts) {
    auto odds = halfTurnOdds(counts);
    assert(std::abs(odds[1] - std::log((double(counts[1]) + 1) / (double(counts[32]) + 1))) < 1e-10);
    assert(odds[63] == 0 && std::abs(odds[1] + odds[32]) < 1e-10);
    auto raster = [] {
        cv::Mat rgb = cv::Mat::zeros(5, 9, CV_8UC3);
        rgb.at<cv::Vec3b>(1, 2)[0] = 255;
        return rgb;
    };
    // Trace an asymmetric landmark through each forced turn on a non-square image.
    for (int turns = 0; turns < 4; ++turns) {
        auto image = raster();
        int calls = 0;
        auto read = [&](const cv::Mat &input, const Progress &) {
            assert(input.size() == (turns % 2 ? cv::Size(5, 9) : cv::Size(9, 5)));
            Point p = std::array<Point, 4>{{{2, 1}, {3, 2}, {6, 3}, {1, 6}}}[turns];
            assert(input.at<cv::Vec3b>(int(p.y), int(p.x))[0] == 255);
            ++calls;
            Page page;
            page.cells.push_back({p, 17, .8, {0, 0}});
            page.dotPoints.emplace_back(p, "verso");
            return page;
        };
        auto result = readOriented(image, turns, odds, read, [](double) {});
        assert(calls == 1 && result.turns == turns && !result.retried);
        assert(result.page.cells.at(0).p == Point(2, 1));
        assert(result.page.dotPoints.at(0).first == Point(2, 1));
    }
    auto trial = [&](int first, int second, int n, int distinct, bool blank = false) {
        auto image = raster();
        PatternOdds scores{};
        for (int i = 1; i <= 4; ++i) {
            scores[i] = first;
            scores[i + 4] = second;
        }
        double last = 0;
        auto read = [&](const cv::Mat &input, const Progress &report) {
            bool turned = input.at<cv::Vec3b>(3, 6)[0] == 255;
            report(.25);
            Page page;
            for (int i = 0; i < n && !(turned && blank); ++i)
                page.cells.push_back({{6, 3}, 1 + i % distinct + (turned ? 4 : 0), .9, {i, 0}});
            report(.92);
            return page;
        };
        return readOriented(image, DB_ORIENTATION_AUTO, scores, read, [&](double f) {
            assert(f >= last && f <= 1);
            last = f;
        });
    };
    auto changed = trial(0, 2, 24, 4);
    assert(changed.retried && changed.turns == 2 && changed.page.cells[0].pattern == 5);
    assert(changed.page.cells[0].p == Point(2, 1));
    assert(!trial(2, 1, 24, 4).retried);
    assert(!trial(0, 2, 3, 3).retried);
    assert(!trial(0, 2, 0, 0).retried);
    assert(trial(-1, 2, 24, 1).turns == 0);
    assert(trial(1, 1, 24, 4).turns == 0);
    assert(trial(-1, 0, 24, 4).turns == 0);
    assert(trial(-1, 0, 24, 4, true).page.cells.empty());
    assert(!trial(0, 0, 24, 4, true).page.cells.empty());
    assert(!trial(-1, 0, 24, 1, true).page.cells.empty());

    // Upright math/numeric pages dense with lower-cell indicators (⠰) and
    // numeric prefixes (⠼⠃) must not falsely flip 180 degrees, while the same
    // page scanned upside down (⠰⠏) must flip back upright.
    auto mathPage = [](bool inverted) {
        // 8 repetitions of: ⠰ ⠼ ⠃ ⠖ (48, 60, 3, 22) and its exact 180-deg half-turn
        // in reverse slot order: ⠚ ⠰ ⠏ ⠃ (26, 48, 15, 3). Unigram odds alone are
        // negative (-0.29/cell), so the prose prior falsely flips this without
        // the numeric-prefix bigram cue.
        const std::array<int, 4> upright{48, 60, 3, 22};
        const std::array<int, 4> flipped{26, 48, 15, 3};
        const auto &seq = inverted ? flipped : upright;
        Page page;
        for (int rep = 0; rep < 8; ++rep) {
            for (int k = 0; k < 4; ++k) {
                page.cells.push_back({{6, 3}, seq[k], .9, {rep * 5 + k, 0}});
            }
        }
        return page;
    };
    {
        auto image = raster();
        auto res = readOriented(
            image, DB_ORIENTATION_AUTO, odds,
            [&](const cv::Mat &input, const Progress &) {
                bool turned = input.at<cv::Vec3b>(3, 6)[0] == 255;
                return mathPage(turned);
            },
            [](double) {});
        assert(res.turns == 0);
    }
    {
        auto image = raster();
        auto res = readOriented(
            image, DB_ORIENTATION_AUTO, odds,
            [&](const cv::Mat &input, const Progress &) {
                bool turned = input.at<cv::Vec3b>(3, 6)[0] == 255;
                return mathPage(!turned);
            },
            [](double) {});
        assert(res.retried && res.turns == 2);
    }
}

enum class Prediction { Complete, Interrupted, NonFinite, Partial };

struct TestProvider {
    int calls = 0;
    Prediction prediction = Prediction::Interrupted;
    int completeFirst = 0;
};
static int32_t predict(void *context, const uint8_t *, float *out) {
    auto &state = *static_cast<TestProvider *>(context);
    auto prediction = state.calls++ < state.completeFirst ? Prediction::Complete : state.prediction;
    if (prediction == Prediction::Interrupted) {
        return 1;
    }
    if (prediction == Prediction::Partial) {
        out[0] = 0.f;
        return 0;
    }
    std::fill_n(out, DB_MAP_HEADS * DB_TILE_MAP_SIZE * DB_TILE_MAP_SIZE, 0.f);
    if (prediction == Prediction::NonFinite) {
        out[0] = std::numeric_limits<float>::quiet_NaN();
    }
    return 0;
}
static void boundary(const std::string &settings) {
    assert(db_valid_source_size(8064, 6048));
    assert(db_valid_source_size(8000, 6500));
    assert(!db_valid_source_size(8000, 6501));
    assert(!db_valid_source_size(16385, 1));
    std::vector<uint8_t> blank(32 * 32 * 4, 255);
    auto read = [&](TestProvider &state, int side) {
        return db_read_printed(blank.data(), blank.size(), 32, 32, side, 0, settings.c_str(),
                               predict, nullptr, &state);
    };
    for (int side = 0; side <= 2; side++) {
        TestProvider state{0, side == 2 ? Prediction::NonFinite : Prediction::Interrupted};
        auto result = read(state, side);
        assert(state.calls == 1 && result.status == DB_DECODE_ERROR && result.text);
        db_printed_text_free(result.text);
    }
    TestProvider valid{0, Prediction::Complete};
    auto result = read(valid, DB_SIDE_SINGLE);
    assert(valid.calls > 1 && result.status == DB_OK && result.text);
    cv::FileStorage page(result.text, cv::FileStorage::MEMORY | cv::FileStorage::READ |
                                          cv::FileStorage::FORMAT_JSON);
    assert(page["cells"].isSeq() && page["cells"].size() == 0);
    db_printed_text_free(result.text);

    // A one-float write is not a blank page, even after a complete tile in the same read.
    for (int completeFirst : {0, 1}) {
        TestProvider state{0, Prediction::Partial, completeFirst};
        auto incomplete = read(state, DB_SIDE_SINGLE);
        assert(state.calls == completeFirst + 1 && incomplete.status == DB_DECODE_ERROR && incomplete.text);
        db_printed_text_free(incomplete.text);
    }
    // A stale Swift resource must not silently mix two recipes. These
    // are valid values by themselves, but differ from Rust's compiled source.
    assert(db_printed_settings_match(settings.c_str()));
    assert(db_printed_settings_match((settings + " ").c_str()));
    assert(!db_printed_settings_match(nullptr));
    auto reject = [&](const std::string &key, const std::string &value) {
        auto changed = settings;
        auto at = changed.find(key);
        assert(at != std::string::npos);
        changed.replace(at, key.size(), value);
        TestProvider state;
        auto result = db_read_printed(blank.data(), blank.size(), 32, 32, 0, 0, changed.c_str(), predict,
                                      nullptr, &state);
        assert(state.calls == 0 && result.status == DB_INVALID_INPUT);
        db_printed_text_free(result.text);
    };
    reject(R"("center_floor": 0.45)", R"("center_floor": 0.46)");
    reject(R"("support_radius": 0.3)", R"("support_radius": 0.31)");
    reject(R"("min_local_angles": 5)", R"("min_local_angles": 4)");
    reject(R"("verification":)", R"("missing":)");
    reject(R"("old_weight": 0.7)", R"("old_weight": 1.1)");
    reject(R"("confirmed_fraction": 0.5)", R"("confirmed_fraction": -1)");
    reject(R"("period_samples": 81)", R"("period_samples": 1)");
    reject(R"("fit_samples": 16)", R"("fit_samples": 0)");
    TestProvider oversized;
    auto rejected = db_read_printed(blank.data(), size_t(8000) * 6501 * 4, 8000, 6501, 0, 0, settings.c_str(),
                                    predict, nullptr, &oversized);
    assert(oversized.calls == 0 && rejected.status != DB_OK && rejected.text);
    db_printed_text_free(rejected.text);
}

int main(int argc, char **argv) {
    assert(argc == 2);
    std::ifstream source(argv[1]);
    std::string json((std::istreambuf_iterator<char>(source)), {});
    cv::FileStorage settings(json,
                             cv::FileStorage::READ | cv::FileStorage::MEMORY | cv::FileStorage::FORMAT_JSON);
    cv::setNumThreads(1);
    const Document doc(settings["document"]);
    tileOwnership(doc.reader.tile_overlap_px);
    saturatedBits(doc);
    phaseAndDedup(doc);
    torch(doc);
    binding(doc);
    lonePitch(doc);
    pitchFromImage(settings["pitch"]);
    missingSpacedCell(doc);
    orientation(settings["printed_model"]["recto_pattern_counts"]);
    boundary(json);
}
