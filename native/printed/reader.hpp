#pragma once
#include "document.hpp"
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace printed {
using Point = cv::Point2d;
using Points = std::vector<Point>;
using Slot = std::pair<int, int>; // physical column and row
using Maps = std::array<cv::Mat, DB_MAP_HEADS>;
using Bits = std::array<double, 6>;
using Sites = std::array<Point, 6>;
inline const Sites dots = {Point(-.5, -1), Point(-.5, 0), Point(-.5, 1),
                           Point(.5, -1),  Point(.5, 0),  Point(.5, 1)};
inline int rounded(double x) {
    return static_cast<int>(std::nearbyint(x));
}
inline double norm(Point p) {
    return std::hypot(p.x, p.y);
}
inline double clip(double x, double lo = 0, double hi = 1) {
    return std::clamp(x, lo, hi);
}
inline Point mul(Point a, Point b) {
    return {a.x * b.x, a.y * b.y};
}
inline Point div(Point a, Point b) {
    return {a.x / b.x, a.y / b.y};
}
double quantile(std::vector<double> values, double q = .5);
struct Neighbor {
    double distance = INFINITY;
    int index = -1;
};
// Exact two-dimensional nearest neighbours for grid fitting and independent dot votes.
class Tree {
    struct Node {
        int point, left, right;
    };
    Points points;
    std::vector<Node> nodes;
    int build(std::vector<int> &ids, int lo, int hi, int axis);
    void visit(int node, Point p, int axis, std::array<Neighbor, 2> &best, int k) const;

  public:
    explicit Tree(const Points &p);
    std::array<Neighbor, 2> query(Point p, int k = 1) const;
    Neighbor nearest(Point p) const { return query(p)[0]; }
};
struct Cell {
    Point p;
    int pattern = 0;
    double score = 0;
    Slot slot{};
};
struct Page {
    std::vector<Cell> cells;
    std::vector<std::pair<Point, std::string>> dotPoints;
    bool registered = false;
    bool radial = false, expandedBinding = false, rejectedPitch = false;
    int verificationSign = 0;
};
struct Frame {
    cv::Size source, size;
    double pitch;
    Point scale() const { return {double(size.width) / source.width, double(size.height) / source.height}; }
    Point image(Point map) const { return div(map * 4 + Point(.5, .5), scale()) - Point(.5, .5); }
    Point map(Point pixel) const { return (mul(pixel + Point(.5, .5), scale()) - Point(.5, .5)) * .25; }
};
using Predict = std::function<Maps(const cv::Mat &)>;
cv::Mat grayFloat(const cv::Mat &rgb);
cv::Mat blur(const cv::Mat &m, double sigma);
std::vector<cv::Point> maxima(const cv::Mat &heat, float threshold);
float sample(const cv::Mat &plane, Point p);
Bits bitsAt(const Maps &maps, cv::Point p, bool average = false);
int pattern(const Bits &bits);
struct Peaks {
    Points xy;
    std::vector<double> quality;
    std::vector<int> codes;
};
Peaks cellsAt(const Maps &maps, float cutoff);
double estimatePitch(const cv::Mat &gray, bool fullSheet, const cv::FileNode &cfg);
Maps tiled(const cv::Mat &rgb, const Predict &tile, int overlap);
struct PitchChoice {
    double pitch;
    int regions;
};
std::optional<double> geometryScore(const Maps &, const Document::Probe &);
PitchChoice probePitch(const cv::Mat &rgb, const cv::Mat &gray, double initial, int side, const Predict &tile,
                       const Document::Probe &);
cv::Mat resizePage(const cv::Mat &rgb, double pitch, int maxEdge);
struct Field {
    Point axis;
    double above, coherence;
    int sites;
    std::optional<Point> source;
};
std::optional<Field> lightField(const cv::Mat &image, const Maps &maps, double pitch, const Document &,
                                bool allowRadial);
std::optional<Point> radialSource(const Points &, const Points &, cv::Size, const Document::Radial &);
Maps blendRadial(const Maps &, const Maps &, Point, double);
std::optional<Maps> bindingView(const Page &, const Frame &, const cv::Mat &, const Predict &,
                                const Document &);
void mergeBinding(Maps &, const Maps &);
void deduplicateAndAlign(Page &, const Maps &, const Frame &, bool, const Document &);
cv::Mat normalizeRelief(const cv::Mat &image, const Maps &maps, double pitch, Point axis,
                        const Document::Relief &);
struct Observations {
    Points xy;
    std::vector<double> polarity, strength;
};
Observations opticalDots(const Maps &raw, const Maps &m, const cv::Mat &gray, double pitch, Point axis,
                         float threshold, bool quantized, const Document &doc);
void verifySites(Maps &maps, const Maps &raw, const cv::Mat &image, double pitch, Point axis,
                 const Document &doc);
struct View {
    Maps maps;
    Frame frame;
    bool singleFace = false;
    bool reflected = false;
};
using Progress = std::function<void(double)>;
using PatternOdds = std::array<double, 64>;
// Orientation is evaluated on decoded pages, independently of relief polarity.
using ReadPage = std::function<Page(const cv::Mat &, const Progress &)>;
struct OrientedPage {
    Page page;
    int turns;
    bool retried;
};
PatternOdds halfTurnOdds(const cv::FileNode &counts);
OrientedPage readOriented(cv::Mat &rgb, int orientation, const PatternOdds &odds, const ReadPage &read,
                          const Progress &progress);
Page readViews(const cv::Mat &rgb, double initial, PitchChoice choice, int side, const Document &doc,
               const PatternOdds &odds, const Predict &forward, const Progress &progress);
Page sparseBase(const Maps &maps, const Frame &frame);
Page decode(const Maps &maps, const Frame &frame, bool singleFace, const Document &);
Page latticePage(const Maps &maps, const Frame &frame, const Document &doc);
void recoverSpaced(Page &page, const Maps &maps, const Frame &frame, bool single, const Document &doc);
struct Grid {
    Point axis, period, phase, origin, lo, hi;
    cv::Mat coeff;
    Point project(Point p) const { return {p.dot(axis), p.dot({-axis.y, axis.x})}; }
    Point unproject(Point p) const { return axis * p.x + Point(-axis.y, axis.x) * p.y; }
    Point correction(Point s) const;
    Point position(Point s) const;
    Slot index(Point p) const;
    Sites offsets(Point s) const;
};
std::optional<Grid> fitGrid(const Points &points, const std::vector<double> &scores, const Document &doc);
bool registerPage(Page &page, const Maps &raw, const Maps &maps, const cv::Mat &image, const Frame &frame,
                  double pitch, Point axis, const Document &doc);
void compactRows(Page &page, const Document::Reader *filter = nullptr);
} // namespace printed
