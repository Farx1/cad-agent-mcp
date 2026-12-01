#include "geomcheck.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace geomcheck {

namespace {

Vec sub(const Vec& a, const Vec& b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
double dot(const Vec& a, const Vec& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
Vec cross(const Vec& a, const Vec& b) {
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}
Vec axpy(const Vec& p, double s, const Vec& d) { return {p[0] + s * d[0], p[1] + s * d[1], p[2] + s * d[2]}; }

// Squared distance from p to triangle abc (Ericson, Real-Time Collision Detection 5.1.5).
double dist2_point_tri(const Vec& p, const Vec& a, const Vec& b, const Vec& c) {
    auto sq = [&](const Vec& q) { Vec d = sub(p, q); return dot(d, d); };
    Vec ab = sub(b, a), ac = sub(c, a), ap = sub(p, a);
    double d1 = dot(ab, ap), d2 = dot(ac, ap);
    if (d1 <= 0 && d2 <= 0) return sq(a);
    Vec bp = sub(p, b);
    double d3 = dot(ab, bp), d4 = dot(ac, bp);
    if (d3 >= 0 && d4 <= d3) return sq(b);
    double vc = d1 * d4 - d3 * d2;
    if (vc <= 0 && d1 >= 0 && d3 <= 0) return sq(axpy(a, d1 / (d1 - d3), ab));
    Vec cp = sub(p, c);
    double d5 = dot(ab, cp), d6 = dot(ac, cp);
    if (d6 >= 0 && d5 <= d6) return sq(c);
    double vb = d5 * d2 - d1 * d6;
    if (vb <= 0 && d2 >= 0 && d6 <= 0) return sq(axpy(a, d2 / (d2 - d6), ac));
    double va = d3 * d6 - d5 * d4;
    if (va <= 0 && (d4 - d3) >= 0 && (d5 - d6) >= 0)
        return sq(axpy(b, (d4 - d3) / ((d4 - d3) + (d5 - d6)), sub(c, b)));
    double denom = 1.0 / (va + vb + vc);
    return sq(axpy(axpy(a, vb * denom, ab), vc * denom, ac));
}

double tri_area(const Vec* t) {
    Vec n = cross(sub(t[1], t[0]), sub(t[2], t[0]));
    return 0.5 * std::sqrt(dot(n, n));
}

// ponytail: brute force O(n * T) per direction (n samples x T triangles); fine for T up to ~1e5.
// Upgrade: build a BVH (or kd-tree over triangle centroids) over the other mesh and prune by box distance.
double directed(const Mesh& a, const Mesh& b, int n, std::mt19937_64& rng) {
    std::vector<double> cum;
    double total = 0;
    for (std::size_t i = 0; i < a.n_triangles(); ++i) cum.push_back(total += tri_area(&a.vertices[3 * i]));
    if (total <= 0 || b.n_triangles() == 0) throw std::runtime_error("empty or degenerate mesh");
    std::uniform_real_distribution<double> u(0.0, 1.0);
    double worst = 0;
    for (int k = 0; k < n; ++k) {
        std::size_t i = std::lower_bound(cum.begin(), cum.end(), u(rng) * total) - cum.begin();
        i = std::min(i, cum.size() - 1);
        const Vec* t = &a.vertices[3 * i];
        double r1 = std::sqrt(u(rng)), r2 = u(rng);  // uniform point on triangle
        Vec p = axpy(axpy(t[0], r1 * (1 - r2), sub(t[1], t[0])), r1 * r2, sub(t[2], t[0]));
        double best = std::numeric_limits<double>::max();
        for (std::size_t j = 0; j < b.n_triangles(); ++j) {
            const Vec* s = &b.vertices[3 * j];
            best = std::min(best, dist2_point_tri(p, s[0], s[1], s[2]));
        }
        worst = std::max(worst, best);
    }
    return std::sqrt(worst);
}

struct Key {
    long long x, y, z;
    bool operator==(const Key& o) const { return x == o.x && y == o.y && z == o.z; }
};
struct KeyHash {
    std::size_t operator()(const Key& k) const {
        std::size_t h = std::hash<long long>()(k.x);
        h = h * 1000003u ^ std::hash<long long>()(k.y);
        return h * 1000003u ^ std::hash<long long>()(k.z);
    }
};

Mesh load_binary(const std::string& data) {
    std::uint32_t n;
    std::memcpy(&n, data.data() + 80, 4);
    Mesh m;
    m.vertices.reserve(3 * std::size_t(n));
    const char* p = data.data() + 84;
    for (std::uint32_t i = 0; i < n; ++i, p += 50)
        for (int v = 0; v < 3; ++v) {
            float f[3];
            std::memcpy(f, p + 12 + 12 * v, 12);
            m.vertices.push_back({f[0], f[1], f[2]});
        }
    return m;
}

Mesh load_ascii(const std::string& data) {
    std::istringstream in(data);
    Mesh m;
    std::string tok;
    while (in >> tok)
        if (tok == "vertex") {
            Vec v;
            if (!(in >> v[0] >> v[1] >> v[2])) throw std::runtime_error("bad vertex in ascii STL");
            m.vertices.push_back(v);
        }
    if (m.vertices.size() % 3) throw std::runtime_error("ascii STL: vertex count not a multiple of 3");
    return m;
}

}  // namespace

double Mesh::volume() const {
    double v = 0;
    for (std::size_t i = 0; i < n_triangles(); ++i) {
        const Vec* t = &vertices[3 * i];
        v += dot(t[0], cross(t[1], t[2])) / 6.0;
    }
    return v;
}

double Mesh::area() const {
    double a = 0;
    for (std::size_t i = 0; i < n_triangles(); ++i) a += tri_area(&vertices[3 * i]);
    return a;
}

std::array<Vec, 2> Mesh::bbox() const {
    if (vertices.empty()) throw std::runtime_error("empty mesh");
    Vec lo = vertices[0], hi = vertices[0];
    for (const Vec& v : vertices)
        for (int k = 0; k < 3; ++k) { lo[k] = std::min(lo[k], v[k]); hi[k] = std::max(hi[k], v[k]); }
    return {lo, hi};
}

bool Mesh::is_watertight(double eps) const {
    if (vertices.empty() || eps <= 0) return false;
    // ponytail: llround(v/eps) welding: two vertices straddling a cell border do not merge (false negative possible),
    // and edge orientation is not checked. Upgrade: probe the 27 neighbour cells / check each edge is used once per direction.
    std::unordered_map<Key, std::uint32_t, KeyHash> ids;
    std::vector<std::uint32_t> id(vertices.size());
    for (std::size_t i = 0; i < vertices.size(); ++i) {
        const Vec& v = vertices[i];
        Key k{std::llround(v[0] / eps), std::llround(v[1] / eps), std::llround(v[2] / eps)};
        id[i] = ids.emplace(k, std::uint32_t(ids.size())).first->second;
    }
    std::unordered_map<std::uint64_t, int> edges;
    for (std::size_t t = 0; t < n_triangles(); ++t) {
        std::uint32_t a = id[3 * t], b = id[3 * t + 1], c = id[3 * t + 2];
        if (a == b || b == c || a == c) continue;  // degenerate after merge
        for (auto [u, w] : {std::pair{a, b}, std::pair{b, c}, std::pair{c, a}})
            ++edges[(std::uint64_t(std::min(u, w)) << 32) | std::max(u, w)];
    }
    if (edges.empty()) return false;
    return std::all_of(edges.begin(), edges.end(), [](const auto& e) { return e.second == 2; });
}

Mesh load_stl(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path);
    std::string data((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (f.bad()) throw std::runtime_error("cannot read " + path);
    bool binary = false;
    if (data.size() >= 84) {
        std::uint32_t n;
        std::memcpy(&n, data.data() + 80, 4);
        binary = data.size() == 84 + 50 * std::size_t(n);  // exact size beats "solid" header sniffing
    }
    if (!binary && data.compare(0, 5, "solid") != 0)
        throw std::runtime_error(data.size() >= 84 ? "binary STL size mismatch: " + path : "not an STL file: " + path);
    Mesh m = binary ? load_binary(data) : load_ascii(data);
    if (m.vertices.empty()) throw std::runtime_error("invalid STL: no triangles" + path);
    for (const Vec& v : m.vertices)
        if (!std::isfinite(v[0]) || !std::isfinite(v[1]) || !std::isfinite(v[2]))
            throw std::runtime_error("invalid STL: non-finite vertex " + path);
    return m;
}

double sampled_distance(const Mesh& a, const Mesh& b, int n, unsigned seed) {
    std::mt19937_64 rng(seed);
    return std::max(directed(a, b, n, rng), directed(b, a, n, rng));
}

}  // namespace geomcheck
