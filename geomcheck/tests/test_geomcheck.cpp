#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

#include "geomcheck.hpp"

using namespace geomcheck;
using Tri = std::array<Vec, 3>;

#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #c); std::exit(1); } } while (0)
#define NEAR(a, b, tol) CHECK(std::fabs((a) - (b)) < (tol))

// Unit cube, outward CCW triangles, shifted by dx along x.
std::vector<Tri> cube(double dx = 0) {
    const int f[12][3] = {{0, 2, 1}, {0, 3, 2}, {4, 5, 6}, {4, 6, 7}, {0, 1, 5}, {0, 5, 4},
                          {3, 7, 6}, {3, 6, 2}, {0, 4, 7}, {0, 7, 3}, {1, 2, 6}, {1, 6, 5}};
    auto p = [&](int i) {  // ring 0-3 on z=0, 4-7 on z=1
        return Vec{double((i & 1) ^ ((i >> 1) & 1)) + dx, double((i >> 1) & 1), double(i >> 2)};
    };
    std::vector<Tri> t;
    for (auto& q : f) t.push_back({p(q[0]), p(q[1]), p(q[2])});
    return t;
}

void write_ascii(const std::string& path, const std::vector<Tri>& ts) {
    std::ofstream o(path);
    o << "solid t\n";
    for (auto& t : ts) {
        o << "facet normal 0 0 0\nouter loop\n";
        for (auto& v : t) o << "vertex " << v[0] << " " << v[1] << " " << v[2] << "\n";
        o << "endloop\nendfacet\n";
    }
    o << "endsolid t\n";
}

void write_binary(const std::string& path, const std::vector<Tri>& ts) {
    std::ofstream o(path, std::ios::binary);
    char hdr[80] = "solid looks-ascii-but-is-binary";  // header sniffing must not fool the loader
    o.write(hdr, 80);
    std::uint32_t n = ts.size();
    o.write(reinterpret_cast<char*>(&n), 4);
    for (auto& t : ts) {
        float z[3] = {0, 0, 0};
        o.write(reinterpret_cast<char*>(z), 12);
        for (auto& v : t) {
            float f[3] = {float(v[0]), float(v[1]), float(v[2])};
            o.write(reinterpret_cast<char*>(f), 12);
        }
        o.write("\0\0", 2);
    }
}

void check_cube(const Mesh& m) {
    CHECK(m.n_triangles() == 12);
    NEAR(m.volume(), 1.0, 1e-9);
    NEAR(m.area(), 6.0, 1e-9);
    auto b = m.bbox();
    for (int k = 0; k < 3; ++k) { NEAR(b[0][k], 0.0, 1e-9); NEAR(b[1][k], 1.0, 1e-9); }
    CHECK(m.is_watertight());
}

int main() {
    write_ascii("cube_a.stl", cube());
    write_binary("cube_b.stl", cube());
    Mesh a = load_stl("cube_a.stl"), b = load_stl("cube_b.stl");
    check_cube(a);
    check_cube(b);

    auto open = cube();
    open.pop_back();
    write_binary("cube_open.stl", open);
    CHECK(!load_stl("cube_open.stl").is_watertight());

    NEAR(sampled_distance(a, b), 0.0, 1e-6);
    write_binary("cube_shift.stl", cube(0.5));
    NEAR(sampled_distance(a, load_stl("cube_shift.stl")), 0.5, 1e-3);

    bool threw = false;
    try { load_stl("does_not_exist.stl"); } catch (const std::exception&) { threw = true; }
    CHECK(threw);

    auto throws = [](const char* p) {
        try { load_stl(p); } catch (const std::runtime_error&) { return true; }
        return false;
    };
    write_binary("trunc.stl", cube());  // "solid" header + size != 84 + 50n
    { std::ifstream i("trunc.stl", std::ios::binary); std::string d((std::istreambuf_iterator<char>(i)), {});
      std::ofstream o("trunc.stl", std::ios::binary); o.write(d.data(), d.size() - 10); }
    CHECK(throws("trunc.stl"));
    { std::ofstream o("empty_ascii.stl"); o << "solid x\nendsolid x\n"; }
    CHECK(throws("empty_ascii.stl"));
    auto nan_t = cube();
    nan_t[0][0][0] = std::nan("");
    write_binary("nan.stl", nan_t);
    CHECK(throws("nan.stl"));
    std::puts("geomcheck tests OK");
    return 0;
}
