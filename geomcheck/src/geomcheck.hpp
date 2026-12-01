#pragma once
#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace geomcheck {

using Vec = std::array<double, 3>;

struct Mesh {
    std::vector<Vec> vertices;
    std::size_t n_triangles() const { return vertices.size() / 3; }
    double volume() const;
    double area() const;
    std::array<Vec, 2> bbox() const;
    bool is_watertight(double eps = 1e-6) const;
};

Mesh load_stl(const std::string& path);

double sampled_distance(const Mesh& a, const Mesh& b, int n = 2000, unsigned seed = 0);

}
