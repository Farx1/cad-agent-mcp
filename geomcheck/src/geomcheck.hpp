// Independent mesh checks on STL files (no CadQuery/OCC dependency).
#pragma once
#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace geomcheck {

using Vec = std::array<double, 3>;

struct Mesh {
    std::vector<Vec> vertices;                    // 3 per triangle, STL-style (unshared)
    std::size_t n_triangles() const { return vertices.size() / 3; }
    double volume() const;                        // signed tetra sum; positive for outward normals
    double area() const;
    std::array<Vec, 2> bbox() const;              // {min, max}
    bool is_watertight(double eps = 1e-6) const;  // every undirected edge shared by exactly 2 triangles
};

// Binary or ascii STL. Throws std::runtime_error on unreadable/malformed input.
Mesh load_stl(const std::string& path);

// Symmetric Hausdorff approximation from n area-weighted samples per mesh.
double sampled_distance(const Mesh& a, const Mesh& b, int n = 2000, unsigned seed = 0);

}  // namespace geomcheck
