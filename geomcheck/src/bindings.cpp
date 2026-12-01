#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "geomcheck.hpp"

namespace py = pybind11;
using namespace geomcheck;

PYBIND11_MODULE(_geomcheck, m) {
    py::class_<Mesh>(m, "Mesh")
        .def_property_readonly("n_triangles", &Mesh::n_triangles)
        .def("volume", &Mesh::volume)
        .def("area", &Mesh::area)
        .def("bbox", [](const Mesh& s) { auto b = s.bbox(); return py::make_tuple(b[0], b[1]); })
        .def("is_watertight", &Mesh::is_watertight, py::arg("eps") = 1e-6);
    m.def("load_stl", &load_stl, py::arg("path"));
    m.def("sampled_distance", &sampled_distance, py::arg("a"), py::arg("b"), py::arg("n") = 2000,
          py::arg("seed") = 0, py::call_guard<py::gil_scoped_release>());
}
