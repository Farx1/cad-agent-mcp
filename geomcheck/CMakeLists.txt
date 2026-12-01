cmake_minimum_required(VERSION 3.18)
project(geomcheck LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
find_package(pybind11 CONFIG REQUIRED)

add_library(geomcheck_core STATIC src/geomcheck.cpp)
target_include_directories(geomcheck_core PUBLIC src)

pybind11_add_module(_geomcheck src/bindings.cpp)
target_link_libraries(_geomcheck PRIVATE geomcheck_core)

enable_testing()
add_executable(geomcheck_tests tests/test_geomcheck.cpp)
target_link_libraries(geomcheck_tests PRIVATE geomcheck_core)
add_test(NAME geomcheck_tests COMMAND geomcheck_tests)
