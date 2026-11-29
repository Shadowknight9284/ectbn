cmake_minimum_required(VERSION 3.18...3.30)
project(ectbn_fast LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

find_package(Python 3.10 COMPONENTS Interpreter Development.Module REQUIRED)
find_package(nanobind CONFIG REQUIRED)

# No -ffast-math or -march=native: results must keep IEEE semantics and the
# wheels must run on any CPU of their platform.
nanobind_add_module(_core NB_STATIC src/core.cpp)
target_compile_features(_core PRIVATE cxx_std_17)

install(TARGETS _core LIBRARY DESTINATION ectbn_fast)
