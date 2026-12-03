# ########################################################################
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights Reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.
#
# ########################################################################

# rocsparse-clients-kit: what the plain GoogleTest integration tests, the unit
# tests and the benchmarks share. Standard C++ and HIP only:
#
#   sparse_types.hpp       matrices as structs of std::vector
#   device_buffer.hpp      RAII over hipMalloc / hipMemcpy / hipFree
#   handles.hpp            RAII over the rocSPARSE handle and descriptors
#   values.hpp             deterministic scalars and vectors
#   matrix_generators.hpp  generated test matrices (matrix_generators.cpp)
#   matrix_presets.hpp     generated stand-ins for the SuiteSparse file matrices
#   compare.hpp            element-wise comparison with a one-line report
#   type_dispatch.hpp      index and value types as test-case data
#   cases.hpp              cartesian products of test parameters
#   graph_capture.hpp      run a call through a hipGraph
#   gtest_support.hpp      the only header that needs GoogleTest
#
# Everything is header-only except the matrix generators, whose pattern code
# does not depend on the index or value types and is compiled once, here. It is
# host-only code: no kernel, no -x hip.
#
# Users include the headers as "kit/<name>.hpp".
add_library(rocsparse-clients-kit STATIC
  matrix_generators.cpp
)

target_include_directories(rocsparse-clients-kit
  PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/..>
)

# roc::rocsparse for the public types; hip::host for the HIP runtime headers
# they include and for the hipMalloc / hipMemcpy calls in the headers.
target_link_libraries(rocsparse-clients-kit PUBLIC roc::rocsparse hip::host)

set_target_properties(rocsparse-clients-kit PROPERTIES
  POSITION_INDEPENDENT_CODE ON
)
