# Standalone gpuistl

Configure opm-simulators with `GPUISTL_STANDALONE=ON` to build the GPU linear
algebra library with opm-common, dune-istl and Boost. The default backend is CUDA.
For ROCm, add `-DCONVERT_CUDA_TO_HIP=ON` and set `CMAKE_HIP_ARCHITECTURES` and
`CMAKE_PREFIX_PATH` for your installation.

```sh
cmake -S opm-simulators -B build-gpuistl -DGPUISTL_STANDALONE=ON \
      -Dopm-common_DIR=<opm-common-build-or-install-directory>
cmake --build build-gpuistl
ctest --test-dir build-gpuistl
cmake --install build-gpuistl --prefix <prefix>
```

Use the exported target from either the build tree or the installation:

```cmake
project(my_project C CXX)
find_package(opm-gpuistl CONFIG REQUIRED)
target_link_libraries(my_target PRIVATE opm::gpuistl)
```

Alternatively, set `GPUISTL_STANDALONE` before `add_subdirectory(opm-simulators)`
and link the same target. `GPUISTL_BUILD_TESTS` defaults to on for a top-level
build and off for a subproject. `GPUISTL_INSTALL` defaults to on.

For other matrix or block types, include the corresponding `_impl.hpp` header
for `GpuSparseMatrix`, `GpuSparseMatrixGeneric`, `GpuDILU`, `GpuJac`,
`GpuSeqILU0` or `OpmGpuILU0`. Use the `opm/simulators/linalg/gpuistl`
include directory for CUDA and `opm/simulators/linalg/gpuistl_hip` for ROCm.

Standalone MPI communication stages buffers on the host by default. To enable
GPU-aware MPI, pass the use and verification flags to
`makeGpuOwnerOverlapCopy(comm, useGpuAwareMpi, verifyGpuAwareMpi)`.
