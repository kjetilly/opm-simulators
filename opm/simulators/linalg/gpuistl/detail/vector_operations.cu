/*
  Copyright 2022-2023 SINTEF AS

  This file is part of the Open Porous Media project (OPM).

  OPM is free software: you can redistribute it and/or modify
  it under the terms of the GNU General Public License as published by
  the Free Software Foundation, either version 3 of the License, or
  (at your option) any later version.

  OPM is distributed in the hope that it will be useful,
  but WITHOUT ANY WARRANTY; without even the implied warranty of
  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
  GNU General Public License for more details.

  You should have received a copy of the GNU General Public License
  along with OPM.  If not, see <http://www.gnu.org/licenses/>.
*/
#include <config.h>
#include <opm/common/ErrorMacros.hpp>
#include <opm/simulators/linalg/gpuistl/GpuVector.hpp>
#include <opm/simulators/linalg/gpuistl/detail/cublas_safe_call.hpp>
#include <opm/simulators/linalg/gpuistl/detail/cublas_wrapper.hpp>
#include <opm/simulators/linalg/gpuistl/detail/gpu_safe_call.hpp>
#include <opm/simulators/linalg/gpuistl/detail/gpuThreadUtils.hpp>
#include <opm/simulators/linalg/gpuistl/detail/vector_operations.hpp>
#include <format>
#include <stdexcept>
namespace Opm::gpuistl::detail
{

namespace
{
    template <class T>
    __global__ void setZeroAtIndexSetKernel(T* devicePointer, size_t numberOfElements, const int* indices)
    {
        const auto globalIndex = blockDim.x * blockIdx.x + threadIdx.x;

        if (globalIndex < numberOfElements) {
            devicePointer[indices[globalIndex]] = T(0);
        }
    }

    template <class T>
    __global__ void setVectorValueKernel(T* devicePointer, size_t numberOfElements, T value)
    {
        const auto globalIndex = blockDim.x * blockIdx.x + threadIdx.x;

        if (globalIndex < numberOfElements) {
            devicePointer[globalIndex] = value;
        }
    }

    template <class T, int blocksize>
    __global__ void weightedDiagMV(
        const T* squareBlockVector, const size_t numberOfElements, const T w, const T* globalSrcVec, T* globalDstVec)
    {
        const auto globalIndex = blockDim.x * blockIdx.x + threadIdx.x;

        if (globalIndex < numberOfElements) {
            const T* localBlock = (squareBlockVector + (blocksize * blocksize * globalIndex));
            const T* localSrcVec = (globalSrcVec + (blocksize * globalIndex));
            T* localDstVec = (globalDstVec + (blocksize * globalIndex));

            for (int i = 0; i < blocksize; ++i) {
                T rowResult = 0.0;
                for (int j = 0; j < blocksize; ++j) {
                    rowResult += localBlock[i * blocksize + j] * localSrcVec[j];
                }
                localDstVec[i] = rowResult * w;
            }
        }
    }

    template <class T>
    __global__ void
    elementWiseMultiplyKernel(const T* a, const T* b, T* buffer, size_t numberOfElements, const int* indices)
    {
        const auto globalIndex = blockDim.x * blockIdx.x + threadIdx.x;

        // TODO: [perf] Is it faster to just use a mask? Probably does not matter either way
        //              This is hopefully not where we will spend most of our time.
        if (globalIndex < numberOfElements) {
            buffer[globalIndex] = a[indices[globalIndex]] * b[indices[globalIndex]];
        }
    }

    template <class T>
    __global__ void prepareSendBufKernel(const T* a, T* buffer, size_t numberOfElements, const int* indices)
    {
        const auto globalIndex = blockDim.x * blockIdx.x + threadIdx.x;

        if (globalIndex < numberOfElements) {
            buffer[globalIndex] = a[indices[globalIndex]];
        }
    }
    template <class T>
    __global__ void syncFromRecvBufKernel(T* a, const T* buffer, size_t numberOfElements, const int* indices)
    {
        const auto globalIndex = blockDim.x * blockIdx.x + threadIdx.x;

        if (globalIndex < numberOfElements) {
            a[indices[globalIndex]] = buffer[globalIndex];
        }
    }

    /// Throws if \p buffer is too small to hold one element per index in \p indices.
    template <class T>
    void assertBufferCanHoldIndices(const GpuView<T>& buffer, const GpuView<const int>& indices)
    {
        if (buffer.size() < indices.size()) {
            OPM_THROW(std::invalid_argument,
                      std::format("Buffer has {} elements, but {} indices were given.", buffer.size(), indices.size()));
        }
    }
} // namespace

template <class T>
void
setVectorValue(GpuView<T> deviceData, const T& value)
{
    const auto numberOfElements = deviceData.size();
    int threadBlockSize = ::Opm::gpuistl::detail::getCudaRecomendedThreadBlockSize(setVectorValueKernel<T>);
    int nThreadBlocks = ::Opm::gpuistl::detail::getNumberOfBlocks(numberOfElements, threadBlockSize);
    setVectorValueKernel<<<nThreadBlocks, threadBlockSize>>>(deviceData.data(), numberOfElements, value);
}

template void setVectorValue(GpuView<double>, const double&);
template void setVectorValue(GpuView<float>, const float&);
template void setVectorValue(GpuView<int>, const int&);

template <class T>
void
setZeroAtIndexSet(GpuView<T> deviceData, GpuView<const int> indices)
{
    const auto numberOfElements = indices.size();
    int threadBlockSize = ::Opm::gpuistl::detail::getCudaRecomendedThreadBlockSize(setZeroAtIndexSetKernel<T>);
    int nThreadBlocks = ::Opm::gpuistl::detail::getNumberOfBlocks(numberOfElements, threadBlockSize);
    setZeroAtIndexSetKernel<<<nThreadBlocks, threadBlockSize>>>(deviceData.data(), numberOfElements, indices.data());
}
template void setZeroAtIndexSet(GpuView<double>, GpuView<const int>);
template void setZeroAtIndexSet(GpuView<float>, GpuView<const int>);
template void setZeroAtIndexSet(GpuView<int>, GpuView<const int>);

template <class T>
T
innerProductAtIndices(cublasHandle_t cublasHandle,
                      GpuView<const T> deviceA,
                      GpuView<const T> deviceB,
                      GpuView<T> buffer,
                      GpuView<const int> indices)
{
    assertBufferCanHoldIndices(buffer, indices);
    const auto numberOfElements = indices.size();
    int threadBlockSize = ::Opm::gpuistl::detail::getCudaRecomendedThreadBlockSize(elementWiseMultiplyKernel<T>);
    int nThreadBlocks = ::Opm::gpuistl::detail::getNumberOfBlocks(numberOfElements, threadBlockSize);
    elementWiseMultiplyKernel<<<nThreadBlocks, threadBlockSize>>>(
        deviceA.data(), deviceB.data(), buffer.data(), numberOfElements, indices.data());

    // TODO: [perf] Get rid of the allocation here.
    GpuVector<T> oneVector(numberOfElements);
    oneVector = 1.0;
    T result = 0.0;
    OPM_CUBLAS_SAFE_CALL(cublasDot(cublasHandle, numberOfElements, oneVector.data(), 1, buffer.data(), 1, &result));
    return result;
}

template double
innerProductAtIndices(cublasHandle_t, GpuView<const double>, GpuView<const double>, GpuView<double>, GpuView<const int>);
template float
innerProductAtIndices(cublasHandle_t, GpuView<const float>, GpuView<const float>, GpuView<float>, GpuView<const int>);
template int
innerProductAtIndices(cublasHandle_t, GpuView<const int>, GpuView<const int>, GpuView<int>, GpuView<const int>);

template <class T>
void
prepareSendBuf(GpuView<const T> deviceA, GpuView<T> buffer, GpuView<const int> indices)
{
    assertBufferCanHoldIndices(buffer, indices);
    const auto numberOfElements = indices.size();
    int threadBlockSize = ::Opm::gpuistl::detail::getCudaRecomendedThreadBlockSize(prepareSendBufKernel<T>);
    int nThreadBlocks = ::Opm::gpuistl::detail::getNumberOfBlocks(numberOfElements, threadBlockSize);
    prepareSendBufKernel<<<nThreadBlocks, threadBlockSize>>>(
        deviceA.data(), buffer.data(), numberOfElements, indices.data());
    OPM_GPU_SAFE_CALL(cudaDeviceSynchronize()); // The buffers are prepared for MPI. Wait for them to finish.
}
template void prepareSendBuf(GpuView<const double>, GpuView<double>, GpuView<const int>);
template void prepareSendBuf(GpuView<const float>, GpuView<float>, GpuView<const int>);
template void prepareSendBuf(GpuView<const int>, GpuView<int>, GpuView<const int>);

template <class T>
void
syncFromRecvBuf(GpuView<T> deviceA, GpuView<const T> buffer, GpuView<const int> indices)
{
    assertBufferCanHoldIndices(buffer, indices);
    const auto numberOfElements = indices.size();
    int threadBlockSize = ::Opm::gpuistl::detail::getCudaRecomendedThreadBlockSize(syncFromRecvBufKernel<T>);
    int nThreadBlocks = ::Opm::gpuistl::detail::getNumberOfBlocks(numberOfElements, threadBlockSize);
    syncFromRecvBufKernel<<<nThreadBlocks, threadBlockSize>>>(
        deviceA.data(), buffer.data(), numberOfElements, indices.data());
    // cudaDeviceSynchronize(); // Not needed, I guess...
}
template void syncFromRecvBuf(GpuView<double>, GpuView<const double>, GpuView<const int>);
template void syncFromRecvBuf(GpuView<float>, GpuView<const float>, GpuView<const int>);
template void syncFromRecvBuf(GpuView<int>, GpuView<const int>, GpuView<const int>);

template <class T>
void
weightedDiagMV(GpuView<const T> squareBlockVector,
               const size_t blocksize,
               T relaxationFactor,
               GpuView<const T> srcVec,
               GpuView<T> dstVec)
{
    if (blocksize == 0 || srcVec.size() % blocksize != 0) {
        OPM_THROW(std::invalid_argument,
                  std::format("Source vector size {} is not a multiple of the blocksize {}.", srcVec.size(), blocksize));
    }
    const auto numberOfElements = srcVec.size() / blocksize;
    if (dstVec.size() != srcVec.size()) {
        OPM_THROW(std::invalid_argument,
                  std::format("Destination vector has {} elements, but source vector has {}.",
                              dstVec.size(),
                              srcVec.size()));
    }
    if (squareBlockVector.size() != numberOfElements * blocksize * blocksize) {
        OPM_THROW(std::invalid_argument,
                  std::format("Block vector has {} elements, expected {} ({} blocks of size {}x{}).",
                              squareBlockVector.size(),
                              numberOfElements * blocksize * blocksize,
                              numberOfElements,
                              blocksize,
                              blocksize));
    }

    switch (blocksize) {
    case 1: {
        int threadBlockSize = ::Opm::gpuistl::detail::getCudaRecomendedThreadBlockSize(weightedDiagMV<T, 1>);
        int nThreadBlocks = ::Opm::gpuistl::detail::getNumberOfBlocks(numberOfElements, threadBlockSize);
        weightedDiagMV<T, 1><<<nThreadBlocks, threadBlockSize>>>(
            squareBlockVector.data(), numberOfElements, relaxationFactor, srcVec.data(), dstVec.data());
    } break;
    case 2: {
        int threadBlockSize = ::Opm::gpuistl::detail::getCudaRecomendedThreadBlockSize(weightedDiagMV<T, 2>);
        int nThreadBlocks = ::Opm::gpuistl::detail::getNumberOfBlocks(numberOfElements, threadBlockSize);
        weightedDiagMV<T, 2><<<nThreadBlocks, threadBlockSize>>>(
            squareBlockVector.data(), numberOfElements, relaxationFactor, srcVec.data(), dstVec.data());
    } break;
    case 3: {
        int threadBlockSize = ::Opm::gpuistl::detail::getCudaRecomendedThreadBlockSize(weightedDiagMV<T, 3>);
        int nThreadBlocks = ::Opm::gpuistl::detail::getNumberOfBlocks(numberOfElements, threadBlockSize);
        weightedDiagMV<T, 3><<<nThreadBlocks, threadBlockSize>>>(
            squareBlockVector.data(), numberOfElements, relaxationFactor, srcVec.data(), dstVec.data());
    } break;
    default:
        OPM_THROW(std::invalid_argument, "blockvector Hadamard product not implemented for blocksize>3");
        break;
    }
}

template void weightedDiagMV(GpuView<const double>, const size_t, double, GpuView<const double>, GpuView<double>);
template void weightedDiagMV(GpuView<const float>, const size_t, float, GpuView<const float>, GpuView<float>);

} // namespace Opm::gpuistl::detail
