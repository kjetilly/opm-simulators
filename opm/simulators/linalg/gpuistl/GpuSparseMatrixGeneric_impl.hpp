/*
  Copyright 2025 Equinor ASA
  Copyright TODO ADD YEAR AND NAME OF AUTHOR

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

#ifndef OPM_GPUISTL_GPU_SPARSE_MATRIX_GENERIC_IMPL_HPP
#define OPM_GPUISTL_GPU_SPARSE_MATRIX_GENERIC_IMPL_HPP

// Implementation of the member function templates of GpuSparseMatrixGeneric that are
// parametrized on the CPU matrix type (fromMatrix and updateNonzeroValues).
// Include this file (instead of GpuSparseMatrixGeneric.hpp) to use these functions with
// matrix types that are not explicitly instantiated in GpuSparseMatrixGeneric.cpp.

#include <opm/simulators/linalg/gpuistl/GpuSparseMatrixGeneric.hpp>
#include <opm/simulators/linalg/gpuistl/detail/gpusparse_matrix_utilities.hpp>

#include <opm/common/ErrorMacros.hpp>

#include <cstddef>
#include <vector>

namespace Opm::gpuistl
{

template <typename T>
template <typename MatrixType>
GpuSparseMatrixGeneric<T>
GpuSparseMatrixGeneric<T>::fromMatrix(const MatrixType& matrix, bool copyNonZeroElementsDirectly)
{
    // TODO: Do we need this intermediate storage? Or this shuffling of data?
    auto [columnIndices, rowIndices] = detail::extractSparsityPattern(matrix);

    constexpr size_t blockSize = MatrixType::block_type::rows;
    const size_t numberOfRows = matrix.N();
    const size_t numberOfNonzeroBlocks = matrix.nonzeroes();

    detail::validateMatrixConversion(matrix, columnIndices, rowIndices);

    const T* nonZeroElements;
    std::vector<T> nonZeroElementsData;

    if (copyNonZeroElementsDirectly) {
        nonZeroElements = detail::findFirstElementPointer<T>(matrix);
        OPM_ERROR_IF(nonZeroElements == nullptr, "error converting DUNE matrix to CuSparse matrix");
    } else {
        nonZeroElementsData = detail::extractNonzeroValues<T>(matrix);
        nonZeroElements = nonZeroElementsData.data();
    }

    return GpuSparseMatrixGeneric<T>(nonZeroElements,
                                     rowIndices.data(),
                                     columnIndices.data(),
                                     numberOfNonzeroBlocks,
                                     blockSize,
                                     numberOfRows);
}

template <class T>
template <class MatrixType>
void
GpuSparseMatrixGeneric<T>::updateNonzeroValues(const MatrixType& matrix,
                                               bool copyNonZeroElementsDirectly)
{
    // Validate matrix compatibility
    detail::validateMatrixCompatibility(
        nonzeroes(), blockSize(), N(), matrix.nonzeroes(), matrix[0][0].N(), matrix.N());

    if (copyNonZeroElementsDirectly) {
        const T* newNonZeroElements = static_cast<const T*>(&((matrix[0][0][0][0])));
        m_nonZeroElements.copyFromHost(newNonZeroElements, nonzeroes() * blockSize() * blockSize());
    } else {
        auto nonZeroElementsData = detail::extractNonzeroValues<T>(matrix);
        m_nonZeroElements.copyFromHost(nonZeroElementsData.data(),
                                       nonzeroes() * blockSize() * blockSize());
    }
}

} // namespace Opm::gpuistl

#endif // OPM_GPUISTL_GPU_SPARSE_MATRIX_GENERIC_IMPL_HPP
