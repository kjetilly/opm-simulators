/*
  Copyright 2022-2023 SINTEF AS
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

#ifndef OPM_GPUISTL_GPU_SPARSE_MATRIX_IMPL_HPP
#define OPM_GPUISTL_GPU_SPARSE_MATRIX_IMPL_HPP

// Implementation of the member function templates of GpuSparseMatrix that are
// parametrized on the CPU matrix type (fromMatrix and updateNonzeroValues).
// Include this file (instead of GpuSparseMatrix.hpp) to use these functions with
// matrix types that are not explicitly instantiated in GpuSparseMatrix.cpp.

#include <opm/simulators/linalg/gpuistl/GpuSparseMatrix.hpp>
#include <opm/simulators/linalg/gpuistl/GpuSparseMatrixGeneric_impl.hpp>
#include <opm/simulators/linalg/gpuistl/detail/gpusparse_matrix_utilities.hpp>

#include <opm/common/ErrorMacros.hpp>

#include <cstddef>
#include <vector>

namespace Opm::gpuistl
{

template <typename T>
template <typename MatrixType>
GpuSparseMatrix<T>
GpuSparseMatrix<T>::fromMatrix(const MatrixType& matrix, bool copyNonZeroElementsDirectly)
{
    // TODO: Do we need this intermediate storage? Or this shuffling of data?
    auto [columnIndices, rowIndices] = detail::extractSparsityPattern(matrix);

    constexpr size_t blockSize = MatrixType::block_type::rows;
    const size_t numberOfRows = matrix.N();
    const size_t numberOfNonzeroBlocks = matrix.nonzeroes();

    detail::validateMatrixConversion(matrix, columnIndices, rowIndices);

    if (copyNonZeroElementsDirectly) {
        // Find pointer to first element for direct copying
        T* nonZeroElementsTmp = detail::findFirstElementPointer<T>(matrix);
        OPM_ERROR_IF(!nonZeroElementsTmp, "error converting DUNE matrix to CuSparse matrix");

        const T* nonZeroElements = nonZeroElementsTmp;
        return GpuSparseMatrix<T>(nonZeroElements,
                                  rowIndices.data(),
                                  columnIndices.data(),
                                  numberOfNonzeroBlocks,
                                  blockSize,
                                  numberOfRows);
    } else {
        auto nonZeroElementData = detail::extractNonzeroValues<T>(matrix);
        return GpuSparseMatrix<T>(nonZeroElementData.data(),
                                  rowIndices.data(),
                                  columnIndices.data(),
                                  numberOfNonzeroBlocks,
                                  blockSize,
                                  numberOfRows);
    }
}

template <class T>
template <class MatrixType>
void
GpuSparseMatrix<T>::updateNonzeroValues(const MatrixType& matrix, bool copyNonZeroElementsDirectly)
{
    detail::validateMatrixCompatibility(
        nonzeroes(), blockSize(), N(), matrix.nonzeroes(), matrix[0][0].N(), matrix.N());

    // For blockSize == 1, use GpuSparseMatrixGeneric
    if (m_genericMatrixForBlockSize1) {
        m_genericMatrixForBlockSize1->updateNonzeroValues(matrix, copyNonZeroElementsDirectly);
        return;
    }

    if (!copyNonZeroElementsDirectly) {
        auto nonZeroElementsData = detail::extractNonzeroValues<T>(matrix);
        m_nonZeroElements.copyFromHost(nonZeroElementsData.data(),
                                       nonzeroes() * blockSize() * blockSize());

    } else {
        const T* newNonZeroElements = static_cast<const T*>(&((matrix[0][0][0][0])));
        // copy from host to device using default stream and asynchronous transfer
        m_nonZeroElements.copyFromHostAsync(newNonZeroElements,
                                            nonzeroes() * blockSize() * blockSize());
    }
}

} // namespace Opm::gpuistl

#endif // OPM_GPUISTL_GPU_SPARSE_MATRIX_IMPL_HPP
