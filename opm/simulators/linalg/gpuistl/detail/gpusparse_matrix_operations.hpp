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
#ifndef OPM_GPUISTL_GPUSPARSE_MATRIX_OPERATIONS_HPP
#define OPM_GPUISTL_GPUSPARSE_MATRIX_OPERATIONS_HPP

#include <cstddef>
#include <opm/simulators/linalg/gpuistl/GpuBuffer.hpp>
#include <opm/simulators/linalg/gpuistl/GpuSparseMatrixWrapper.hpp>
#include <opm/simulators/linalg/gpuistl/GpuView.hpp>
#include <opm/simulators/linalg/gpuistl/detail/gpuThreadUtils.hpp>
#include <cuda.h>
#include <cuda_runtime.h>
namespace Opm::gpuistl::detail
{

/**
 * @brief Reorders the elements of a matrix by copying them from one matrix to another using a permutation list
 * @param srcMatrix The non-zero values of the source matrix we will copy data from
 * @param srcRowIndices Row indices for the source matrix compliant with bsr format
 * @param [out] dstMatrix The non-zero values of the destination matrix that we copy data to
 * @param dstRowIndices Row indices for the destination matrix compliant with bsr format
 * @param naturalToReordered Permuation list that converts indices in the src matrix to the indices in the dst matrix.
 *                           Its size determines the number of rows in the matrices.
 * @param threadBlockSize Block size for threads
 */
template <class T, int blocksize>
void copyMatDataToReordered(GpuView<const T> srcMatrix,
                            GpuView<const int> srcRowIndices,
                            GpuView<T> dstMatrix,
                            GpuView<const int> dstRowIndices,
                            GpuView<const int> naturalToReordered,
                            int threadBlockSize);

/**
 * @brief Reorders the elements of a matrix by copying them from one matrix to a split matrix using a permutation list
 * @param srcMatrix The non-zero values of the source matrix we will copy data from
 * @param srcRowIndices Row indices for the source matrix compliant with bsr format
 * @param srcColumnIndices Column indices for the source matrix compliant with bsr format
 * @param [out] dstLowerMatrix The destination of entries that originates from the strictly lower triangular matrix
 * @param dstLowerRowIndices Row indices for the destination lower matrix compliant with bsr format
 * @param [out] dstUpperMatrix The destination of entries that originates from the strictly upper triangular matrix
 * @param dstUpperRowIndices Row indices for the destination upper matrix compliant with bsr format
 * @param [out] dstDiag The destination buffer for the diagonal part of the matrix
 * @param naturalToReordered Permuation list that converts indices in the src matrix to the indices in the dst matrix.
 *                           Its size determines the number of rows in the matrices.
 * @param threadBlockSize Block size for threads
 */
template <class T, int blocksize>
void copyMatDataToReorderedSplit(GpuView<const T> srcMatrix,
                                 GpuView<const int> srcRowIndices,
                                 GpuView<const int> srcColumnIndices,
                                 GpuView<T> dstLowerMatrix,
                                 GpuView<const int> dstLowerRowIndices,
                                 GpuView<T> dstUpperMatrix,
                                 GpuView<const int> dstUpperRowIndices,
                                 GpuView<T> dstDiag,
                                 GpuView<const int> naturalToReordered,
                                 int threadBlockSize);

/**
 * @brief Return typed pointers to diagonal block elements in a GpuBuffer
 *
 * Like getDiagPtrs, but returns pointers typed as MatrixBlockType* instead of T*,
 * avoiding the need for reinterpret_cast at the call sites.
 *
 * @tparam MatrixBlockType The block matrix type (e.g. MiniMatrix<T, N>) whose size
 *         must match T[blockSize^2] in the underlying storage.
 * @param matrix The matrix to extract diagonal pointers from
 * @return GpuBuffer containing typed pointers to the diagonal block elements
 */
template <class MatrixBlockType, class T>
GpuBuffer<MatrixBlockType*> getDiagPtrsTyped(GpuSparseMatrixWrapper<T>& matrix);

} // namespace Opm::gpuistl::detail

#endif
