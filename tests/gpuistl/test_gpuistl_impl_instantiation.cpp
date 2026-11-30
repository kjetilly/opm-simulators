/*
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
#include <config.h>

#define BOOST_TEST_MODULE TestGpuIstlImplInstantiation

#include <boost/test/unit_test.hpp>

#include <dune/common/fmatrix.hh>
#include <dune/istl/bcrsmatrix.hh>

// The _impl headers make it possible to instantiate the gpuistl classes for
// matrix types that are not explicitly instantiated in the gpuistl library.
#include <opm/simulators/linalg/gpuistl/GpuDILU_impl.hpp>
#include <opm/simulators/linalg/gpuistl/GpuJac_impl.hpp>
#include <opm/simulators/linalg/gpuistl/GpuSeqILU0_impl.hpp>
#include <opm/simulators/linalg/gpuistl/GpuSparseMatrixWrapper.hpp>
#include <opm/simulators/linalg/gpuistl/GpuSparseMatrix_impl.hpp>
#include <opm/simulators/linalg/gpuistl/GpuVector.hpp>
#include <opm/simulators/linalg/gpuistl/OpmGpuILU0_impl.hpp>

#include <vector>

BOOST_AUTO_TEST_CASE(TestCustomBlockMatrix)
{
    // A distinct block type forces the consumer to instantiate the templates.
    struct Block : Dune::FieldMatrix<double, 2, 2> {
    };
    using Matrix = Dune::BCRSMatrix<Block>;
    using Vector = Opm::gpuistl::GpuVector<double>;

    Matrix matrix(1, 1, 1, Matrix::row_wise);
    auto row = matrix.createbegin();
    row.insert(0);
    ++row;
    auto& block = matrix[0][0];
    block[0] = 0.0;
    block[1] = 0.0;
    block[0][0] = 2.0;
    block[1][1] = 4.0;

    auto gpuMatrix = Opm::gpuistl::GpuSparseMatrixWrapper<double>::fromMatrix(matrix);
    const Vector defect(std::vector<double> {4.0, 12.0});
    const auto check = [&defect](auto& preconditioner) {
        Vector update(2);
        preconditioner.apply(update, defect);
        const auto values = update.asStdVector();
        BOOST_REQUIRE_EQUAL(values.size(), 2u);
        BOOST_CHECK_CLOSE(values[0], 2.0, 1e-10);
        BOOST_CHECK_CLOSE(values[1], 3.0, 1e-10);
    };

    using DeviceMatrix = decltype(gpuMatrix)::matrix_type;
    Opm::gpuistl::GpuJac<DeviceMatrix, Vector, Vector> jacobi(gpuMatrix.get(), 1.0);
    check(jacobi);
    Opm::gpuistl::GpuDILU<Matrix, Vector, Vector> dilu(gpuMatrix, matrix, false, false, 0, true);
    check(dilu);
    Opm::gpuistl::OpmGpuILU0<Matrix, Vector, Vector> ilu(gpuMatrix, matrix, false, false, 0);
    check(ilu);
    Opm::gpuistl::GpuSeqILU0<Matrix, Vector, Vector> seqIlu(matrix, 1.0);
    check(seqIlu);
}
