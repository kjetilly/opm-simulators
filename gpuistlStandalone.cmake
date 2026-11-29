# Copyright TODO ADD YEAR AND NAME OF AUTHOR
#
# This file is part of the Open Porous Media project (OPM).
#
# OPM is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# OPM is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with OPM.  If not, see <http://www.gnu.org/licenses/>.

option(GPUISTL_BUILD_TESTS "Build the gpuistl unit tests?" ${PROJECT_IS_TOP_LEVEL})
option(GPUISTL_INSTALL "Generate install rules for gpuistl?" ON)

include(CMakePackageConfigHelpers)
include(GNUInstallDirs)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT TARGET Dune::ISTL)
  find_package(dune-istl REQUIRED)
endif()
find_package(Boost CONFIG REQUIRED)
option(USE_MPI "Use MPI for parallel computing" ON)
if(USE_MPI)
  find_package(MPI COMPONENTS CXX)
  set(MPI_FOUND ${MPI_CXX_FOUND})
else()
  set(MPI_FOUND OFF)
endif()

cmake_language(CALL opm-simulators_language_hook)
if(CONVERT_CUDA_TO_HIP)
  find_package(hip REQUIRED)
  find_package(hipsparse REQUIRED)
  find_package(hipblas REQUIRED)
  if(NOT TARGET hipify-perl)
    find_program(HIPIFY_PERL_COMMAND hipify-perl HINTS /opt/rocm/bin REQUIRED)
    add_executable(hipify-perl IMPORTED)
    set_target_properties(hipify-perl PROPERTIES IMPORTED_LOCATION "${HIPIFY_PERL_COMMAND}")
  endif()
  set(CMAKE_HIP_STANDARD 20)
elseif(CUDA_FOUND)
  find_package(CUDAToolkit REQUIRED)
  set(CMAKE_CUDA_STANDARD 20)
else()
  message(FATAL_ERROR "gpuistl requires CUDA or CONVERT_CUDA_TO_HIP=ON")
endif()

include(${PROJECT_SOURCE_DIR}/CMakeLists_files.cmake)
set(GPUISTL_OTHER_HEADERS
  opm/simulators/linalg/AmgxPreconditioner.hpp
  opm/simulators/linalg/BCRSMatrix.hpp
  opm/simulators/linalg/GraphColoring.hpp
  opm/simulators/linalg/HyprePreconditioner.hpp
  opm/simulators/linalg/PreconditionerWithUpdate.hpp
  opm/simulators/linalg/PropertyTree.hpp
  opm/simulators/linalg/is_gpu_operator.hpp
  opm/simulators/linalg/matrixblock.hh
  opm/simulators/linalg/hypreinterface/HypreCpuTransfers.hpp
  opm/simulators/linalg/hypreinterface/HypreDataStructures.hpp
  opm/simulators/linalg/hypreinterface/HypreErrorHandling.hpp
  opm/simulators/linalg/hypreinterface/HypreInterface.hpp
  opm/simulators/linalg/hypreinterface/HypreSetup.hpp
  opm/simulators/linalg/hypreinterface/HypreUtils.hpp
)

set(HAVE_MPI ${MPI_FOUND})
configure_file(cmake/gpuistl/config.h.in gpuistl/private/config.h)
add_library(opmgpuistl ${MAIN_SOURCE_FILES} opm/simulators/linalg/PropertyTree.cpp)
add_library(opm::gpuistl ALIAS opmgpuistl)
set_target_properties(opmgpuistl PROPERTIES EXPORT_NAME gpuistl VERSION ${opm-common_VERSION})
target_compile_features(opmgpuistl PUBLIC cxx_std_20)
target_compile_definitions(opmgpuistl PUBLIC GPUISTL_STANDALONE=1 HAVE_CUDA=1)
target_include_directories(opmgpuistl PRIVATE ${PROJECT_BINARY_DIR}/gpuistl/private)
target_sources(opmgpuistl PUBLIC FILE_SET HEADERS BASE_DIRS ${PROJECT_SOURCE_DIR}
               FILES ${PUBLIC_HEADER_FILES} ${GPUISTL_OTHER_HEADERS})
target_link_libraries(opmgpuistl PUBLIC opmcommon Boost::headers)
if(TARGET Dune::ISTL)
  target_link_libraries(opmgpuistl PUBLIC Dune::ISTL)
else()
  target_include_directories(opmgpuistl PUBLIC ${dune-istl_INCLUDE_DIRS} ${dune-common_INCLUDE_DIRS})
  target_link_libraries(opmgpuistl PUBLIC ${dune-istl_LIBRARIES} ${dune-common_LIBRARIES})
endif()

if(MPI_FOUND)
  target_link_libraries(opmgpuistl PUBLIC MPI::MPI_CXX)
endif()
if(CONVERT_CUDA_TO_HIP)
  add_custom_target(opmgpuistl_hipified_headers DEPENDS ${PUBLIC_HEADER_FILES_HIPIFIED})
  add_dependencies(opmgpuistl opmgpuistl_hipified_headers)
  target_sources(opmgpuistl PUBLIC FILE_SET hip_headers TYPE HEADERS BASE_DIRS ${PROJECT_BINARY_DIR}
                 FILES ${PUBLIC_HEADER_FILES_HIPIFIED})
  target_compile_definitions(opmgpuistl PUBLIC USE_HIP=1)
  target_link_libraries(opmgpuistl PUBLIC hip::host roc::hipblas roc::hipsparse)
  find_library(GPUISTL_HIPBLAS_LIBRARY hipblas REQUIRED)
  get_filename_component(rocm_libdir "${GPUISTL_HIPBLAS_LIBRARY}" DIRECTORY)
  target_link_options(opmgpuistl PUBLIC "LINKER:-rpath,${rocm_libdir}")
else()
  target_link_libraries(opmgpuistl PUBLIC CUDA::cudart CUDA::cublas CUDA::cusparse)
endif()

if(GPUISTL_BUILD_TESTS)
  enable_testing()
  find_package(Boost CONFIG REQUIRED COMPONENTS unit_test_framework)
  foreach(source IN LISTS TEST_SOURCE_FILES)
    get_filename_component(test ${source} NAME_WE)
    add_executable(${test} ${source})
    target_include_directories(${test} PRIVATE ${PROJECT_BINARY_DIR}/gpuistl/private)
    target_compile_definitions(${test} PRIVATE BOOST_TEST_DYN_LINK=1)
    target_link_libraries(${test} PRIVATE opm::gpuistl Boost::unit_test_framework)
    add_test(NAME ${test} COMMAND ${test})
  endforeach()
endif()

set(package_dir ${CMAKE_INSTALL_LIBDIR}/cmake/opm-gpuistl)
configure_file(cmake/gpuistl/opm-gpuistl-config.cmake.in opm-gpuistl-config.cmake @ONLY)
write_basic_package_version_file(${PROJECT_BINARY_DIR}/opm-gpuistl-config-version.cmake
  VERSION ${opm-common_VERSION} COMPATIBILITY SameMajorVersion)
export(TARGETS opmgpuistl NAMESPACE opm:: FILE ${PROJECT_BINARY_DIR}/opm-gpuistl-targets.cmake)
if(GPUISTL_INSTALL)
  install(TARGETS opmgpuistl EXPORT opm-gpuistl-targets FILE_SET HEADERS FILE_SET hip_headers)
  install(EXPORT opm-gpuistl-targets NAMESPACE opm:: DESTINATION ${package_dir})
  install(FILES ${PROJECT_BINARY_DIR}/opm-gpuistl-config.cmake
                ${PROJECT_BINARY_DIR}/opm-gpuistl-config-version.cmake DESTINATION ${package_dir})
endif()
