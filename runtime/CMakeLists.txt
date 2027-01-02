cmake_minimum_required(VERSION 3.20)
project(py_dealii LANGUAGES CXX)
find_package(deal.II 9.8 REQUIRED)

find_package(Python 3.11 REQUIRED COMPONENTS Interpreter Development.Module)
find_package(nanobind 2 CONFIG REQUIRED)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# Each enabled pair supplies its native registration and assembly translation units.
set(py_dealii_native_pairs 1_1 1_2 1_3 2_2 2_3 3_3)
set(pair_sources)
set(pair_declarations "")
foreach(pair IN LISTS py_dealii_native_pairs)
  string(REPLACE "_" ", " dimensions "${pair}")
  string(APPEND pair_declarations "PY_DEALII_PAIR(${dimensions})\n")
  list(APPEND pair_sources
    "cpp/pairs/pair_${pair}.cc" "cpp/pairs/types_${pair}.cc" "cpp/pairs/assembly_${pair}.cc")
endforeach()
file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/native_pairs.inc" CONTENT "${pair_declarations}")

nanobind_add_module(_native
  cpp/assembly/error_norms.cc
  cpp/discrete_time.cc
  cpp/discretization/data_out.cc
  cpp/discretization/dof_cell_bindings.cc
  cpp/discretization/dof_cells.cc
  cpp/discretization/dof_support_points.cc
  cpp/discretization/fe_interface_values_bindings.cc
  cpp/discretization/fe_point_evaluation.cc
  cpp/discretization/fe_values_bindings.cc
  cpp/discretization/grid_msh.cc
  cpp/discretization/grid_out.cc
  cpp/discretization/mesh_motion.cc
  cpp/discretization/point_values.cc
  cpp/discretization/quadrature_data.cc
  cpp/discretization/quadrature_bindings.cc
  cpp/discretization/quadrature_rule.cc
  cpp/discretization/solution_transfer.cc
  cpp/discretization/fe_interpolation.cc
  cpp/output/convergence_table.cc
  cpp/parameter_handler.cc
  cpp/pairs/module.cc
  cpp/discretization/cell_data.cc
  cpp/discretization/cell_data_bindings.cc
  cpp/discretization/step_one_grids.cc
  cpp/discretization/triangulation_cells.cc
  cpp/discretization/triangulation_cell_bindings.cc
  cpp/discretization/triangulation_manifold_bindings.cc
  ${pair_sources})
target_sources(_native PRIVATE cpp/discretization/kelly_estimator.cc)
target_sources(_native PRIVATE cpp/discretization/derivative_approximation.cc)
target_include_directories(_native PRIVATE cpp "${CMAKE_CURRENT_BINARY_DIR}")
target_link_libraries(_native PRIVATE dealii::dealii ${CMAKE_DL_LIBS})
set_target_properties(_native PROPERTIES INSTALL_RPATH_USE_LINK_PATH TRUE)
target_sources(_native PRIVATE cpp/discretization/grid_in.cc cpp/discretization/grid_vtk.cc)
install(TARGETS _native LIBRARY DESTINATION dealii)

target_sources(_native PRIVATE cpp/discretization/point_source.cc)
target_sources(_native PRIVATE cpp/linear/block_ssor.cc)
target_sources(_native PRIVATE cpp/discretization/sparsity_patterns.cc)
target_sources(_native PRIVATE cpp/discretization/multigrid_bindings.cc)
target_sources(_native PRIVATE cpp/discretization/tagged_connectivity.cc
                               cpp/discretization/tagged_connectivity_bindings.cc)

target_sources(_native PRIVATE cpp/mpi/communicator.cc cpp/mpi/petsc_bindings.cc)

option(PY_DEALII_ENABLE_PETSC_MPI "Enable distributed PETSc wrappers when the SDK supports them" ON)
set(py_dealii_petsc_mpi OFF)
if(PY_DEALII_ENABLE_PETSC_MPI AND DEAL_II_WITH_MPI AND DEAL_II_WITH_PETSC)
  include(CheckCXXSourceCompiles)
  include(CMakePushCheckState)
  cmake_push_check_state(RESET)
  if(TARGET "${DEAL_II_TARGET_RELEASE}")
    set(CMAKE_REQUIRED_LIBRARIES "${DEAL_II_TARGET_RELEASE}")
  else()
    set(CMAKE_REQUIRED_LIBRARIES "${DEAL_II_TARGET_DEBUG}")
  endif()
  check_cxx_source_compiles([[
#include <petscsys.h>
#include <limits>
#include <type_traits>
static_assert(std::is_same<PetscScalar, double>::value, "Expected real double PETSc");
static_assert(std::numeric_limits<PetscInt>::is_signed &&
              (sizeof(PetscInt) == 4 || sizeof(PetscInt) == 8),
              "Expected signed 32-bit or 64-bit PETSc indices");
int main()
{
  PetscBool initialized = PETSC_FALSE;
  return PetscInitialized(&initialized);
}
  ]] PY_DEALII_REAL_PETSC_MPI_ABI)
  cmake_pop_check_state()
  if(PY_DEALII_REAL_PETSC_MPI_ABI)
    set(py_dealii_petsc_mpi ON)
    set_source_files_properties(cpp/mpi/petsc_bindings.cc PROPERTIES COMPILE_DEFINITIONS PY_DEALII_WITH_PETSC_MPI)
  endif()
endif()
message(STATUS "py-dealii distributed PETSc wrappers: ${py_dealii_petsc_mpi}")

include(CTest)
if(BUILD_TESTING)
  if(py_dealii_petsc_mpi)
    add_executable(test_reference_petsc_mpi ../tests/mpi/reference_petsc.cc)
    target_link_libraries(test_reference_petsc_mpi PRIVATE dealii::dealii)
  endif()

  add_executable(test_native_quadrature
    ../tests/discretization/native_quadrature.cc cpp/discretization/quadrature_rule.cc)
  target_include_directories(test_native_quadrature PRIVATE cpp)
  target_link_libraries(test_native_quadrature PRIVATE dealii::dealii)
  add_test(NAME native_quadrature COMMAND test_native_quadrature)

  add_executable(test_reference_discrete_time ../tests/discretization/reference_discrete_time.cc)
  target_link_libraries(test_reference_discrete_time PRIVATE dealii::dealii)
  add_test(
    NAME native_discrete_time
    COMMAND "${CMAKE_COMMAND}" -E env "PYTHONPATH=$<TARGET_FILE_DIR:_native>"
            "${Python_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/../tests/discretization/native_discrete_time_check.py"
            "$<TARGET_FILE:test_reference_discrete_time>"
  )

  add_executable(test_reference_manifold ../tests/discretization/reference_manifold.cc)
  target_link_libraries(test_reference_manifold PRIVATE dealii::dealii)
  add_test(
    NAME native_manifold
    COMMAND "${CMAKE_COMMAND}" -E env "PYTHONPATH=$<TARGET_FILE_DIR:_native>"
            "${Python_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/../tests/discretization/manifold_check.py"
            "$<TARGET_FILE:test_reference_manifold>"
  )

  add_executable(test_native_parameter_handler ../tests/reference/step28/parameter_handler.cc)
  target_link_libraries(test_native_parameter_handler PRIVATE dealii::dealii)
  add_test(NAME native_parameter_handler
    COMMAND test_native_parameter_handler "${CMAKE_CURRENT_SOURCE_DIR}/../tests/reference/step28/project.prm")

  add_executable(test_ucd_reference ../tests/discretization/ucd_reference.cc)
  target_link_libraries(test_ucd_reference PRIVATE dealii::dealii)
  add_test(
    NAME native_grid_in
    COMMAND "${CMAKE_COMMAND}" -E env "PYTHONPATH=$<TARGET_FILE_DIR:_native>"
            "${Python_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/../tests/discretization/ucd_reference_check.py"
            "$<TARGET_FILE:test_ucd_reference>"
            "${CMAKE_CURRENT_SOURCE_DIR}/../examples/step5/circle-grid.inp"
  )

  add_executable(test_msh_reference ../tests/discretization/msh_reference.cc)
  target_link_libraries(test_msh_reference PRIVATE dealii::dealii)
  add_test(
    NAME native_gmsh_streams
    COMMAND "${CMAKE_COMMAND}" -E env "PYTHONPATH=$<TARGET_FILE_DIR:_native>"
            "${Python_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/../tests/discretization/msh_reference_check.py"
            "$<TARGET_FILE:test_msh_reference>"
            "${CMAKE_CURRENT_SOURCE_DIR}/../tests/fixtures/msh/skew-triangles-2.2.msh"
            "${CMAKE_CURRENT_SOURCE_DIR}/../tests/fixtures/msh/skew-quadrilateral-4.1.msh"
  )

  add_executable(test_native_cells
    ../tests/discretization/native_cells.cc
    cpp/pairs/types_2_2.cc
    cpp/pairs/types_3_3.cc
    cpp/discretization/triangulation_cells.cc
    cpp/discretization/dof_cells.cc
    cpp/discretization/step_one_grids.cc)
  target_include_directories(test_native_cells PRIVATE cpp)
  target_link_libraries(test_native_cells PRIVATE dealii::dealii)
  add_test(NAME native_cells COMMAND test_native_cells)

  add_executable(test_native_tagged_connectivity
    ../tests/discretization/native_tagged_connectivity.cc
    cpp/discretization/tagged_connectivity.cc
    cpp/pairs/types_2_2.cc)
  target_include_directories(test_native_tagged_connectivity PRIVATE cpp)
  target_link_libraries(test_native_tagged_connectivity PRIVATE dealii::dealii)
  add_test(NAME native_tagged_connectivity COMMAND test_native_tagged_connectivity)

  add_executable(test_native_step_one_grids
    ../tests/discretization/native_step_one_grids.cc
    cpp/pairs/types_2_2.cc
    cpp/discretization/step_one_grids.cc)
  target_include_directories(test_native_step_one_grids PRIVATE cpp)
  target_link_libraries(test_native_step_one_grids PRIVATE dealii::dealii)
  add_test(NAME native_step_one_grids COMMAND test_native_step_one_grids)

  add_executable(test_native_cell_data
    ../tests/discretization/native_cell_data.cc
    cpp/discretization/cell_data.cc
    cpp/pairs/types_2_2.cc
    cpp/pairs/types_3_3.cc
    cpp/discretization/triangulation_cells.cc)
  target_include_directories(test_native_cell_data PRIVATE cpp)
  target_link_libraries(test_native_cell_data PRIVATE dealii::dealii)
  add_test(NAME native_cell_data COMMAND test_native_cell_data)

  add_executable(test_reference_kelly ../tests/discretization/reference_kelly.cc)
  target_link_libraries(test_reference_kelly PRIVATE dealii::dealii)
  add_test(
    NAME native_kelly
    COMMAND "${CMAKE_COMMAND}" -E env "PYTHONPATH=$<TARGET_FILE_DIR:_native>"
            "${Python_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/../tests/discretization/native_kelly_check.py"
            "$<TARGET_FILE:test_reference_kelly>"
  )

  add_executable(test_reference_error_norms ../tests/discretization/reference_error_norms.cc)
  target_link_libraries(test_reference_error_norms PRIVATE dealii::dealii)
  add_test(
    NAME native_error_norms
    COMMAND "${CMAKE_COMMAND}" -E env "PYTHONPATH=$<TARGET_FILE_DIR:_native>"
            "${Python_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/../tests/discretization/native_error_norms_check.py"
            "$<TARGET_FILE:test_reference_error_norms>"
  )

  add_test(
    NAME native_discretization
    COMMAND "${CMAKE_COMMAND}" -E env "PYTHONPATH=$<TARGET_FILE_DIR:_native>"
            "${Python_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/../tests/discretization/native_check.py"
  )
  foreach(rank RANGE 0 2)
    add_library(test_point_rank${rank} MODULE ../tests/kernel/native_fixture.cc)
    target_compile_definitions(test_point_rank${rank} PRIVATE FIXTURE_RANK=${rank})
  endforeach()
  add_library(test_point_moment MODULE ../tests/kernel/native_fixture.cc)
  target_compile_definitions(test_point_moment PRIVATE FIXTURE_RANK=0 FIXTURE_MOMENT)
  add_executable(test_reference_fe_nothing ../tests/discretization/reference_fe_nothing.cc)
  target_link_libraries(test_reference_fe_nothing PRIVATE dealii::dealii)
  add_test(
    NAME native_fe_nothing
    COMMAND "${CMAKE_COMMAND}" -E env "PYTHONPATH=$<TARGET_FILE_DIR:_native>"
            "${Python_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/../tests/discretization/native_fe_nothing_check.py"
            "$<TARGET_FILE:test_reference_fe_nothing>"
  )
  add_executable(test_reference_raviart_thomas ../tests/discretization/reference_raviart_thomas.cc)
  target_link_libraries(test_reference_raviart_thomas PRIVATE dealii::dealii)
  add_test(
    NAME native_raviart_thomas
    COMMAND "${CMAKE_COMMAND}" -E env "PYTHONPATH=$<TARGET_FILE_DIR:_native>"
            "${Python_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/../tests/discretization/native_raviart_thomas_check.py"
            "$<TARGET_FILE:test_reference_raviart_thomas>"
            "${CMAKE_CURRENT_SOURCE_DIR}/../tests/fixtures/ucd/rt-two-distorted.inp"
  )
  add_executable(test_reference_fe_values ../tests/discretization/reference_fe_values.cc)
  target_link_libraries(test_reference_fe_values PRIVATE dealii::dealii)
  add_test(
    NAME native_fe_values
    COMMAND "${CMAKE_COMMAND}" -E env "PYTHONPATH=$<TARGET_FILE_DIR:_native>"
            "${Python_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/../tests/discretization/native_fe_values_check.py"
            "$<TARGET_FILE:test_reference_fe_values>"
  )
  add_executable(test_reference_mg_levels ../tests/discretization/reference_mg_levels.cc)
  target_link_libraries(test_reference_mg_levels PRIVATE dealii::dealii)
  add_test(
    NAME native_mg_levels
    COMMAND "${CMAKE_COMMAND}" -E env "PYTHONPATH=$<TARGET_FILE_DIR:_native>"
            "${Python_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/../tests/discretization/native_mg_levels_check.py"
            "$<TARGET_FILE:test_reference_mg_levels>"
  )
  add_executable(test_reference_mg_constraints ../tests/discretization/reference_mg_constraints.cc)
  target_link_libraries(test_reference_mg_constraints PRIVATE dealii::dealii)
  add_test(
    NAME native_mg_constraints
    COMMAND "${CMAKE_COMMAND}" -E env "PYTHONPATH=$<TARGET_FILE_DIR:_native>"
            "${Python_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/../tests/discretization/native_mg_constraints_check.py"
            "$<TARGET_FILE:test_reference_mg_constraints>"
  )
  add_executable(test_reference_face_values ../tests/discretization/reference_face_values.cc)
  target_link_libraries(test_reference_face_values PRIVATE dealii::dealii)
  add_test(
    NAME native_face_values
    COMMAND "${CMAKE_COMMAND}" -E env "PYTHONPATH=$<TARGET_FILE_DIR:_native>"
            "${Python_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/../tests/discretization/native_face_values_check.py"
            "$<TARGET_FILE:test_reference_face_values>"
  )
  add_executable(test_reference_mapping_q ../tests/discretization/reference_mapping_q.cc)
  target_link_libraries(test_reference_mapping_q PRIVATE dealii::dealii)
  add_test(
    NAME native_mapping_q
    COMMAND "${CMAKE_COMMAND}" -E env "PYTHONPATH=$<TARGET_FILE_DIR:_native>"
            "${Python_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/../tests/discretization/native_mapping_q_check.py"
            "$<TARGET_FILE:test_reference_mapping_q>"
  )
  add_executable(test_native_mapping_q_cache ../tests/discretization/native_mapping_q_cache.cc)
  target_include_directories(test_native_mapping_q_cache PRIVATE cpp)
  target_link_libraries(test_native_mapping_q_cache PRIVATE dealii::dealii)
  add_test(NAME native_mapping_q_cache COMMAND test_native_mapping_q_cache)

  add_executable(test_reference_cells ../tests/discretization/reference_cells.cc)
  target_link_libraries(test_reference_cells PRIVATE dealii::dealii)
  add_test(
    NAME native_affine_constraints
    COMMAND "${CMAKE_COMMAND}" -E env "PYTHONPATH=$<TARGET_FILE_DIR:_native>"
            "${Python_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/../tests/discretization/native_affine_constraints_check.py"
            "$<TARGET_FILE:test_reference_cells>"
  )
  add_test(
    NAME native_fesystem
    COMMAND "${CMAKE_COMMAND}" -E env "PYTHONPATH=$<TARGET_FILE_DIR:_native>"
            "${Python_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/../tests/discretization/native_fesystem_check.py"
            "$<TARGET_FILE:test_reference_cells>"
  )
  add_executable(test_reference_support_points ../tests/discretization/reference_support_points.cc)
  target_link_libraries(test_reference_support_points PRIVATE dealii::dealii)
  add_executable(test_reference_point_values ../tests/discretization/reference_point_values.cc)
  target_link_libraries(test_reference_point_values PRIVATE dealii::dealii)
  add_test(
    NAME native_point_values
    COMMAND "${CMAKE_COMMAND}" -E env "PYTHONPATH=$<TARGET_FILE_DIR:_native>"
            "${Python_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/../tests/discretization/native_point_values_check.py"
            "$<TARGET_FILE:test_reference_point_values>"
  )
  add_executable(test_reference_boundary_values ../tests/discretization/reference_boundary_values.cc)
  target_link_libraries(test_reference_boundary_values PRIVATE dealii::dealii)
  add_test(
    NAME native_boundary_values
    COMMAND "${CMAKE_COMMAND}" -E env "PYTHONPATH=$<TARGET_FILE_DIR:_native>"
            "${Python_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/../tests/discretization/native_boundary_values_check.py"
            "$<TARGET_FILE:test_reference_boundary_values>"
  )

  add_executable(test_reference_solution_transfer ../tests/discretization/reference_solution_transfer.cc)
  target_link_libraries(test_reference_solution_transfer PRIVATE dealii::dealii)
  add_test(
    NAME native_solution_transfer
    COMMAND "${CMAKE_COMMAND}" -E env "PYTHONPATH=$<TARGET_FILE_DIR:_native>"
            "${Python_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/../tests/discretization/native_solution_transfer_check.py"
            "$<TARGET_FILE:test_reference_solution_transfer>"
  )
  add_test(
    NAME native_dof_support_points
    COMMAND "${CMAKE_COMMAND}" -E env "PYTHONPATH=$<TARGET_FILE_DIR:_native>"
            "${Python_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/../tests/discretization/native_support_points_check.py"
            "$<TARGET_FILE:test_reference_support_points>"
  )
  add_executable(test_reference_point_source ../tests/discretization/reference_point_source.cc)
  target_link_libraries(test_reference_point_source PRIVATE dealii::dealii)
  add_test(
    NAME native_point_source
    COMMAND "${CMAKE_COMMAND}" -E env "PYTHONPATH=$<TARGET_FILE_DIR:_native>"
            "${Python_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/../tests/discretization/native_point_source_check.py"
            "$<TARGET_FILE:test_reference_point_source>"
  )
  add_executable(test_reference_dof_numbering ../tests/discretization/reference_dof_numbering.cc)
  target_link_libraries(test_reference_dof_numbering PRIVATE dealii::dealii)
  add_test(
    NAME native_dof_numbering
    COMMAND "${CMAKE_COMMAND}" -E env "PYTHONPATH=$<TARGET_FILE_DIR:_native>"
            "${Python_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/../tests/discretization/native_dof_numbering_check.py"
            "$<TARGET_FILE:test_reference_dof_numbering>"
  )
  add_executable(test_reference_sparsity ../tests/discretization/reference_sparsity.cc)
  target_link_libraries(test_reference_sparsity PRIVATE dealii::dealii)
  add_test(
    NAME native_sparsity
    COMMAND "${CMAKE_COMMAND}" -E env "PYTHONPATH=$<TARGET_FILE_DIR:_native>"
            "${Python_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/../tests/discretization/native_sparsity_check.py"
            "$<TARGET_FILE:test_reference_sparsity>"
  )
  add_executable(test_reference_simplex_dgp ../tests/discretization/reference_simplex_dgp.cc)
  target_link_libraries(test_reference_simplex_dgp PRIVATE dealii::dealii)
  add_test(
    NAME native_simplex_dgp
    COMMAND "${CMAKE_COMMAND}" -E env "PYTHONPATH=$<TARGET_FILE_DIR:_native>"
            "${Python_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/../tests/discretization/native_simplex_dgp_check.py"
            "$<TARGET_FILE:test_reference_simplex_dgp>"
  )
  add_executable(test_reference_matrix_tools ../tests/discretization/reference_matrix_tools.cc)
  target_link_libraries(test_reference_matrix_tools PRIVATE dealii::dealii)
  add_test(
    NAME native_matrix_tools
    COMMAND "${CMAKE_COMMAND}" -E env "PYTHONPATH=$<TARGET_FILE_DIR:_native>"
            "${Python_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/../tests/discretization/native_matrix_tools_check.py"
            "$<TARGET_FILE:test_reference_matrix_tools>"
  )
  add_test(
    NAME native_assembly
    COMMAND "${CMAKE_COMMAND}" -E env "PYTHONPATH=$<TARGET_FILE_DIR:_native>"
            "${Python_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/../tests/kernel/native_assembly_check.py"
            "$<TARGET_FILE:test_point_rank0>"
            "$<TARGET_FILE:test_point_rank1>"
            "$<TARGET_FILE:test_point_rank2>"
            "$<TARGET_FILE:test_point_moment>"
            "$<TARGET_FILE:test_reference_cells>"
  )

  add_executable(test_native_hexahedron
    ../tests/discretization/native_hexahedron.cc
    cpp/pairs/types_3_3.cc)
  target_include_directories(test_native_hexahedron PRIVATE cpp)
  target_link_libraries(test_native_hexahedron PRIVATE dealii::dealii)
  add_test(NAME native_hexahedron COMMAND test_native_hexahedron)

  add_executable(test_reference_boundary_marking ../tests/discretization/reference_boundary_marking.cc)
  target_link_libraries(test_reference_boundary_marking PRIVATE dealii::dealii)
  add_test(
    NAME native_boundary_marking
    COMMAND "${CMAKE_COMMAND}" -E env "PYTHONPATH=$<TARGET_FILE_DIR:_native>"
            "${Python_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/../tests/discretization/native_boundary_marking_check.py"
            "$<TARGET_FILE:test_reference_boundary_marking>"
  )
  add_executable(test_vtk_reference ../tests/discretization/vtk_reference.cc)
  target_link_libraries(test_vtk_reference PRIVATE dealii::dealii)
  add_test(
    NAME native_grid_vtk
    COMMAND "${CMAKE_COMMAND}" -E env "PYTHONPATH=$<TARGET_FILE_DIR:_native>"
            "${Python_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/../tests/discretization/vtk_reference_check.py"
            "$<TARGET_FILE:test_vtk_reference>"
            "${CMAKE_CURRENT_SOURCE_DIR}/../tests/fixtures/vtk/tagged-triangles.vtk"
            "${CMAKE_CURRENT_SOURCE_DIR}/../tests/fixtures/vtk/tagged-quadrilaterals.vtk"
  )
endif()
