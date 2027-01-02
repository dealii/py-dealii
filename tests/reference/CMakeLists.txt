cmake_minimum_required(VERSION 3.18)

find_package(deal.II 9.8 REQUIRED)
deal_ii_initialize_cached_variables()
project(py_dealii_cell_reference LANGUAGES CXX)

enable_testing()

add_executable(cell_reference cell_reference.cc)
deal_ii_setup_target(cell_reference)

add_executable(step1_reference step1/step1_reference.cc)
deal_ii_setup_target(step1_reference)

add_executable(step2_reference step2/step2_reference.cc)
deal_ii_setup_target(step2_reference)

add_executable(step4_reference step4/step4_reference.cc)
deal_ii_setup_target(step4_reference)

add_executable(step6_reference step6/step6_reference.cc)
deal_ii_setup_target(step6_reference)
add_test(NAME reference_step6_compact COMMAND step6_reference --compact)
add_test(NAME reference_step6_square COMMAND step6_reference --nonconforming-square)

add_executable(step9_reference step9/step9_reference.cc)
deal_ii_setup_target(step9_reference)

add_executable(poisson_reference poisson_reference.cc)
deal_ii_setup_target(poisson_reference)
add_test(NAME reference_poisson_mixed COMMAND poisson_reference mixed)

add_executable(step10_reference step10/step10_reference.cc)
deal_ii_setup_target(step10_reference)

add_executable(step11_reference step11/step11_reference.cc)
deal_ii_setup_target(step11_reference)

add_executable(step12_reference step12/step12_reference.cc)
deal_ii_setup_target(step12_reference)

add_executable(step13_reference step13/step13_reference.cc)
deal_ii_setup_target(step13_reference)

add_executable(triangle_amr_reference triangle_amr/triangle_amr.cc)
deal_ii_setup_target(triangle_amr_reference)
add_test(NAME reference_triangle_amr COMMAND triangle_amr_reference)

option(PY_DEALII_REFERENCE_PYTHON_TESTS "Enable Python reference checks" ON)
option(PY_DEALII_REFERENCE_RUNTIME_TESTS "Compare tutorials against the installed Python runtime" OFF)
if(PY_DEALII_REFERENCE_PYTHON_TESTS OR PY_DEALII_REFERENCE_RUNTIME_TESTS)
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
endif()
if(PY_DEALII_REFERENCE_PYTHON_TESTS)
  add_test(NAME reference_oracles
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/test_oracles.py")
  add_test(NAME reference_fevalues
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/compare_fevalues.py"
            $<TARGET_FILE:cell_reference>)
  add_test(NAME reference_poisson
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/compare_poisson.py"
            $<TARGET_FILE:poisson_reference>)
  add_test(NAME reference_step1_tutorial
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/step1/check_tutorial.py"
            $<TARGET_FILE:step1_reference>)
  set_tests_properties(reference_step1_tutorial PROPERTIES SKIP_RETURN_CODE 77)
  add_test(NAME reference_step6_trace
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/step6/check_trace.py"
            $<TARGET_FILE:step6_reference>)
endif()
if(PY_DEALII_REFERENCE_RUNTIME_TESTS)
  add_executable(step8_reference step8/step8_reference.cc)
  deal_ii_setup_target(step8_reference)
  add_test(NAME reference_step8_runtime
    COMMAND "${CMAKE_COMMAND}" -E env "PY_DEALII_STEP8_ORACLE=$<TARGET_FILE:step8_reference>"
            "${Python3_EXECUTABLE}" -m pytest -q
            "${CMAKE_CURRENT_SOURCE_DIR}/../integration/test_step8_tutorial.py")
  add_test(NAME reference_step2_runtime
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/step2/check_tutorial.py"
            $<TARGET_FILE:step2_reference>)
  add_test(NAME reference_step4_manual_runtime
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/step4/check_manual.py"
            $<TARGET_FILE:step4_reference>)
  add_test(NAME reference_step10_runtime
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/step10/check.py"
            $<TARGET_FILE:step10_reference>)
  add_test(NAME reference_step11_runtime
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/step11/compare.py"
            $<TARGET_FILE:step11_reference>)
  add_test(NAME reference_step6_runtime
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/../integration/step6_acceptance.py"
            --oracle $<TARGET_FILE:step6_reference>)
  add_test(NAME reference_triangle_amr_runtime
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/triangle_amr/check.py"
            $<TARGET_FILE:triangle_amr_reference>)
  add_test(NAME reference_step12_tutorial
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/step12/compare.py"
            $<TARGET_FILE:step12_reference>)
  add_test(NAME reference_step13_tutorial
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/step13/compare.py"
            $<TARGET_FILE:step13_reference>)
  add_test(NAME reference_step9_workstream
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/step9/compare.py"
            --oracle $<TARGET_FILE:step9_reference>)
endif()
