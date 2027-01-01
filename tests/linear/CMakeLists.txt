cmake_minimum_required(VERSION 3.20)
project(py_dealii_linear_tests LANGUAGES CXX)

find_package(deal.II 9.8 REQUIRED)

enable_testing()
add_executable(serial_system_test serial_system.cc ../../runtime/cpp/linear/block_ssor.cc)
target_include_directories(serial_system_test PRIVATE ../../runtime/cpp)
deal_ii_setup_target(serial_system_test)
add_test(NAME linear_serial_system COMMAND serial_system_test)

# Compile the same fixture through the no-UMFPACK path, while retaining the
# installed library and its public configuration unchanged.
add_executable(serial_system_no_umfpack_test serial_system.cc ../../runtime/cpp/linear/block_ssor.cc)
target_compile_definitions(serial_system_no_umfpack_test PRIVATE PY_DEALII_TEST_WITHOUT_UMFPACK)
target_include_directories(serial_system_no_umfpack_test PRIVATE ../../runtime/cpp)
deal_ii_setup_target(serial_system_no_umfpack_test)
add_test(NAME linear_serial_system_no_umfpack COMMAND serial_system_no_umfpack_test)

add_executable(block_ssor_test block_ssor.cc ../../runtime/cpp/linear/block_ssor.cc)
target_include_directories(block_ssor_test PRIVATE ../../runtime/cpp)
deal_ii_setup_target(block_ssor_test)
add_test(NAME linear_block_ssor COMMAND block_ssor_test)
