cmake_minimum_required(VERSION 3.20)
project(conditional_vectorized_kernel LANGUAGES CXX)
find_package(deal.II 9.8 REQUIRED)
find_package(Python3 REQUIRED COMPONENTS Interpreter)

add_custom_command(
  OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/kernel.hpp"
  COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/generate.py"
          "${CMAKE_CURRENT_BINARY_DIR}/kernel.hpp"
  DEPENDS generate.py
  VERBATIM)
add_executable(conditional_consumer conditional_consumer.cc
  "${CMAKE_CURRENT_BINARY_DIR}/kernel.hpp")
target_compile_features(conditional_consumer PRIVATE cxx_std_17)
target_compile_definitions(conditional_consumer PRIVATE USE_VECTORIZED_ARRAY)
target_include_directories(conditional_consumer PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
target_link_libraries(conditional_consumer PRIVATE dealii::dealii)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  foreach(kind file debug macro)
    target_compile_options(conditional_consumer PRIVATE
      "-f${kind}-prefix-map=${CMAKE_CURRENT_SOURCE_DIR}=/dealii-ufl/test"
      "-f${kind}-prefix-map=${CMAKE_CURRENT_BINARY_DIR}=/dealii-ufl/build")
  endforeach()
endif()

enable_testing()
add_test(NAME conditional_vectorized_kernel COMMAND conditional_consumer)
