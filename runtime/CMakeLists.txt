cmake_minimum_required(VERSION 3.20)
find_package(deal.II 9.8 REQUIRED)
deal_ii_initialize_cached_variables()
project(py_dealii LANGUAGES CXX)
