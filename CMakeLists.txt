cmake_minimum_required(VERSION 3.11)

set(CMAKE_CXX_STANDARD 20)

find_package(deal.II 9.4.0 QUIET
  HINTS ${deal.II_DIR} ${DEAL_II_DIR} ../ ../../ $ENV{DEAL_II_DIR}
)
if(NOT ${deal.II_FOUND})
  message(FATAL_ERROR "\n"
    "*** Could not locate a (sufficiently recent) version of deal.II. ***\n\n"
    "You may want to either pass a flag -DDEAL_II_DIR=/path/to/deal.II to cmake\n"
    "or set an environment variable \"DEAL_II_DIR\" that contains this path."
  )
endif()

if(NOT ${DEAL_II_WITH_ARBORX})
  message(FATAL_ERROR "\n"
    "*** deal.II has not been built with ArborX support. ***\n\n"
    "Please rebuild deal.II with ArborX support enabled."
  )
endif()

deal_ii_initialize_cached_variables()
project(particle_search_algorithm_benchmark)

include_directories("include")

include(FetchContent)

# Benchmarks
set(BENCHMARK_ENABLE_TESTING OFF)
string(APPEND CMAKE_CXX_FLAGS_RELEASE " -DNDEBUG")
FetchContent_Declare(
  google_benchmark
  GIT_REPOSITORY https://github.com/google/benchmark.git
  GIT_TAG v1.9.3)

FetchContent_MakeAvailable(google_benchmark)
include_directories(${google_benchmark_SOURCE_DIR}/src)

set(benchmark_src "benchmark.cpp")
set(benchmark_exec "benchmark_particle_search_algorithm")
add_executable(${benchmark_exec} ${benchmark_src})
deal_ii_setup_target(${benchmark_exec})
target_include_directories(${benchmark_exec} PRIVATE ${CMAKE_SOURCE_DIR}/benchmarks)
target_link_libraries(${benchmark_exec} ${BENCHMARK_LIBRARY} benchmark::benchmark)

# Tests
fetchcontent_declare(
  googletest
  GIT_REPOSITORY https://github.com/google/googletest.git
  GIT_TAG v1.16.0
)
fetchcontent_makeavailable(googletest)

set(test_src "test.cpp")
set(test_exec "test_particle_search_algorithm")
add_executable(${test_exec} ${test_src})
deal_ii_setup_target(${test_exec})
target_link_libraries(${test_exec} gtest gtest_main gmock)

