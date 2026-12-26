cmake_minimum_required(VERSION 3.28)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "")
  set(CMAKE_CUDA_ARCHITECTURES native)
endif()
project(peach_math LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

include(GNUInstallDirs)

add_library(peach_math INTERFACE)
add_library(peach_math::peach_math ALIAS peach_math)

target_include_directories(peach_math INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
target_compile_features(peach_math INTERFACE cxx_std_20)

install(TARGETS peach_math
  EXPORT peach_mathTargets
)
install(DIRECTORY include/
  DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)
install(EXPORT peach_mathTargets
  FILE peach_mathConfig.cmake
  NAMESPACE peach_math::
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/peach_math
)

include(CTest)
if(BUILD_TESTING)
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 20)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)

  find_package(GTest REQUIRED)

  add_executable(peach_math_tests
    tests/algebraic.cu
    tests/scalar.cu
    tests/algebra_linear.cu
    tests/algebra_linear/vector3.cu
    tests/algebra_linear/matrix3.cu
    tests/algebra_linear/symmetric3.cu
    tests/algebra_linear/symmetric6.cu
    tests/quaternion.cu
    tests/rotation.cu
    tests/algebra_spatial.cu
    tests/algebra_spatial/spatial6.cu
    tests/algebra_spatial/transform.cu
  )
  target_include_directories(peach_math_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
  target_link_libraries(peach_math_tests PRIVATE peach_math::peach_math GTest::gtest_main)

  include(GoogleTest)
  gtest_discover_tests(peach_math_tests)
endif()
