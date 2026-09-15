cmake_minimum_required(VERSION 3.18)

project(convolutional_engine LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(convolution_cpu src/cpu_convolution.cpp)
target_include_directories(convolution_cpu PUBLIC include)

option(CONVOLUTION_ENABLE_CUDA "Build the CUDA implementation when available" ON)

if(CONVOLUTION_ENABLE_CUDA)
    include(CheckLanguage)
    check_language(CUDA)

    if(CMAKE_CUDA_COMPILER)
        enable_language(CUDA)
        add_library(convolution_cuda src/convolution.cu)
        target_include_directories(convolution_cuda PUBLIC include)
        set_target_properties(convolution_cuda PROPERTIES
            CUDA_STANDARD 17
            CUDA_STANDARD_REQUIRED ON
        )
    else()
        message(STATUS "CUDA compiler not found; building CPU tests only")
    endif()
endif()

add_executable(test_convolution tests/test_convolution.cpp)
target_link_libraries(test_convolution PRIVATE convolution_cpu)

if(TARGET convolution_cuda)
    target_link_libraries(test_convolution PRIVATE convolution_cuda)
    target_compile_definitions(test_convolution PRIVATE CONVOLUTION_HAS_CUDA=1)
endif()

enable_testing()
add_test(NAME convolution_tests COMMAND test_convolution)
