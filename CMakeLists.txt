cmake_minimum_required(VERSION 3.18)

project(
    ConvolutionalEngine
    VERSION 0.2.0
    DESCRIPTION "A small convolution library for learning CUDA"
    LANGUAGES CXX
)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CONVOLUTION_TOP_LEVEL OFF)
if(CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR)
    set(CONVOLUTION_TOP_LEVEL ON)
endif()

option(CONVOLUTION_ENABLE_CUDA "Build the CUDA implementation when available" ON)
option(CONVOLUTION_BUILD_TESTS "Build correctness tests" ${CONVOLUTION_TOP_LEVEL})
option(CONVOLUTION_BUILD_EXAMPLES "Build examples" ${CONVOLUTION_TOP_LEVEL})

add_library(convolution_cpu src/cpu_convolution.cpp)
add_library(ConvolutionalEngine::cpu ALIAS convolution_cpu)
set_target_properties(convolution_cpu PROPERTIES EXPORT_NAME cpu)
target_include_directories(
    convolution_cpu
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
target_compile_features(convolution_cpu PUBLIC cxx_std_17)

set(CONVOLUTION_BUILT_WITH_CUDA OFF)

if(CONVOLUTION_ENABLE_CUDA)
    include(CheckLanguage)
    check_language(CUDA)

    if(CMAKE_CUDA_COMPILER)
        enable_language(CUDA)
        find_package(CUDAToolkit REQUIRED)

        add_library(convolution_cuda src/convolution.cu)
        add_library(ConvolutionalEngine::cuda ALIAS convolution_cuda)
        set_target_properties(
            convolution_cuda
            PROPERTIES
                EXPORT_NAME cuda
                CUDA_STANDARD 17
                CUDA_STANDARD_REQUIRED ON
        )
        target_include_directories(
            convolution_cuda
            PUBLIC
                $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
                $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
        )
        target_compile_features(convolution_cuda PUBLIC cxx_std_17)
        target_link_libraries(convolution_cuda PUBLIC CUDA::cudart)
        set(CONVOLUTION_BUILT_WITH_CUDA ON)
    else()
        message(STATUS "CUDA compiler not found; building CPU targets only")
    endif()
endif()

if(CONVOLUTION_BUILD_EXAMPLES)
    add_executable(convolution_example examples/basic.cpp)
    target_link_libraries(convolution_example PRIVATE ConvolutionalEngine::cpu)
endif()

if(CONVOLUTION_BUILD_TESTS)
    enable_testing()

    add_executable(test_convolution tests/test_convolution.cpp)
    target_link_libraries(test_convolution PRIVATE ConvolutionalEngine::cpu)

    if(TARGET convolution_cuda)
        target_link_libraries(test_convolution PRIVATE ConvolutionalEngine::cuda)
        target_compile_definitions(test_convolution PRIVATE CONVOLUTION_HAS_CUDA=1)
    endif()

    add_test(NAME convolution_tests COMMAND test_convolution)
endif()

set(CONVOLUTION_INSTALL_TARGETS convolution_cpu)
if(TARGET convolution_cuda)
    list(APPEND CONVOLUTION_INSTALL_TARGETS convolution_cuda)
endif()

install(
    TARGETS ${CONVOLUTION_INSTALL_TARGETS}
    EXPORT ConvolutionalEngineTargets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)

install(
    DIRECTORY include/convolutional_engine
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)

configure_package_config_file(
    cmake/ConvolutionalEngineConfig.cmake.in
    ${CMAKE_CURRENT_BINARY_DIR}/ConvolutionalEngineConfig.cmake
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/ConvolutionalEngine
)

write_basic_package_version_file(
    ${CMAKE_CURRENT_BINARY_DIR}/ConvolutionalEngineConfigVersion.cmake
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMinorVersion
)

install(
    EXPORT ConvolutionalEngineTargets
    FILE ConvolutionalEngineTargets.cmake
    NAMESPACE ConvolutionalEngine::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/ConvolutionalEngine
)

install(
    FILES
        ${CMAKE_CURRENT_BINARY_DIR}/ConvolutionalEngineConfig.cmake
        ${CMAKE_CURRENT_BINARY_DIR}/ConvolutionalEngineConfigVersion.cmake
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/ConvolutionalEngine
)
