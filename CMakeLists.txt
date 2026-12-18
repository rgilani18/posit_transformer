cmake_minimum_required(VERSION 3.16)

project(trans_posit LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

include(CTest)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(OpenMP)

add_executable(trans_posit
    src/main.cpp
    src/data_loader.cpp
)

target_include_directories(trans_posit PRIVATE
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/config
)

if(OpenMP_CXX_FOUND)
    target_link_libraries(trans_posit PRIVATE OpenMP::OpenMP_CXX)
endif()

# Universal library headers
if(EXISTS "${PROJECT_SOURCE_DIR}/third_party/universal/include")
    target_include_directories(trans_posit PRIVATE
        ${PROJECT_SOURCE_DIR}/third_party/universal/include
        ${PROJECT_SOURCE_DIR}/third_party/universal/include/sw
    )
endif()

if(MSVC)
    target_compile_options(trans_posit PRIVATE /W4)
else()
    target_compile_options(trans_posit PRIVATE
        -Wall
        -Wextra
        -Wpedantic
    )
endif()

if(BUILD_TESTING)
    add_executable(tensor_test
        tests/tensor_test.cpp
    )
    target_include_directories(tensor_test PRIVATE
        ${PROJECT_SOURCE_DIR}/include
        ${PROJECT_SOURCE_DIR}/config
        ${PROJECT_SOURCE_DIR}/third_party/universal/include
        ${PROJECT_SOURCE_DIR}/third_party/universal/include/sw
    )
    if(OpenMP_CXX_FOUND)
        target_link_libraries(tensor_test PRIVATE OpenMP::OpenMP_CXX)

        add_executable(tensor_cpu_benchmark
            tests/tensor_cpu_benchmark.cpp
        )
        target_include_directories(tensor_cpu_benchmark PRIVATE
            ${PROJECT_SOURCE_DIR}/include
            ${PROJECT_SOURCE_DIR}/config
            ${PROJECT_SOURCE_DIR}/third_party/universal/include
            ${PROJECT_SOURCE_DIR}/third_party/universal/include/sw
        )
        target_link_libraries(tensor_cpu_benchmark PRIVATE OpenMP::OpenMP_CXX)
    endif()
    add_test(NAME tensor_operations COMMAND tensor_test)

    add_executable(posit16_linear_tiling_test
        tests/posit16_linear_tiling_test.cpp
    )
    target_include_directories(posit16_linear_tiling_test PRIVATE
        ${PROJECT_SOURCE_DIR}/include
        ${PROJECT_SOURCE_DIR}/config
        ${PROJECT_SOURCE_DIR}/third_party/universal/include
        ${PROJECT_SOURCE_DIR}/third_party/universal/include/sw
    )
    if(OpenMP_CXX_FOUND)
        target_link_libraries(posit16_linear_tiling_test PRIVATE OpenMP::OpenMP_CXX)
    endif()
    add_test(NAME posit16_linear_tiling COMMAND posit16_linear_tiling_test)

    add_executable(posit16_quire_smoke_test
        tests/posit16_quire_smoke_test.cpp
    )
    target_include_directories(posit16_quire_smoke_test PRIVATE
        ${PROJECT_SOURCE_DIR}/include
        ${PROJECT_SOURCE_DIR}/config
        ${PROJECT_SOURCE_DIR}/third_party/universal/include
        ${PROJECT_SOURCE_DIR}/third_party/universal/include/sw
    )
    if(OpenMP_CXX_FOUND)
        target_link_libraries(posit16_quire_smoke_test PRIVATE OpenMP::OpenMP_CXX)
    endif()
    add_test(NAME posit16_quire_smoke COMMAND posit16_quire_smoke_test)

    add_executable(optimization_equivalence_test
        tests/optimization_equivalence_test.cpp
    )
    target_include_directories(optimization_equivalence_test PRIVATE
        ${PROJECT_SOURCE_DIR}/include
        ${PROJECT_SOURCE_DIR}/config
        ${PROJECT_SOURCE_DIR}/third_party/universal/include
        ${PROJECT_SOURCE_DIR}/third_party/universal/include/sw
    )
    if(OpenMP_CXX_FOUND)
        target_link_libraries(optimization_equivalence_test PRIVATE OpenMP::OpenMP_CXX)
    endif()
    add_test(NAME optimization_equivalence COMMAND optimization_equivalence_test)
endif()
