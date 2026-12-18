cmake_minimum_required(VERSION 3.16)

project(non_llm_transformer LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(OpenMP REQUIRED)

get_filename_component(TRANS_POSIT_ROOT "${CMAKE_CURRENT_LIST_DIR}/../.." ABSOLUTE)

add_executable(non_llm_transformer main.cpp)
target_include_directories(non_llm_transformer PRIVATE
    "${TRANS_POSIT_ROOT}/include"
    "${TRANS_POSIT_ROOT}/config"
    "${TRANS_POSIT_ROOT}/third_party/universal/include"
    "${TRANS_POSIT_ROOT}/third_party/universal/include/sw"
)
target_link_libraries(non_llm_transformer PRIVATE OpenMP::OpenMP_CXX)

if(MSVC)
    target_compile_options(non_llm_transformer PRIVATE /W4)
else()
    target_compile_options(non_llm_transformer PRIVATE
        -Wall
        -Wextra
        -Wpedantic
    )
endif()
