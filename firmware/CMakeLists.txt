cmake_minimum_required(VERSION 3.16)
project(upright_firmware LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if (NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release)
endif()

add_library(upright INTERFACE)
target_include_directories(upright INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
if (MSVC)
    target_compile_options(upright INTERFACE /W4 /permissive-)
else()
    target_compile_options(upright INTERFACE -Wall -Wextra -Wpedantic -Wshadow -Wconversion)
endif()

add_executable(upright_example src/example_loop.cpp)
target_link_libraries(upright_example PRIVATE upright)

include(CTest)
if (BUILD_TESTING)
    add_executable(upright_tests tests/test_firmware.cpp)
    target_link_libraries(upright_tests PRIVATE upright)
    add_test(NAME firmware_unit_tests COMMAND upright_tests)
    add_test(NAME closed_loop_demo COMMAND upright_example)
endif()
