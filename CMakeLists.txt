cmake_minimum_required(VERSION 3.20)
project(fastjoins LANGUAGES CXX)

# ==========================================================================
# 1. Language Standard and Build Type
# ==========================================================================
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(FJ_USE_OPENMP "Link OpenMP (threads are plumbed through, algorithms start single-threaded)" ON)
option(FJ_NATIVE_ARCH "Tune for the build machine's CPU" ON)
option(FJ_ASAN "Build with AddressSanitizer" OFF)

# --- ASan on Windows cannot use the debug CRT (/MDd) or runtime checks (/RTC1) ---
if(FJ_ASAN AND MSVC)
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreadedDLL")
    string(REPLACE "/RTC1" "" CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS_DEBUG}")
endif()

# ==========================================================================
# 2. Dependencies
# ==========================================================================
find_package(Python 3.11 REQUIRED COMPONENTS Interpreter Development.Module)
find_package(pybind11 CONFIG REQUIRED)

# ==========================================================================
# 3. Core Library Sources
# ==========================================================================
set(FJ_CORE_SOURCES
    cpp/src/registry.cpp
    cpp/src/debug_algorithms.cpp
)

# --- Every algorithm branch drops its file in cpp/src/algorithms/ and it is
#     picked up here (a glob, so parallel branches never conflict on this list) ---
file(GLOB FJ_ALGORITHM_SOURCES CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/cpp/src/algorithms/*.cpp)
list(APPEND FJ_CORE_SOURCES ${FJ_ALGORITHM_SOURCES})

if(WIN32)
    list(APPEND FJ_CORE_SOURCES
        cpp/src/platform/memory_windows.cpp
        cpp/src/platform/affinity_windows.cpp
    )
else()
    list(APPEND FJ_CORE_SOURCES
        cpp/src/platform/memory_linux.cpp
        cpp/src/platform/affinity_linux.cpp
    )
endif()

# --- Object library so every algorithm branch links the same core objects ---
add_library(fj_core OBJECT ${FJ_CORE_SOURCES})
target_include_directories(fj_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/cpp/include)

# ==========================================================================
# 4. Compiler Flags (same flags for every algorithm)
# ==========================================================================
if(MSVC)
    target_compile_options(fj_core PUBLIC /W4 /EHsc /permissive- /utf-8)
    target_compile_definitions(fj_core PUBLIC NOMINMAX WIN32_LEAN_AND_MEAN)
    if(CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
        # clang-cl: silence warnings that come from pybind11 headers
        target_compile_options(fj_core PUBLIC -Wno-unused-parameter)
        if(FJ_NATIVE_ARCH)
            target_compile_options(fj_core PUBLIC $<$<CONFIG:Release>:/clang:-march=native>)
        endif()
    elseif(FJ_NATIVE_ARCH)
        target_compile_options(fj_core PUBLIC $<$<CONFIG:Release>:/arch:AVX2>)
    endif()
    target_compile_options(fj_core PUBLIC $<$<CONFIG:Release>:/O2>)
    if(FJ_ASAN)
        target_compile_options(fj_core PUBLIC /fsanitize=address)
        if(CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
            # lld-link is not driven by clang, so name the ASan runtime explicitly.
            # At run time clang_rt.asan_dynamic-x86_64.dll must be on PATH.
            get_filename_component(FJ_LLVM_BIN "${CMAKE_CXX_COMPILER}" DIRECTORY)
            string(REGEX MATCH "^[0-9]+" FJ_CLANG_MAJOR "${CMAKE_CXX_COMPILER_VERSION}")
            set(FJ_ASAN_LIB_DIR "${FJ_LLVM_BIN}/../lib/clang/${FJ_CLANG_MAJOR}/lib/windows")
            target_link_directories(fj_core PUBLIC "${FJ_ASAN_LIB_DIR}")
            target_link_libraries(fj_core PUBLIC
                clang_rt.asan_dynamic-x86_64
                clang_rt.asan_dynamic_runtime_thunk-x86_64
            )
        endif()
    endif()
else()
    target_compile_options(fj_core PUBLIC -Wall -Wextra -Wpedantic)
    target_compile_options(fj_core PUBLIC $<$<CONFIG:Release>:-O3>)
    if(FJ_NATIVE_ARCH)
        target_compile_options(fj_core PUBLIC $<$<CONFIG:Release>:-march=native>)
    endif()
    if(FJ_ASAN)
        target_compile_options(fj_core PUBLIC -fsanitize=address,undefined -fno-omit-frame-pointer)
        target_link_options(fj_core PUBLIC -fsanitize=address,undefined)
    endif()
endif()

# --- OpenMP (optional: the build still works without it) ---
set(FJ_HAVE_OPENMP 0)
if(FJ_USE_OPENMP)
    # clang-cl: point FindOpenMP at the LLVM libomp shipped with Visual Studio
    if(MSVC AND CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
        get_filename_component(FJ_LLVM_BIN "${CMAKE_CXX_COMPILER}" DIRECTORY)
        find_library(FJ_LIBOMP_LIB NAMES libomp PATHS "${FJ_LLVM_BIN}/../lib" NO_DEFAULT_PATH)
        find_file(FJ_LIBOMP_DLL NAMES libomp.dll PATHS "${FJ_LLVM_BIN}" NO_DEFAULT_PATH)
        if(FJ_LIBOMP_LIB)
            set(OpenMP_CXX_FLAGS "/openmp" CACHE STRING "" FORCE)
            set(OpenMP_CXX_LIB_NAMES "libomp" CACHE STRING "" FORCE)
            set(OpenMP_libomp_LIBRARY "${FJ_LIBOMP_LIB}" CACHE FILEPATH "" FORCE)
        endif()
    endif()
    find_package(OpenMP COMPONENTS CXX)
    if(OpenMP_CXX_FOUND)
        target_link_libraries(fj_core PUBLIC OpenMP::OpenMP_CXX)
        set(FJ_HAVE_OPENMP 1)
    else()
        message(WARNING "OpenMP not found: building single-threaded only")
    endif()
endif()
target_compile_definitions(fj_core PUBLIC FJ_HAVE_OPENMP=${FJ_HAVE_OPENMP})

# ==========================================================================
# 5. Python Module (_fjcore)
# ==========================================================================
# Linking an OBJECT library pulls its objects in directly, so self-registering
# algorithms are never dropped by the linker.
pybind11_add_module(_fjcore MODULE cpp/src/bindings.cpp)
target_link_libraries(_fjcore PRIVATE fj_core)

# --- Build information recorded with every result ---
target_compile_definitions(_fjcore PRIVATE
    FJ_COMPILER_ID="${CMAKE_CXX_COMPILER_ID}"
    FJ_COMPILER_VERSION="${CMAKE_CXX_COMPILER_VERSION}"
    FJ_BUILD_TYPE="${CMAKE_BUILD_TYPE}"
    FJ_NATIVE_ARCH_ON=$<BOOL:${FJ_NATIVE_ARCH}>
)

install(TARGETS _fjcore DESTINATION fastjoins)

# ==========================================================================
# 6. Native Differential Tester (no Python, so ASan runs on Windows too)
# ==========================================================================
option(FJ_BUILD_NATIVE_TESTS "Build the native differential tester" ON)
if(FJ_BUILD_NATIVE_TESTS AND NOT SKBUILD)
    enable_testing()
    add_executable(fj_native_differential cpp/tests/native_differential.cpp)
    target_link_libraries(fj_native_differential PRIVATE fj_core)
    add_test(NAME native_differential COMMAND fj_native_differential 500)

    # --- runtime DLLs next to the executable ---
    if(WIN32 AND FJ_HAVE_OPENMP AND FJ_LIBOMP_DLL)
        add_custom_command(TARGET fj_native_differential POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different "${FJ_LIBOMP_DLL}" $<TARGET_FILE_DIR:fj_native_differential>)
    endif()
    if(WIN32 AND FJ_ASAN)
        # clang-cl keeps the ASan DLL in its lib dir; MSVC keeps it next to cl.exe
        if(FJ_ASAN_LIB_DIR)
            set(FJ_ASAN_DLL "${FJ_ASAN_LIB_DIR}/clang_rt.asan_dynamic-x86_64.dll")
        else()
            get_filename_component(FJ_CL_DIR "${CMAKE_CXX_COMPILER}" DIRECTORY)
            set(FJ_ASAN_DLL "${FJ_CL_DIR}/clang_rt.asan_dynamic-x86_64.dll")
        endif()
        add_custom_command(TARGET fj_native_differential POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different "${FJ_ASAN_DLL}" $<TARGET_FILE_DIR:fj_native_differential>)
    endif()
endif()

# --- libomp.dll must sit next to the module so Windows can load it ---
if(FJ_HAVE_OPENMP AND FJ_LIBOMP_DLL)
    install(FILES "${FJ_LIBOMP_DLL}" DESTINATION fastjoins)
endif()
