cmake_minimum_required(VERSION 3.28)

include(cmake/NinferPlatform.cmake)

# On Windows, host C and C++ use clang-cl; nvcc requires cl as its host compiler.
# Set before compiler detection, and only when the caller named no compiler.
if(CMAKE_HOST_WIN32)
  if(NOT DEFINED CMAKE_C_COMPILER AND NOT DEFINED ENV{CC})
    set(CMAKE_C_COMPILER clang-cl)
  endif()
  if(NOT DEFINED CMAKE_CXX_COMPILER AND NOT DEFINED ENV{CXX})
    set(CMAKE_CXX_COMPILER clang-cl)
  endif()
  if(NOT DEFINED CMAKE_CUDA_HOST_COMPILER AND NOT DEFINED ENV{CUDAHOSTCXX})
    set(CMAKE_CUDA_HOST_COMPILER cl CACHE FILEPATH "nvcc host compiler")
  endif()
endif()

project(ninfer LANGUAGES C CXX CUDA)
ninfer_validate_platform()

# --- Global settings ---------------------------------------------------------
option(NINFER_BUILD_ENGINE "Build models, frontend and Engine" ON)
option(NINFER_BUILD_APPS "Build the NInfer CLI, server and perplexity evaluator" ON)
option(BUILD_TESTING "Build NInfer tests" OFF)
option(NINFER_BUILD_BENCHMARKS "Build NInfer benchmarks" OFF)
option(NINFER_ENABLE_DISTRIBUTED "Build distributed execution and NCCL communication" OFF)
if(WIN32)
  set(NINFER_MEDIA_DEFAULT OFF)
  set(NINFER_MODELS_DEFAULT "qwen3_5;inkling2")
else()
  set(NINFER_MEDIA_DEFAULT ON)
  set(NINFER_MODELS_DEFAULT "qwen3_5;qwen4_exp;glm5next;inkling2")
endif()
option(NINFER_ENABLE_MEDIA "Build image/video decoding and media acquisition for Vision"
  ${NINFER_MEDIA_DEFAULT})
set(NINFER_MODELS "${NINFER_MODELS_DEFAULT}" CACHE STRING
  "Model architectures compiled into the Engine (qwen3_5;qwen4_exp;glm5next;inkling2)")

if(NINFER_BUILD_APPS AND NOT NINFER_BUILD_ENGINE)
  message(FATAL_ERROR "NINFER_BUILD_APPS requires NINFER_BUILD_ENGINE")
endif()
if(WIN32 AND NINFER_ENABLE_DISTRIBUTED)
  message(FATAL_ERROR "Distributed execution is not supported on Windows")
endif()
if(WIN32 AND NINFER_ENABLE_MEDIA)
  message(FATAL_ERROR "Media decoding is not supported on Windows")
endif()
set(NINFER_KNOWN_MODELS qwen3_5 qwen4_exp glm5next inkling2)
foreach(model IN LISTS NINFER_MODELS)
  if(NOT model IN_LIST NINFER_KNOWN_MODELS)
    message(FATAL_ERROR "Unknown model architecture '${model}' in NINFER_MODELS")
  endif()
endforeach()
if(NOT "qwen3_5" IN_LIST NINFER_MODELS)
  message(FATAL_ERROR "NINFER_MODELS must include qwen3_5")
endif()
foreach(model IN LISTS NINFER_KNOWN_MODELS)
  string(TOUPPER "${model}" model_upper)
  if(model IN_LIST NINFER_MODELS)
    set(NINFER_MODEL_${model_upper} 1)
  else()
    set(NINFER_MODEL_${model_upper} 0)
  endif()
endforeach()
if(NINFER_ENABLE_DISTRIBUTED AND NOT (NINFER_MODEL_QWEN4_EXP AND NINFER_MODEL_GLM5NEXT))
  message(FATAL_ERROR "NINFER_ENABLE_DISTRIBUTED requires the qwen4_exp and glm5next models")
endif()
configure_file(${PROJECT_SOURCE_DIR}/src/core/build_features.h.in
  ${PROJECT_BINARY_DIR}/generated/core/build_features.h @ONLY)
message(STATUS "NInfer models: ${NINFER_MODELS}; media: ${NINFER_ENABLE_MEDIA}")

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)        # clangd / IDE tooling
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# clang-cl reports headers the way cl does (/showIncludes) instead of a depfile.
foreach(lang C CXX)
  if(CMAKE_${lang}_COMPILER_ID STREQUAL "Clang" AND
     CMAKE_${lang}_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
    set(CMAKE_DEPFILE_FLAGS_${lang} "/showIncludes")
    set(CMAKE_${lang}_DEPFILE_FORMAT msvc)
  endif()
endforeach()

if(WIN32)
  # Host C++ builds only with clang-cl; nvcc keeps cl for the host side of CUDA.
  if(NOT (CMAKE_CXX_COMPILER_ID STREQUAL "Clang" AND
          CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC"))
    message(FATAL_ERROR "Windows builds require clang-cl as the C++ compiler")
  endif()
  # UTF-8 sources, section headroom for large kernel TUs, the conforming preprocessor CCCL
  # requires (clang-cl already conforms), and C++ module scanning off (unused).
  add_compile_options(
    $<$<COMPILE_LANGUAGE:C,CXX>:/utf-8>
    $<$<COMPILE_LANGUAGE:C,CXX>:/bigobj>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/bigobj>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:preprocessor>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:__cplusplus>)
  # utf8proc is compiled into ninfer_text, never imported from a DLL. The STL's vectorized
  # algorithms are off: with clang-cl they select a find path for trivially comparable structs
  # of sizes they cannot handle (static_assert "unexpected size" for 12-byte HistoryId).
  add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS UTF8PROC_STATIC
    _USE_STD_VECTOR_ALGORITHMS=0)
  set(CMAKE_CXX_SCAN_FOR_MODULES OFF)
  # clang-cl lowers 128-bit division to compiler-rt helpers (__udivti3 and friends), which the
  # MSVC runtime does not provide; link LLVM's builtins library into every target.
  execute_process(COMMAND "${CMAKE_CXX_COMPILER}" /clang:-print-resource-dir
    OUTPUT_VARIABLE NINFER_CLANG_RESOURCE_DIR OUTPUT_STRIP_TRAILING_WHITESPACE)
  find_library(NINFER_CLANG_BUILTINS NAMES clang_rt.builtins-x86_64
    PATHS "${NINFER_CLANG_RESOURCE_DIR}/lib/windows" NO_DEFAULT_PATH REQUIRED)
  link_libraries("${NINFER_CLANG_BUILTINS}")
endif()

if(CMAKE_GENERATOR MATCHES "Ninja")
  set_property(GLOBAL PROPERTY JOB_POOLS ninfer_link=1)
  set(CMAKE_JOB_POOL_LINK ninfer_link)
endif()

# Tests also exercise product input, logging and protocol adapters.
set(NINFER_BUILD_PRODUCT_SUPPORT OFF)
if(NINFER_BUILD_ENGINE AND (NINFER_BUILD_APPS OR BUILD_TESTING))
  set(NINFER_BUILD_PRODUCT_SUPPORT ON)
endif()

include(cmake/Dependencies.cmake)
include(cmake/NinferTargets.cmake)

# Project binaries share the same libraries and CUDA runtime. These defaults are
# set after third-party targets so their build policies remain independent.
set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/lib")
set(CMAKE_BUILD_RPATH_USE_ORIGIN ON)
if(WIN32)
  # Windows resolves DLLs beside the executable, not through RPATH.
  set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/bin")
  set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/bin")
  set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/lib")
endif()
set(CMAKE_LINK_DEPENDS_NO_SHARED ON)

# --- Subdirectories ----------------------------------------------------------
add_subdirectory(src)
if(NINFER_BUILD_APPS)
  add_subdirectory(apps)
endif()
if(BUILD_TESTING)
  enable_testing()
  add_subdirectory(tests)
endif()
if(NINFER_BUILD_BENCHMARKS)
  add_subdirectory(bench)
endif()
