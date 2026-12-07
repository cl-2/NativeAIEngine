cmake_minimum_required(VERSION 3.22.1)
project(native_ai_android LANGUAGES C CXX)

get_filename_component(REPOSITORY_ROOT
    "${CMAKE_CURRENT_LIST_DIR}/../../../../../.." ABSOLUTE)
set(NATIVE_ENGINE_DIR "${REPOSITORY_ROOT}/entry/src/main/cpp")

add_library(native_ai_android SHARED
    AndroidAudioCapture.cpp
    native_bridge.cpp
    "${NATIVE_ENGINE_DIR}/llm/GgufLlmEngine.cpp"
    "${NATIVE_ENGINE_DIR}/metrics/MetricsCollector.cpp"
    "${REPOSITORY_ROOT}/src/core/AudioInputPipeline.cpp"
    "${REPOSITORY_ROOT}/src/core/ConversationCoordinator.cpp"
    "${REPOSITORY_ROOT}/src/core/EngineFacade.cpp"
    "${REPOSITORY_ROOT}/src/core/SileroVadEngine.cpp"
    "${REPOSITORY_ROOT}/src/core/StreamingAsrEngine.cpp"
)

target_include_directories(native_ai_android PRIVATE
    "${REPOSITORY_ROOT}/src/core"
    "${REPOSITORY_ROOT}/src/utils"
    "${NATIVE_ENGINE_DIR}"
    "${CMAKE_CURRENT_LIST_DIR}/../../../../.deps/include"
)

target_compile_features(native_ai_android PRIVATE cxx_std_17)

set(SHERPA_LIBRARY_DIR
    "${CMAKE_CURRENT_LIST_DIR}/../../../../.deps/jni/${ANDROID_ABI}")
if(NOT EXISTS "${SHERPA_LIBRARY_DIR}/libsherpa-onnx-c-api.so")
    message(FATAL_ERROR
        "sherpa-onnx Android libraries are missing. Run "
        "platforms/android/setup_sherpa.ps1 first.")
endif()
add_library(onnxruntime SHARED IMPORTED)
set_target_properties(onnxruntime PROPERTIES IMPORTED_LOCATION
    "${SHERPA_LIBRARY_DIR}/libonnxruntime.so")
add_library(sherpa_onnx_c_api SHARED IMPORTED)
set_target_properties(sherpa_onnx_c_api PROPERTIES IMPORTED_LOCATION
    "${SHERPA_LIBRARY_DIR}/libsherpa-onnx-c-api.so")

find_package(oboe REQUIRED CONFIG)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_COMMON OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_APP OFF CACHE BOOL "" FORCE)
set(LLAMA_OPENSSL OFF CACHE BOOL "" FORCE)
set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
set(GGML_CCACHE OFF CACHE BOOL "" FORCE)
set(GGML_LLAMAFILE OFF CACHE BOOL "" FORCE)
add_subdirectory("${NATIVE_ENGINE_DIR}/third_party/llama.cpp" llama EXCLUDE_FROM_ALL)
foreach(llama_target llama ggml ggml-base ggml-cpu)
    if(TARGET ${llama_target})
        target_compile_options(${llama_target} PRIVATE -O3 -g0)
    endif()
endforeach()
target_link_libraries(native_ai_android PRIVATE
    android log oboe::oboe sherpa_onnx_c_api onnxruntime llama)
