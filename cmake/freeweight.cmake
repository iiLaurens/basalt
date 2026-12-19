# cmake/freeweight.cmake - self-contained FreeWeights orthogonal-projection decensoring module.
# Included from CMakeLists.txt right after core_libs.cmake so every model library and program inherits it via `core`.

add_library(freeweight STATIC
  src/freeweight/basis.cpp
  src/freeweight/gguf_io.cpp
  src/freeweight/projection.cu
  src/freeweight/runtime.cpp)
target_include_directories(freeweight PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(freeweight PUBLIC model_file artifact platform warnings ${_gpu_runtime_target})

# Every model library and program links `core`; attaching `freeweight` as PUBLIC keeps model CMake files untouched.
target_link_libraries(core PUBLIC freeweight)

if(BUILD_TESTING)
  add_executable(freeweight_cpu_test tests/freeweight/freeweight_test.cpp)
  target_link_libraries(freeweight_cpu_test PRIVATE freeweight)
  basalt_embed_manifest(freeweight_cpu_test)
  basalt_cpu_test(NAME freeweight_cpu_test COMMAND freeweight_cpu_test)

  add_executable(freeweight_gpu_test tests/freeweight/freeweight_gpu_test.cpp)
  target_link_libraries(freeweight_gpu_test PRIVATE core freeweight ${_gpu_runtime_target})
  basalt_embed_manifest(freeweight_gpu_test)
  basalt_gpu_test(NAME freeweight_gpu_test COMMAND freeweight_gpu_test)
endif()
