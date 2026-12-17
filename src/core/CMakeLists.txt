add_library(ninfer_cpu ${NINFER_LIBRARY_TYPE}
  cpu/system.cpp
  cpu/task_pool.cpp
)
ninfer_internal_includes(ninfer_cpu)
target_link_libraries(ninfer_cpu PRIVATE Threads::Threads)
if(WIN32)
  target_sources(ninfer_cpu PRIVATE cpu/topology_win32.cpp)
else()
  target_sources(ninfer_cpu PRIVATE cpu/topology_hwloc.cpp)
  target_link_libraries(ninfer_cpu PRIVATE PkgConfig::HWLOC)
endif()

if(NINFER_TARGET STREQUAL "rtx5090")
  add_library(ninfer_cpu_executor ${NINFER_LIBRARY_TYPE} cpu/executor.cpp cpu/x86.cpp)
  ninfer_internal_includes(ninfer_cpu_executor)
  target_link_libraries(ninfer_cpu_executor PUBLIC ninfer_cpu)
endif()

add_library(ninfer_core ${NINFER_LIBRARY_TYPE}
  arena.cpp
  buffer.cpp
  buffer.cu
  memory.cpp
  transfer.cpp
  transfer.cu
  device.cu
  device_memory.cpp
  dtype.cpp
  nf4.cpp
  q8_row.cpp
  io/file.cpp
  gdn_replay_records.cpp
  kda_replay_records.cpp
  cyclic_kv_cache.cpp
  context_pool.cpp
  paged_kv_cache.cpp
  paged_kv_geometry.cpp
  linear_attention_state.cpp
  state_image.cpp
  layout.cpp
  tensor.cpp
  weight_view.cpp
  weight_bank.cpp
  expert_cache.cpp
  decode_graph.cpp
  decode_graph.cu
)
ninfer_internal_includes(ninfer_core)
ninfer_cuda_library(ninfer_core)
target_link_libraries(ninfer_core PUBLIC ninfer_cpu CUDA::cudart CUDA::nvtx3 Threads::Threads)
if(WIN32)
  # The io_uring DirectReadQueue has no Windows equivalent; its Windows implementation rejects
  # construction. Its only consumer is the Qwen4 PLE Disk placement, which Auto reaches only
  # after Device and Host.
  target_sources(ninfer_core PRIVATE io/file_win32.cpp io/read_queue_win32.cpp)
else()
  target_sources(ninfer_core PRIVATE io/file_posix.cpp io/read_queue.cpp)
  target_link_libraries(ninfer_core PRIVATE PkgConfig::URING)
endif()
