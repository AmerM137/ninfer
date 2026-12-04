#pragma once

#include <cuda.h>

#include <cstdint>
#include <cstring>

namespace ninfer::ops {

// Kernel-parameter copy of a CUtensorMap. CUDA 13 declares CUtensorMap alignas(128), and MSVC,
// nvcc's Windows host compiler, rejects by-value parameters aligned above 64 (C2719), including
// those in nvcc's generated launch stubs. The driver requires a tensor map address aligned to 64
// bytes (cuda.h, cuTensorMapEncodeTiled), which is also the boundary CUDA graph replay keeps for
// kernel parameters. Maps are encoded into an aligned CUtensorMap and copied into this type for
// launch; device code passes its address to the TMA instructions.
struct alignas(64) TensorMap {
    std::uint64_t opaque[CU_TENSOR_MAP_NUM_QWORDS];

    TensorMap() = default;
    __host__ __device__ TensorMap(const CUtensorMap& map) noexcept {
        std::memcpy(opaque, &map, sizeof(opaque));
    }
};

static_assert(sizeof(TensorMap) == sizeof(CUtensorMap));

} // namespace ninfer::ops
