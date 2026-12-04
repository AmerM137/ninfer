#pragma once

#include <cstdint>

namespace ninfer::io {

// Platform implementations share the signed 64-bit file offset limit.
void check_file_offset(std::uint64_t offset);

} // namespace ninfer::io
