#include "product/media_acquire/acquire.h"

#include <stdexcept>

// Text-only builds (NINFER_ENABLE_MEDIA=OFF) keep the acquisition contract and reject all media.
namespace ninfer::product::media_acquire {

std::vector<std::uint8_t> acquire_bytes(const Source&, const Policy&) {
    throw std::invalid_argument("media input is not available in this build");
}

} // namespace ninfer::product::media_acquire
