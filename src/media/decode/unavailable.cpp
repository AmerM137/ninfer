#include "media/decode/decode.h"

#include <stdexcept>

// Text-only builds (NINFER_ENABLE_MEDIA=OFF) keep the decode contract and reject all media.
namespace ninfer::media::decode {
namespace {

[[noreturn]] void unavailable() {
    throw std::invalid_argument("media decoding is not available in this build");
}

} // namespace

ImageInfo inspect_image(std::span<const std::uint8_t>, const Policy&, const ImageDecodeOptions&) {
    unavailable();
}

VideoSource probe_video(std::span<const std::uint8_t>, const Policy&) { unavailable(); }

VideoInfo inspect_video(std::span<const std::uint8_t>, const Policy&, const VideoSelection&) {
    unavailable();
}

Image decode_image(std::span<const std::uint8_t>, const Policy&, const ImageDecodeOptions&) {
    unavailable();
}

Video decode_video(std::span<const std::uint8_t>, const Policy&, const VideoSelection&) {
    unavailable();
}

} // namespace ninfer::media::decode
