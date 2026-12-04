if(NINFER_ENABLE_MEDIA)
  add_library(ninfer_media_decode STATIC
    decode/decode.cpp
    decode/jpeg.cpp
  )
  target_link_libraries(ninfer_media_decode PRIVATE PkgConfig::FFMPEG JPEG::JPEG)
else()
  # Text-only builds keep the decode contract and reject every media input.
  add_library(ninfer_media_decode STATIC decode/unavailable.cpp)
endif()
ninfer_internal_includes(ninfer_media_decode)
