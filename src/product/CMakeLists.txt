if(NINFER_ENABLE_MEDIA)
  add_library(ninfer_media_acquire STATIC
    media_acquire/acquire.cpp
  )
  target_link_libraries(ninfer_media_acquire PRIVATE PkgConfig::LIBCURL)
else()
  # Text-only builds keep the acquisition contract and reject every media source.
  add_library(ninfer_media_acquire STATIC media_acquire/unavailable.cpp)
endif()
ninfer_internal_includes(ninfer_media_acquire)

add_library(ninfer_product_prompt_input STATIC
  prompt_input/prompt_input.cpp
)
ninfer_internal_includes(ninfer_product_prompt_input)
target_link_libraries(ninfer_product_prompt_input PRIVATE ninfer_media_acquire ninfer::json)

add_library(ninfer_product_logging STATIC
  logging/logging.cpp
  logging/configuration.cpp
  logging/pretty_format.cpp
  logging/startup_log.cpp
  statistics.cpp
  observations.cpp
)
ninfer_internal_includes(ninfer_product_logging)
target_link_libraries(ninfer_product_logging PUBLIC spdlog::spdlog ninfer::json)

add_library(ninfer_product_config STATIC
  config/options.cpp
  config/schema.cpp
  config/file.cpp
  config/configuration.cpp)
ninfer_internal_includes(ninfer_product_config)
target_link_libraries(ninfer_product_config
  PUBLIC ninfer_product_logging ninfer_deployment
  PRIVATE ninfer::toml)

# UTF-8 argv and console code pages for product entry points (passthrough off Windows).
add_library(ninfer_product_console_unicode STATIC console_unicode/console_unicode.cpp)
ninfer_internal_includes(ninfer_product_console_unicode)
if(WIN32)
  target_link_libraries(ninfer_product_console_unicode PRIVATE shell32)
endif()
