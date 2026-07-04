idf_component_register(SRCS "main.c"
                             "wifi_manager.c"
                             "camera_controller.c"
                             "image_processor.c"
                             "mjpeg_server.c"
                             "yolo_task.cpp"
                       INCLUDE_DIRS "."
                       REQUIRES esp_mm esp_driver_isp esp_driver_cam esp_driver_i2c sensor_init esp_h264 esp_wifi nvs_flash esp_http_server esp_driver_ppa esp_timer esp_new_jpeg esp-dl esp_ringbuf
                       )

# Get the esp-dl directory to include utilities.cmake
idf_component_get_property(espdl_dir espressif__esp-dl COMPONENT_DIR)
set(cmake_dir ${espdl_dir}/fbs_loader/cmake)
include(${cmake_dir}/utilities.cmake)

# Add the aligned binary model
target_add_aligned_binary_data(${COMPONENT_LIB} "${CMAKE_CURRENT_SOURCE_DIR}/yolo26_cards_final.espdl" BINARY)

# Fix Ninja dependency tracking for .incbin in embedded model
set_source_files_properties("${CMAKE_BINARY_DIR}/yolo26_cards_final.espdl.S" PROPERTIES
    OBJECT_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/yolo26_cards_final.espdl"
)

# Force model binary data into the final binary.
# --gc-sections eliminates .rodata.embedded sections because the reference chain
# through virtual dispatch is not visible to the linker GC. Adding --undefined
# makes these symbols GC roots so their sections are preserved.
target_link_options(${COMPONENT_LIB} INTERFACE
    "-Wl,--undefined=_binary_yolo26_cards_final_espdl_start"
)
