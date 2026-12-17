cmake_minimum_required(VERSION 3.24)
project(tvb_studio_android LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Force headless core-only build of tvb_gui.
set(TVB_BUILD_GUI OFF CACHE BOOL "" FORCE)
set(TVB_BUILD_TUI OFF CACHE BOOL "" FORCE)
set(TVB_GUI_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(TVB_CPP_MULTI_ISA OFF CACHE BOOL "" FORCE)

get_filename_component(TVB_GUI_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../../../.." ABSOLUTE)
add_subdirectory("${TVB_GUI_ROOT}" "${CMAKE_CURRENT_BINARY_DIR}/tvb_gui_core_build")

# Keep scientific kernels fast even in Android debug APK builds without downgrading Release -O3.
target_compile_options(tvb_gui_core PRIVATE $<$<CONFIG:Debug>:-O2>)

add_library(tvb_studio_jni SHARED
  tvb_jni_bridge.cpp
)

target_link_libraries(tvb_studio_jni PRIVATE
  tvb_gui_core
  log
)

target_compile_options(tvb_studio_jni PRIVATE
  $<$<NOT:$<CONFIG:Debug>>:-O3>
  -fvisibility=hidden
  -ffunction-sections
  -fdata-sections
)

target_link_options(tvb_studio_jni PRIVATE
  -Wl,--gc-sections
  -Wl,-z,max-page-size=16384
)
