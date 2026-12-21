cmake_minimum_required(VERSION 3.24)
project(tvb_gui LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_C_STANDARD 11)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Default macOS / iOS deployment target matching tvb_library C++17 requirements.
if(APPLE AND NOT DEFINED CMAKE_OSX_DEPLOYMENT_TARGET AND NOT DEFINED ENV{MACOSX_DEPLOYMENT_TARGET})
  if(CMAKE_SYSTEM_NAME STREQUAL "iOS")
    set(CMAKE_OSX_DEPLOYMENT_TARGET "17.0" CACHE STRING "Minimum iOS deployment target")
  elseif(CMAKE_HOST_SYSTEM_PROCESSOR MATCHES "arm64")
    set(CMAKE_OSX_DEPLOYMENT_TARGET "11.0" CACHE STRING "Minimum macOS deployment target")
  else()
    set(CMAKE_OSX_DEPLOYMENT_TARGET "10.15" CACHE STRING "Minimum macOS deployment target")
  endif()
endif()
if(APPLE)
  add_compile_definitions(GL_SILENCE_DEPRECATION=1)
endif()

option(TVB_BUILD_GUI "Build native OpenGL/SDL2 tvb-studio GUI executable" ON)
option(TVB_BUILD_TUI "Build standalone terminal tvb-tui executable (Ghostty/Kitty + Unicode)" ON)
option(TVB_BUILD_WASM "Build Emscripten WebAssembly module tvb_studio_wasm" OFF)
option(TVB_GUI_BUILD_TESTS "Build tvb_gui unit and integration tests" ON)
option(TVB_CPP_MULTI_ISA "Enable multi-ISA x86_64 dispatch (SSE4.2 + AVX2)" ON)
option(TVB_CPP_NATIVE_ARCH "Build with -march=native (not portable)" OFF)
option(TVB_ENABLE_VULKAN_SWEEP "Embed Vulkan SPIR-V GPU parameter sweep kernels" ON)

if(EMSCRIPTEN)
  set(TVB_BUILD_GUI OFF CACHE BOOL "" FORCE)
  set(TVB_BUILD_TUI OFF CACHE BOOL "" FORCE)
  set(TVB_GUI_BUILD_TESTS OFF CACHE BOOL "" FORCE)
  set(TVB_CPP_MULTI_ISA OFF CACHE BOOL "" FORCE)
  set(TVB_ENABLE_VULKAN_SWEEP OFF CACHE BOOL "" FORCE)
  set(TVB_BUILD_WASM ON CACHE BOOL "" FORCE)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/vendor/tvb/tvb_library")
  set(_TVB_LIB_DEFAULT "${CMAKE_CURRENT_SOURCE_DIR}/vendor/tvb/tvb_library")
else()
  set(_TVB_LIB_DEFAULT "${CMAKE_CURRENT_SOURCE_DIR}/../tvb_library")
endif()
set(TVB_LIB_DIR "${_TVB_LIB_DEFAULT}" CACHE PATH "Path to tvb_library")
set(TVB_CPP_DIR "${TVB_LIB_DIR}/tvb/simulator/backend/cpp")

if(NOT EXISTS "${TVB_CPP_DIR}/src/tvb_ir_specs.hpp")
  message(FATAL_ERROR "Could not locate TVB C++17 engine headers at ${TVB_CPP_DIR}")
endif()

if(NOT EMSCRIPTEN)
  find_package(Threads REQUIRED)
endif()
if(TVB_BUILD_GUI)
  find_package(OpenGL REQUIRED)
endif()
find_package(Python3 REQUIRED COMPONENTS Interpreter)

# Detect x86_64 multi-ISA cleanly (matches tvb_library/CMakeLists.txt).
set(_tvb_proc "${CMAKE_SYSTEM_PROCESSOR}")
if(NOT _tvb_proc)
  set(_tvb_proc "${CMAKE_HOST_SYSTEM_PROCESSOR}")
endif()
set(_tvb_is_x86_64 OFF)
if(CMAKE_SIZEOF_VOID_P EQUAL 8 AND _tvb_proc MATCHES "^(x86_64|AMD64|amd64)$")
  set(_tvb_is_x86_64 ON)
endif()
set(_tvb_use_multi_isa_x86 OFF)
if(_tvb_is_x86_64 AND TVB_CPP_MULTI_ISA AND NOT TVB_CPP_NATIVE_ARCH)
  set(_tvb_use_multi_isa_x86 ON)
endif()

# -----------------------------------------------------------------------------
# 1. Pre-generate built-in TVB C++17 model dfun kernels via dfungen.py
# -----------------------------------------------------------------------------
set(_tvb_gen_dir "${CMAKE_CURRENT_BINARY_DIR}/generated")
set(_tvb_gen_cpp "${_tvb_gen_dir}/models_gen.cpp")
set(_tvb_gen_json "${_tvb_gen_dir}/models_gen.json")
set(_tvb_gen_kernels "${_tvb_gen_dir}/models_kernels_gen.hpp")
set(_tvb_gen_meta_cpp "${_tvb_gen_dir}/models_meta_gen.cpp")

file(MAKE_DIRECTORY "${_tvb_gen_dir}")

if(NOT EXISTS "${_tvb_gen_kernels}" OR NOT EXISTS "${_tvb_gen_meta_cpp}" OR NOT EXISTS "${_tvb_gen_cpp}")
  message(STATUS "Generating TVB built-in C++17 model kernels via dfungen.py...")
  if(CMAKE_HOST_WIN32)
    set(_tvb_pypath "${TVB_LIB_DIR};$ENV{PYTHONPATH}")
  else()
    set(_tvb_pypath "${TVB_LIB_DIR}:$ENV{PYTHONPATH}")
  endif()
  execute_process(
    COMMAND ${CMAKE_COMMAND} -E env "PYTHONPATH=${_tvb_pypath}"
      "${Python3_EXECUTABLE}" "${TVB_CPP_DIR}/dfungen.py"
      --emit "${_tvb_gen_cpp}"
      --meta "${_tvb_gen_json}"
      --emit-kernels "${_tvb_gen_kernels}"
      --emit-meta-cpp "${_tvb_gen_meta_cpp}"
      --entry-name tvb_builtin_dfun
      --strict
      --only-supported
      --hermetic
    WORKING_DIRECTORY "${TVB_LIB_DIR}"
    RESULT_VARIABLE _dfungen_rc
  )
  if(NOT _dfungen_rc EQUAL 0)
    message(FATAL_ERROR "dfungen.py failed with exit code ${_dfungen_rc}")
  endif()
endif()

file(GLOB _tvb_model_modules CONFIGURE_DEPENDS "${TVB_LIB_DIR}/tvb/simulator/models/*.py")
add_custom_command(
  OUTPUT "${_tvb_gen_cpp}" "${_tvb_gen_json}" "${_tvb_gen_kernels}" "${_tvb_gen_meta_cpp}"
  COMMAND ${CMAKE_COMMAND} -E env "PYTHONPATH=${TVB_LIB_DIR}"
    "${Python3_EXECUTABLE}" "${TVB_CPP_DIR}/dfungen.py"
    --emit "${_tvb_gen_cpp}"
    --meta "${_tvb_gen_json}"
    --emit-kernels "${_tvb_gen_kernels}"
    --emit-meta-cpp "${_tvb_gen_meta_cpp}"
    --entry-name tvb_builtin_dfun
    --strict
    --only-supported
    --hermetic
  DEPENDS "${TVB_CPP_DIR}/dfungen.py" ${_tvb_model_modules}
  WORKING_DIRECTORY "${TVB_LIB_DIR}"
  VERBATIM
  COMMENT "Regenerating TVB C++17 model kernels"
)
add_custom_target(tvb_gui_generated_models
  DEPENDS "${_tvb_gen_cpp}" "${_tvb_gen_json}" "${_tvb_gen_kernels}" "${_tvb_gen_meta_cpp}"
)

# -----------------------------------------------------------------------------
# 2. Hermetic Static Third-Party Dependencies (FetchContent)
# -----------------------------------------------------------------------------
include(FetchContent)

# Check if system zlib exists (Linux/macOS always have zlib; Windows/Emscripten omit host zlib).
if(NOT EMSCRIPTEN)
  find_package(ZLIB QUIET)
else()
  set(ZLIB_FOUND FALSE)
endif()

# 2a. SQLite 3.46.1 amalgamation
FetchContent_Declare(
  sqlite3_amalgamation
  URL https://www.sqlite.org/2024/sqlite-amalgamation-3460100.zip
  URL_HASH SHA256=77823cb110929c2bcb0f5d48e4833b5c59a8a6e40cdea3936b99e199dbbe5784
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)
FetchContent_MakeAvailable(sqlite3_amalgamation)
add_library(tvb_sqlite3 STATIC
  "${sqlite3_amalgamation_SOURCE_DIR}/sqlite3.c"
)
set_target_properties(tvb_sqlite3 PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(tvb_sqlite3 PUBLIC "${sqlite3_amalgamation_SOURCE_DIR}")
target_compile_definitions(tvb_sqlite3 PRIVATE
  SQLITE_THREADSAFE=$<IF:$<BOOL:${EMSCRIPTEN}>,0,1>
  SQLITE_ENABLE_JSON1=1
  SQLITE_DEFAULT_WAL_SYNCHRONOUS=1
  SQLITE_ENABLE_FTS5=1
)
if(UNIX AND NOT APPLE AND NOT EMSCRIPTEN)
  target_link_libraries(tvb_sqlite3 PRIVATE ${CMAKE_DL_LIBS} Threads::Threads m)
endif()

# 2b. miniz 3.0.2 (ZIP & DEFLATE/GZIP for .zip, .npz, .nii.gz)
FetchContent_Declare(
  miniz_src
  URL https://github.com/richgel999/miniz/releases/download/3.0.2/miniz-3.0.2.zip
  URL_HASH SHA256=ada38db0b703a56d3dd6d57bf84a9c5d664921d870d8fea4db153979fb5332c5
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)
FetchContent_MakeAvailable(miniz_src)
add_library(tvb_miniz STATIC
  "${miniz_src_SOURCE_DIR}/miniz.c"
)
set_target_properties(tvb_miniz PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(tvb_miniz PUBLIC "${miniz_src_SOURCE_DIR}")
if(MSVC)
  target_compile_definitions(tvb_miniz PRIVATE _CRT_SECURE_NO_WARNINGS)
endif()

# 2c. nlohmann/json v3.11.3
set(JSON_BuildTests OFF CACHE BOOL "" FORCE)
set(JSON_Install OFF CACHE BOOL "" FORCE)
FetchContent_Declare(
  nlohmann_json
  URL https://github.com/nlohmann/json/releases/download/v3.11.3/json.tar.xz
  URL_HASH SHA256=d6c65aca6b1ed68e7a182f4757257b107ae403032760ed6ef121c9d55e81757d
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)
FetchContent_MakeAvailable(nlohmann_json)

# 2d. Static libhdf5 1.14.4.3 (never bundles LZO!)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(BUILD_STATIC_LIBS ON CACHE BOOL "" FORCE)
set(ONLY_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(HDF5_BUILD_CPP_LIB OFF CACHE BOOL "" FORCE)
set(HDF5_BUILD_HL_LIB OFF CACHE BOOL "" FORCE)
set(HDF5_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(HDF5_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(HDF5_BUILD_UTILS OFF CACHE BOOL "" FORCE)
set(HDF5_BUILD_GENERATORS OFF CACHE BOOL "" FORCE)
set(HDF5_BUILD_DOC OFF CACHE BOOL "" FORCE)
set(HDF5_BUILD_FORTRAN OFF CACHE BOOL "" FORCE)
set(HDF5_BUILD_JAVA OFF CACHE BOOL "" FORCE)
set(BUILD_TESTING OFF CACHE BOOL "" FORCE)
set(HDF5_ENABLE_SZIP_SUPPORT OFF CACHE BOOL "" FORCE)
set(HDF5_ENABLE_PARALLEL OFF CACHE BOOL "" FORCE)
set(HDF5_ENABLE_HDFS OFF CACHE BOOL "" FORCE)
set(HDF5_ENABLE_EMBEDDED_LIBINFO OFF CACHE BOOL "" FORCE)
if(ZLIB_FOUND)
  set(HDF5_ENABLE_Z_LIB_SUPPORT ON CACHE BOOL "" FORCE)
else()
  set(HDF5_ENABLE_Z_LIB_SUPPORT OFF CACHE BOOL "" FORCE)
endif()
FetchContent_Declare(
  hdf5_src
  URL https://github.com/HDFGroup/hdf5/archive/refs/tags/hdf5_1.14.4.3.tar.gz
  URL_HASH SHA256=690c1db7ba0fed4ffac61709236675ffd99d95d191e8920ee79c58d7e7ea3361
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)
FetchContent_MakeAvailable(hdf5_src)
if(EMSCRIPTEN AND TARGET hdf5-static)
  target_compile_definitions(hdf5-static PRIVATE FE_INVALID=0)
endif()

# HDF5's CMakeLists overrides global output directories into _deps/hdf5_src-build/bin;
# restore build-root output directories for downstream targets.
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")

# 2e-2g. Native GUI Dependencies (SDL2 + Dear ImGui + ImPlot)
if(TVB_BUILD_GUI)
  set(SDL_SHARED OFF CACHE BOOL "" FORCE)
  set(SDL_STATIC ON CACHE BOOL "" FORCE)
  set(SDL_TEST OFF CACHE BOOL "" FORCE)
  set(SDL_WAYLAND OFF CACHE BOOL "" FORCE)
  set(SDL_AUDIO OFF CACHE BOOL "" FORCE)
  set(SDL_JOYSTICK OFF CACHE BOOL "" FORCE)
  set(SDL_HAPTIC OFF CACHE BOOL "" FORCE)
  set(SDL_SENSOR OFF CACHE BOOL "" FORCE)
  set(SDL_POWER OFF CACHE BOOL "" FORCE)
  set(SDL_VULKAN OFF CACHE BOOL "" FORCE)
  set(SDL_OPENGLES OFF CACHE BOOL "" FORCE)
  FetchContent_Declare(
    sdl2_src
    URL https://github.com/libsdl-org/SDL/releases/download/release-2.32.2/SDL2-2.32.2.tar.gz
    URL_HASH SHA256=c5f30c427fd8107ee4a400c84d4447dd211352512eaf0b6e89cc6a50a2821922
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
  )
  FetchContent_MakeAvailable(sdl2_src)

  FetchContent_Declare(
    imgui_src
    URL https://github.com/ocornut/imgui/archive/refs/tags/v1.91.8-docking.tar.gz
    URL_HASH SHA256=55f5e65abea635f2a8bfa9a92cd966448a363a262cf6dead7cc662fb0ab37612
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
  )
  FetchContent_MakeAvailable(imgui_src)
  add_library(tvb_imgui STATIC
    "${imgui_src_SOURCE_DIR}/imgui.cpp"
    "${imgui_src_SOURCE_DIR}/imgui_draw.cpp"
    "${imgui_src_SOURCE_DIR}/imgui_tables.cpp"
    "${imgui_src_SOURCE_DIR}/imgui_widgets.cpp"
    "${imgui_src_SOURCE_DIR}/backends/imgui_impl_sdl2.cpp"
    "${imgui_src_SOURCE_DIR}/backends/imgui_impl_opengl3.cpp"
  )
  target_include_directories(tvb_imgui PUBLIC
    "${imgui_src_SOURCE_DIR}"
    "${imgui_src_SOURCE_DIR}/backends"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/ui"
  )
  target_compile_definitions(tvb_imgui PUBLIC IMGUI_USER_CONFIG="tvb_imconfig.h")
  target_link_libraries(tvb_imgui PUBLIC SDL2::SDL2-static OpenGL::GL)

  FetchContent_Declare(
    implot_src
    URL https://github.com/epezent/implot/archive/refs/tags/v1.0.tar.gz
    URL_HASH SHA256=e4a9db64eef7bcc604e2a5ea380af124eb97aa3e8a6a96330079c88add0f7e93
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
  )
  FetchContent_MakeAvailable(implot_src)
  add_library(tvb_implot STATIC
    "${implot_src_SOURCE_DIR}/implot.cpp"
    "${implot_src_SOURCE_DIR}/implot_items.cpp"
  )
  target_include_directories(tvb_implot PUBLIC "${implot_src_SOURCE_DIR}")
  target_link_libraries(tvb_implot PUBLIC tvb_imgui)
endif()

# 2h. Standalone Terminal UI Dependency (FTXUI v6.0.0 — C++17, zero system deps)
if(TVB_BUILD_TUI)
  set(FTXUI_BUILD_DOCS OFF CACHE BOOL "" FORCE)
  set(FTXUI_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
  set(FTXUI_BUILD_TESTS OFF CACHE BOOL "" FORCE)
  set(FTXUI_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)
  FetchContent_Declare(
    ftxui_src
    URL https://github.com/ArthurSonzogni/FTXUI/archive/refs/tags/v6.0.0.tar.gz
    URL_HASH SHA256=05c3810c7a671b733adda0411038f481540f331a1dda9094e896c845ee653b18
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
  )
  FetchContent_MakeAvailable(ftxui_src)
endif()

# -----------------------------------------------------------------------------
# 2i. Vendored C11 AUTO-2000 Continuation Core (BSD-3-Clause, zero deps, iOS-safe)
# -----------------------------------------------------------------------------
set(_tvb_auto2000_dir "${TVB_CPP_DIR}/third_party/auto2000")
set(_tvb_auto2000_sources
  "${_tvb_auto2000_dir}/auto.c"
  "${_tvb_auto2000_dir}/auto2000_runtime.c"
  "${_tvb_auto2000_dir}/autlib1.c"
  "${_tvb_auto2000_dir}/autlib2.c"
  "${_tvb_auto2000_dir}/autlib3.c"
  "${_tvb_auto2000_dir}/autlib4.c"
  "${_tvb_auto2000_dir}/autlib5.c"
  "${_tvb_auto2000_dir}/conpar.c"
  "${_tvb_auto2000_dir}/dmatrix.c"
  "${_tvb_auto2000_dir}/eispack.c"
  "${_tvb_auto2000_dir}/reduce.c"
  "${_tvb_auto2000_dir}/setubv.c"
  "${_tvb_auto2000_dir}/libf2c/cabs.c"
  "${_tvb_auto2000_dir}/libf2c/d_imag.c"
  "${_tvb_auto2000_dir}/libf2c/d_lg10.c"
  "${_tvb_auto2000_dir}/libf2c/d_sign.c"
  "${_tvb_auto2000_dir}/libf2c/i_dnnt.c"
  "${_tvb_auto2000_dir}/libf2c/i_nint.c"
  "${_tvb_auto2000_dir}/libf2c/pow_dd.c"
  "${_tvb_auto2000_dir}/libf2c/pow_di.c"
  "${_tvb_auto2000_dir}/libf2c/pow_ii.c"
  "${_tvb_auto2000_dir}/libf2c/r_lg10.c"
  "${_tvb_auto2000_dir}/libf2c/z_abs.c"
  "${_tvb_auto2000_dir}/libf2c/z_exp.c"
  "${_tvb_auto2000_dir}/libf2c/z_log.c"
)
add_library(tvb_auto2000 STATIC ${_tvb_auto2000_sources})
set_target_properties(tvb_auto2000 PROPERTIES
  C_STANDARD 11
  C_STANDARD_REQUIRED ON
  POSITION_INDEPENDENT_CODE ON
)
target_include_directories(tvb_auto2000 PUBLIC "${_tvb_auto2000_dir}/include")
if(MSVC)
  target_compile_options(tvb_auto2000 PRIVATE /O2 /fp:precise /W0)
else()
  target_compile_options(tvb_auto2000 PRIVATE -O2 -ffp-contract=off -w)
  if(EMSCRIPTEN)
    target_compile_options(tvb_auto2000 PRIVATE -fwasm-exceptions)
  endif()
endif()

# -----------------------------------------------------------------------------
# 3. TVB Pure C++17 Scientific Core + GUI Core Static Library
# -----------------------------------------------------------------------------
set(TVB_GUI_CORE_SOURCES
  "${_tvb_gen_cpp}"
  "${_tvb_gen_meta_cpp}"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/core/datatypes.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/core/resource_monitor.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/dao/h5_io.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/dao/project_dao.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/io/importers.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/io/data_downloader.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/analyzers/native_analyzers.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/viz/brain_mesh_builder.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/app/job_manager.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/workbench/dyn_tools.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/workbench/fit_tools.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/workbench/studio_tools.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/workbench/workbench_session.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/workbench/session_dag.cpp"
)
if(TVB_ENABLE_VULKAN_SWEEP AND NOT IOS AND NOT EMSCRIPTEN AND NOT CMAKE_SYSTEM_NAME STREQUAL "Emscripten")
  if(EXISTS "${TVB_CPP_DIR}/src/tvb_sweep_vk_spv.cpp")
    list(APPEND TVB_GUI_CORE_SOURCES
      "${TVB_CPP_DIR}/src/tvb_sweep_vk_spv.cpp"
    )
    set_source_files_properties("${TVB_CPP_DIR}/src/tvb_sweep_vk_spv.cpp"
      PROPERTIES INTERPROCEDURAL_OPTIMIZATION OFF)
  endif()
endif()
if(_tvb_use_multi_isa_x86)
  list(APPEND TVB_GUI_CORE_SOURCES
    "${TVB_CPP_DIR}/tvb_isa_sse42.cpp"
    "${TVB_CPP_DIR}/tvb_isa_avx2.cpp"
  )
endif()

add_library(tvb_gui_core STATIC ${TVB_GUI_CORE_SOURCES})
set_target_properties(tvb_gui_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
add_dependencies(tvb_gui_core tvb_gui_generated_models)

target_include_directories(tvb_gui_core PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}/src"
  "${TVB_CPP_DIR}"
  "${_tvb_gen_dir}"
  "${hdf5_src_SOURCE_DIR}/src"
  "${hdf5_src_BINARY_DIR}/src"
)

target_compile_definitions(tvb_gui_core PUBLIC
  TVB_HAVE_BUILTIN_GEN=1
  TVB_HAVE_GEN_KERNELS_HPP=1
)
if(NOT TVB_ENABLE_VULKAN_SWEEP)
  target_compile_definitions(tvb_gui_core PUBLIC TVB_DISABLE_VULKAN_SWEEP=1)
endif()
if(_tvb_use_multi_isa_x86)
  target_compile_definitions(tvb_gui_core PUBLIC TVB_MULTI_ISA_X86=1)
endif()

if(MSVC)
  target_compile_options(tvb_gui_core PRIVATE /O2 /fp:precise /wd4068)
  if(TVB_ENABLE_VULKAN_SWEEP AND EXISTS "${TVB_CPP_DIR}/src/tvb_sweep_vk_spv.cpp" AND NOT IOS AND NOT EMSCRIPTEN)
    set_source_files_properties("${TVB_CPP_DIR}/src/tvb_sweep_vk_spv.cpp"
      PROPERTIES COMPILE_OPTIONS "/O2;/GL-")
  endif()
  if(_tvb_use_multi_isa_x86)
    set_source_files_properties("${TVB_CPP_DIR}/tvb_isa_sse42.cpp"
      PROPERTIES COMPILE_OPTIONS "/O2;/fp:precise;/wd4068;/GL-" OBJECT_DEPENDS "${_tvb_gen_kernels}")
    set_source_files_properties("${TVB_CPP_DIR}/tvb_isa_avx2.cpp"
      PROPERTIES COMPILE_OPTIONS "/O2;/arch:AVX2;/fp:precise;/wd4068;/GL-" OBJECT_DEPENDS "${_tvb_gen_kernels}")
  endif()
else()
  set(_tvb_simd_flag "")
  if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    set(_tvb_simd_flag "-fopenmp-simd")
  elseif(CMAKE_CXX_COMPILER_ID MATCHES "^(Clang|AppleClang)$")
    include(CheckCXXCompilerFlag)
    check_cxx_compiler_flag("-fopenmp-simd" _tvb_have_omp_simd)
    if(_tvb_have_omp_simd)
      set(_tvb_simd_flag "-fopenmp-simd")
    endif()
  endif()
  target_compile_options(tvb_gui_core PRIVATE $<$<NOT:$<CONFIG:Debug>>:-O3> -ffp-contract=off -Wno-unknown-pragmas ${_tvb_simd_flag})
  if(EMSCRIPTEN)
    target_compile_options(tvb_gui_core PUBLIC -msimd128 -fwasm-exceptions)
  endif()
  if(TVB_ENABLE_VULKAN_SWEEP AND EXISTS "${TVB_CPP_DIR}/src/tvb_sweep_vk_spv.cpp" AND NOT IOS AND NOT EMSCRIPTEN)
    set_source_files_properties("${TVB_CPP_DIR}/src/tvb_sweep_vk_spv.cpp"
      PROPERTIES COMPILE_OPTIONS "-O2;-fno-lto")
  endif()
  if(_tvb_use_multi_isa_x86)
    set_source_files_properties("${TVB_CPP_DIR}/tvb_isa_sse42.cpp"
      PROPERTIES COMPILE_OPTIONS "$<$<NOT:$<CONFIG:Debug>>:-O3>;-msse4.2;-mno-avx;-mno-fma;-ffp-contract=off;-fno-lto" OBJECT_DEPENDS "${_tvb_gen_kernels}")
    set_source_files_properties("${TVB_CPP_DIR}/tvb_isa_avx2.cpp"
      PROPERTIES COMPILE_OPTIONS "$<$<NOT:$<CONFIG:Debug>>:-O3>;-mavx2;-mno-avx512f;-mno-fma;-ffp-contract=off;-fno-lto" OBJECT_DEPENDS "${_tvb_gen_kernels}")
  endif()
endif()

target_link_libraries(tvb_gui_core PUBLIC
  hdf5-static
  tvb_sqlite3
  tvb_miniz
  tvb_auto2000
  nlohmann_json::nlohmann_json
)
if(NOT EMSCRIPTEN)
  target_link_libraries(tvb_gui_core PUBLIC Threads::Threads)
endif()
if(ZLIB_FOUND)
  target_link_libraries(tvb_gui_core PUBLIC ZLIB::ZLIB)
endif()
if(UNIX AND NOT APPLE AND NOT EMSCRIPTEN)
  target_link_libraries(tvb_gui_core PUBLIC ${CMAKE_DL_LIBS})
elseif(WIN32)
  target_link_libraries(tvb_gui_core PUBLIC winhttp psapi)
endif()

# -----------------------------------------------------------------------------
# 4. Native GUI / Visualization Static Library & Main Executable: tvb-studio
# -----------------------------------------------------------------------------
if(TVB_BUILD_GUI)
  add_library(tvb_gui_ui STATIC
    "${CMAKE_CURRENT_SOURCE_DIR}/src/ui/keymap.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/ui/command_palette.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/ui/queue_panel.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/ui/telemetry_hud.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/ui/theme.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/ui/trait_inspector.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/ui/tutorial.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/viz/gl_viewport.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/viz/plots_2d.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/app/studio_app.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/workspaces/data_workspace.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/workspaces/mosaic_workspace.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/workspaces/sweep_workspace.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/workspaces/sbi_workspace.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/workspaces/analyze_workspace.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/workspaces/viz_workspace.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/workspaces/session_workspace.cpp"
  )
  target_include_directories(tvb_gui_ui PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")
  target_link_libraries(tvb_gui_ui PUBLIC
    tvb_gui_core
    tvb_implot
    tvb_imgui
    SDL2::SDL2-static
    OpenGL::GL
  )

  add_executable(tvb-studio
    "${CMAKE_CURRENT_SOURCE_DIR}/src/main.cpp"
  )
  set_target_properties(tvb-studio PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
  target_link_libraries(tvb-studio PRIVATE
    tvb_gui_ui
    SDL2::SDL2main
  )
  if(APPLE)
    find_library(COCOA_FRAMEWORK Cocoa REQUIRED)
    find_library(IOKIT_FRAMEWORK IOKit REQUIRED)
    find_library(COREVIDEO_FRAMEWORK CoreVideo REQUIRED)
    target_link_libraries(tvb-studio PRIVATE
      ${COCOA_FRAMEWORK} ${IOKIT_FRAMEWORK} ${COREVIDEO_FRAMEWORK}
    )
  endif()
endif()

# -----------------------------------------------------------------------------
# 4b. Standalone Terminal UI Library & Executable: tvb-tui (Ghostty/Kitty + FTXUI)
# -----------------------------------------------------------------------------
if(TVB_BUILD_TUI)
  add_library(tvb_tui_lib STATIC
    "${CMAKE_CURRENT_SOURCE_DIR}/src/tui/soft_renderer.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/tui/term_gfx.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/tui/unicode_plots.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/tui/tui_app.cpp"
  )
  target_include_directories(tvb_tui_lib PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")
  if(NOT MSVC)
    target_compile_options(tvb_tui_lib PRIVATE $<$<NOT:$<CONFIG:Debug>>:-O3>)
  endif()
  target_link_libraries(tvb_tui_lib PUBLIC
    tvb_gui_core
    ftxui::screen
    ftxui::dom
    ftxui::component
  )

  add_executable(tvb-tui
    "${CMAKE_CURRENT_SOURCE_DIR}/src/tui/tui_main.cpp"
  )
  set_target_properties(tvb-tui PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
  target_link_libraries(tvb-tui PRIVATE tvb_tui_lib)
endif()

# -----------------------------------------------------------------------------
# 5. Headless Core & TUI Unit & Integration Tests
# -----------------------------------------------------------------------------
if(TVB_GUI_BUILD_TESTS)
  enable_testing()
  add_executable(tvb_gui_tests
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_main.cpp"
  )
  set_target_properties(tvb_gui_tests PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
  target_link_libraries(tvb_gui_tests PRIVATE tvb_gui_core)
  add_test(NAME tvb_gui_tests COMMAND tvb_gui_tests)

  if(TVB_BUILD_TUI)
    add_executable(tvb_tui_tests
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_tui.cpp"
    )
    set_target_properties(tvb_tui_tests PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
    target_link_libraries(tvb_tui_tests PRIVATE tvb_tui_lib)
    add_test(NAME tvb_tui_tests COMMAND tvb_tui_tests)
    # Runs in an isolated temp directory created & removed automatically by tvb-tui --self-test.
    add_test(NAME tvb_tui_selftest COMMAND tvb-tui --self-test)
  endif()
endif()

# -----------------------------------------------------------------------------
# 6. Emscripten WebAssembly Module: tvb_studio_wasm
# -----------------------------------------------------------------------------
if(TVB_BUILD_WASM AND EMSCRIPTEN)
  add_executable(tvb_studio_wasm
    "${CMAKE_CURRENT_SOURCE_DIR}/web/wasm/tvb_wasm_bridge.cpp"
  )
  set_target_properties(tvb_studio_wasm PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
    SUFFIX ".js"
  )
  target_link_libraries(tvb_studio_wasm PRIVATE tvb_gui_core)
  target_compile_options(tvb_studio_wasm PRIVATE -O3 -msimd128 -fwasm-exceptions -ffp-contract=off)
  target_link_options(tvb_studio_wasm PRIVATE
    -O3
    -msimd128
    -fwasm-exceptions
    -lembind
    -lidbfs.js
    -sMODULARIZE=1
    -sEXPORT_ES6=1
    -sEXPORT_NAME=createTvbModule
    -sENVIRONMENT=web,worker,node
    -sALLOW_MEMORY_GROWTH=1
    -sINITIAL_MEMORY=134217728
    -sMAXIMUM_MEMORY=2147483648
    -sSTACK_SIZE=8388608
    -sALLOW_TABLE_GROWTH=1
    -sFILESYSTEM=1
    -sFORCE_FILESYSTEM=1
    -sEXPORTED_RUNTIME_METHODS=FS,IDBFS,HEAPF32,HEAPU32,HEAPU8
  )
endif()
