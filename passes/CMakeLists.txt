# Open RR Phase 4-2 (2026-12-06): the runners (Vulkan; D3D12 on Windows) and the Unity plugin. Configure / build:
#   cmake -S passes -B passes\_build\win -G "Visual Studio 17 2022"
#   cmake --build passes\_build\win --config Release
# The SPIR-V comes from build_spv.py (_build\spv). The checks without a GPU run in WSL on lavapipe (build_wsl.sh).
cmake_minimum_required(VERSION 3.20...3.30)
project(p4passes CXX)
set(CMAKE_CXX_STANDARD 17)
find_package(Vulkan)   # without it (a PC without the Vulkan SDK) only the D3D12 runner and the plugin are built (2027-01-01)
# Release preparation (2026-12-16): -DOPENRR_KIT=ON builds the runners for the kit handed to other PCs: the VC++ runtime
# linked in (no install), the shaders and the reference next to the exe (spv\ dxil\ ref\), no build-machine path inside
option(OPENRR_KIT "runners for the release kit" OFF)
if (OPENRR_KIT)
  set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded")
endif()
if (Vulkan_FOUND)
  add_executable(pass_run pass_run.cpp pass_host.h version.h)
  target_link_libraries(pass_run PRIVATE Vulkan::Vulkan)
  target_compile_definitions(pass_run PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)
  if (MSVC)
    target_compile_options(pass_run PRIVATE /W3 /FC /utf-8)
    target_sources(pass_run PRIVATE utf8.manifest)   # file names in any language (utf8.manifest)
  endif()
elseif (NOT WIN32)
  message(FATAL_ERROR "Vulkan not found (VULKAN_SDK, or the distribution's Vulkan headers and loader)")
else()
  message(STATUS "Vulkan SDK not found: pass_run (Vulkan) is not built")
endif()

# Phase 4-4 (2026-12-07): the D3D12 runner (DXIL from build_spv.py --dxil). With -DAGILITY_SDK_DIR=<the unpacked NuGet
# package Microsoft.Direct3D.D3D12> -DAGILITY_SDK_VERSION=<its SDK version, e.g. 621> it uses that (retail) runtime and its
# debug layer, copied next to the exe in D3D12\ (the OS has no D3D12 debug layer installed); without them the OS runtime.
if (WIN32)
  # Phase 4-5 (2026-12-07): the Unity native plugin (Unity's own D3D12 device and command list, so the OS headers and no
  # Agility SDK). Copy it to Assets/NRLive/Plugins/x86_64/ of the Unity project. Its file name has a number (2027-01-01): Unity
  # keeps a loaded plugin, so an import cannot replace its file. Count it up with every release whose DLL differs, here and in
  # OpenRRIndirectPass.cs (DLL); the version of the interface is NRRR_Version.
  # Built only with -DUNITY_PLUGIN_API=<Unity install>/Editor/Data/PluginAPI (the Unity headers it includes).
  set(UNITY_PLUGIN_API "" CACHE PATH "Unity's PluginAPI headers (<Unity install>/Editor/Data/PluginAPI); empty: no plugin")
  if (UNITY_PLUGIN_API)
    add_library(nrrr_unity SHARED nrrr_unity.cpp d3d12_host.h pass_host.h version.h)
    # the VC++ runtime linked in, in every build (2027-01-01): a game's player does not bring MSVCP140 / VCRUNTIME140, and on a
    # PC without them the plugin did not load
    set_property(TARGET nrrr_unity PROPERTY MSVC_RUNTIME_LIBRARY "MultiThreaded")
    target_include_directories(nrrr_unity PRIVATE "${UNITY_PLUGIN_API}")
    target_link_libraries(nrrr_unity PRIVATE d3d12 dxgi)
    target_compile_definitions(nrrr_unity PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)
    target_compile_options(nrrr_unity PRIVATE /W3 /FC /utf-8)
    set_target_properties(nrrr_unity PROPERTIES OUTPUT_NAME nrrr_unity_2)
  endif()

  add_executable(pass_run_d3d12 pass_run_d3d12.cpp d3d12_host.h pass_host.h version.h utf8.manifest)
  target_link_libraries(pass_run_d3d12 PRIVATE d3d12 dxgi)
  target_compile_definitions(pass_run_d3d12 PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)
  target_compile_options(pass_run_d3d12 PRIVATE /W3 /FC /utf-8)
  set(AGILITY_SDK_DIR "" CACHE PATH "unpacked Microsoft.Direct3D.D3D12 NuGet package (retail), or empty for the OS runtime")
  set(AGILITY_SDK_VERSION "" CACHE STRING "its D3D12SDKVersion (e.g. 621)")
  if (AGILITY_SDK_DIR)
    target_include_directories(pass_run_d3d12 BEFORE PRIVATE "${AGILITY_SDK_DIR}/build/native/include")
    target_compile_definitions(pass_run_d3d12 PRIVATE AGILITY_SDK_VERSION=${AGILITY_SDK_VERSION})
    add_custom_command(TARGET pass_run_d3d12 POST_BUILD
      COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:pass_run_d3d12>/D3D12"
      COMMAND ${CMAKE_COMMAND} -E copy_if_different "${AGILITY_SDK_DIR}/build/native/bin/x64/D3D12Core.dll"
              "${AGILITY_SDK_DIR}/build/native/bin/x64/d3d12SDKLayers.dll" "$<TARGET_FILE_DIR:pass_run_d3d12>/D3D12/")
  endif()
endif()
if (OPENRR_KIT)
  if (Vulkan_FOUND)
    target_compile_definitions(pass_run PRIVATE OPENRR_KIT)
  endif()
  if (WIN32)
    target_compile_definitions(pass_run_d3d12 PRIVATE OPENRR_KIT)
  endif()
endif()
