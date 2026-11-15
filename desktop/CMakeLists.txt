cmake_minimum_required(VERSION 3.22)
# JUCE adds C sources to targets owned by this directory. Enabling C only in
# JUCE's subdirectory leaves this scope without CMAKE_C_COMPILE_OBJECT.
project(MidiStudioDesktop VERSION 0.9.2 LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
add_library(studio_core INTERFACE)
target_include_directories(studio_core INTERFACE src)
include(CTest)
if(BUILD_TESTING)
  add_executable(studio_core_tests tests/CoreTests.cpp)
  target_link_libraries(studio_core_tests PRIVATE studio_core)
  add_test(NAME studio_core COMMAND studio_core_tests)
endif()
option(STUDIO_BUILD_APP "Build native JUCE desktop application" ${APPLE})
if(STUDIO_BUILD_APP)
  if(NOT APPLE)
    message(FATAL_ERROR "The first desktop target is macOS. Core tests run on Linux without JUCE.")
  endif()
  if(NOT EXISTS "${JUCE_PATH}/CMakeLists.txt")
    message(FATAL_ERROR "Set JUCE_PATH to the verified JUCE checkout; see desktop/README.md")
  endif()
  add_subdirectory("${JUCE_PATH}" "${CMAKE_BINARY_DIR}/juce")
  juce_add_gui_app(MidiStudio PRODUCT_NAME "Midi Studio" COMPANY_NAME "Midi Studio"
    BUNDLE_ID "com.midistudio.desktop" MICROPHONE_PERMISSION_ENABLED FALSE)
  juce_generate_juce_header(MidiStudio)
  juce_add_binary_data(StudioSamples SOURCES
    ../public/soundfonts/piano.json ../public/soundfonts/epiano.json
    ../public/soundfonts/strings.json ../public/soundfonts/bass.json
    ../public/soundfonts/guitar.json ../public/soundfonts/flute.json
    ../public/soundfonts/synth.json ../public/soundfonts/pad.json)
  if(BUILD_TESTING)
    add_executable(studio_io_tests tests/IOTests.cpp src/ProjectIO.cpp src/StudioEngine.cpp)
    target_link_libraries(studio_io_tests PRIVATE studio_core StudioSamples juce::juce_audio_formats)
    target_compile_definitions(studio_io_tests PRIVATE JUCE_USE_CURL=0 JUCE_USE_MP3AUDIOFORMAT=1)
    add_test(NAME studio_io_and_pcm COMMAND studio_io_tests "${CMAKE_CURRENT_SOURCE_DIR}/../public/soundfonts/GeneralUser-GS.sf2")
  endif()
  target_sources(MidiStudio PRIVATE src/Main.cpp src/ProjectIO.cpp src/StudioEngine.cpp)
  target_compile_definitions(MidiStudio PRIVATE JUCE_WEB_BROWSER=0 JUCE_USE_CURL=0
    JUCE_USE_MP3AUDIOFORMAT=1 JUCE_DISPLAY_SPLASH_SCREEN=0)
  target_link_libraries(MidiStudio PRIVATE studio_core StudioSamples
    juce::juce_audio_utils juce::juce_recommended_config_flags juce::juce_recommended_warning_flags)
  add_custom_command(TARGET MidiStudio POST_BUILD
    COMMAND "${CMAKE_COMMAND}" -E make_directory "$<TARGET_BUNDLE_DIR:MidiStudio>/Contents/Resources/SoundfontLicenses"
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different
      "${CMAKE_CURRENT_SOURCE_DIR}/../public/soundfonts/ATTRIBUTION.md"
      "${CMAKE_CURRENT_SOURCE_DIR}/../public/soundfonts/SALAMANDER-README.txt"
      "${CMAKE_CURRENT_SOURCE_DIR}/../public/soundfonts/manifest.json"
      "${CMAKE_CURRENT_SOURCE_DIR}/../public/soundfonts/GENERALUSER-LICENSE.txt"
      "${CMAKE_CURRENT_SOURCE_DIR}/../public/soundfonts/GENERALUSER-SOURCE.json"
      "${CMAKE_CURRENT_SOURCE_DIR}/vendor/tinysoundfont/LICENSE"
      "${CMAKE_CURRENT_SOURCE_DIR}/vendor/tinysoundfont/NOTICE"
      "$<TARGET_BUNDLE_DIR:MidiStudio>/Contents/Resources/SoundfontLicenses"
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different
      "${CMAKE_CURRENT_SOURCE_DIR}/../public/soundfonts/GeneralUser-GS.sf2"
      "$<TARGET_BUNDLE_DIR:MidiStudio>/Contents/Resources/GeneralUser-GS.sf2")
endif()

# Linux CI verifies the real codecs/renderer without opening a device or
# compiling JUCE's GUI helper. Uses the same checked SDK and bundled assets.
option(STUDIO_BUILD_HEADLESS_AUDIO_TESTS "Build JUCE project and PCM tests on Linux" OFF)
if(STUDIO_BUILD_HEADLESS_AUDIO_TESTS AND NOT APPLE)
  if(NOT EXISTS "${JUCE_PATH}/modules/juce_core/juce_core.cpp")
    message(FATAL_ERROR "JUCE_PATH is required for headless audio tests")
  endif()
  set(generated "${CMAKE_CURRENT_BINARY_DIR}/generated")
  file(MAKE_DIRECTORY "${generated}")
  file(WRITE "${generated}/BinaryData.h" "#pragma once\nnamespace BinaryData { const char* getNamedResource(const char*, int&); }\n")
  file(WRITE "${generated}/Assets.cpp" "#include <cstring>\n#include \"BinaryData.h\"\nnamespace BinaryData {\n")
  set(lookup "const char* getNamedResource(const char* name, int& size) {\n")
  foreach(id piano epiano strings bass guitar flute synth pad)
    set(asset "${CMAKE_CURRENT_SOURCE_DIR}/../public/soundfonts/${id}.json")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${asset}")
    file(READ "${asset}" content)
    file(APPEND "${generated}/Assets.cpp" "static const char ${id}[] = R\"asset(${content})asset\";\n")
    string(APPEND lookup "if (std::strcmp(name, \"${id}_json\")==0) { size=sizeof(${id})-1; return ${id}; }\n")
  endforeach()
  file(APPEND "${generated}/Assets.cpp" "${lookup} size=0; return nullptr; }\n}\n")
  add_library(studio_audio_core STATIC src/ProjectIO.cpp src/StudioEngine.cpp
    "${generated}/Assets.cpp"
    "${JUCE_PATH}/modules/juce_core/juce_core.cpp"
    "${JUCE_PATH}/modules/juce_core/juce_core_CompilationTime.cpp"
    "${JUCE_PATH}/modules/juce_audio_basics/juce_audio_basics.cpp"
    "${JUCE_PATH}/modules/juce_audio_formats/juce_audio_formats.cpp")
  target_include_directories(studio_audio_core PUBLIC "${JUCE_PATH}/modules" "${generated}")
  target_compile_definitions(studio_audio_core PUBLIC JUCE_GLOBAL_MODULE_SETTINGS_INCLUDED=1
    JUCE_STANDALONE_APPLICATION=1 JUCE_USE_CURL=0 JUCE_WEB_BROWSER=0 JUCE_USE_MP3AUDIOFORMAT=1)
  target_link_libraries(studio_audio_core PUBLIC studio_core pthread dl rt)
  add_executable(studio_io_tests tests/IOTests.cpp)
  target_link_libraries(studio_io_tests PRIVATE studio_audio_core)
  add_test(NAME studio_io_and_pcm COMMAND studio_io_tests "${CMAKE_CURRENT_SOURCE_DIR}/../public/soundfonts/GeneralUser-GS.sf2")
  file(WRITE "${generated}/JuceHeader.h" "#include <juce_audio_utils/juce_audio_utils.h>\n")
  add_test(NAME studio_gui_syntax COMMAND "${CMAKE_CXX_COMPILER}" -std=c++17 -fsyntax-only
    -DJUCE_GLOBAL_MODULE_SETTINGS_INCLUDED=1 -DJUCE_STANDALONE_APPLICATION=1 -DJUCE_WEB_BROWSER=0 -DJUCE_USE_CURL=0
    "-I${JUCE_PATH}/modules" "-I${generated}" "${CMAKE_CURRENT_SOURCE_DIR}/src/Main.cpp")
endif()

if(STUDIO_BUILD_HEADLESS_AUDIO_TESTS AND NOT APPLE)
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  add_executable(studio_ai_client_tests tests/ClientTests.cpp
    "${JUCE_PATH}/modules/juce_events/juce_events.cpp")
  target_link_libraries(studio_ai_client_tests PRIVATE studio_audio_core)
  target_compile_definitions(studio_ai_client_tests PRIVATE JUCE_MODAL_LOOPS_PERMITTED=1)
  add_executable(studio_next_note_client tests/NextNoteClient.cpp
    "${JUCE_PATH}/modules/juce_events/juce_events.cpp")
  target_link_libraries(studio_next_note_client PRIVATE studio_audio_core)
  target_compile_definitions(studio_next_note_client PRIVATE JUCE_MODAL_LOOPS_PERMITTED=1)
  add_test(NAME studio_native_ai_protocol COMMAND "${Python3_EXECUTABLE}"
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/client_fixture.py" "$<TARGET_FILE:studio_ai_client_tests>")
  set_tests_properties(studio_native_ai_protocol PROPERTIES
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/.."
    ENVIRONMENT "PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}/..")
endif()

if(STUDIO_BUILD_HEADLESS_AUDIO_TESTS AND NOT APPLE)
  add_executable(studio_audio_melody_client tests/AudioMelodyClient.cpp
    "${JUCE_PATH}/modules/juce_events/juce_events.cpp")
  target_link_libraries(studio_audio_melody_client PRIVATE studio_audio_core)
  target_compile_definitions(studio_audio_melody_client PRIVATE JUCE_MODAL_LOOPS_PERMITTED=1)
endif()
