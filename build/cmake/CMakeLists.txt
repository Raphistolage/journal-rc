# This CMakeLists file's goal is : 
# - fetch the 5.0.0 version from Kokkos' github repo
# - Then proceeds to create a shared library named 'krokkos' from the generated krokkos_bridge.rs.cc file, and link this shared lib with Kokkos.
# - It then adds the necessary include directories for all the dependencies
# - And finally it installs this shared lib, available through the name 'krokkos'.
cmake_minimum_required(VERSION 3.16)
project(krokkos CXX)

  include(FetchContent)
  FetchContent_Declare(
    Kokkos
    URL https://github.com/kokkos/kokkos/archive/refs/tags/5.0.0.zip
  )
  FetchContent_MakeAvailable(Kokkos)

# Krokkos

add_library(krokkos SHARED ${TARGET_DIR}/cxxbridge/${PKG_NAME}/${TARGET_DIR}/krokkosbridge/krokkos_bridge.rs.cc)

target_link_libraries(krokkos PUBLIC Kokkos::kokkos)

target_include_directories(krokkos PUBLIC 
${TARGET_DIR}/cxxbridge/rust/
${TARGET_DIR}/cxxbridge/${PKG_NAME}/${TARGET_DIR}/krokkosbridge/
${TARGET_DIR}/krokkosbridge/
)

install(TARGETS krokkos DESTINATION .)
