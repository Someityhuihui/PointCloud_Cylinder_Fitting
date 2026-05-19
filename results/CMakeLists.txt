cmake_minimum_required(VERSION 3.10)
project(CylinderFitting)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Find required packages
find_package(PCL 1.10 REQUIRED COMPONENTS common io visualization segmentation filters)
find_package(Eigen3 REQUIRED)

# Try to find OpenMP (optional)
find_package(OpenMP)
if(OPENMP_FOUND)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${OpenMP_CXX_FLAGS}")
    message(STATUS "OpenMP found, enabling parallel processing")
endif()

# PCL and Eigen includes
include_directories(${PCL_INCLUDE_DIRS})
include_directories(${EIGEN3_INCLUDE_DIR})
link_directories(${PCL_LIBRARY_DIRS})

add_definitions(${PCL_DEFINITIONS})

# Add source files
add_executable(cylinder_fitting 
    src/main.cpp
    src/cylinder_fitter.cpp
    src/robust_pca.cpp
    src/circle_fitter.cpp
    src/point_cloud_segmentation.cpp
)

# Link libraries
target_link_libraries(cylinder_fitting 
    ${PCL_LIBRARIES}
    ${EIGEN3_LIBRARIES}
)

if(OPENMP_FOUND)
    target_link_libraries(cylinder_fitting OpenMP::OpenMP_CXX)
endif()

# Compiler optimization flags
target_compile_options(cylinder_fitting PRIVATE -O3 -march=native -DNDEBUG)
