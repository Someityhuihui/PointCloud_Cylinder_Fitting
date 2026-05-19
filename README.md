# Point Cloud Cylinder Fitting

A robust 3D point cloud cylinder fitting system using Randomized Least Trimmed Squares (RLTS) and Weighted RLTS (WRLTS) algorithms with automatic segmentation capabilities.

## Overview

This project implements robust statistical methods for fitting cylinders to 3D point clouds, with support for:

- **Robust Cylinder Fitting**: RLTS and WRLTS algorithms for accurate fitting in presence of outliers
- **Automatic Segmentation**: Detect and fit multiple cylinders in complex scenes
- **Robust PCA**: Deterministic MCD-based principal component analysis
- **Visualization**: Export fitted cylinders as meshes and point cloud patches

## Features

- **Robust Fitting Algorithms**

   - RLTS (Randomized Least Trimmed Squares)
   - WRLTS (Weighted RLTS with Tukey's bi-square weights)
   - Supports cylinders with different radii at ends (tapered cylinders)

- **Automatic Segmentation Pipeline**

   - Ground filtering
   - Linear feature extraction
   - Euclidean clustering
   - Statistical outlier removal

- **Input/Output Formats**

   - Input: `.pcd` and `.ply` point cloud files
   - Output: Cylinder parameters, point cloud patches, mesh visualizations

- **Flexible Configuration**

   - Adjustable radius and length thresholds
   - Multiple output formats (PCD, PLY)
   - Save options for full point clouds, inliers only, or both

## Dependencies

- **PCL (Point Cloud Library)**: Point cloud processing and I/O
- **Eigen3**: Linear algebra and matrix operations
- **CMake**: Build system (version 3.28+)
- **C++ Compiler**: C++11 or later
- **OpenMP**: Parallel processing (optional but recommended)

### Python Scripts (data preprocessing)

- **Open3D**: Point cloud and mesh processing
- **NumPy**: Numerical computations

## Project Structure

```ini
PointCloud_Cylinder_Fitting/
├── include/
│   ├── cylinder_fitter.h           # Cylinder fitting algorithms
│   ├── circle_fitter.h             # Circle fitting methods
│   ├── point_cloud_segmentation.h  # Segmentation pipeline
│   └── robust_pca.h                # Robust PCA implementation
├── src/
│   ├── cylinder_fitter.cpp         # RLTS/WRLTS implementation
│   ├── circle_fitter.cpp           # Hyper, Pratt, Taubin circle fits
│   ├── point_cloud_segmentation.cpp # Segmentation logic
│   ├── robust_pca.cpp              # ROBPCA with DetMCD
│   └── main.cpp                    # CLI interface
├── data/
│   ├── *.pcd                       # Sample point cloud files
│   ├── normalize_mesh.py           # Normalize meshes
│   └── ply2pcd.py                  # Convert PLY to PCD
└── results/
    └── *.txt                       # Fitting results
```

## Building

### Prerequisites

Install required dependencies:

```bash
# Ubuntu/Debian
sudo apt-get install libpcl-dev libeigen3-dev cmake build-essential

# Fedora/RHEL
sudo dnf install pcl-devel eigen3-devel cmake gcc-c++
```

### Build Steps

```bash
# Clone or navigate to project directory
cd PointCloud_Cylinder_Fitting

# Create build directory
mkdir build && cd build

# Configure with CMake
cmake ..

# Build
make

# The executable will be created as: build/cylinder_fitting
```

## Usage

### Basic Usage

```bash
# Fit a single cylinder to entire point cloud
./cylinder_fitting input.pcd

# With automatic segmentation for multiple cylinders
./cylinder_fitting -s input.pcd
```

### Command Line Options

```yaml
Options:
  -h, --help                 Show this help message
  -o, --output FILE         Output file for parameters (default: cylinders.txt)
  -d, --output_dir DIR      Output directory for point cloud patches (default: segmentation_results)
  -r, --radius_thresh TH    Radius threshold (default: 0.05)
  -l, --length_thresh TH    Length threshold (default: 0.1)
  -s, --segmentation        Perform automatic segmentation
  -m, --method METHOD       Fitting method: rlts, wrlts (default: wrlts)
  --save-full               Save full point clouds (including outliers)
  --save-inlier             Save inlier point clouds only (default)
  --save-both               Save both full and inlier point clouds
  --format FORMAT           Output format: pcd, ply (default: pcd)
  -v, --verbose             Verbose output
```

### Examples

```bash
# Fit cylinder using WRLTS method (default)
./cylinder_fitting -s data/cylinder_normalized_center_and_scale.pcd

# Fit cylinder using RLTS method
./cylinder_fitting -s -m rlts data/cylinder.pcd -o results/my_cylinder.txt

# Save both full and inlier point clouds in PLY format
./cylinder_fitting -s --save-both --format ply input.pcd -d results/output

# Custom radius and length thresholds
./cylinder_fitting -s -r 0.03 -l 0.15 data/scene.pcd
```

## Output

The program generates three types of output:

### 1. Parameters File (e.g., `cylinders.txt`)

```sh
# Cylinder Fitting Results
# Format: label x y z radius length axis_x axis_y axis_z num_points num_inliers

0 0.0123 0.0456 0.0789 0.05 0.1 0.7071 0.0 0.7071 5000 4800
1 -0.0234 0.0567 0.0890 0.04 0.12 0.0 0.7071 0.7071 3000 2850
```

### 2. Point Cloud Patches

Segmented cylinder patches saved in PCD/PLY format:

- `cylinder_0_full.pcd` - Full point cloud (with outliers)
- `cylinder_0_inlier.pcd` - Inlier points only
- `cylinder_1_full.pcd`, `cylinder_1_inlier.pcd`, etc.

### 3. Mesh Visualizations

3D mesh representations of fitted cylinders:

- `meshes/cylinder_0.ply`
- `meshes/cylinder_1.ply`, etc.

## Algorithms

### Robust Cylinder Fitting

1. **Robust PCA (ROBPCA)**

   - Uses DetMCD (Deterministic Minimum Covariance Determinant)
   - Computes robust mean and covariance matrix
   - Identifies cylinder axis as first principal component

2. **2D Projection**

   - Projects points onto plane spanned by second and third PCs
   - Reduces 3D cylinder fitting to 2D circle fitting problem

3. **Robust Circle Fitting**

   - **RLTS**: Randomized subset selection with iterative refinement
   - **WRLTS**: Weighted RLTS using Tukey's bi-square function
   - Algebraic fits: Hyper, Pratt, Taubin methods

4. **Residual Calculation**

   - Computes geometric distance from points to fitted cylinder
   - Identifies inliers based on residual threshold

### Segmentation Pipeline

1. **Ground Filtering**: Grid-based filtering to remove ground points
2. **Linear Feature Extraction**: Geometric index-based linearity detection
3. **Euclidean Clustering**: Groups nearby points into segments
4. **Statistical Outlier Removal**: Removes noise using statistical analysis
5. **Cylinder Fitting**: Fits robust cylinder model to each segment

## Data Preprocessing

### Normalize Mesh

Center and scale meshes to unit sphere:

```bash
cd data
python normalize_mesh.py
```

### Convert PLY to PCD

Sample points from meshes and convert to PCD format:

```bash
cd data
python ply2pcd.py
```

## Sample Data

The `data/` directory includes sample point clouds:

- `cylinder_normalized_center_and_scale.pcd` - Single cylinder
- `seam_cylinder_many_normalized_center_and_scale.pcd` - Multiple cylinders
- `seam_3_pipe_scene_normalized_center_and_scale.pcd` - Pipe scene
- `big_square_small_cylinder_normalized_center_and_scale.pcd` - Mixed geometry
- `cane_normalized_center_and_scale.pcd` - Cane-like object
- And more test cases...

## Performance

- **Robust to outliers**: Handles up to 50% outlier ratio
- **Efficient**: Randomized algorithms for scalability
- **Parallel**: OpenMP acceleration where available
- **Accurate**: Sub-millimeter fitting precision on clean data

## Algorithm References

- **RLTS/WRLTS**: Based on iterative random subset selection with trimmed squares
- **ROBPCA**: Deterministic MCD with outlyingness measure
- **Tukey's Bi-square**: Weight function for robust estimation
- **Circle Fitting**: Hyper (Kåsa), Pratt, and Taubin algebraic methods

## License

MIT License

## Author

Zhou Weihui (Englishname: Alexander), Student from South China University of Technology, Guangzhou, China.

## Citation

Nurunnabi, A., Sadahiro, Y., Lindenbergh, R., & Belton, D. (2019).
Robust cylinder fitting in laser scanning point cloud data.
Measurement, 138, 632–651.
https://doi.org/10.1016/j.measurement.2019.01.095

* This project is for academic research purposes. The core algorithm implementation follows the statistical principles of the original paper, with engineering-level extensions and optimizations targeting industrial inspection scenarios. Edited in haste — please reach out if you spot any errors or omissions. *