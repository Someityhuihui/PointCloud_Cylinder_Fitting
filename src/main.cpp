#include <iostream>
#include <fstream>
#include <string>
#include <vector>
#include <chrono>
#include <pcl/io/pcd_io.h>
#include <pcl/io/ply_io.h>
#include <pcl/console/parse.h>
#include "cylinder_fitter.h"
#include "point_cloud_segmentation.h"

void printUsage(const char* program_name) {
    std::cout << "Usage: " << program_name << " [options] input_file" << std::endl;
    std::cout << "Options:" << std::endl;
    std::cout << "  -h, --help                 Show this help message" << std::endl;
    std::cout << "  -o, --output FILE         Output file for parameters (default: cylinders.txt)" << std::endl;
    std::cout << "  -d, --output_dir DIR      Output directory for point cloud patches (default: segmentation_results)" << std::endl;
    std::cout << "  -r, --radius_thresh TH    Radius threshold (default: 0.05)" << std::endl;
    std::cout << "  -l, --length_thresh TH    Length threshold (default: 0.1)" << std::endl;
    std::cout << "  -s, --segmentation        Perform automatic segmentation" << std::endl;
    std::cout << "  -m, --method METHOD       Fitting method: rlts, wrlts (default: wrlts)" << std::endl;
    std::cout << "  --save-full               Save full point clouds (including outliers)" << std::endl;
    std::cout << "  --save-inlier             Save inlier point clouds only (default)" << std::endl;
    std::cout << "  --save-both               Save both full and inlier point clouds" << std::endl;
    std::cout << "  --format FORMAT           Output format: pcd, ply (default: pcd)" << std::endl;
    std::cout << "  -v, --verbose             Verbose output" << std::endl;
}

void saveCylindersToFile(const std::vector<CylinderSegment>& cylinders, 
                         const std::string& filename) {
    std::ofstream file(filename);
    if (!file.is_open()) {
        std::cerr << "Error: Cannot open output file " << filename << std::endl;
        return;
    }
    
    file << "# Cylinder Fitting Results" << std::endl;
    file << "# Format: label x y z radius length axis_x axis_y axis_z num_points num_inliers" << std::endl;
    file << std::endl;
    
    for (const auto& cylinder : cylinders) {
        file << cylinder.label << " "
             << cylinder.params.center(0) << " "
             << cylinder.params.center(1) << " "
             << cylinder.params.center(2) << " "
             << cylinder.params.radius << " "
             << cylinder.params.length << " "
             << cylinder.params.axis(0) << " "
             << cylinder.params.axis(1) << " "
             << cylinder.params.axis(2) << " "
             << cylinder.cloud->size() << " "
             << (cylinder.inlier_cloud ? cylinder.inlier_cloud->size() : 0) << std::endl;
    }
    
    file.close();
    std::cout << "Parameters saved to " << filename << std::endl;
}

void saveCylinderMeshes(const std::vector<CylinderSegment>& cylinders,
                        const std::string& output_dir) {
    // Create output directory
    std::string cmd = "mkdir -p " + output_dir;
    #ifdef _WIN32
        int ret = system(cmd.c_str());
    #else
        int ret = system(cmd.c_str());
    #endif
        if (ret != 0) {
            std::cerr << "Warning: Command failed: " << cmd << std::endl;
        }
    
    for (const auto& cylinder : cylinders) {
        std::string filename = output_dir + "/cylinder_" + std::to_string(cylinder.label) + ".ply";
        
        // Generate cylinder mesh points
        const auto& params = cylinder.params;
        
        std::ofstream file(filename);
        if (!file.is_open()) continue;
        
        // Estimate number of points for mesh
        int n_rings = std::max(10, static_cast<int>(params.length * 20));
        int n_sectors = 36;
        int n_points = n_rings * n_sectors;
        
        file << "ply\nformat ascii 1.0\nelement vertex " << n_points << "\n";
        file << "property float x\nproperty float y\nproperty float z\n";
        file << "element face " << (n_rings - 1) * n_sectors * 2 << "\n";
        file << "property list uchar int vertex_indices\nend_header\n";
        
        // Generate vertices
        Eigen::Vector3d u, v;
        if (std::abs(params.axis(2)) < 0.9) {
            u = params.axis.cross(Eigen::Vector3d(0, 0, 1)).normalized();
        } else {
            u = params.axis.cross(Eigen::Vector3d(1, 0, 0)).normalized();
        }
        v = params.axis.cross(u).normalized();
        
        std::vector<Eigen::Vector3d> vertices;
        for (int i = 0; i < n_rings; ++i) {
            double t = static_cast<double>(i) / (n_rings - 1);
            double z = -params.length / 2 + t * params.length;
            Eigen::Vector3d center_on_axis = params.center + z * params.axis;
            
            for (int j = 0; j < n_sectors; ++j) {
                double angle = 2 * M_PI * j / n_sectors;
                Eigen::Vector3d point = center_on_axis + 
                    params.radius * (std::cos(angle) * u + std::sin(angle) * v);
                vertices.push_back(point);
                file << point(0) << " " << point(1) << " " << point(2) << "\n";
            }
        }
        
        // Generate faces
        for (int i = 0; i < n_rings - 1; ++i) {
            for (int j = 0; j < n_sectors; ++j) {
                int next_j = (j + 1) % n_sectors;
                int idx1 = i * n_sectors + j;
                int idx2 = i * n_sectors + next_j;
                int idx3 = (i + 1) * n_sectors + j;
                int idx4 = (i + 1) * n_sectors + next_j;
                
                file << "3 " << idx1 << " " << idx2 << " " << idx3 << "\n";
                file << "3 " << idx2 << " " << idx4 << " " << idx3 << "\n";
            }
        }
        
        file.close();
        std::cout << "Saved cylinder mesh to " << filename << std::endl;
    }
}

int main(int argc, char** argv) {
    // Parse command line arguments
    if (pcl::console::find_switch(argc, argv, "-h") ||
        pcl::console::find_switch(argc, argv, "--help")) {
        printUsage(argv[0]);
        return 0;
    }
    
    std::vector<int> filenames = pcl::console::parse_file_extension_argument(argc, argv, ".pcd");
    if (filenames.empty()) {
        filenames = pcl::console::parse_file_extension_argument(argc, argv, ".ply");
    }
    if (filenames.empty()) {
        std::cerr << "Error: No input file specified" << std::endl;
        printUsage(argv[0]);
        return 1;
    }
    
    std::string input_file = argv[filenames[0]];
    std::string output_file = "cylinders.txt";
    std::string output_dir = "segmentation_results";
    pcl::console::parse_argument(argc, argv, "-o", output_file);
    pcl::console::parse_argument(argc, argv, "-d", output_dir);
    
    std::string method = "wrlts";
    pcl::console::parse_argument(argc, argv, "-m", method);
    
    std::string output_format = "pcd";
    pcl::console::parse_argument(argc, argv, "--format", output_format);
    
    bool do_segmentation = pcl::console::find_switch(argc, argv, "-s");
    bool save_full = pcl::console::find_switch(argc, argv, "--save-full");
    bool save_inlier = pcl::console::find_switch(argc, argv, "--save-inlier");
    bool save_both = pcl::console::find_switch(argc, argv, "--save-both");
    bool verbose = pcl::console::find_switch(argc, argv, "-v");
    
    // Default: save inlier only
    if (!save_full && !save_both) {
        save_inlier = true;
    }
    
    // Load point cloud
    pcl::PointCloud<pcl::PointXYZ>::Ptr cloud(new pcl::PointCloud<pcl::PointXYZ>);
    
    std::string ext = input_file.substr(input_file.find_last_of(".") + 1);
    if (ext == "pcd") {
        if (pcl::io::loadPCDFile<pcl::PointXYZ>(input_file, *cloud) == -1) {
            std::cerr << "Error: Could not read PCD file " << input_file << std::endl;
            return -1;
        }
    } else if (ext == "ply") {
        if (pcl::io::loadPLYFile<pcl::PointXYZ>(input_file, *cloud) == -1) {
            std::cerr << "Error: Could not read PLY file " << input_file << std::endl;
            return -1;
        }
    } else {
        std::cerr << "Error: Unsupported file format. Use .pcd or .ply" << std::endl;
        return -1;
    }
    
    std::cout << "Loaded point cloud with " << cloud->size() << " points" << std::endl;
    std::cout << "Output format: " << output_format << std::endl;
    
    auto start_time = std::chrono::high_resolution_clock::now();
    
    std::vector<CylinderSegment> cylinders;
    
    if (do_segmentation) {
        // Automatic segmentation
        PointCloudSegmentation segmenter;
        cylinders = segmenter.segmentCylinders(cloud);
        
        // Save segmentation results (point cloud patches)
        segmenter.saveSegmentationResults(cylinders, output_dir);
    } else {
        // Direct fitting to entire cloud (assumes cloud contains a single cylinder)
        CylinderFitter fitter;
        CylinderParameters params;
        
        if (method == "rlts") {
            params = fitter.fitRLTS(cloud);
        } else {
            params = fitter.fitWRLTS(cloud);
        }
        
        CylinderSegment segment;
        segment.cloud = cloud;
        segment.params = params;
        segment.label = 0;
        
        // Extract inlier cloud
        PointCloudSegmentation segmenter;
        segment.inlier_cloud = segmenter.extractInlierCloud(cloud, params, 0.05);
        
        cylinders.push_back(segment);
        
        // Save point cloud patches
        std::string base_filename = output_dir + "/cylinder_0";
        segmenter.saveCylinderPatch(segment, base_filename + "." + output_format);
    }
    
    auto end_time = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end_time - start_time);
    
    std::cout << "\nFitting completed in " << duration.count() << " ms" << std::endl;
    
    // Save parameters to file
    saveCylindersToFile(cylinders, output_file);
    
    // Generate mesh visualizations
    saveCylinderMeshes(cylinders, output_dir + "/meshes");
    
    // Print summary
    std::cout << "\n=== Summary ===" << std::endl;
    for (const auto& cylinder : cylinders) {
        std::cout << "Cylinder " << cylinder.label << ":" << std::endl;
        std::cout << "  Center: (" << cylinder.params.center(0) << ", "
                  << cylinder.params.center(1) << ", " << cylinder.params.center(2) << ")" << std::endl;
        std::cout << "  Radius: " << cylinder.params.radius << " m ("
                  << cylinder.params.radius * 100 << " cm)" << std::endl;
        std::cout << "  Length: " << cylinder.params.length << " m" << std::endl;
        std::cout << "  Axis: (" << cylinder.params.axis(0) << ", "
                  << cylinder.params.axis(1) << ", " << cylinder.params.axis(2) << ")" << std::endl;
        std::cout << "  Points: " << cylinder.cloud->size() << std::endl;
        std::cout << "  Inliers: " << (cylinder.inlier_cloud ? cylinder.inlier_cloud->size() : 0) << std::endl;
        std::cout << "  Residuals (mean/std): " << cylinder.params.residuals_mean
                  << " / " << cylinder.params.residuals_std << std::endl;
        std::cout << std::endl;
    }
    
    std::cout << "\nOutput files:" << std::endl;
    std::cout << "  - Parameters: " << output_file << std::endl;
    std::cout << "  - Point clouds: " << output_dir << "/" << std::endl;
    std::cout << "  - Meshes: " << output_dir << "/meshes/" << std::endl;
    
    return 0;
}
