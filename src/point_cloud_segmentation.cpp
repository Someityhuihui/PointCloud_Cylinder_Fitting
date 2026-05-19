#include "point_cloud_segmentation.h"
#include "cylinder_fitter.h"
#include <pcl/filters/statistical_outlier_removal.h>
#include <pcl/filters/extract_indices.h>
#include <pcl/segmentation/extract_clusters.h>
#include <pcl/features/normal_3d.h>
#include <pcl/features/moment_invariants.h>
#include <pcl/kdtree/kdtree.h>
#include <pcl/common/common.h>
#include <pcl/io/pcd_io.h>
#include <pcl/io/ply_io.h>
#include <Eigen/Eigenvalues>
#include <iostream>
#include <fstream>
#include <filesystem>

namespace fs = std::filesystem;

PointCloudSegmentation::PointCloudSegmentation() {}
PointCloudSegmentation::~PointCloudSegmentation() {}

pcl::PointCloud<pcl::PointXYZ>::Ptr PointCloudSegmentation::removeStatisticalOutliers(
    const pcl::PointCloud<pcl::PointXYZ>::Ptr& cloud,
    int mean_k,
    double std_dev_thresh) {
    
    pcl::StatisticalOutlierRemoval<pcl::PointXYZ> sor;
    sor.setInputCloud(cloud);
    sor.setMeanK(mean_k);
    sor.setStddevMulThresh(std_dev_thresh);
    
    pcl::PointCloud<pcl::PointXYZ>::Ptr filtered(new pcl::PointCloud<pcl::PointXYZ>);
    sor.filter(*filtered);
    
    return filtered;
}

pcl::PointCloud<pcl::PointXYZ>::Ptr PointCloudSegmentation::filterGround(
    const pcl::PointCloud<pcl::PointXYZ>::Ptr& cloud,
    double cell_size) {
    
    pcl::PointCloud<pcl::PointXYZ>::Ptr non_ground(new pcl::PointCloud<pcl::PointXYZ>);
    
    if (cloud->empty()) return non_ground;
    
    double min_z = std::numeric_limits<double>::max();
    double max_z = std::numeric_limits<double>::lowest();
    
    for (const auto& point : cloud->points) {
        if (point.z < min_z) min_z = point.z;
        if (point.z > max_z) max_z = point.z;
    }
    
    double z_range = max_z - min_z;
    double ground_threshold = min_z + z_range * 0.1;
    
    for (const auto& point : cloud->points) {
        if (point.z > ground_threshold) {
            non_ground->push_back(point);
        }
    }
    
    return non_ground;
}

double PointCloudSegmentation::computeGeometricIndex(
    const pcl::PointCloud<pcl::PointXYZ>::Ptr& cloud,
    int k_neighbors) {
    
    if (cloud->size() < static_cast<size_t>(k_neighbors)) {
        return 0.0;
    }
    
    Eigen::MatrixXd points(cloud->size(), 3);
    for (size_t i = 0; i < cloud->size(); ++i) {
        points(i, 0) = cloud->points[i].x;
        points(i, 1) = cloud->points[i].y;
        points(i, 2) = cloud->points[i].z;
    }
    
    Eigen::Vector3d mean = points.colwise().mean();
    Eigen::MatrixXd centered = points.rowwise() - mean.transpose();
    
    Eigen::Matrix3d cov = (centered.adjoint() * centered) / (points.rows() - 1);
    
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver(cov);
    Eigen::Vector3d eigenvalues = solver.eigenvalues();
    
    std::sort(eigenvalues.data(), eigenvalues.data() + eigenvalues.size(), std::greater<double>());
    
    if (eigenvalues(0) < 1e-10) return 0.0;
    
    double linearity = (eigenvalues(0) - eigenvalues(1)) / eigenvalues(0);
    
    return linearity;
}

std::vector<pcl::PointCloud<pcl::PointXYZ>::Ptr> PointCloudSegmentation::extractLinearFeatures(
    const pcl::PointCloud<pcl::PointXYZ>::Ptr& cloud,
    double geometric_index_threshold,
    int k_neighbors) {
    
    std::vector<pcl::PointCloud<pcl::PointXYZ>::Ptr> linear_clusters;
    
    if (cloud->empty()) return linear_clusters;
    
    pcl::KdTreeFLANN<pcl::PointXYZ> kdtree;
    kdtree.setInputCloud(cloud);
    
    std::vector<bool> is_linear(cloud->size(), false);
    
    for (int i = 0; i < static_cast<int>(cloud->size()); ++i) {
        std::vector<int> indices(k_neighbors);
        std::vector<float> distances(k_neighbors);
        
        if (kdtree.nearestKSearch(cloud->points[i], k_neighbors, indices, distances) > 0) {
            pcl::PointCloud<pcl::PointXYZ>::Ptr neighborhood(new pcl::PointCloud<pcl::PointXYZ>);
            for (int idx : indices) {
                neighborhood->push_back(cloud->points[idx]);
            }
            
            double gi = computeGeometricIndex(neighborhood, k_neighbors);
            if (gi > geometric_index_threshold) {
                is_linear[i] = true;
            }
        }
    }
    
    pcl::PointCloud<pcl::PointXYZ>::Ptr linear_points(new pcl::PointCloud<pcl::PointXYZ>);
    for (size_t i = 0; i < cloud->size(); ++i) {
        if (is_linear[i]) {
            linear_points->push_back(cloud->points[i]);
        }
    }
    
    if (!linear_points->empty()) {
        linear_clusters = euclideanClustering(linear_points, 0.2, 20, 100000);
    }
    
    return linear_clusters;
}

std::vector<pcl::PointCloud<pcl::PointXYZ>::Ptr> PointCloudSegmentation::euclideanClustering(
    const pcl::PointCloud<pcl::PointXYZ>::Ptr& cloud,
    double cluster_tolerance,
    int min_cluster_size,
    int max_cluster_size) {
    
    std::vector<pcl::PointCloud<pcl::PointXYZ>::Ptr> clusters;
    
    if (cloud->empty()) return clusters;
    
    pcl::search::KdTree<pcl::PointXYZ>::Ptr tree(new pcl::search::KdTree<pcl::PointXYZ>);
    tree->setInputCloud(cloud);
    
    std::vector<pcl::PointIndices> cluster_indices;
    pcl::EuclideanClusterExtraction<pcl::PointXYZ> ec;
    ec.setClusterTolerance(cluster_tolerance);
    ec.setMinClusterSize(min_cluster_size);
    ec.setMaxClusterSize(max_cluster_size);
    ec.setSearchMethod(tree);
    ec.setInputCloud(cloud);
    ec.extract(cluster_indices);
    
    for (const auto& indices : cluster_indices) {
        pcl::PointCloud<pcl::PointXYZ>::Ptr cluster(new pcl::PointCloud<pcl::PointXYZ>);
        for (int idx : indices.indices) {
            cluster->push_back(cloud->points[idx]);
        }
        cluster->width = cluster->points.size();
        cluster->height = 1;
        cluster->is_dense = true;
        clusters.push_back(cluster);
    }
    
    return clusters;
}

pcl::PointCloud<pcl::PointXYZ>::Ptr PointCloudSegmentation::extractInlierCloud(
    const pcl::PointCloud<pcl::PointXYZ>::Ptr& cloud,
    const CylinderParameters& params,
    double residual_threshold) {
    
    pcl::PointCloud<pcl::PointXYZ>::Ptr inlier_cloud(new pcl::PointCloud<pcl::PointXYZ>);
    
    for (size_t i = 0; i < cloud->size(); ++i) {
        const auto& point = cloud->points[i];
        Eigen::Vector3d pt(point.x, point.y, point.z);
        Eigen::Vector3d to_pt = pt - params.center;
        
        double along_axis = to_pt.dot(params.axis);
        Eigen::Vector3d radial_vec = to_pt - along_axis * params.axis;
        double radial_dist = radial_vec.norm();
        
        double residual = std::abs(radial_dist - params.radius);
        
        if (residual <= residual_threshold) {
            inlier_cloud->push_back(point);
        }
    }
    
    inlier_cloud->width = inlier_cloud->points.size();
    inlier_cloud->height = 1;
    inlier_cloud->is_dense = true;
    
    return inlier_cloud;
}

// ============================================================
// 手动保存函数 - 完全绕过 PCL IO
// ============================================================
static bool writePCD_ASCII(const std::string& filename, const pcl::PointCloud<pcl::PointXYZ>::Ptr& cloud) {
    if (!cloud || cloud->empty()) return false;
    std::ofstream fs(filename);
    if (!fs.is_open()) {
        std::cerr << "  [ManualPCD] Cannot open " << filename << std::endl;
        return false;
    }
    
    size_t n = cloud->points.size();
    fs << "# .PCD v.7 - Point Cloud Data file format\n";
    fs << "VERSION .7\n";
    fs << "FIELDS x y z\n";
    fs << "SIZE 4 4 4\n";
    fs << "TYPE F F F\n";
    fs << "COUNT 1 1 1\n";
    fs << "WIDTH " << n << "\n";
    fs << "HEIGHT 1\n";
    fs << "VIEWPOINT 0 0 0 1 0 0 0\n";
    fs << "POINTS " << n << "\n";
    fs << "DATA ascii\n";
    for (const auto& pt : cloud->points) {
        fs << pt.x << " " << pt.y << " " << pt.z << "\n";
    }
    bool ok = fs.good();
    fs.close();
    return ok;
}

static bool writePLY_ASCII(const std::string& filename, const pcl::PointCloud<pcl::PointXYZ>::Ptr& cloud) {
    if (!cloud || cloud->empty()) return false;
    std::ofstream fs(filename);
    if (!fs.is_open()) {
        std::cerr << "  [ManualPLY] Cannot open " << filename << std::endl;
        return false;
    }
    
    fs << "ply\nformat ascii 1.0\nelement vertex " << cloud->points.size() << "\n";
    fs << "property float x\nproperty float y\nproperty float z\nend_header\n";
    for (const auto& pt : cloud->points) {
        fs << pt.x << " " << pt.y << " " << pt.z << "\n";
    }
    bool ok = fs.good();
    fs.close();
    return ok;
}

// ============================================================
// saveCylinderPatch - 使用手动保存
// ============================================================
void PointCloudSegmentation::saveCylinderPatch(const CylinderSegment& cylinder,
                                                const std::string& filename) {
    fs::path p(filename);
    if (p.has_parent_path()) {
        fs::create_directories(p.parent_path());
    }

    if (cylinder.cloud && !cylinder.cloud->empty()) {
        std::string full_filename = filename;
        size_t dot_pos = full_filename.find_last_of('.');
        if (dot_pos != std::string::npos) {
            full_filename.insert(dot_pos, "_full");
        } else {
            full_filename += "_full";
        }

        bool ok = false;
        if (full_filename.find(".pcd") != std::string::npos) {
            ok = writePCD_ASCII(full_filename, cylinder.cloud);
        } else if (full_filename.find(".ply") != std::string::npos) {
            ok = writePLY_ASCII(full_filename, cylinder.cloud);
        } else {
            ok = writePCD_ASCII(full_filename + ".pcd", cylinder.cloud);
        }
        
        if (ok) {
            std::cout << "  Saved full patch to: " << full_filename << std::endl;
        } else {
            std::cerr << "  Error saving full patch: " << full_filename << std::endl;
        }
    }

    if (cylinder.inlier_cloud && !cylinder.inlier_cloud->empty()) {
        std::string inlier_filename = filename;
        size_t dot_pos = inlier_filename.find_last_of('.');
        if (dot_pos != std::string::npos) {
            inlier_filename.insert(dot_pos, "_inlier");
        } else {
            inlier_filename += "_inlier";
        }

        bool ok = false;
        if (inlier_filename.find(".pcd") != std::string::npos) {
            ok = writePCD_ASCII(inlier_filename, cylinder.inlier_cloud);
        } else if (inlier_filename.find(".ply") != std::string::npos) {
            ok = writePLY_ASCII(inlier_filename, cylinder.inlier_cloud);
        } else {
            ok = writePCD_ASCII(inlier_filename + ".pcd", cylinder.inlier_cloud);
        }
        
        if (ok) {
            std::cout << "  Saved inlier patch to: " << inlier_filename << std::endl;
        } else {
            std::cerr << "  Error saving inlier patch: " << inlier_filename << std::endl;
        }
    } else {
        std::cout << "  No inlier cloud to save for this cylinder" << std::endl;
    }
}

// ============================================================
// saveSegmentationResults - 完全按照用户提供的修复方案
// ============================================================
void PointCloudSegmentation::saveSegmentationResults(const std::vector<CylinderSegment>& cylinders,
                                                      const std::string& output_dir) {
    // 创建目录
    try {
        fs::create_directories(output_dir);
    } catch (const std::exception& e) {
        std::cerr << "  Warning: Failed to create directory " << output_dir << ": " << e.what() << std::endl;
        return;
    }

    if (cylinders.empty()) {
        std::cout << "  No cylinders to save" << std::endl;
        return;
    }

    for (const auto& cylinder : cylinders) {
        if (!cylinder.cloud || cylinder.cloud->empty()) {
            std::cerr << "  Warning: Cylinder " << cylinder.label << " has no cloud, skipping" << std::endl;
            continue;
        }

        std::string base_filename = output_dir + "/cylinder_" + std::to_string(cylinder.label);
        
        // 保存完整点云
        if (cylinder.cloud && !cylinder.cloud->empty()) {
            std::string full_filename = base_filename + "_full.pcd";
            try {
                // 确保点云有正确的 header
                pcl::PointCloud<pcl::PointXYZ> cloud_copy = *cylinder.cloud;
                cloud_copy.width = cloud_copy.points.size();
                cloud_copy.height = 1;
                cloud_copy.is_dense = true;
                pcl::io::savePCDFileBinary(full_filename, cloud_copy);
                std::cout << "  Saved full patch to: " << full_filename << std::endl;
            } catch (const std::exception& e) {
                std::cerr << "  Error saving full patch: " << e.what() << std::endl;
            }
        }

        // 保存内点云
        if (cylinder.inlier_cloud && !cylinder.inlier_cloud->empty()) {
            std::string inlier_filename = base_filename + "_inlier.pcd";
            try {
                pcl::PointCloud<pcl::PointXYZ> inlier_copy = *cylinder.inlier_cloud;
                inlier_copy.width = inlier_copy.points.size();
                inlier_copy.height = 1;
                inlier_copy.is_dense = true;
                pcl::io::savePCDFileBinary(inlier_filename, inlier_copy);
                std::cout << "  Saved inlier patch to: " << inlier_filename << std::endl;
            } catch (const std::exception& e) {
                std::cerr << "  Error saving inlier patch: " << e.what() << std::endl;
            }
        }
    }

    // 保存汇总文件
    std::string summary_file = output_dir + "/segmentation_summary.txt";
    std::ofstream summary(summary_file);
    if (summary.is_open()) {
        summary << "# Cylinder Segmentation Summary" << std::endl;
        summary << "# Format: label num_points num_inliers radius(m) length(m)" << std::endl;
        for (const auto& cylinder : cylinders) {
            size_t num_inliers = (cylinder.inlier_cloud) ? cylinder.inlier_cloud->size() : 0;
            summary << cylinder.label << " "
                    << ((cylinder.cloud) ? cylinder.cloud->size() : 0) << " "
                    << num_inliers << " "
                    << cylinder.params.radius << " "
                    << cylinder.params.length << std::endl;
        }
        summary.close();
        std::cout << "Saved segmentation summary to: " << summary_file << std::endl;
    }

    // 保存所有内点合并文件
    pcl::PointCloud<pcl::PointXYZ> all_inliers;
    for (const auto& cylinder : cylinders) {
        if (cylinder.inlier_cloud && !cylinder.inlier_cloud->empty()) {
            all_inliers += *cylinder.inlier_cloud;
        }
    }

    if (!all_inliers.empty()) {
        all_inliers.width = all_inliers.points.size();
        all_inliers.height = 1;
        all_inliers.is_dense = true;
        std::string all_inliers_file = output_dir + "/all_inliers.pcd";
        pcl::io::savePCDFileBinary(all_inliers_file, all_inliers);
        std::cout << "Saved all inliers to: " << all_inliers_file << std::endl;
    }
}

// ============================================================
// segmentCylinders - 完全按照用户提供的修复方案
// ============================================================
std::vector<CylinderSegment> PointCloudSegmentation::segmentCylinders(
    const pcl::PointCloud<pcl::PointXYZ>::Ptr& cloud,
    double ground_resolution, double euclidean_threshold, int k_neighbors) {

    std::vector<CylinderSegment> cylinders;

    std::cout << "=== Point Cloud Segmentation Pipeline ===" << std::endl;
    std::cout << "Step 1: Removing statistical outliers..." << std::endl;
    pcl::PointCloud<pcl::PointXYZ>::Ptr filtered = removeStatisticalOutliers(cloud, 50, 1.0);
    std::cout << "  Removed " << (cloud->size() - filtered->size()) << " outliers" << std::endl;

    std::cout << "Step 2: Filtering ground points..." << std::endl;
    pcl::PointCloud<pcl::PointXYZ>::Ptr non_ground = filterGround(filtered, ground_resolution);
    
    size_t ground_removed = filtered->size() - non_ground->size();
    if (ground_removed > filtered->size() / 2) {
        std::cout << "  Ground filter removed too many points, skipping" << std::endl;
        non_ground = filtered;
    }
    std::cout << "  Removed " << (filtered->size() - non_ground->size()) << " ground points" << std::endl;

    std::cout << "Step 3: Extracting linear features..." << std::endl;
    std::vector<pcl::PointCloud<pcl::PointXYZ>::Ptr> linear_features = 
        extractLinearFeatures(non_ground, 0.6, k_neighbors);
    std::cout << "  Found " << linear_features.size() << " linear features" << std::endl;

    std::cout << "Step 4: Fitting cylinders..." << std::endl;
    CylinderFitter fitter;

    int label = 0;
    for (const auto& feature : linear_features) {
        if (!feature || feature->size() < 50) {
            std::cout << "  Feature " << label << ": too small, skipping" << std::endl;
            continue;
        }

        CylinderSegment segment;
        segment.cloud = feature;
        segment.label = label;

        segment.params = fitter.fitRLTS(feature);

        pcl::PointXYZ min_pt, max_pt;
        pcl::getMinMax3D(*feature, min_pt, max_pt);
        double max_span = std::max({max_pt.x - min_pt.x, max_pt.y - min_pt.y, max_pt.z - min_pt.z});
        
        bool fit_ok = (segment.params.radius > max_span * 1e-4 && 
                       segment.params.radius < max_span * 5.0 &&
                       segment.params.length > max_span * 1e-2 && 
                       segment.params.length < max_span * 10.0);

        if (fit_ok) {
            CylinderParameters refined = fitter.fitWRLTS(feature);
            if (refined.radius > max_span * 1e-4 && refined.radius < max_span * 5.0) {
                segment.params = refined;
            }

            double residual_threshold = 0.05;
            segment.inlier_cloud = extractInlierCloud(feature, segment.params, residual_threshold);

            // 确保 inlier_cloud 不为空（即使没有内点，也创建空点云）
            if (!segment.inlier_cloud) {
                segment.inlier_cloud.reset(new pcl::PointCloud<pcl::PointXYZ>);
            }
            
            // 确保点云有正确的 header
            if (segment.inlier_cloud->empty()) {
                std::cout << "  Warning: No inliers found for cylinder " << label << std::endl;
            } else {
                segment.inlier_cloud->width = segment.inlier_cloud->points.size();
                segment.inlier_cloud->height = 1;
                segment.inlier_cloud->is_dense = true;
            }

            cylinders.push_back(segment);
            std::cout << "  Cylinder " << label 
                      << ": radius=" << segment.params.radius * 100 << "cm"
                      << ", length=" << segment.params.length << "m"
                      << ", inliers=" << segment.inlier_cloud->size() << "/" << feature->size()
                      << std::endl;
        } else {
            std::cout << "  Feature " << label << ": fit failed (radius=" 
                      << segment.params.radius << ", length=" << segment.params.length << ")" << std::endl;
        }

        label++;
    }

    std::cout << "Total cylinders found: " << cylinders.size() << std::endl;
    return cylinders;
}
