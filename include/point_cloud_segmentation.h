#ifndef POINT_CLOUD_SEGMENTATION_H
#define POINT_CLOUD_SEGMENTATION_H

#include <pcl/point_types.h>
#include <pcl/point_cloud.h>
#include <vector>
#include <tuple>
#include <string>
#include "cylinder_fitter.h"   // ← 添加这一行

struct CylinderSegment {
    pcl::PointCloud<pcl::PointXYZ>::Ptr cloud;       // 原始点云（包含离群点）
    pcl::PointCloud<pcl::PointXYZ>::Ptr inlier_cloud; // 内点云（只包含圆柱表面的点）
    std::vector<int> indices;                         // 内点在原始云中的索引
    CylinderParameters params;
    int label;
};

class PointCloudSegmentation {
public:
    PointCloudSegmentation();
    ~PointCloudSegmentation();
    
    // Main segmentation pipeline
    std::vector<CylinderSegment> segmentCylinders(
        const pcl::PointCloud<pcl::PointXYZ>::Ptr& cloud,
        double ground_resolution = 0.2,
        double euclidean_threshold = 0.2,
        int k_neighbors = 50);
    
    // 保存分割结果到文件
    void saveSegmentationResults(const std::vector<CylinderSegment>& cylinders,
                                 const std::string& output_dir = "segmentation_results");
    
    // 保存单个圆柱面片
    void saveCylinderPatch(const CylinderSegment& cylinder, 
                           const std::string& filename);
    
    // Ground filtering
    pcl::PointCloud<pcl::PointXYZ>::Ptr filterGround(
        const pcl::PointCloud<pcl::PointXYZ>::Ptr& cloud,
        double cell_size = 0.2);
    
    // Extract linear features
    std::vector<pcl::PointCloud<pcl::PointXYZ>::Ptr> extractLinearFeatures(
        const pcl::PointCloud<pcl::PointXYZ>::Ptr& cloud,
        double geometric_index_threshold = 0.6,
        int k_neighbors = 50);
    
    // Euclidean clustering
    std::vector<pcl::PointCloud<pcl::PointXYZ>::Ptr> euclideanClustering(
        const pcl::PointCloud<pcl::PointXYZ>::Ptr& cloud,
        double cluster_tolerance = 0.2,
        int min_cluster_size = 50,
        int max_cluster_size = 100000);
    
    // Compute geometric index for linearity
    double computeGeometricIndex(const pcl::PointCloud<pcl::PointXYZ>::Ptr& cloud,
                                int k_neighbors = 50);
    
    // 提取圆柱内点
    pcl::PointCloud<pcl::PointXYZ>::Ptr extractInlierCloud(
        const pcl::PointCloud<pcl::PointXYZ>::Ptr& cloud,
        const CylinderParameters& params,
        double residual_threshold = 0.05);
    
private:
    // Remove statistical outliers
    pcl::PointCloud<pcl::PointXYZ>::Ptr removeStatisticalOutliers(
        const pcl::PointCloud<pcl::PointXYZ>::Ptr& cloud,
        int mean_k = 50,
        double std_dev_thresh = 1.0);
};

#endif // POINT_CLOUD_SEGMENTATION_H
