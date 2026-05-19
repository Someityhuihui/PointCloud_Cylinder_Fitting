#ifndef CYLINDER_FITTER_H
#define CYLINDER_FITTER_H

#include <pcl/point_types.h>
#include <pcl/point_cloud.h>
#include <Eigen/Dense>
#include <vector>
#include <tuple>

struct CylinderParameters {
    Eigen::Vector3d center;     // Cylinder center point on axis
    double radius;              // Cylinder radius
    double length;              // Cylinder length
    Eigen::Vector3d axis;       // Cylinder axis direction (unit vector)
    std::vector<int> inliers;   // Indices of inlier points
    double residuals_mean;      // Mean fitting residual
    double residuals_std;       // Standard deviation of residuals
};

class CylinderFitter {
public:
    CylinderFitter();
    ~CylinderFitter();

    // Main fitting functions
    CylinderParameters fitRLTS(const pcl::PointCloud<pcl::PointXYZ>::Ptr& cloud,
                               double outlier_ratio = 0.5,
                               double probability = 0.999);
    
    CylinderParameters fitWRLTS(const pcl::PointCloud<pcl::PointXYZ>::Ptr& cloud,
                                double outlier_ratio = 0.5,
                                double probability = 0.999);

    // For cylinders with different radii at ends
    std::pair<CylinderParameters, CylinderParameters> fitTaperedCylinder(
        const pcl::PointCloud<pcl::PointXYZ>::Ptr& cloud);

private:
    // Robust PCA using DetMCD with outlyingness (ROBPCA)
    Eigen::Matrix3d robustPCA(const pcl::PointCloud<pcl::PointXYZ>::Ptr& cloud,
                              Eigen::Vector3d& robust_mean,
                              Eigen::Vector3d& axis,
                              Eigen::Vector3d& pc2,
                              Eigen::Vector3d& pc3);
    
    // Compute outlyingness (论文 Eq. 2)
    Eigen::VectorXd computeOutlyingness(const Eigen::MatrixXd& X,
                                        const Eigen::VectorXd& mu,
                                        const Eigen::MatrixXd& S);
    
    // DetMCD algorithm (Deterministic Minimum Covariance Determinant)
    std::pair<Eigen::Vector3d, Eigen::Matrix3d> detMCD(
        const Eigen::MatrixXd& data, double alpha = 0.5);
    
    // C-step for MCD
    std::pair<Eigen::VectorXd, Eigen::MatrixXd> cStep(
        const Eigen::MatrixXd& data, const std::vector<int>& subset);
    
    // Mahalanobis distance
    Eigen::VectorXd mahalanobisDistance(
        const Eigen::MatrixXd& data,
        const Eigen::VectorXd& mean,
        const Eigen::MatrixXd& covariance);
    
    // Robust circle fitting using RLTS (论文 Eq. 9-11)
    std::tuple<Eigen::Vector2d, double, std::vector<int>> fitCircleRLTS(
        const Eigen::MatrixXd& points_2d,
        int h0 = 3,
        double outlier_ratio = 0.5,
        double probability = 0.999);
    
    // Robust circle fitting using WRLTS with Tukey's bi-square (论文 Eq. 12-13)
    std::tuple<Eigen::Vector2d, double, std::vector<int>> fitCircleWRLTS(
        const Eigen::MatrixXd& points_2d,
        int h0 = 3,
        double outlier_ratio = 0.5,
        double probability = 0.999);
    
    // Hyper circle fitting algorithm (Algebraic fit)
    std::pair<Eigen::Vector2d, double> hyperCircleFit(const Eigen::MatrixXd& points);
    
    // Calculate residuals between points and cylinder model
    std::vector<double> calculateResiduals(const pcl::PointCloud<pcl::PointXYZ>::Ptr& cloud,
                                           const CylinderParameters& params);
    
    // Calculate circle residuals (2D)
    Eigen::VectorXd calculateCircleResiduals(const Eigen::MatrixXd& points_2d,
                                              const Eigen::Vector2d& center,
                                              double radius);
    
    // Check if point is inlier based on residual threshold
    std::vector<int> getInliers(const pcl::PointCloud<pcl::PointXYZ>::Ptr& cloud,
                                const CylinderParameters& params,
                                double residual_threshold);
    
    // Project 3D points to 2D plane spanned by PC2 and PC3
    Eigen::MatrixXd projectTo2D(const pcl::PointCloud<pcl::PointXYZ>::Ptr& cloud,
                                const Eigen::Vector3d& pc2,
                                const Eigen::Vector3d& pc3,
                                const Eigen::Vector3d& center);
    
    // Bi-square weighting function (Tukey's bi-square)
    Eigen::VectorXd biSquareWeights(const Eigen::VectorXd& residuals, double tuning = 4.685);
    
    // Calculate number of iterations needed (论文 Eq. 9)
    int computeIterations(double outlier_ratio, int h0, double probability);
    
private:
    double m_inlier_threshold;
    int m_max_iterations;

    std::pair<Eigen::Vector2d, double> prattFit(const Eigen::MatrixXd& points);
};

#endif // CYLINDER_FITTER_H
