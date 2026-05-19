#ifndef ROBUST_PCA_H
#define ROBUST_PCA_H

#include <Eigen/Dense>
#include <vector>
#include <tuple>

class RobustPCA {
public:
    RobustPCA();
    ~RobustPCA();
    
    // DetMCD based robust PCA (ROBPCA from Hubert et al. 2005)
    static std::tuple<Eigen::Vector3d, Eigen::Matrix3d, Eigen::Matrix3d> 
    computeDetRPCA(const Eigen::MatrixXd& data, double alpha = 0.5);
    
private:
    // Deterministic MCD algorithm
    static std::pair<Eigen::VectorXd, Eigen::MatrixXd> detMCD(
        const Eigen::MatrixXd& data, double alpha);
    
    // Outlyingness measure (Eq. 2 in paper)
    static Eigen::VectorXd computeOutlyingness(
        const Eigen::MatrixXd& data,
        const Eigen::VectorXd& mean,
        const Eigen::MatrixXd& covariance);
};

#endif // ROBUST_PCA_H
