#include "robust_pca.h"
#include <cmath>
#include <algorithm>
#include <random>
#include <limits>
#include <Eigen/Eigenvalues>

// Helper function for chi-squared quantile (替代PCL函数)
double chiSqQuantile(double p, int df) {
    // 对于 df=2, p=0.975 的精确值
    if (df == 2 && std::abs(p - 0.975) < 0.001) {
        return 7.3778;
    }
    // Wilson-Hilferty 近似
    double z = 1.95996;  // 标准正态分布0.975分位数
    return df * std::pow(1 - 2.0/(9*df) + z * std::sqrt(2.0/(9*df)), 3);
}

RobustPCA::RobustPCA() {}
RobustPCA::~RobustPCA() {}

std::pair<Eigen::VectorXd, Eigen::MatrixXd> RobustPCA::detMCD(
    const Eigen::MatrixXd& data, double alpha) {
    
    int n = data.rows();
    int p = data.cols();
    int h = static_cast<int>(alpha * n) + 1;
    if (h > n) h = n;
    
    // 按范数排序
    std::vector<std::pair<double, int>> norms(n);
    for (int i = 0; i < n; ++i) {
        norms[i] = {data.row(i).norm(), i};
    }
    std::sort(norms.begin(), norms.end());
    
    std::vector<int> best_subset;
    double best_det = std::numeric_limits<double>::max();
    Eigen::VectorXd best_mean;
    Eigen::MatrixXd best_cov;
    
    int n_trials = std::min(10, n / h);
    for (int trial = 0; trial < n_trials; ++trial) {
        std::vector<int> subset(h);
        int start = trial * (n - h) / std::max(1, n_trials);
        for (int i = 0; i < h; ++i) {
            subset[i] = norms[start + i].second;
        }
        
        // 计算均值和协方差
        Eigen::VectorXd mean = Eigen::VectorXd::Zero(p);
        for (int idx : subset) {
            mean += data.row(idx);
        }
        mean /= h;
        
        Eigen::MatrixXd cov = Eigen::MatrixXd::Zero(p, p);
        for (int idx : subset) {
            Eigen::VectorXd centered = data.row(idx) - mean.transpose();
            cov += centered * centered.transpose();
        }
        cov /= (h - 1);
        cov += Eigen::MatrixXd::Identity(p, p) * 1e-6;
        
        double det = cov.determinant();
        
        if (det < best_det && det > 0) {
            best_det = det;
            best_mean = mean;
            best_cov = cov;
            best_subset = subset;
        }
    }
    
    // C-step 迭代
    for (int iter = 0; iter < 50; ++iter) {
        // 计算马氏距离
        Eigen::MatrixXd inv_cov = best_cov.inverse();
        std::vector<std::pair<double, int>> distances(n);
        for (int i = 0; i < n; ++i) {
            Eigen::VectorXd diff = data.row(i) - best_mean.transpose();
            double dist = std::sqrt(diff.transpose() * inv_cov * diff);
            distances[i] = {dist, i};
        }
        std::sort(distances.begin(), distances.end());
        
        std::vector<int> new_subset(h);
        for (int i = 0; i < h; ++i) {
            new_subset[i] = distances[i].second;
        }
        
        // 计算新子集的均值和协方差
        Eigen::VectorXd new_mean = Eigen::VectorXd::Zero(p);
        for (int idx : new_subset) {
            new_mean += data.row(idx);
        }
        new_mean /= h;
        
        Eigen::MatrixXd new_cov = Eigen::MatrixXd::Zero(p, p);
        for (int idx : new_subset) {
            Eigen::VectorXd centered = data.row(idx) - new_mean.transpose();
            new_cov += centered * centered.transpose();
        }
        new_cov /= (h - 1);
        new_cov += Eigen::MatrixXd::Identity(p, p) * 1e-6;
        
        double new_det = new_cov.determinant();
        
        if (std::abs(new_det - best_det) < 1e-12) {
            break;
        }
        
        best_det = new_det;
        best_mean = new_mean;
        best_cov = new_cov;
        best_subset = new_subset;
    }
    
    // 加权步骤
    Eigen::MatrixXd inv_cov = best_cov.inverse();
    std::vector<std::pair<double, int>> distances(n);
    for (int i = 0; i < n; ++i) {
        Eigen::VectorXd diff = data.row(i) - best_mean.transpose();
        double dist = std::sqrt(diff.transpose() * inv_cov * diff);
        distances[i] = {dist, i};
    }
    
    double chi2_quantile = std::sqrt(chiSqQuantile(0.975, 2));
    
    std::vector<int> final_indices;
    for (int i = 0; i < n; ++i) {
        if (distances[i].first <= chi2_quantile) {
            final_indices.push_back(distances[i].second);
        }
    }
    
    if (final_indices.size() < 3) {
        return {best_mean, best_cov};
    }
    
    // 最终估计
    Eigen::VectorXd final_mean = Eigen::VectorXd::Zero(p);
    for (int idx : final_indices) {
        final_mean += data.row(idx);
    }
    final_mean /= final_indices.size();
    
    Eigen::MatrixXd final_cov = Eigen::MatrixXd::Zero(p, p);
    for (int idx : final_indices) {
        Eigen::VectorXd centered = data.row(idx) - final_mean.transpose();
        final_cov += centered * centered.transpose();
    }
    final_cov /= (final_indices.size() - 1);
    final_cov += Eigen::MatrixXd::Identity(p, p) * 1e-6;
    
    return {final_mean, final_cov};
}

Eigen::VectorXd RobustPCA::computeOutlyingness(
    const Eigen::MatrixXd& data,
    const Eigen::VectorXd& mean,
    const Eigen::MatrixXd& covariance) {
    
    int n = data.rows();
    int p = data.cols();
    Eigen::VectorXd outlyingness = Eigen::VectorXd::Zero(n);
    
    std::random_device rd;
    std::mt19937 gen(rd());
    std::normal_distribution<> dist(0, 1);
    
    int n_directions = 250;
    
    for (int d = 0; d < n_directions; ++d) {
        Eigen::VectorXd v(p);
        for (int i = 0; i < p; ++i) {
            v(i) = dist(gen);
        }
        v.normalize();
        
        Eigen::VectorXd proj = data * v;
        double mean_proj = mean.dot(v);
        double std_proj = std::sqrt(v.transpose() * covariance * v);
        
        if (std_proj < 1e-10) continue;
        
        for (int i = 0; i < n; ++i) {
            double val = std::abs(proj(i) - mean_proj) / std_proj;
            if (val > outlyingness(i)) {
                outlyingness(i) = val;
            }
        }
    }
    
    return outlyingness;
}

std::tuple<Eigen::Vector3d, Eigen::Matrix3d, Eigen::Matrix3d> 
RobustPCA::computeDetRPCA(const Eigen::MatrixXd& data, double alpha) {
    
    int n = data.rows();
    int p = data.cols();
    
    // Step 1: DetMCD for robust location and scatter
    auto [robust_mean, robust_cov] = detMCD(data, alpha);
    
    // Step 2: Compute outlyingness
    Eigen::VectorXd outlyingness = computeOutlyingness(data, robust_mean, robust_cov);
    
    // Step 3: Select points with outlyingness below threshold
    double threshold = std::sqrt(chiSqQuantile(0.975, p));
    std::vector<int> selected_indices;
    for (int i = 0; i < n; ++i) {
        if (outlyingness(i) <= threshold) {
            selected_indices.push_back(i);
        }
    }
    
    if (selected_indices.size() < 3) {
        // Fallback: use all points
        for (int i = 0; i < n; ++i) selected_indices.push_back(i);
    }
    
    // Step 4: PCA on selected points
    Eigen::MatrixXd selected_data(selected_indices.size(), p);
    for (size_t i = 0; i < selected_indices.size(); ++i) {
        selected_data.row(i) = data.row(selected_indices[i]);
    }
    
    Eigen::VectorXd selected_mean = selected_data.colwise().mean();
    Eigen::MatrixXd centered = selected_data.rowwise() - selected_mean.transpose();
    Eigen::MatrixXd cov = (centered.adjoint() * centered) / (selected_data.rows() - 1);
    
    // Eigen decomposition
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver(cov);
    Eigen::VectorXd eigenvalues = solver.eigenvalues();
    Eigen::MatrixXd eigenvectors = solver.eigenvectors();
    
    // Order by descending eigenvalues
    std::vector<int> idx(p);
    for (int i = 0; i < p; ++i) idx[i] = i;
    std::sort(idx.begin(), idx.end(), [&](int a, int b) {
        return eigenvalues(a) > eigenvalues(b);
    });
    
    Eigen::MatrixXd ordered_eigenvectors(p, p);
    for (int i = 0; i < p; ++i) {
        ordered_eigenvectors.col(i) = eigenvectors.col(idx[i]);
    }
    
    return {robust_mean, cov, ordered_eigenvectors};
}
