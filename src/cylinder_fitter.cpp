// cylinder_fitter.cpp - 修复版 v3
// 修复内容：
// 1. robustPCA 轴线方向：选择两个最接近特征值平面的法向作为轴线（支持短粗管/圆盘）
// 2. fitRLTS/fitWRLTS：沿轴线方向投影计算长度和中心（替代硬编码Z轴）
// 3. 空 inliers 保护

#include "cylinder_fitter.h"
#include <cmath>
#include <algorithm>
#include <random>
#include <limits>
#include <iostream>
#include <Eigen/Geometry>

// ============================================================
// Helper: chi-squared quantile
// ============================================================
double chiSquaredQuantile(double p, int df) {
    if (df == 2 && std::abs(p - 0.975) < 0.001) return 7.3778;
    double z = 1.95996;
    return df * pow(1 - 2.0/(9*df) + z * sqrt(2.0/(9*df)), 3);
}

CylinderFitter::CylinderFitter() 
    : m_inlier_threshold(0.05), m_max_iterations(1000) {}

CylinderFitter::~CylinderFitter() {}

// ============================================================
// hyperCircleFit - 增强数值稳定性
// ============================================================
std::pair<Eigen::Vector2d, double> CylinderFitter::hyperCircleFit(const Eigen::MatrixXd& points) {
    int n = points.rows();
    if (n < 3) {
        std::cerr << "  hyperCircleFit: need at least 3 points, got " << n << std::endl;
        return {Eigen::Vector2d::Zero(), 0.0};
    }

    double min_x = points.col(0).minCoeff();
    double max_x = points.col(0).maxCoeff();
    double min_y = points.col(1).minCoeff();
    double max_y = points.col(1).maxCoeff();
    double span_x = max_x - min_x;
    double span_y = max_y - min_y;
    double span = std::max(span_x, span_y);

    if (span_x < 1e-6 || span_y < 1e-6) {
        std::cerr << "  hyperCircleFit: data too flat (span_x=" << span_x 
                  << ", span_y=" << span_y << "), using Pratt" << std::endl;
        return prattFit(points);
    }

    double meanX = points.col(0).mean();
    double meanY = points.col(1).mean();

    double Mxx = 0, Myy = 0, Mxy = 0, Mxz = 0, Myz = 0, Mzz = 0;
    for (int i = 0; i < n; ++i) {
        double Xi = points(i, 0) - meanX;
        double Yi = points(i, 1) - meanY;
        double Zi = Xi*Xi + Yi*Yi;
        Mxy += Xi*Yi;
        Mxx += Xi*Xi;
        Myy += Yi*Yi;
        Mxz += Xi*Zi;
        Myz += Yi*Zi;
        Mzz += Zi*Zi;
    }
    Mxx /= n; Myy /= n; Mxy /= n; Mxz /= n; Myz /= n; Mzz /= n;

    double Cov_xy = Mxx*Myy - Mxy*Mxy;
    if (std::abs(Cov_xy) < 1e-15) {
        std::cerr << "  hyperCircleFit: Cov_xy too small (" << Cov_xy << "), using Pratt" << std::endl;
        return prattFit(points);
    }

    double Mz = Mxx + Myy;
    double Var_z = Mzz - Mz*Mz;

    double A2 = 4*Cov_xy - 3*Mz*Mz - Mzz;
    double A1 = Var_z*Mz + 4*Cov_xy*Mz - Mxz*Mxz - Myz*Myz;
    double A0 = Mxz*(Mxz*Myy - Myz*Mxy) + Myz*(Myz*Mxx - Mxz*Mxy) - Var_z*Cov_xy;
    double A22 = A2 + A2;

    double x = 0.0, y = A0;
    const int IterMAX = 99;
    for (int iter = 0; iter < IterMAX; ++iter) {
        double Dy = A1 + x*(A22 + 16.0*x*x);
        if (std::abs(Dy) < 1e-15) break;
        double xnew = x - y/Dy;
        if ((xnew == x) || !std::isfinite(xnew)) break;
        double ynew = A0 + xnew*(A1 + xnew*(A2 + 4.0*xnew*xnew));
        if (std::abs(ynew) >= std::abs(y)) break;
        x = xnew; y = ynew;
    }

    double DET = x*x - x*Mz + Cov_xy;

    if (std::abs(DET) < 1e-12 || !std::isfinite(DET)) {
        std::cerr << "  hyperCircleFit: DET=" << DET << " (too small or invalid), using Pratt" << std::endl;
        return prattFit(points);
    }

    double Xcenter = (Mxz*(Myy - x) - Myz*Mxy) / DET / 2.0;
    double Ycenter = (Myz*(Mxx - x) - Mxz*Mxy) / DET / 2.0;

    double centerX = Xcenter + meanX;
    double centerY = Ycenter + meanY;
    double radius_sq = Xcenter*Xcenter + Ycenter*Ycenter + Mz - x - x;

    if (radius_sq <= 0 || !std::isfinite(radius_sq)) {
        std::cerr << "  hyperCircleFit: radius_sq=" << radius_sq << " invalid, using Pratt" << std::endl;
        return prattFit(points);
    }
    double radius = std::sqrt(radius_sq);

    if (radius > 100 * span || radius < 1e-6 || std::isnan(radius) || std::isinf(radius)) {
        std::cerr << "  hyperCircleFit: radius=" << radius << " unreasonable (span=" << span 
                  << "), using Pratt" << std::endl;
        return prattFit(points);
    }

    return {Eigen::Vector2d(centerX, centerY), radius};
}

// ============================================================
// Pratt Fit (fallback)
// ============================================================
std::pair<Eigen::Vector2d, double> CylinderFitter::prattFit(const Eigen::MatrixXd& points) {
    int n = points.rows();
    if (n < 3) return {Eigen::Vector2d::Zero(), 0.0};

    Eigen::Vector2d centroid = points.colwise().mean();
    Eigen::MatrixXd centered = points.rowwise() - centroid.transpose();

    double span = centered.cwiseAbs().maxCoeff();
    if (span < 1e-10) return {centroid, 0.01};

    centered /= span;

    Eigen::MatrixXd Z(n, 3);
    for (int i = 0; i < n; ++i) {
        Z(i, 0) = centered(i, 0);
        Z(i, 1) = centered(i, 1);
        Z(i, 2) = 1.0;
    }

    Eigen::VectorXd w(n);
    for (int i = 0; i < n; ++i) {
        w(i) = centered(i, 0)*centered(i, 0) + centered(i, 1)*centered(i, 1);
    }

    Eigen::JacobiSVD<Eigen::MatrixXd> svd(Z, Eigen::ComputeThinU | Eigen::ComputeThinV);
    Eigen::VectorXd solution = svd.solve(w);

    double B = solution(0), C = solution(1), D = solution(2);

    Eigen::Vector2d center_centered(-B/2, -C/2);
    double r2 = center_centered.squaredNorm() - D;

    center_centered *= span;
    double radius = std::sqrt(std::max(0.0, r2)) * span;

    return {centroid + center_centered, radius};
}

// ============================================================
// RLTS
// ============================================================
std::tuple<Eigen::Vector2d, double, std::vector<int>> CylinderFitter::fitCircleRLTS(
    const Eigen::MatrixXd& points_2d, int h0, double outlier_ratio, double probability) {

    int n = points_2d.rows();
    if (n < 3) {
        std::cerr << "  Error: Not enough points for circle fitting (n=" << n << ")" << std::endl;
        return {Eigen::Vector2d::Zero(), 0.0, std::vector<int>()};
    }

    int h = static_cast<int>((1 - outlier_ratio) * n);
    if (h < 3) h = n;
    if (h > n) h = n;
    if (h0 < 3) h0 = std::min(3, n);

    int I_n = computeIterations(outlier_ratio, h0, probability);
    std::cout << "    RLTS: n=" << n << ", h=" << h << ", I_n=" << I_n << std::endl;

    double min_x = points_2d.col(0).minCoeff();
    double max_x = points_2d.col(0).maxCoeff();
    double min_y = points_2d.col(1).minCoeff();
    double max_y = points_2d.col(1).maxCoeff();
    double data_span = std::max(max_x - min_x, max_y - min_y);
    double min_reasonable_radius = data_span * 0.01;
    double max_reasonable_radius = data_span * 10.0;

    double best_sum_sq = std::numeric_limits<double>::max();
    Eigen::Vector2d best_center = Eigen::Vector2d::Zero();
    double best_radius = 0;
    std::vector<int> best_inliers;

    std::random_device rd;
    std::mt19937 gen(rd());

    int successful_fits = 0;

    for (int iter = 0; iter < I_n; ++iter) {
        std::vector<int> subset_indices;
        std::uniform_int_distribution<> dis(0, n - 1);

        while (subset_indices.size() < static_cast<size_t>(h0)) {
            int idx = dis(gen);
            if (std::find(subset_indices.begin(), subset_indices.end(), idx) == subset_indices.end()) {
                subset_indices.push_back(idx);
            }
        }

        Eigen::MatrixXd subset(h0, 2);
        for (int i = 0; i < h0; ++i) {
            subset.row(i) = points_2d.row(subset_indices[i]);
        }

        Eigen::FullPivLU<Eigen::MatrixXd> lu(subset);
        int rank = lu.rank();
        int attempts = 0;
        while (rank < 2 && attempts < 10 && subset_indices.size() < static_cast<size_t>(n)) {
            int idx = dis(gen);
            if (std::find(subset_indices.begin(), subset_indices.end(), idx) == subset_indices.end()) {
                subset_indices.push_back(idx);
                subset.resize(subset_indices.size(), 2);
                subset.row(subset_indices.size() - 1) = points_2d.row(idx);
                Eigen::FullPivLU<Eigen::MatrixXd> lu2(subset);
                rank = lu2.rank();
            }
            attempts++;
        }
        if (rank < 2) continue;

        auto [center, radius] = hyperCircleFit(subset);

        if (radius < min_reasonable_radius || radius > max_reasonable_radius 
            || std::isnan(radius) || std::isinf(radius)) {
            continue;
        }

        successful_fits++;

        Eigen::VectorXd residuals = calculateCircleResiduals(points_2d, center, radius);

        std::vector<std::pair<double, int>> sq_residuals(n);
        for (int i = 0; i < n; ++i) {
            sq_residuals[i] = {residuals(i)*residuals(i), i};
        }
        std::sort(sq_residuals.begin(), sq_residuals.end());

        std::vector<int> h_indices(h);
        Eigen::MatrixXd h_points(h, 2);
        for (int i = 0; i < h; ++i) {
            h_indices[i] = sq_residuals[i].second;
            h_points.row(i) = points_2d.row(h_indices[i]);
        }

        auto [new_center, new_radius] = hyperCircleFit(h_points);

        if (new_radius < min_reasonable_radius || new_radius > max_reasonable_radius
            || std::isnan(new_radius) || std::isinf(new_radius)) {
            continue;
        }

        Eigen::VectorXd new_residuals = calculateCircleResiduals(points_2d, new_center, new_radius);

        double new_sum_sq = 0;
        for (int i = 0; i < h; ++i) {
            int idx = h_indices[i];
            new_sum_sq += new_residuals(idx) * new_residuals(idx);
        }

        if (new_sum_sq < best_sum_sq) {
            best_sum_sq = new_sum_sq;
            best_center = new_center;
            best_radius = new_radius;
            best_inliers = h_indices;
        }
    }

    std::cout << "    RLTS: " << successful_fits << " successful fits, best radius=" << best_radius << std::endl;

    if (best_radius < min_reasonable_radius || best_radius > max_reasonable_radius) {
        std::cout << "    RLTS: Using fallback (all points)" << std::endl;
        auto [c, r] = hyperCircleFit(points_2d);
        if (r >= min_reasonable_radius && r <= max_reasonable_radius) {
            best_center = c;
            best_radius = r;
            best_inliers.clear();
            Eigen::VectorXd res = calculateCircleResiduals(points_2d, c, r);
            for (int i = 0; i < n; ++i) {
                if (std::abs(res(i)) < data_span * 0.1) best_inliers.push_back(i);
            }
        }
    }

    return {best_center, best_radius, best_inliers};
}

// ============================================================
// WRLTS
// ============================================================
std::tuple<Eigen::Vector2d, double, std::vector<int>> CylinderFitter::fitCircleWRLTS(
    const Eigen::MatrixXd& points_2d, int h0, double epsilon, double probability) {

    int n = points_2d.rows();
    if (n < 3) {
        return {Eigen::Vector2d::Zero(), 0.0, std::vector<int>()};
    }

    std::cout << "  WRLTS: Step 1 - RLTS initialization..." << std::endl;

    auto [center_init, radius_init, inliers_init] = fitCircleRLTS(points_2d, h0, epsilon, probability);

    double data_span = std::max(
        points_2d.col(0).maxCoeff() - points_2d.col(0).minCoeff(),
        points_2d.col(1).maxCoeff() - points_2d.col(1).minCoeff()
    );
    double min_r = data_span * 0.01;
    double max_r = data_span * 10.0;

    if (radius_init < min_r || radius_init > max_r) {
        std::cerr << "  WRLTS: RLTS initialization failed (radius=" << radius_init << ")" << std::endl;
        return {center_init, radius_init, inliers_init};
    }

    Eigen::VectorXd residuals = calculateCircleResiduals(points_2d, center_init, radius_init);
    Eigen::VectorXd abs_res = residuals.cwiseAbs();

    std::vector<double> abs_vec(abs_res.data(), abs_res.data() + n);
    std::sort(abs_vec.begin(), abs_vec.end());
    double MAD = abs_vec[n / 2];
    if (MAD < 1e-10) MAD = 1.0;

    std::cout << "    WRLTS: MAD=" << MAD << ", computing weights..." << std::endl;

    Eigen::VectorXd weights(n);
    for (int i = 0; i < n; ++i) {
        double u = residuals(i) / (6.0 * MAD);
        if (std::abs(u) < 1.0) {
            double u2 = u * u;
            weights(i) = (1 - u2) * (1 - u2);
        } else {
            weights(i) = 0;
        }
    }

    std::vector<int> weighted_indices;
    for (int i = 0; i < n; ++i) {
        if (weights(i) > 0.5) weighted_indices.push_back(i);
    }

    std::cout << "    WRLTS: " << weighted_indices.size() << " weighted inliers" << std::endl;

    if (weighted_indices.size() < 3) {
        std::cout << "    WRLTS: Too few weighted inliers, returning RLTS result" << std::endl;
        return {center_init, radius_init, inliers_init};
    }

    Eigen::MatrixXd weighted_points(weighted_indices.size(), 2);
    for (size_t i = 0; i < weighted_indices.size(); ++i) {
        weighted_points.row(i) = points_2d.row(weighted_indices[i]);
    }

    auto [center_final, radius_final] = hyperCircleFit(weighted_points);

    if (radius_final < min_r || radius_final > max_r || std::isnan(radius_final)) {
        std::cout << "    WRLTS: Refit failed (radius=" << radius_final << "), returning RLTS result" << std::endl;
        return {center_init, radius_init, inliers_init};
    }

    std::vector<int> final_inliers;
    for (int i = 0; i < n; ++i) {
        if (weights(i) > 0.5) final_inliers.push_back(i);
    }

    std::cout << "    WRLTS: Final radius=" << radius_final << ", inliers=" << final_inliers.size() << std::endl;

    return {center_final, radius_final, final_inliers};
}

// ============================================================
// ROBPCA - 修复：轴线方向判断
// ============================================================
Eigen::Matrix3d CylinderFitter::robustPCA(
    const pcl::PointCloud<pcl::PointXYZ>::Ptr& cloud,
    Eigen::Vector3d& robust_mean,
    Eigen::Vector3d& axis,
    Eigen::Vector3d& pc2,
    Eigen::Vector3d& pc3) {

    int n = cloud->size();
    int p = 3;

    Eigen::MatrixXd X(n, p);
    for (int i = 0; i < n; ++i) {
        X(i, 0) = cloud->points[i].x;
        X(i, 1) = cloud->points[i].y;
        X(i, 2) = cloud->points[i].z;
    }

    auto [mu, S] = detMCD(X, 0.5);
    robust_mean = mu;

    Eigen::VectorXd outlyingness = computeOutlyingness(X, mu, S);

    double chi2_975 = chiSquaredQuantile(0.975, p);
    std::vector<std::pair<double, int>> outlier_pairs;
    for (int i = 0; i < n; ++i) {
        outlier_pairs.push_back({outlyingness(i), i});
    }
    std::sort(outlier_pairs.begin(), outlier_pairs.end());

    int h = std::max(static_cast<int>(0.5 * n), p + 1);
    std::vector<int> h_subset;
    for (int i = 0; i < h; ++i) {
        h_subset.push_back(outlier_pairs[i].second);
    }

    Eigen::MatrixXd X_h(h, p);
    for (int i = 0; i < h; ++i) {
        X_h.row(i) = X.row(h_subset[i]);
    }
    Eigen::VectorXd mean_h = X_h.colwise().mean();
    Eigen::MatrixXd centered_h = X_h.rowwise() - mean_h.transpose();
    Eigen::MatrixXd cov_h = (centered_h.adjoint() * centered_h) / (h - 1);

    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver(cov_h);
    Eigen::Vector3d eigenvalues = solver.eigenvalues();
    Eigen::Matrix3d eigenvectors = solver.eigenvectors();

    std::vector<int> idx = {0, 1, 2};
    std::sort(idx.begin(), idx.end(), [&](int a, int b) {
        return eigenvalues(a) > eigenvalues(b);
    });

    // 修复：找到最接近的两个特征值，轴线是第三个方向
    double d01 = std::abs(eigenvalues(idx[0]) - eigenvalues(idx[1]));
    double d12 = std::abs(eigenvalues(idx[1]) - eigenvalues(idx[2]));
    double d02 = std::abs(eigenvalues(idx[0]) - eigenvalues(idx[2]));

    if (d12 < d01 && d12 < d02) {
        // λ1 ≈ λ2 (两个接近且较小)，轴线是 λ0 (最大方向) → 长管
        axis = eigenvectors.col(idx[0]).normalized();
        pc2  = eigenvectors.col(idx[1]).normalized();
        pc3  = eigenvectors.col(idx[2]).normalized();
    } else if (d01 < d12 && d01 < d02) {
        // λ0 ≈ λ1 (两个接近且较大)，轴线是 λ2 (最小方向) → 短粗管/圆盘
        axis = eigenvectors.col(idx[2]).normalized();
        pc2  = eigenvectors.col(idx[0]).normalized();
        pc3  = eigenvectors.col(idx[1]).normalized();
    } else {
        // λ0 ≈ λ2 (罕见)，轴线是 λ1 (中间方向)
        axis = eigenvectors.col(idx[1]).normalized();
        pc2  = eigenvectors.col(idx[0]).normalized();
        pc3  = eigenvectors.col(idx[2]).normalized();
    }

    // Reweighted estimation
    Eigen::MatrixXd inv_cov = cov_h.inverse();
    std::vector<std::pair<double, int>> distances;
    for (int i = 0; i < n; ++i) {
        Eigen::VectorXd diff = X.row(i) - mean_h.transpose();
        double dist = sqrt(diff.transpose() * inv_cov * diff);
        distances.push_back({dist, i});
    }
    std::sort(distances.begin(), distances.end());

    std::vector<int> reweighted_indices;
    for (int i = 0; i < n; ++i) {
        if (distances[i].first <= sqrt(chi2_975)) {
            reweighted_indices.push_back(distances[i].second);
        }
    }

    if (reweighted_indices.size() >= p + 1) {
        Eigen::MatrixXd X_rw(reweighted_indices.size(), p);
        for (size_t i = 0; i < reweighted_indices.size(); ++i) {
            X_rw.row(i) = X.row(reweighted_indices[i]);
        }
        Eigen::VectorXd mean_rw = X_rw.colwise().mean();
        Eigen::MatrixXd centered_rw = X_rw.rowwise() - mean_rw.transpose();
        Eigen::MatrixXd cov_rw = (centered_rw.adjoint() * centered_rw) / (reweighted_indices.size() - 1);

        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver_rw(cov_rw);
        Eigen::Vector3d ev_rw = solver_rw.eigenvalues();
        Eigen::Matrix3d evec_rw = solver_rw.eigenvectors();

        std::vector<int> idx_rw = {0, 1, 2};
        std::sort(idx_rw.begin(), idx_rw.end(), [&](int a, int b) {
            return ev_rw(a) > ev_rw(b);
        });

        // 修复：重加权后同样用特征值间距判断轴线
        double d01_rw = std::abs(ev_rw(idx_rw[0]) - ev_rw(idx_rw[1]));
        double d12_rw = std::abs(ev_rw(idx_rw[1]) - ev_rw(idx_rw[2]));
        double d02_rw = std::abs(ev_rw(idx_rw[0]) - ev_rw(idx_rw[2]));

        if (d12_rw < d01_rw && d12_rw < d02_rw) {
            axis = evec_rw.col(idx_rw[0]).normalized();
            pc2  = evec_rw.col(idx_rw[1]).normalized();
            pc3  = evec_rw.col(idx_rw[2]).normalized();
        } else if (d01_rw < d12_rw && d01_rw < d02_rw) {
            axis = evec_rw.col(idx_rw[2]).normalized();
            pc2  = evec_rw.col(idx_rw[0]).normalized();
            pc3  = evec_rw.col(idx_rw[1]).normalized();
        } else {
            axis = evec_rw.col(idx_rw[1]).normalized();
            pc2  = evec_rw.col(idx_rw[0]).normalized();
            pc3  = evec_rw.col(idx_rw[2]).normalized();
        }
        robust_mean = mean_rw;
    }

    return cov_h;
}

// ============================================================
// DetMCD
// ============================================================
std::pair<Eigen::Vector3d, Eigen::Matrix3d> CylinderFitter::detMCD(
    const Eigen::MatrixXd& data, double alpha) {

    int n = data.rows();
    int p = data.cols();
    int h = static_cast<int>(alpha * n) + 1;
    if (h > n) h = n;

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

        auto [mean, cov] = cStep(data, subset);
        double det = cov.determinant();

        if (det < best_det && det > 0) {
            best_det = det;
            best_mean = mean;
            best_cov = cov;
            best_subset = subset;
        }
    }

    for (int iter = 0; iter < 50; ++iter) {
        auto [new_mean, new_cov] = cStep(data, best_subset);
        double new_det = new_cov.determinant();

        if (std::abs(new_det - best_det) < 1e-10 || new_det <= 0) break;

        best_det = new_det;
        best_mean = new_mean;
        best_cov = new_cov;

        Eigen::VectorXd distances = mahalanobisDistance(data, best_mean, best_cov);
        std::vector<std::pair<double, int>> sorted_dist(n);
        for (int i = 0; i < n; ++i) {
            sorted_dist[i] = {distances(i), i};
        }
        std::sort(sorted_dist.begin(), sorted_dist.end());

        best_subset.resize(h);
        for (int i = 0; i < h; ++i) {
            best_subset[i] = sorted_dist[i].second;
        }
    }

    return {best_mean, best_cov};
}

std::pair<Eigen::VectorXd, Eigen::MatrixXd> CylinderFitter::cStep(
    const Eigen::MatrixXd& data, const std::vector<int>& subset) {

    int h = subset.size();
    int p = data.cols();

    Eigen::VectorXd mean = Eigen::VectorXd::Zero(p);
    for (int idx : subset) mean += data.row(idx);
    mean /= h;

    Eigen::MatrixXd cov = Eigen::MatrixXd::Zero(p, p);
    for (int idx : subset) {
        Eigen::VectorXd centered = data.row(idx) - mean.transpose();
        cov += centered * centered.transpose();
    }
    cov /= (h - 1);
    cov += Eigen::MatrixXd::Identity(p, p) * 1e-6;

    return {mean, cov};
}

Eigen::VectorXd CylinderFitter::mahalanobisDistance(
    const Eigen::MatrixXd& data, const Eigen::VectorXd& mean, const Eigen::MatrixXd& covariance) {

    int n = data.rows();
    Eigen::VectorXd distances(n);
    Eigen::MatrixXd inv_cov = covariance.inverse();

    for (int i = 0; i < n; ++i) {
        Eigen::VectorXd diff = data.row(i) - mean.transpose();
        distances(i) = sqrt(diff.transpose() * inv_cov * diff);
    }

    return distances;
}

Eigen::VectorXd CylinderFitter::computeOutlyingness(
    const Eigen::MatrixXd& X, const Eigen::VectorXd& mu, const Eigen::MatrixXd& S) {

    int n = X.rows();
    int p = X.cols();
    Eigen::VectorXd outlyingness = Eigen::VectorXd::Zero(n);

    std::random_device rd;
    std::mt19937 gen(rd());
    std::normal_distribution<> dist(0, 1);

    int n_directions = 250;

    for (int d = 0; d < n_directions; ++d) {
        Eigen::VectorXd v(p);
        for (int i = 0; i < p; ++i) v(i) = dist(gen);
        v.normalize();

        Eigen::VectorXd proj = X * v;
        double mean_proj = mu.dot(v);
        double std_proj = sqrt(v.transpose() * S * v);
        if (std_proj < 1e-10) continue;

        for (int i = 0; i < n; ++i) {
            double val = std::abs(proj(i) - mean_proj) / std_proj;
            if (val > outlyingness(i)) outlyingness(i) = val;
        }
    }

    return outlyingness;
}

// ============================================================
// 投影和辅助函数
// ============================================================
Eigen::MatrixXd CylinderFitter::projectTo2D(
    const pcl::PointCloud<pcl::PointXYZ>::Ptr& cloud,
    const Eigen::Vector3d& pc2, const Eigen::Vector3d& pc3,
    const Eigen::Vector3d& center) {

    Eigen::MatrixXd projected(cloud->size(), 2);
    for (size_t i = 0; i < cloud->size(); ++i) {
        Eigen::Vector3d point(cloud->points[i].x, cloud->points[i].y, cloud->points[i].z);
        Eigen::Vector3d centered = point - center;
        projected(i, 0) = centered.dot(pc2);
        projected(i, 1) = centered.dot(pc3);
    }
    return projected;
}

Eigen::VectorXd CylinderFitter::calculateCircleResiduals(
    const Eigen::MatrixXd& points_2d, const Eigen::Vector2d& center, double radius) {

    int n = points_2d.rows();
    Eigen::VectorXd residuals(n);
    for (int i = 0; i < n; ++i) {
        double dx = points_2d(i, 0) - center(0);
        double dy = points_2d(i, 1) - center(1);
        residuals(i) = sqrt(dx*dx + dy*dy) - radius;
    }
    return residuals;
}

int CylinderFitter::computeIterations(double outlier_ratio, int h0, double probability) {
    double epsilon = outlier_ratio;
    double p_r = probability;
    double prob_no_outlier = pow(1 - epsilon, h0);
    double denominator = log(1 - prob_no_outlier);

    if (std::abs(denominator) < 1e-10) return 1000;

    int iterations = static_cast<int>(log(1 - p_r) / denominator) + 1;
    if (iterations > 10000) iterations = 10000;
    if (iterations < 10) iterations = 10;
    return iterations;
}

// ============================================================
// fitRLTS - 修复：沿轴线投影计算长度和中心
// ============================================================
CylinderParameters CylinderFitter::fitRLTS(
    const pcl::PointCloud<pcl::PointXYZ>::Ptr& cloud,
    double outlier_ratio, double probability) {

    CylinderParameters params;
    params.radius = 0; params.length = 0;
    params.center = Eigen::Vector3d::Zero();
    params.axis = Eigen::Vector3d::Zero();

    if (cloud->empty()) return params;

    std::cout << "  Fitting cylinder with RLTS..." << std::endl;

    Eigen::Vector3d robust_mean, axis, pc2, pc3;
    robustPCA(cloud, robust_mean, axis, pc2, pc3);
    params.axis = axis;

    Eigen::MatrixXd points_2d = projectTo2D(cloud, pc2, pc3, robust_mean);

    auto [center_2d, radius, circle_inliers] = fitCircleRLTS(
        points_2d, 3, outlier_ratio, probability);

    params.radius = radius;

    if (radius <= 0) {
        std::cerr << "    Circle fitting failed" << std::endl;
        return params;
    }

    // 修复：沿轴线方向投影计算范围（替代硬编码Z轴）
    double axis_min = std::numeric_limits<double>::max();
    double axis_max = std::numeric_limits<double>::lowest();
    for (const auto& pt : cloud->points) {
        Eigen::Vector3d point(pt.x, pt.y, pt.z);
        double proj = point.dot(params.axis);
        axis_min = std::min(axis_min, proj);
        axis_max = std::max(axis_max, proj);
    }

    // 轴线中点作为 corrected_mean
    Eigen::Vector3d axis_center = ((axis_min + axis_max) / 2.0) * params.axis;
    Eigen::Vector3d corrected_mean = robust_mean + (axis_center - robust_mean.dot(params.axis) * params.axis);

    // Eq. (14) 修正版
    params.center = corrected_mean + center_2d(0) * pc2 + center_2d(1) * pc3;

    // Eq. (17): length using INLIERS（修复：空保护）
    double max_proj = -std::numeric_limits<double>::max();
    double min_proj = std::numeric_limits<double>::max();

    if (!circle_inliers.empty()) {
        for (int idx : circle_inliers) {
            const auto& pt = cloud->points[idx];
            Eigen::Vector3d point(pt.x, pt.y, pt.z);
            double proj = point.dot(params.axis);
            max_proj = std::max(max_proj, proj);
            min_proj = std::min(min_proj, proj);
        }
        params.length = max_proj - min_proj;
    } else {
        params.length = 0;
    }

    params.inliers = circle_inliers;
    std::vector<double> residuals = calculateResiduals(cloud, params);
    double sum = 0, sum_sq = 0;
    for (double r : residuals) { sum += r; sum_sq += r*r; }
    if (!residuals.empty()) {
        params.residuals_mean = sum / residuals.size();
        params.residuals_std = sqrt(sum_sq / residuals.size() - params.residuals_mean * params.residuals_mean);
    }

    std::cout << "    Radius: " << radius * 100 << " cm, Length: " << params.length << " m" << std::endl;
    return params;
}

// ============================================================
// fitWRLTS - 修复：沿轴线投影计算长度和中心
// ============================================================
CylinderParameters CylinderFitter::fitWRLTS(
    const pcl::PointCloud<pcl::PointXYZ>::Ptr& cloud,
    double outlier_ratio, double probability) {

    CylinderParameters params;
    params.radius = 0; params.length = 0;
    params.center = Eigen::Vector3d::Zero();
    params.axis = Eigen::Vector3d::Zero();

    if (cloud->empty()) return params;

    std::cout << "  Fitting cylinder with WRLTS..." << std::endl;

    Eigen::Vector3d robust_mean, axis, pc2, pc3;
    robustPCA(cloud, robust_mean, axis, pc2, pc3);
    params.axis = axis;

    Eigen::MatrixXd points_2d = projectTo2D(cloud, pc2, pc3, robust_mean);

    auto [center_2d, radius, circle_inliers] = fitCircleWRLTS(
        points_2d, 3, outlier_ratio, probability);

    params.radius = radius;

    if (radius <= 0) {
        std::cerr << "    Circle fitting failed" << std::endl;
        return params;
    }

    // 修复：沿轴线方向投影计算范围
    double axis_min = std::numeric_limits<double>::max();
    double axis_max = std::numeric_limits<double>::lowest();
    for (const auto& pt : cloud->points) {
        Eigen::Vector3d point(pt.x, pt.y, pt.z);
        double proj = point.dot(params.axis);
        axis_min = std::min(axis_min, proj);
        axis_max = std::max(axis_max, proj);
    }

    Eigen::Vector3d axis_center = ((axis_min + axis_max) / 2.0) * params.axis;
    Eigen::Vector3d corrected_mean = robust_mean + (axis_center - robust_mean.dot(params.axis) * params.axis);

    params.center = corrected_mean + center_2d(0) * pc2 + center_2d(1) * pc3;

    // Eq. (17): length using INLIERS（修复：空保护）
    double max_proj = -std::numeric_limits<double>::max();
    double min_proj = std::numeric_limits<double>::max();

    if (!circle_inliers.empty()) {
        for (int idx : circle_inliers) {
            const auto& pt = cloud->points[idx];
            Eigen::Vector3d point(pt.x, pt.y, pt.z);
            double proj = point.dot(params.axis);
            max_proj = std::max(max_proj, proj);
            min_proj = std::min(min_proj, proj);
        }
        params.length = max_proj - min_proj;
    } else {
        params.length = 0;
    }

    params.inliers = circle_inliers;
    std::vector<double> residuals = calculateResiduals(cloud, params);
    double sum = 0, sum_sq = 0;
    for (double r : residuals) { sum += r; sum_sq += r*r; }
    if (!residuals.empty()) {
        params.residuals_mean = sum / residuals.size();
        params.residuals_std = sqrt(sum_sq / residuals.size() - params.residuals_mean * params.residuals_mean);
    }

    std::cout << "    Radius: " << radius * 100 << " cm, Length: " << params.length << " m" << std::endl;
    return params;
}

std::vector<double> CylinderFitter::calculateResiduals(
    const pcl::PointCloud<pcl::PointXYZ>::Ptr& cloud,
    const CylinderParameters& params) {

    std::vector<double> residuals(cloud->size());
    for (size_t i = 0; i < cloud->size(); ++i) {
        const auto& point = cloud->points[i];
        Eigen::Vector3d pt(point.x, point.y, point.z);
        Eigen::Vector3d to_pt = pt - params.center;
        double along_axis = to_pt.dot(params.axis);
        Eigen::Vector3d radial_vec = to_pt - along_axis * params.axis;
        double radial_dist = radial_vec.norm();
        residuals[i] = std::abs(radial_dist - params.radius);
    }
    return residuals;
}

std::vector<int> CylinderFitter::getInliers(
    const pcl::PointCloud<pcl::PointXYZ>::Ptr& cloud,
    const CylinderParameters& params, double residual_threshold) {

    std::vector<int> inliers;
    std::vector<double> residuals = calculateResiduals(cloud, params);
    for (size_t i = 0; i < residuals.size(); ++i) {
        if (residuals[i] <= residual_threshold) inliers.push_back(static_cast<int>(i));
    }
    return inliers;
}

std::pair<CylinderParameters, CylinderParameters> CylinderFitter::fitTaperedCylinder(
    const pcl::PointCloud<pcl::PointXYZ>::Ptr& cloud) {

    CylinderParameters top_params, bottom_params;
    if (cloud->empty()) return {top_params, bottom_params};

    double z_min = std::numeric_limits<double>::max();
    double z_max = std::numeric_limits<double>::lowest();
    for (const auto& pt : cloud->points) {
        z_min = std::min(z_min, (double)pt.z);
        z_max = std::max(z_max, (double)pt.z);
    }

    double z_range = z_max - z_min;
    double top_thresh = z_max - z_range * 0.15;
    double bottom_thresh = z_min + z_range * 0.15;

    pcl::PointCloud<pcl::PointXYZ>::Ptr top_cloud(new pcl::PointCloud<pcl::PointXYZ>);
    pcl::PointCloud<pcl::PointXYZ>::Ptr bottom_cloud(new pcl::PointCloud<pcl::PointXYZ>);

    for (const auto& pt : cloud->points) {
        if (pt.z >= top_thresh) top_cloud->push_back(pt);
        if (pt.z <= bottom_thresh) bottom_cloud->push_back(pt);
    }

    if (top_cloud->size() > 50) top_params = fitRLTS(top_cloud);
    if (bottom_cloud->size() > 50) bottom_params = fitRLTS(bottom_cloud);

    if (top_params.radius > bottom_params.radius && bottom_params.radius > 0) {
        std::swap(top_params, bottom_params);
    }

    return {top_params, bottom_params};
}

Eigen::VectorXd CylinderFitter::biSquareWeights(const Eigen::VectorXd& residuals, double tuning) {
    int n = residuals.size();
    Eigen::VectorXd abs_res = residuals.cwiseAbs();
    std::vector<double> abs_vec(abs_res.data(), abs_res.data() + n);
    std::sort(abs_vec.begin(), abs_vec.end());
    double mad = 1.4826 * abs_vec[n / 2];
    if (mad < 1e-10) mad = 1.0;

    Eigen::VectorXd weights(n);
    for (int i = 0; i < n; ++i) {
        double u = residuals(i) / (tuning * mad);
        if (std::abs(u) < 1.0) {
            double u2 = u * u;
            weights(i) = (1 - u2) * (1 - u2);
        } else {
            weights(i) = 0;
        }
    }
    return weights;
}
