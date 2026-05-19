#include "circle_fitter.h"
#include <Eigen/Eigenvalues>
#include <cmath>

std::pair<Eigen::Vector2d, double> CircleFitter::hyperFit(const Eigen::MatrixXd& points) {
    int n = points.rows();
    
    if (n < 3) {
        return {Eigen::Vector2d::Zero(), 0.0};
    }
    
    // Compute centroid
    Eigen::Vector2d centroid = points.colwise().mean();
    
    // Center the points
    Eigen::MatrixXd centered = points.rowwise() - centroid.transpose();
    
    // Build the design matrix for algebraic circle
    Eigen::MatrixXd design(n, 4);
    for (int i = 0; i < n; ++i) {
        double x = centered(i, 0);
        double y = centered(i, 1);
        design(i, 0) = x * x + y * y;
        design(i, 1) = x;
        design(i, 2) = y;
        design(i, 3) = 1.0;
    }
    
    // Solve using SVD
    Eigen::JacobiSVD<Eigen::MatrixXd> svd(design, Eigen::ComputeThinV);
    Eigen::VectorXd solution = svd.matrixV().col(3);
    
    double A = solution(0);
    double B = solution(1);
    double C = solution(2);
    double D = solution(3);
    
    if (std::abs(A) < 1e-10) {
        return prattFit(points);
    }
    
    Eigen::Vector2d center_centered(-B / (2 * A), -C / (2 * A));
    double radius = std::sqrt((B * B + C * C) / (4 * A * A) - D / A);
    
    Eigen::Vector2d center = centroid + center_centered;
    
    return {center, radius};
}

std::pair<Eigen::Vector2d, double> CircleFitter::prattFit(const Eigen::MatrixXd& points) {
    int n = points.rows();
    
    if (n < 3) {
        return {Eigen::Vector2d::Zero(), 0.0};
    }
    
    Eigen::Vector2d centroid = points.colwise().mean();
    Eigen::MatrixXd centered = points.rowwise() - centroid.transpose();
    
    Eigen::MatrixXd Z(n, 3);
    for (int i = 0; i < n; ++i) {
        double x = centered(i, 0);
        double y = centered(i, 1);
        Z(i, 0) = x;
        Z(i, 1) = y;
        Z(i, 2) = 1.0;
    }
    
    Eigen::VectorXd w(n);
    for (int i = 0; i < n; ++i) {
        w(i) = centered(i, 0) * centered(i, 0) + centered(i, 1) * centered(i, 1);
    }
    
    Eigen::JacobiSVD<Eigen::MatrixXd> svd(Z, Eigen::ComputeThinV);
    Eigen::VectorXd solution = svd.solve(w);
    
    double B = solution(0);
    double C = solution(1);
    double D = solution(2);
    
    Eigen::Vector2d center_centered(-B / 2, -C / 2);
    double radius = std::sqrt(center_centered.squaredNorm() - D);
    
    Eigen::Vector2d center = centroid + center_centered;
    
    return {center, radius};
}

std::pair<Eigen::Vector2d, double> CircleFitter::taubinFit(const Eigen::MatrixXd& points) {
    // Taubin's method - similar to hyper fit but with different normalization
    return hyperFit(points);
}

Eigen::VectorXd CircleFitter::calculateResiduals(
    const Eigen::MatrixXd& points,
    const Eigen::Vector2d& center,
    double radius) {
    
    int n = points.rows();
    Eigen::VectorXd residuals(n);
    
    for (int i = 0; i < n; ++i) {
        double dx = points(i, 0) - center(0);
        double dy = points(i, 1) - center(1);
        double dist = std::sqrt(dx * dx + dy * dy);
        residuals(i) = dist - radius;
    }
    
    return residuals;
}

double CircleFitter::pointToCircleDistance(
    const Eigen::Vector2d& point,
    const Eigen::Vector2d& center,
    double radius) {
    
    double dx = point(0) - center(0);
    double dy = point(1) - center(1);
    double dist = std::sqrt(dx * dx + dy * dy);
    return std::abs(dist - radius);
}

Eigen::VectorXd CircleFitter::solveAlgebraicCircle(const Eigen::MatrixXd& points) {
    int n = points.rows();
    Eigen::MatrixXd A(n, 4);
    Eigen::VectorXd b(n);
    
    for (int i = 0; i < n; ++i) {
        double x = points(i, 0);
        double y = points(i, 1);
        A(i, 0) = x * x + y * y;
        A(i, 1) = x;
        A(i, 2) = y;
        A(i, 3) = 1.0;
        b(i) = 0;
    }
    
    Eigen::JacobiSVD<Eigen::MatrixXd> svd(A, Eigen::ComputeThinV);
    return svd.matrixV().col(3);
}
