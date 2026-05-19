#ifndef CIRCLE_FITTER_H
#define CIRCLE_FITTER_H

#include <Eigen/Dense>
#include <vector>
#include <utility>

class CircleFitter {
public:
    // Hyper circle fitting (algebraic method)
    static std::pair<Eigen::Vector2d, double> hyperFit(const Eigen::MatrixXd& points);
    
    // Pratt's method for circle fitting
    static std::pair<Eigen::Vector2d, double> prattFit(const Eigen::MatrixXd& points);
    
    // Taubin method
    static std::pair<Eigen::Vector2d, double> taubinFit(const Eigen::MatrixXd& points);
    
    // Calculate residuals
    static Eigen::VectorXd calculateResiduals(
        const Eigen::MatrixXd& points, 
        const Eigen::Vector2d& center, 
        double radius);
    
    // Geometric distance from point to circle
    static double pointToCircleDistance(
        const Eigen::Vector2d& point,
        const Eigen::Vector2d& center,
        double radius);
    
private:
    // Helper for hyper fit: solve algebraic circle equation
    static Eigen::VectorXd solveAlgebraicCircle(const Eigen::MatrixXd& points);
};

#endif // CIRCLE_FITTER_H
