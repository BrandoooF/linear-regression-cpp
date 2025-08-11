#ifndef LINEARREGRESSION_HPP
#define LINEARREGRESSION_HPP

#include <Eigen/Dense>

class LinearRegression {

private:
    double weight;
    double bias;
    double learning_rate;
    int n_iterations;

public:
    LinearRegression(double lr=0.01, int n_iterations=1000);
    void fit(const Eigen::VectorXd& data, const Eigen::VectorXd& target);
    Eigen::VectorXd predict(const Eigen::VectorXd& x);
    double getWeight();
    double getBias();
};

#endif