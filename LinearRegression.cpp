#include "LinearRegression.hpp"
#include <iostream>
#include <Eigen/Dense>

LinearRegression::LinearRegression(double lr, int iterations)
  : weight(0.0), bias(0.0), learning_rate(lr), n_iterations(iterations) {} 

void LinearRegression::fit(const Eigen::VectorXd& data, const Eigen::VectorXd& target) {
    int n = data.size();

    for(int i=0; i<n_iterations; i++){
        Eigen::VectorXd y_pred = weight * data + Eigen::VectorXd::Ones(n) * bias;
        Eigen::VectorXd error = y_pred - target;

        // calculate loss gradient of MSE
        double dw = (2.0/n) * error.dot(data);
        double db = (2.0/n) * error.sum();

        // move weights and biases opposite mse gradient
        weight -= learning_rate * dw;
        bias -= learning_rate * db;
    }
}

Eigen::VectorXd LinearRegression::predict(const Eigen::VectorXd& x) {
    Eigen::VectorXd pred = ( weight * x ) + Eigen::VectorXd::Ones(x.size()) * bias;
    return pred;
}

double LinearRegression::getWeight() {return weight;}

double LinearRegression::getBias() {return bias;}