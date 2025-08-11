#include <iostream>
#include <Eigen/Dense>
#include "LinearRegression.hpp"

int main(){
    std::cout << "hello" << std::endl;

    Eigen::VectorXd x(5);
    Eigen::VectorXd y(5);

    x << 1, 2, 3, 4, 5;
    y << 3, 5, 7, 9, 11;

    LinearRegression model(0.01, 1000);

    model.fit(x, y);

    Eigen::VectorXd preds = model.predict(x);

    std::cout << "prediction is:\n " << preds << std::endl;
    std::cout << "weight: " << model.getWeight() << std::endl << "bias: " << model.getBias() << std::endl;

    return 0;
}