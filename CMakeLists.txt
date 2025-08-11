
cmake_minimum_required(VERSION 3.10)
project(MyLinearRegression)

set(CMAKE_CXX_STANDARD 17)

include_directories(/opt/homebrew/opt/eigen/include/eigen3)

add_executable(linear-regression main.cpp LinearRegression.cpp)