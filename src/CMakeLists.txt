cmake_minimum_required(VERSION 3.16)
project(ver2)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -g")
set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -g")
# Путь к deal.II
set(DEAL_II_DIR "/Applications/deal.II.app/Contents/Resources/spack/opt/dealii-9.6.2-mp27/lib/cmake/deal.II")

# Тут убрал 9.4, чтобы версия подходила
find_package(deal.II REQUIRED HINTS ${DEAL_II_DIR})

add_executable(ver2 main.cpp)
deal_ii_setup_target(ver2)
