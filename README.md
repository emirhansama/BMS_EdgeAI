# BMS Edge AI

## Project Overview

Development of an FPGA-based Edge AI system for battery State of Charge (SoC) and State of Health (SoH) estimation using NASA battery datasets.

## Development Environment

- Python 3.11.9
- TensorFlow 2.15.1
- Keras
- NumPy
- SciPy
- Pandas
- Matplotlib
- Scikit-learn

## Dataset

NASA Battery Aging Dataset:

- B0005
- B0006
- B0007
- B0018

The processed dataset contains 185,721 measurement samples collected from 636 discharge cycles.

## Development Progress

- [x] Development environment setup
- [x] Dataset inspection
- [x] Sensor data visualization
- [x] Capacity degradation analysis
- [x] SoC calculation using Coulomb Counting
- [x] Relative SoH calculation
- [x] Dataset preparation
- [x] Data normalization
- [ ] MLP model training
- [ ] LSTM model training
- [ ] Model evaluation
- [ ] Model quantization
- [ ] FPGA implementation
- [ ] Hardware verification

## Current Status

Data preparation and normalization have been completed. Neural network training and FPGA implementation have not started.