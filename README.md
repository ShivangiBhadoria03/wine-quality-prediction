# Wine Quality Prediction — Multivariable Linear Regression

A machine learning project implementing multivariable linear regression and polynomial regression with regularization using gradient descent, built in MATLAB. Completed as Assignment 1 for COSC 3117 at Algoma University.

## Overview

This project explores how gradient descent, feature normalization, learning rate selection, and regularization affect model performance on real-world data.

## Project Structure

```
├── toComplete/
│   ├── Part 1/
│   │   ├── multivar_regression.m       # Gradient descent implementation
│   │   └── wine_predict.m              # Wine quality prediction script
│   └── Part 2/
│       ├── multivar_regression_reg.m   # Regression with regularization
│       └── water_level.m               # Polynomial regression script
├── provided_Code/
│   ├── normalize_features.m            # Feature normalization utility
│   ├── normalize_input.m               # Input normalization utility
│   ├── poly_features.m                 # Polynomial feature expansion
│   ├── plot_costs.m                    # Cost plotting utility
│   └── ...
└── data/
    ├── lab1winedata.mat                # Wine quality dataset
    └── lab1poly.mat                    # Water level dataset
```

## Part 1 — Wine Quality Prediction

Used multivariable linear regression to predict wine quality scores based on three selected chemical features from the dataset.

**Key findings:**
- Without normalization: gradient descent converges slowly due to features at different scales
- With normalization: faster, smoother convergence
- Best learning rate: α = 0.1 (tested range: 0.001 to 30)

## Part 2 — Polynomial Regression with Regularization

Applied polynomial regression (degree 8) to a water level / water flow dataset, testing three regularization values:

| Lambda (λ) | Result |
|------------|--------|
| 0 | Overfitting — curve follows training data too closely |
| 1 | Best fit — smooth curve that generalizes well |
| 100 | Underfitting — model too constrained to capture trend |

## Concepts Covered

- Multivariable linear regression
- Gradient descent (batch)
- Feature normalization (zero mean, unit variance)
- Learning rate analysis
- Polynomial feature expansion
- L2 Regularization (Ridge)
- Overfitting vs underfitting

## Requirements

- MATLAB (R2020a or later recommended)

## How to Run

1. Open MATLAB and set the working directory to the project folder
2. Run `wine_predict.m` for Part 1
3. Run `water_level.m` for Part 2

## Technologies Used

- MATLAB
- Gradient Descent 
