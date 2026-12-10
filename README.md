# PriceWise – Week 2: Better Models and Avoiding Overfitting

## Project Overview

This project explores tree-based regression models using the California Housing dataset. The main goals are to understand overfitting, compare models using cross-validation, and evaluate model performance.

## Dataset

- Dataset: California Housing
- Total samples: 20,640
- Original features: 8
- Target: Median House Value

## What I Learned

- Decision Trees and Random Forests
- Overfitting and underfitting
- Hyperparameter tuning with `max_depth`
- 5-fold Cross-Validation
- Feature Engineering
- Feature Importance
- Saving and loading models with Joblib

## Models Compared

| Model | Cross-Validation MAE |
|---|---:|
| Linear Regression | 0.5291 |
| Decision Tree | 0.4232 |
| Random Forest | 0.3480 |

Random Forest achieved the lowest MAE among the three required models.

## Overfitting Experiment

![Overfitting Plot](overfitting_plot.png)
I trained Decision Tree models with different maximum depths.

The unlimited-depth tree achieved almost zero training error but a much higher test error. This showed that the model was overfitting the training data.

Depth 10 performed best among the tested depths.

## Feature Engineering

I created a new feature:

`BedroomRatio = AveBedrms / AveRooms`

However, this feature did not improve cross-validation performance, so I kept the original features.

## Feature Importance

![Feature Importance](feature_importance.png)
The most important feature was `MedInc`, followed by `AveOccup`.

## Final Model Evaluation

Random Forest Test MAE: **0.3459**

This improved upon the Week 1 Linear Regression Test MAE of 0.5332.

## Optional Experiment: HistGradientBoosting

I also tested `HistGradientBoostingRegressor`.

| Model | CV MAE | Test MAE |
|---|---:|---:|
| Random Forest | 0.348 | 0.3459 |
| HistGradientBoosting | 0.317 | 0.3111 |

HistGradientBoosting achieved better results in this experiment.

## Model Saving

The trained model was saved using Joblib and successfully loaded for making predictions.

## Tools and Libraries

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Joblib
