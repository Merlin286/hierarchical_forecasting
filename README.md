# hierarchical_forecasting
Hierarchical time series forecasting using SARIMA with Bottom-Up and MinT reconciliation.

# Hierarchical Time Series Forecasting

This project implements a hierarchical time series forecasting pipeline using synthetic data.

## Overview
- Base forecasting at product level using SARIMA
- Hierarchical reconciliation using Bottom-Up and MinT (Optimal Combination)
- Evaluation using sMAPE and MASE metrics

## Hierarchy
- Product
- Category
- Total

## Output
Final reconciled forecasts are generated programmatically and exported as a CSV during execution.

## Notes
The dataset is synthetically generated to ensure a clean and reproducible hierarchy.
