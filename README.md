
# Smart City Traffic Intelligence

## From Data Analytics to AI-Powered Mobility

NUS School of Computing
AI, ML and Data Science - Capstone Project

## Project Structure

- data/: Original traffic dataset
- part1_data_analytics/: SQL, statistics and Power BI
- part2_python/: Python pipeline and feature engineering
- part3_machine_learning/: Machine learning and AI
- requirements.txt: Python dependencies

## Main Findings

- Random Forest regression MAE: 270.42 vehicles
- Regression R-squared: 0.9370
- Proxy classification accuracy: 97.86%
- Proxy classification F1-score: 91.70%
- Neural network MAE: 302.61 vehicles
- Four traffic condition clusters
- Five completed MLflow experiments
- Functional Flask deployment API
- Eight monitoring months passed and one triggered an alert

## How to Run

Install the dependencies using:

pip install -r requirements.txt

Execute the notebooks in the following order:

1. part1_data_analytics/01_data_analytics.ipynb
2. part2_python/02_python_pipeline.ipynb
3. part3_machine_learning/03_machine_learning.ipynb

Enter 0 to exit the interactive application in Part 2.

MLflow experiments were recorded locally.
Use a fresh local tracking database and artifact
directory when reproducing on another computer.

## Limitations

No actual accident dataset was provided.
Classification uses a documented proxy risk indicator.

Recommendations are based on historical traffic
patterns rather than real-time conditions.

This project represents a decision-support prototype,
not an autonomous traffic management system.

Detailed methodology and findings are provided in
the accompanying analytical reports.
