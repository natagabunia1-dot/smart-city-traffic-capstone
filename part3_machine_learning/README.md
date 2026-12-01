
# Smart City Traffic Intelligence

## Part 3 - Machine Learning and AI

### Overview

This project develops machine learning models for
traffic volume prediction, proxy accident-risk
classification and intelligent travel recommendations.

### Methodology

- Chronological training, validation and test split
- Linear Regression and Random Forest Regression
- Logistic Regression and Random Forest Classification
- K-means clustering
- Association rule mining
- Multilayer perceptron neural network
- SHAP explainability
- MLflow experiment tracking
- Flask deployment simulation
- Prediction error monitoring
- Subgroup performance analysis

### Accident Dataset

No actual accident dataset was provided.

A documented proxy risk indicator combines high
or severe congestion with adverse or low-visibility
weather conditions.

The resulting classification model does not predict
validated accident risk.

### Main Files

- 03_machine_learning.ipynb: Modelling and evaluation
- models/: Saved models and metadata
- recommendation.py: Travel timing recommendation engine
- deployment.py: Flask prediction API
- monitoring.py: Model performance monitoring
- mlflow.db: Local experiment tracking database
- mlflow_artifacts/: Experiment artifacts
- machine_learning.log: Processing and modelling logs
- Bias_and_Fairness_Report.docx: Responsible AI assessment
- Final_Capstone_Report.docx: Integrated project report

### Reproduction Instructions

Install the required Python libraries using:

```bash
pip install -r ../requirements.txt
```

Complete the Part 2 data pipeline before running
03_machine_learning.ipynb in Jupyter Notebook.

Run the recommendation system:

```bash
python recommendation.py
```

Run the deployment prototype:

```bash
python deployment.py
```

Run the monitoring simulation:

```bash
python monitoring.py
```

### Key Results

- Random Forest regression MAE: 270.42
- Random Forest regression R-squared: 0.9370
- Proxy classification accuracy: 97.86%
- Proxy classification F1: 91.70%
- Neural network MAE: 302.61
- Selected K-means clusters: 4
- Monitoring: 8 PASS and 1 ALERT

### Limitations

The dataset represents a single highway corridor.

The accident-risk label is a constructed proxy.

Historical data coverage is uneven, and prediction
performance differs across operating conditions.

Monthly imputation was performed before splitting
the dataset, introducing a preprocessing limitation.

Recommendations are not based on real-time traffic.
