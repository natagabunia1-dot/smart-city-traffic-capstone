
# Smart City Traffic Intelligence

## Part 2 - Python Analytics Pipeline

### Project Overview

This project develops a reproducible traffic analytics
pipeline using historical Interstate I-94 traffic data
from the Minneapolis–St Paul area.

The pipeline prepares historical traffic and weather
observations for analysis and machine learning.

### Technologies

- Python
- Pandas
- NumPy
- Matplotlib
- Python Logging
- Jupyter Notebook
- Git and GitHub

### Project Structure

- data/traffic.csv: Original dataset
- part1_data_analytics/: SQL, statistics and Power BI
- part2_python/: Python analytics pipeline
- part3_machine_learning/: Machine learning and AI

### Python Scripts

- pipeline.py: Data loading, validation and cleaning
- feature_engineering.py: Creation of ML-ready features
- visualizations.py: Traffic pattern visualisations
- traffic_app.py: Interactive command-line application

The original features.py and visualisations.py files
are retained for compatibility with the notebook.

### How to Run

Open a terminal in the part2_python folder and execute:

```bash
python pipeline.py
python feature_engineering.py
python visualizations.py
python traffic_app.py
```

Alternatively, execute the scripts through Jupyter
Notebook using the %run command.

### Data Cleaning

The pipeline removes exact duplicates, validates
timestamps, standardises categorical variables and
handles impossible sensor readings.

Monthly median imputation preserves seasonal
characteristics when replacing invalid weather values.

### Feature Engineering

The processed dataset includes time features, cyclical
encoding, weather indicators, normalised numerical
variables and congestion target categories.

### Logging Configuration

Logs are written to both the console and log files.

Log files:

- pipeline.log
- features.log
- visualisations.log
- application.log

Logging levels:

- DEBUG: Detailed intermediate calculations
- INFO: Successful operations and saved outputs
- WARNING: Data quality issues and modifications
- ERROR: Processing failures and invalid inputs

The default logging level is INFO.

### Main Findings

- Peak average traffic occurs at 16:00.
- The quietest average traffic occurs at 03:00.
- Weekday traffic is approximately 37.4% higher
  than weekend traffic.
- Congestion probability reaches 64.19% at 16:00.

### Limitations

The dataset covers one highway location and contains
uneven historical coverage and repeated timestamps.

Historical traffic recommendations should not be
interpreted as real-time predictions.
