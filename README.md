# Customer Churn Prediction

A machine learning project to predict customer churn using classification models and ensemble techniques.

## Project Overview

This project builds predictive models to identify customers at risk of churning (leaving) from a telecommunications service. The goal is to help the business proactively retain customers by identifying those most likely to leave.

## Dataset

- **Source**: Telco Customer Churn dataset
- **Training Set**: `datasets/train.csv`
- **Test Set**: `datasets/test.csv`
- **Sample Submission**: `datasets/sample_submission.csv`

### Dataset Features

The dataset includes customer information such as:
- Demographics (age, gender, location)
- Account information (tenure, contract type, payment method)
- Services (internet type, phone service, streaming services)
- Charges (monthly, total)

## Project Structure

```
Customer Churn/
├── pipeline.py              # Main baseline model pipeline
├── pipeline_v2.py           # Version 2 with improvements
├── pipeline_v3.py           # Version 3 with additional features
├── pipeline_v4.py           # Version 4 with CatBoost (latest)
├── submission.csv           # Predictions from pipeline.py
├── submission_v2.csv        # Predictions from pipeline_v2.py
├── submission_v3.csv        # Predictions from pipeline_v3.py
├── submission_v4.csv        # Predictions from pipeline_v4.py
├── datasets/                # Training, test, and sample data
└── README.md               # This file
```

## Models & Approach

The project explores multiple model versions:

1. **Pipeline v1**: Baseline classification model
2. **Pipeline v2**: Improved feature engineering
3. **Pipeline v3**: Additional enhancements
4. **Pipeline v4**: CatBoost ensemble model (recommended)

## Requirements

- Python 3.8+
- scikit-learn
- pandas
- numpy
- catboost
- matplotlib / seaborn (for visualization)

## Installation

```bash
# Clone the repository
git clone https://github.com/MitudruDutta/kaggle-custchurn.git
cd "Customer Churn"

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Usage

Run any of the pipeline versions:

```bash
# Run the latest pipeline (v4)
python pipeline_v4.py

# Or run other versions
python pipeline.py
python pipeline_v2.py
python pipeline_v3.py
```

Each script will:
1. Load and preprocess the data
2. Train the model
3. Generate predictions
4. Save results to a submission CSV file

## Results

Check the `submission*.csv` files for model predictions on the test set.

## Notes

- The `.gitignore` file excludes Python cache, virtual environments, and ML framework logs
- CatBoost information and training logs are stored in `catboost_info/`
- Modify the pipeline scripts as needed for hyperparameter tuning and feature engineering

## Future Improvements

- Cross-validation and ensemble stacking
- Hyperparameter optimization (GridSearch, Bayesian)
- Additional feature engineering
- Model interpretability analysis
- API deployment

## Author

ML Project - Customer Churn Prediction



