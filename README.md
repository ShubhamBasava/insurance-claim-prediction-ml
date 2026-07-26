# PRCP-1010 Insurance Claim Prediction

A machine learning project to predict insurance claim behavior and help the insurance marketing team identify customers who are more likely to buy the product. This notebook also compares multiple models and recommends the best one for production.

## Problem Statement

The goal of this project is to:

1. Build a predictive model that helps the insurance marketing team identify which customer is likely to buy the product.
2. Suggest practical ways for the insurance team to improve customer conversions.
3. Compare multiple models and recommend the best model for production.
4. Document the challenges faced and the techniques used to handle them.

## Dataset

The dataset is part of the PRCP-1010 Insurance Claim Prediction problem.

- Domain: Finance
- Train set size: 595,212 observations
- Features: 59
- Feature names are anonymized due to privacy concerns, so the notebook focuses on modeling and comparison rather than detailed feature interpretation.

## Project Highlights

- Data loading and basic inspection
- Missing value analysis and preprocessing
- Exploratory analysis of numerical, categorical, and target variables
- Train-test split
- Model building using PySpark and scikit-learn
- Performance comparison across multiple models
- Final production model recommendation

## Models Used

### PySpark Models
- Logistic Regression
- Decision Tree
- Random Forest
- Linear SVC
- Gradient Boosting (Spark GBT)

### scikit-learn / Boosting Models
- KNN
- Gradient Boosting
- XGBoost
- LightGBM

## Suggested Best Model

Based on the notebook conclusion, **XGBoost / LightGBM** performed the best and are the recommended models for production use because they:

- Handle large datasets efficiently
- Capture non-linear relationships well
- Generalize better than simpler baseline models

## Key Challenges and Solutions

### 1. Anonymous Feature Columns
Since the dataset does not expose feature names, the analysis is limited to statistical behavior and model performance rather than feature-level business interpretation.

### 2. Large Dataset Size
The dataset contains more than 595k rows, so efficient preprocessing and model training were important. Spark-based modeling helped manage scale.

### 3. Model Comparison
Multiple models were tested to compare performance fairly and identify the best option for production.

### 4. Preprocessing and Missing Values
Missing values were handled during preprocessing before model training to improve stability and model quality.

## Suggested Business Actions

To improve customer conversion, the insurance marketing team can:

- Focus campaigns on the customer segments with higher predicted purchase probability
- Personalize offers based on model-driven risk or purchase likelihood
- Use historical customer behavior to improve targeting
- Test different marketing messages and track response patterns
- Prioritize high-value leads for follow-up by sales or marketing teams

## Repository Structure

```text
PRCP-1010-InsClaimPred.ipynb
PRCP-1010-InsClaimPred.docx
README.md
```

## How to Run

### Requirements
- Python 3.x
- Jupyter Notebook
- PySpark
- pandas
- numpy
- scikit-learn
- xgboost
- lightgbm
- matplotlib
- seaborn

### Steps
1. Clone the repository
2. Open the notebook in Jupyter or VS Code
3. Install required packages
4. Run all cells in order

## Example Usage

```bash
pip install pyspark pandas numpy scikit-learn xgboost lightgbm matplotlib seaborn
jupyter notebook
```

## Notes

This project was built as a single notebook submission, as required by the project brief.

## License

For educational and portfolio use.
