# Insurance Claim Prediction (PRCP-1010)

## Project Overview

Insurance companies face significant challenges in identifying customers who are likely to file claims. Accurate prediction of claim behavior enables better risk management, optimized pricing strategies, and more effective marketing campaigns.

This project builds a machine learning solution to predict the likelihood of an insurance claim using historical customer data. The pipeline leverages both **PySpark** (for scalable data processing) and **Scikit-learn / XGBoost** (for advanced modeling), delivering a production-ready model for claim risk assessment.

**Business Objective:**
- Predict claim likelihood (`target`)
- Support underwriting and risk pricing decisions
- Enable targeted marketing and customer engagement strategies

---

## Dataset

- **Source**: PRCP-1010 Insurance Claim Prediction dataset  
- **File**: `train.csv` (large-scale tabular data)  
- **Characteristics**:
  - High dimensionality with anonymized features
  - Feature groups:
    - `ps_ind_*` → Individual / demographic related
    - `ps_reg_*` → Regional features
    - `ps_car_*` → Vehicle / car related features
    - `ps_calc_*` → Calculated / engineered features
  - Binary target variable indicating claim occurrence
  - Significant class imbalance (typical in insurance claim data)
  - Missing values encoded as `-1` (common in Porto Seguro-style datasets)

---

## Technology Stack

| Component              | Tool / Library                          |
|------------------------|-----------------------------------------|
| Distributed Processing | **PySpark** (SparkSession, DataFrame API) |
| Feature Engineering    | VectorAssembler, StringIndexer, StandardScaler |
| Classical ML (Spark)   | LogisticRegression, RandomForestClassifier, LinearSVC |
| Advanced Modeling      | **XGBoost**, LightGBM (via Scikit-learn style) |
| Evaluation             | BinaryClassificationEvaluator (AUC), Cross-validation |
| Model Persistence      | joblib (`final_model.pkl`)              |

---

## Project Pipeline

1. **Business Understanding** – Define claim prediction problem and business value
2. **Environment Setup** – Initialize SparkSession and import ML libraries
3. **Data Ingestion** – Download, unzip, and load large `train.csv` into Spark DataFrame
4. **Exploratory Data Analysis (EDA)** – Feature distributions, missing value analysis (`-1` handling), class imbalance assessment
5. **Data Preprocessing**
   - Handle missing values (initially fillna / domain-aware strategies)
   - Encode categorical features
   - Assemble feature vectors
   - Scale numerical features where required
6. **Model Development**
   - Baseline models using PySpark MLlib
   - Advanced gradient boosting models (XGBoost / LightGBM)
7. **Model Evaluation** – Primary metric: **AUC-ROC** (robust to class imbalance)
8. **Hyperparameter Tuning** – Grid / Randomized search with cross-validation
9. **Final Model Selection** – Best performing model chosen based on CV AUC
10. **Model Persistence** – Save trained model for deployment
11. **Business Recommendations** – Actionable insights for marketing and underwriting teams

---

## Models Evaluated

### PySpark MLlib Models
- Logistic Regression
- Random Forest Classifier
- Linear Support Vector Classifier (LinearSVC)

### Advanced Models
- **XGBoost** (selected as final model)
- LightGBM (mentioned as strong alternative)

### Final Model: XGBoost

**Best Hyperparameters:**
```
subsample         : 1.0
n_estimators      : 200
max_depth         : 3
learning_rate     : 0.1
colsample_bytree  : 0.8
```

**Best Cross-Validation AUC Score:** **0.6317**

> Ensemble methods (especially gradient boosting) outperformed linear models due to their ability to capture complex non-linear interactions present in the high-dimensional insurance data.

---

## Key Challenges & Solutions

| Challenge                          | Solution Applied                                      |
|------------------------------------|-------------------------------------------------------|
| Large dataset size                 | Used **PySpark** for distributed processing           |
| Missing values (`-1` placeholders) | Explicit handling + imputation strategies             |
| High class imbalance               | Evaluated using **AUC-ROC** instead of accuracy       |
| Risk of overfitting                | Cross-validation + careful hyperparameter tuning      |
| Limited initial data understanding | Added comprehensive EDA and statistical summaries     |
| Complex feature interactions       | Gradient boosting models (XGBoost / LightGBM)         |

---

## Business Recommendations for Insurance Teams

1. **Prioritize high-risk segments** identified by the model for closer underwriting review.
2. **Target customers with historical claim patterns** using personalized risk-based pricing.
3. **Design marketing campaigns** focused on customers predicted as likely claim filers or high-value low-risk segments.
4. **Improve engagement** with low-probability claim customers through retention and cross-sell offers.
5. **Integrate model scores** into real-time decisioning systems for pricing, marketing, and fraud detection workflows.

---

## How to Reproduce

### Requirements
```bash
pyspark
pandas
numpy
scikit-learn
xgboost
joblib
```

### Steps
1. Open the Jupyter notebook `PRCP-1010-InsClaimPred.ipynb`
2. Initialize SparkSession and download/unzip the dataset
3. Run data loading, EDA, and preprocessing cells
4. Train baseline Spark models and advanced XGBoost model
5. Perform hyperparameter tuning
6. The final model is saved as:
   ```python
   import joblib
   final_model = xgb_search.best_estimator_
   joblib.dump(final_model, "final_model.pkl")
   ```

### Loading the Saved Model
```python
import joblib

model = joblib.load("final_model.pkl")
predictions = model.predict(X_new)
probabilities = model.predict_proba(X_new)[:, 1]
```

---

## Project Structure

```
├── PRCP-1010-InsClaimPred.ipynb     # Main analysis notebook
├── final_model.pkl                  # Trained XGBoost model
├── Data/
│   └── train.csv                    # Training dataset
└── README_InsuranceClaim.md         # This file
```

---

## Conclusion

This project delivers a complete, scalable machine learning solution for insurance claim prediction. By combining **PySpark** for large-scale data handling with powerful gradient boosting algorithms, the pipeline achieves a robust **AUC of 0.6317**.

The selected **XGBoost** model effectively captures complex patterns in customer and vehicle data, providing insurance companies with a practical tool for risk assessment, pricing optimization, and targeted marketing.

**Future enhancements** may include:
- Advanced missing value imputation
- Feature engineering and interaction terms
- Model interpretability (SHAP / feature importance analysis)
- Real-time scoring API deployment
- Integration of additional external data sources

---

**Project Code**: PRCP-1010  
**Domain**: Insurance / Risk Management  
**Task Type**: Binary Classification (Claim Prediction)  
**Final Model**: XGBoost  
**Key Metric**: Cross-Validation AUC = 0.6317  
**Frameworks**: PySpark + Scikit-learn / XGBoost
