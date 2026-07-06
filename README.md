# 💳 Credit Card Approval Prediction

**Domain:** Artificial Intelligence & Machine Learning
**Type:** Supervised Learning — Binary Classification

A complete end-to-end machine learning project that predicts whether a credit
card application will be **approved** or **rejected** based on applicant
attributes such as income, credit score, employment status, and credit
history.

---

## 📌 Project Overview

Banks and financial institutions receive thousands of credit card
applications and need a fast, consistent, and unbiased way to assess risk.
This project builds a machine learning pipeline that automates that decision
by learning patterns from historical applicant data.

The project covers the full ML lifecycle:

1. **Data generation / ingestion**
2. **Exploratory Data Analysis (EDA)**
3. **Data preprocessing** (missing values, encoding, scaling)
4. **Model training & comparison** (5 algorithms)
5. **Model evaluation** (accuracy, precision, recall, F1, ROC-AUC)
6. **Model persistence & inference** on new applicants

> **Note on data:** This project uses a realistically simulated dataset
> (schema inspired by the well-known UCI *Credit Approval* dataset) so the
> project is fully self-contained, reproducible, and free of any real
> personal/financial data. Swap in a real dataset by matching the column
> schema described below.

---

## 🗂️ Project Structure

```
credit-card-approval-prediction/
├── data/
│   └── credit_card_approval.csv       # dataset
├── notebooks/
│   └── EDA.ipynb                      # exploratory data analysis
├── src/
│   ├── generate_data.py               # synthetic data generator
│   ├── preprocessing.py                # cleaning / encoding / scaling
│   ├── train.py                       # trains & compares models
│   └── predict.py                     # inference on new applicants
├── models/
│   └── best_model.joblib              # saved best pipeline
├── results/
│   └── metrics.json                   # evaluation metrics
├── images/                            # generated charts
├── requirements.txt
└── README.md
```

---

## 📊 Dataset

| Feature | Description |
|---|---|
| Gender | Applicant gender |
| Age | Applicant age |
| Debt | Existing debt level |
| Married | Marital status |
| BankCustomer | Existing bank relationship |
| EducationLevel | Highest education attained |
| Ethnicity | Anonymized ethnicity group |
| YearsEmployed | Years in current employment |
| PriorDefault | History of prior default |
| Employed | Current employment status |
| CreditScore | Credit score (300–850) |
| DriversLicense | Holds a driver's license |
| Citizen | Citizenship status |
| Income | Annual income |
| **Approved** | **Target** — 1 = Approved, 0 = Rejected |

1,000 applicant records, ~34% approval rate, ~2% missing values (handled via
imputation).

---

## 🧠 Methodology

**Preprocessing pipeline** (`src/preprocessing.py`):
- Median imputation for numeric features, mode imputation for categorical
- One-hot encoding for categorical variables
- Standard scaling for numeric variables
- All wrapped in a `scikit-learn` `ColumnTransformer` + `Pipeline` so
  training and inference always apply identical transformations

**Models compared** (`src/train.py`):
- Logistic Regression
- Decision Tree
- Random Forest
- Gradient Boosting
- Support Vector Machine (SVM)

The best model is automatically selected by **ROC-AUC** on a held-out test
set (80/20 split, stratified).

---

## 📈 Results

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---|---|---|---|---|
| **Logistic Regression** ⭐ | **0.870** | 0.800 | 0.824 | 0.812 | **0.952** |
| Gradient Boosting | 0.870 | 0.809 | 0.809 | 0.809 | 0.938 |
| SVM | 0.870 | 0.828 | 0.779 | 0.803 | 0.932 |
| Random Forest | 0.850 | 0.807 | 0.735 | 0.769 | 0.931 |
| Decision Tree | 0.805 | 0.688 | 0.779 | 0.731 | 0.819 |

**Best model: Logistic Regression**, selected for its top ROC-AUC score,
strong interpretability, and consistent performance across metrics.

### Visualizations

| Model Comparison | Confusion Matrix |
|---|---|
| ![Model Comparison](images/model_comparison.png) | ![Confusion Matrix](images/confusion_matrix.png) |

| ROC Curves | Feature Correlation |
|---|---|
| ![ROC Curves](images/roc_curves.png) | ![Correlation Heatmap](images/correlation_heatmap.png) |

---

## ⚙️ Installation & Usage

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/credit-card-approval-prediction.git
cd credit-card-approval-prediction

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Optional) Regenerate the dataset
python src/generate_data.py

# 4. Train & evaluate all models
python src/train.py

# 5. Predict on new applicants
python src/predict.py
```

### Example inference

```python
from src.predict import predict
import pandas as pd

new_applicant = pd.DataFrame([{
    "Age": 29, "Debt": 1.5, "YearsEmployed": 4.0, "CreditScore": 720,
    "Income": 55000, "Gender": "Male", "Married": "Yes", "BankCustomer": "Yes",
    "EducationLevel": "Bachelors", "Ethnicity": "Group1",
    "PriorDefault": "No", "Employed": "Yes", "DriversLicense": "Yes",
    "Citizen": "ByBirth"
}])

print(predict(new_applicant))
# -> Predicted_Approval: Approved | Approval_Probability: 0.981
```

---

## 🛠️ Tech Stack

- **Language:** Python 3.12
- **Libraries:** pandas, NumPy, scikit-learn, matplotlib, seaborn, joblib
- **Techniques:** Data imputation, one-hot encoding, feature scaling,
  ensemble learning, ROC-AUC model selection, pipeline serialization

---

## 🚀 Future Improvements

- Integrate a real-world dataset (e.g., UCI Credit Approval / Kaggle)
- Hyperparameter tuning with `GridSearchCV` / `Optuna`
- Add SHAP-based model explainability
- Deploy as a REST API (FastAPI/Flask) or interactive Streamlit app
- Address class imbalance with SMOTE or class-weighting
- Add fairness/bias auditing across demographic groups

---

## 📄 License

This project is released under the [MIT License](LICENSE).

---

## 🙋 Author

Feel free to connect, fork, or open an issue if you'd like to contribute or
discuss the project!
