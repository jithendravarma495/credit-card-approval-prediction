"""
predict.py
----------
Loads the trained model pipeline and predicts credit card approval
for one or more new applicants.

Example:
    python src/predict.py
"""

import joblib
import pandas as pd

MODEL_PATH = "models/best_model.joblib"


def predict(applicants: pd.DataFrame) -> pd.DataFrame:
    model = joblib.load(MODEL_PATH)
    preds = model.predict(applicants)
    probs = model.predict_proba(applicants)[:, 1]

    result = applicants.copy()
    result["Predicted_Approval"] = ["Approved" if p == 1 else "Rejected" for p in preds]
    result["Approval_Probability"] = probs.round(3)
    return result


if __name__ == "__main__":
    # Example new applicants
    sample_applicants = pd.DataFrame(
        [
            {
                "Age": 29, "Debt": 1.5, "YearsEmployed": 4.0, "CreditScore": 720, "Income": 55000,
                "Gender": "Male", "Married": "Yes", "BankCustomer": "Yes",
                "EducationLevel": "Bachelors", "Ethnicity": "Group1",
                "PriorDefault": "No", "Employed": "Yes", "DriversLicense": "Yes", "Citizen": "ByBirth",
            },
            {
                "Age": 22, "Debt": 8.2, "YearsEmployed": 0.3, "CreditScore": 480, "Income": 18000,
                "Gender": "Female", "Married": "No", "BankCustomer": "No",
                "EducationLevel": "HighSchool", "Ethnicity": "Group2",
                "PriorDefault": "Yes", "Employed": "No", "DriversLicense": "No", "Citizen": "ByBirth",
            },
        ]
    )

    output = predict(sample_applicants)
    print(output[["Age", "Income", "CreditScore", "Predicted_Approval", "Approval_Probability"]])
