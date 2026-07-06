"""
generate_data.py
-----------------
Generates a realistic synthetic Credit Card Approval dataset.

The dataset schema is modeled on the well-known UCI "Credit Approval"
dataset structure (anonymized applicant attributes), but all values here
are synthetically generated so the project is fully self-contained and
reproducible without needing to download external data.

Run:
    python src/generate_data.py
"""

import numpy as np
import pandas as pd

RANDOM_STATE = 42
N_SAMPLES = 1000


def generate_dataset(n_samples: int = N_SAMPLES, seed: int = RANDOM_STATE) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    gender = rng.choice(["Male", "Female"], size=n_samples, p=[0.55, 0.45])
    age = np.round(rng.normal(35, 11, n_samples).clip(18, 75), 1)
    debt = np.round(rng.exponential(4, n_samples).clip(0, 30), 2)
    married = rng.choice(["Yes", "No"], size=n_samples, p=[0.6, 0.4])
    bank_customer = rng.choice(["Yes", "No"], size=n_samples, p=[0.65, 0.35])
    education_level = rng.choice(
        ["HighSchool", "Bachelors", "Masters", "PhD"], size=n_samples, p=[0.3, 0.4, 0.22, 0.08]
    )
    ethnicity = rng.choice(["Group1", "Group2", "Group3", "Group4"], size=n_samples)
    years_employed = np.round(rng.exponential(4, n_samples).clip(0, 40), 1)
    prior_default = rng.choice(["Yes", "No"], size=n_samples, p=[0.25, 0.75])
    employed = rng.choice(["Yes", "No"], size=n_samples, p=[0.7, 0.3])
    credit_score = rng.integers(300, 851, n_samples)
    drivers_license = rng.choice(["Yes", "No"], size=n_samples, p=[0.5, 0.5])
    citizen = rng.choice(["ByBirth", "ByOther", "Temporary"], size=n_samples, p=[0.75, 0.2, 0.05])
    income = np.round(rng.lognormal(mean=10.5, sigma=0.6, size=n_samples), 2)

    df = pd.DataFrame(
        {
            "Gender": gender,
            "Age": age,
            "Debt": debt,
            "Married": married,
            "BankCustomer": bank_customer,
            "EducationLevel": education_level,
            "Ethnicity": ethnicity,
            "YearsEmployed": years_employed,
            "PriorDefault": prior_default,
            "Employed": employed,
            "CreditScore": credit_score,
            "DriversLicense": drivers_license,
            "Citizen": citizen,
            "Income": income,
        }
    )

    # ---- Build a realistic latent "approval probability" ----
    # Good credit history, income, employment & low debt raise approval odds.
    score = (
        0.0035 * df["CreditScore"]
        - 0.045 * df["Debt"]
        + 0.02 * df["YearsEmployed"]
        + 0.000012 * df["Income"]
        - 1.6 * (df["PriorDefault"] == "Yes").astype(int)
        + 0.5 * (df["Employed"] == "Yes").astype(int)
        + 0.15 * (df["BankCustomer"] == "Yes").astype(int)
        - 0.01 * (df["Age"] < 21).astype(int) * 5
        - 3.0
    )
    prob_approved = 1 / (1 + np.exp(-score))
    noise = rng.normal(0, 0.08, n_samples)
    approved = ((prob_approved + noise) > 0.5).astype(int)

    df["Approved"] = approved

    # introduce a small amount of realistic missingness
    for col in ["Income", "YearsEmployed", "Age"]:
        mask = rng.random(n_samples) < 0.02
        df.loc[mask, col] = np.nan

    return df


if __name__ == "__main__":
    df = generate_dataset()
    df.to_csv("data/credit_card_approval.csv", index=False)
    print(f"Saved dataset with shape {df.shape} to data/credit_card_approval.csv")
    print(df["Approved"].value_counts(normalize=True))
