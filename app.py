"""
BUS 458 Final Project - Loan Approval and Lender Matching
Sean Zieles
"""

import streamlit as st
import pickle
import json
import pandas as pd
from pathlib import Path

# 1. Page configuration and model loading

st.set_page_config(
    page_title="Loan Approval and Lender Matching",
    page_icon="🏦",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent

@st.cache_resource
def load_model():
    with open(BASE_DIR / "my_model.pkl", "rb") as file:
        return pickle.load(file)

@st.cache_data
def load_metadata():
    with open(BASE_DIR / "model_metadata.json", "r") as file:
        return json.load(file)

model = load_model()
metadata = load_metadata()

cutoff = metadata["deployment_model_cutoff"]
payouts = metadata["lender_payouts"]
medians = metadata["imputation_medians"]
feature_columns = metadata["feature_columns"]

st.title("Loan Approval and Lender Matching Dashboard")
st.write("BUS 458 Final Project - Sean Zieles")

st.markdown(
    "This application basically estimates loan approval probabilities "
    "across three lenders and recommends the lender that "
    "maximizes expected revenue per applicant."
)

st.divider()

# 2. Applicant information

st.subheader("Applicant Financial Profile")

with st.form("applicant_form"):

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("##### Loan & Financial Information")

        loan = st.number_input(
            "Requested Loan Amount ($)",
            min_value=5000,
            max_value=2500000,
            value=44000,
            step=1000
        )

        reasons = {
            "Debt Consolidation": "debt_conslidation",
            "Cover an Unexpected Cost": "cover_an_unexpected_cost",
            "Credit Card Refinancing": "credit_card_refinancing",
            "Home Improvement": "home_improvement",
            "Major Purchase": "major_purchase",
            "Other": "other"
        }

        reason = st.selectbox("Reason for Loan", list(reasons))

        housing = st.slider(
            "Monthly Housing Payment ($)",
            min_value=0,
            max_value=50000,
            value=1700,
            step=50
        )

    with col2:
        st.markdown("##### Employment & Income")

        employment = st.selectbox(
            "Employment Status",
            ["full_time", "part_time", "unemployed"],
            format_func=lambda x: x.replace("_", " ").title()
        )

        sectors = [
            "information_technology",
            "communication_services",
            "consumer_discretionary",
            "consumer_staples",
            "energy",
            "financials",
            "health_care",
            "industrials",
            "materials",
            "real_estate",
            "utilities",
            "Unknown"
        ]

        sector = st.selectbox(
            "Employment Sector",
            sectors,
            format_func=lambda x: x.replace("_", " ").title()
        )

        income = st.number_input(
            "Monthly Gross Income ($)",
            min_value=0,
            max_value=20000,
            value=5160,
            step=100
        )

        missing_income = st.checkbox("Income information unavailable")

    with col3:
        st.markdown("##### Credit History")

        fico = st.slider(
            "FICO Score",
            min_value=300,
            max_value=850,
            value=650
        )

        missing_fico = st.checkbox("FICO score unavailable")

        fico_group = st.selectbox(
            "FICO Score Group",
            ["poor", "fair", "good", "very_good", "excellent"],
            index=1,
            format_func=lambda x: x.replace("_", " ").title()
        )

        bankrupt = st.selectbox(
            "Previous Bankruptcy or Foreclosure",
            ["No", "Yes"]
        )

    submitted = st.form_submit_button(
        "Evaluate Loan Application",
        type="primary"
    )

# 3. Data preprocessing and lender predictions

if submitted:

    applicant = {
        "Reason": reasons[reason],
        "Requested_Loan_Amount": loan,
        "FICO_score": medians["FICO_score"] if missing_fico else fico,
        "Fico_Score_group": fico_group,
        "Employment_Status": employment,
        "Employment_Sector": sector,
        "Monthly_Gross_Income": (
            medians["Monthly_Gross_Income"] if missing_income else income
        ),
        "Monthly_Housing_Payment": housing,
        "Ever_Bankrupt_or_Foreclose": int(bankrupt == "Yes")
    }

    results = []

    # Evaluate the same applicant across all three lenders
    for lender, payout in payouts.items():

        input_data = pd.DataFrame([
            {**applicant, "Lender": lender}
        ])

        # Encode categorical variables
        input_encoded = pd.get_dummies(input_data, dtype=int)

        # Match the exact features used during training
        input_encoded = input_encoded.reindex(
            columns=feature_columns,
            fill_value=0
        )

        # Predict approval probability
        probability = model.predict_proba(input_encoded)[0][1]

        # Calculate expected revenue
        expected_payout = probability * payout

        results.append({
            "Lender": lender,
            "Approval Probability": probability,
            "Payout per Approval": payout,
            "Expected Payout": expected_payout,
            "Prediction": (
                "Likely Approved" if probability >= cutoff
                else "Likely Denied"
            )
        })

    results = pd.DataFrame(results)

    best = results.loc[results["Expected Payout"].idxmax()]

    # 4. Display results and lender recommendation

    st.divider()
    st.subheader("Recommended Lender")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Recommended Lender",
        f"Lender {best['Lender']}"
    )

    col2.metric(
        "Estimated Approval Probability",
        f"{best['Approval Probability']:.2%}"
    )

    col3.metric(
        "Expected Revenue",
        f"${best['Expected Payout']:,.2f}"
    )

    st.write(
        f"Lender {best['Lender']} is recommended because it "
        "provides the highest expected payout for this applicant."
    )

    if best["Approval Probability"] >= cutoff:
        st.success("The recommended lender's prediction meets the approval cutoff.")
    else:
        st.warning(
            "The recommended lender maximizes expected revenue, "
            "but its approval probability is below the classification cutoff."
        )

    st.subheader("Lender Comparison")

    display_results = results.copy()

    display_results["Approval Probability"] = (
        display_results["Approval Probability"].map("{:.2%}".format)
    )

    for col in ["Payout per Approval", "Expected Payout"]:
        display_results[col] = display_results[col].map("${:,.2f}".format)

    st.dataframe(display_results, hide_index=True)

    st.subheader("Expected Revenue by Lender")

    st.bar_chart(
        results.set_index("Lender")["Expected Payout"]
    )

    st.caption(
        f"Classification cutoff: {cutoff:.2%}. "
        "Expected revenue = estimated approval probability "
        "multiplied by payout per approval."
    )

# 5. Model explanation and limitations

st.divider()

with st.expander("About the Model and Its Limitations"):

    st.write(
        "This application basically uses a depth 6 decision tree trained "
        "on historical personal loan application data. "
        "Also the classification cutoff was selected by maximizing "
        "the F1-score on validation data."
    )

    st.write(
        "Also: missing income and FICO scores are replaced with "
        "the medians calculated from the training data."
    )

    st.write(
        "Lender recommendations maximize estimated revenue, "
        "which does not necessarily mean maximizing approval probability."
    )

    st.write(
        "Predictions and expected payouts are estimates, "
        "and are not guaranteed outcomes. Also model performance may change "
        "over time as applicant characteristics and lending "
        "criteria change."
    )

    st.caption(
        "This is for educational demonstration only. This is not intended for "
        "actual lending decisions. Use hypothetical applicant information."
    )
