# BUS 458 Final Project: Loan Approval and Lender Matching

**Sean Zieles - NC State University**

## Live Streamlit Application

[Click here to access the interactive Loan Approval and Lender Matching Dashboard](https://bus458-final-loan-approval.streamlit.app)

## Project Overview

This project basically uses machine learning to predict personal loan approval probabilities and determine which lender should be recommended for each applicant to maximize expected revenue.

## Application Features

- Interactive applicant financial profile
- Loan approval probability predictions for three lenders
- Expected revenue calculations for each lender
- Individualized lender recommendations
- Classification using an optimized probability cutoff
- Visual comparison of expected lender payouts

## Model and Methodology

The analysis basically compares logistic regression and decision tree classifiers. The Streamlit application uses a depth 6 decision tree with a classification cutoff of approximately 17.35%, which was selected by maximizing the F1-score on validation data. Also expected revenue is basically calculated by multiplying each lender's predicted approval probability by its respective payout per approved loan.

## Key Findings

Overall:
- FICO score and FICO score group were very influential predictors of loan approval.
- Lender C was generally recommended for applicants with lower credit scores.
- Lender B was generally recommended for applicants with higher credit scores because of its higher payout per approval.
- The lender routing analysis basically produced a projected expected revenue improvement of approximately 43.31%.

## Technologies Used

- Python 3.13
- Scikit-learn 1.6.1
- Pandas 2.2.3
- NumPy 2.4.6
- Streamlit 1.67.0
- GitHub

## Limitations

It's important to note that predicted approval probabilities and expected revenue are estimates rather than guaranteed outcomes. Also this application is intended for educational purposes only and is not designed for actual lending decisions.
