# Credit Risk Assessment

## Overview
This project predicts **loan default risk** using **probability, statistics, and logistic regression**.  
Applicants are classified into **Low, Medium, and High risk** based on predicted default probability.

## Dataset
- 32,581 loan records  
- Target: `loan_status` (0 = No Default, 1 = Default)

## Methodology
- Exploratory Data Analysis (EDA)
- Conditional Probability Analysis
- Logistic Regression Model
- ROC–AUC and Confusion Matrix evaluation

## Results
- Accuracy: ~83.5%
- ROC–AUC: ~0.83
- Key risk factors: loan percent of income, interest rate

## Tools
Python, Pandas, Scikit-learn, Matplotlib, Seaborn

## Run
```bash
python app.py