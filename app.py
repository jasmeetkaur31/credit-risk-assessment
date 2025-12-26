import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    roc_curve
)
# 1. Load Dataset
df = pd.read_csv("data/loan_data.csv")

print("\nDataset Info:")
print(df.info())

# 2. Exploratory Data Analysis (EDA)
# Default distribution
print("\nLoan Status Distribution:")
print(df['loan_status'].value_counts(normalize=True))

# Income vs Default
sns.boxplot(x='loan_status', y='person_income', data=df)
plt.title("Person Income vs Loan Default")
plt.xlabel("Loan Status (0 = No Default, 1 = Default)")
plt.ylabel("Income")
plt.show()

# Interest Rate vs Default
sns.boxplot(x='loan_status', y='loan_int_rate', data=df)
plt.title("Interest Rate vs Loan Default")
plt.show()

# 3. Probability (Conditional Probability)
income_threshold = df['person_income'].quantile(0.25)

low_income = df[df['person_income'] < income_threshold]
prob_default_low_income = low_income['loan_status'].mean()

print("\nP(Default | Low Income):", round(prob_default_low_income, 3))

# 4. Feature Selection
X = df[
    [
        'person_income',
        'loan_amnt',
        'loan_int_rate',
        'loan_percent_income',
        'person_emp_length',
        'cb_person_cred_hist_length'
    ]
]

y = df['loan_status']

# Handle missing values
X = X.fillna(X.median())

# 5. Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 6. Feature Scaling
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 7. Logistic Regression Model
model = LogisticRegression(max_iter=1000)
model.fit(X_train_scaled, y_train)

# 8. Model Evaluation
y_pred = model.predict(X_test_scaled)
y_prob = model.predict_proba(X_test_scaled)[:, 1]

print("\nAccuracy:", round(accuracy_score(y_test, y_pred), 3))
print("ROC-AUC:", round(roc_auc_score(y_test, y_prob), 3))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()

# 9. ROC Curve
fpr, tpr, _ = roc_curve(y_test, y_prob)

plt.plot(fpr, tpr, label="Logistic Regression")
plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.show()

# 10. Feature Importance
coefficients = pd.DataFrame({
    'Feature': X.columns,
    'Coefficient': model.coef_[0]
}).sort_values(by='Coefficient', ascending=False)

print("\nFeature Importance:")
print(coefficients)

# 11. Risk Classification
def risk_category(prob):
    if prob >= 0.7:
        return "High Risk"
    elif prob >= 0.4:
        return "Medium Risk"
    else:
        return "Low Risk"

df['default_probability'] = model.predict_proba(
    scaler.transform(X)
)[:, 1]

df['risk_category'] = df['default_probability'].apply(risk_category)

print("\nSample Risk Classification:")
print(df[['person_income', 'loan_amnt', 'default_probability', 'risk_category']].head())