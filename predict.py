
import pandas as pd
import joblib

# Load trained model
model = joblib.load("models/best_churn_model.pkl")

# New customer information
new_customer = pd.DataFrame([{
    "gender": "Male",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 12,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "Yes",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 85.50,
    "TotalCharges": 1026.00
}])

# Prediction
prediction = model.predict(new_customer)[0]
probability = model.predict_proba(new_customer)[0][1]

print("\nCUSTOMER CHURN PREDICTION")
print("------------------------")

print("Churn probability:", round(probability * 100, 2), "%")

if prediction == 1:
    print("Status: CUSTOMER LIKELY TO LEAVE")
else:
    print("Status: CUSTOMER LIKELY TO STAY")
