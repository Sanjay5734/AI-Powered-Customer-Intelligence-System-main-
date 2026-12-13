

# Customer Churn Prediction Using Logistic Regression

## Overview
This project focuses on predicting whether a customer is likely to leave a telecom service using Logistic Regression.

## Link : https://churn-app-0xwi.onrender.com/

## Dataset
We used the IBM Telco Customer Churn Dataset, which contains customer information, service details, account information, and churn status.

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Imbalanced-learn (SMOTE)

## Project Workflow
1. Loaded the IBM Telco Customer Churn dataset.
2. Performed data analysis and preprocessing.
3. Divided the dataset into training and testing sets.
4. Trained a Logistic Regression model.
5. Applied SMOTE to handle class imbalance.
6. Evaluated the model using accuracy, precision, recall, and F1-score.

## Model Performance
After applying SMOTE, the model's recall improved from approximately **55% to 80%**.

This helped the model identify more customers who were likely to leave the service.

## Conclusion
Logistic Regression with SMOTE improved the identification of potential customers who might churn. This project demonstrates how machine learning can help businesses identify at-risk customers and support better customer retention decisions.
### 4. Launch the Interactive Dashboard
Launch the Streamlit web platform:
```powershell
streamlit run app.py
```
Open your browser at `http://localhost:8501`.
