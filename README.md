# 👥 Customer Churn Prediction System

## 📌 Project Overview

Customer Churn Prediction is a Machine Learning-based project developed using Python. It predicts whether a bank customer is likely to leave the bank or continue using its services.

The project uses the **Random Forest Classifier** algorithm to analyze customer information and predict customer churn.

It also provides an interactive web application built using Streamlit, where users can explore the dataset, view model performance, and predict customer churn by entering customer details.

## 🎯 Objectives

- To understand customer churn using Machine Learning.
- To analyze customer information and identify churn patterns.
- To build a predictive model using the Random Forest algorithm.
- To evaluate the performance of the trained model.
- To provide an interactive interface for customer churn prediction.

## 🛠️ Technologies Used

- **Python** – Programming language.
- **Pandas** – Data manipulation and analysis.
- **NumPy** – Numerical operations.
- **Scikit-learn** – Machine Learning model development and evaluation.
- **Streamlit** – Interactive web application.

## 📂 Project Structure

```text
Churn_Modelling/
│
├── Churn_Modelling.csv
├── main.py
├── requirements.txt
├── dockerfile
├── .dockerignore
└── README.md
```

## 📊 Dataset Information

The project uses the `Churn_Modelling.csv` dataset, which contains bank customer information.

Some important customer attributes include:

- Credit Score
- Geography
- Gender
- Age
- Tenure
- Balance
- Number of Products
- Credit Card
- Active Membership
- Estimated Salary

**Target Variable:** `Exited`

- 0 – Customer stayed with the bank.
- 1 – Customer left the bank.

## 🤖 Machine Learning Algorithm

This project uses the **Random Forest Classifier** algorithm.

Random Forest is a supervised Machine Learning algorithm that combines multiple decision trees to make predictions.

It is used to classify customers into two categories:

- Stayed – Customer is likely to continue using bank services.
- Exited – Customer is likely to leave the bank.

## ✨ Project Features

### 1. Home Page
- Displays total customers.
- Shows total features.
- Displays churned customer statistics.
- Shows customer churn distribution.

### 2. Dataset Overview
- Displays the first 10 dataset records.
- Shows dataset shape.
- Displays missing values.
- Provides churn statistics.

### 3. Model Performance
- Accuracy Score
- Precision Score
- Recall Score
- F1 Score
- Confusion Matrix
- Classification Report
- Actual vs Predicted Results

### 4. Customer Churn Prediction
- Allows users to enter customer details.
- Predicts whether a customer will stay or leave.
- Displays the predicted churn probability.

## ⚙️ Installation and Setup

Follow these steps to run the project on your computer.

**Step 1: Clone the repository**

```bash
git clone https://github.com/prajaktalohar30pl-svg/Churn_Modelling.git
```

**Step 2: Open the project folder**

```bash
cd Churn_Modelling
```

**Step 3: Install the required libraries**

```bash
pip install -r requirements.txt
```

**Step 4: Run the application**

```bash
streamlit run main.py
```

**Step 5: Open the application**

Streamlit will provide a local URL in your terminal. Open that URL in your browser to use the application.

## 📈 Model Evaluation

The model is evaluated using the following performance metrics:

- Accuracy – Measures the overall correctness of predictions.
- Precision – Measures how many predicted churn cases are actually churn cases.
- Recall – Measures how many actual churn cases are correctly identified.
- F1 Score – Combines precision and recall into one metric.

The application displays the actual evaluation results when the model is trained.

## 📸 Application Screenshots

Screenshots of the working application will be added here.

**Home Page**

_Add your Home Page screenshot here._

**Dataset Overview**

_Add your Dataset screenshot here._

**Model Performance**

_Add your Model Performance screenshot here._

**Customer Churn Prediction**

_Add your Prediction Page screenshot here._

## 🎓 Learning Outcomes

Through this project, I learned:

- Basics of Machine Learning and supervised learning.
- Data preprocessing and handling missing values.
- Training and testing a Machine Learning model.
- Using the Random Forest Classifier.
- Evaluating model performance.
- Building an interactive application using Streamlit.
- Integrating Machine Learning with a real-world application.

## 🔮 Future Improvements

- Improve prediction performance through model tuning.
- Add more interactive visualizations.
- Deploy the application online.
- Explore additional Machine Learning algorithms.

## 👩‍💻 Author

**Prajakta Lohar**

BCA Student

GitHub: [prajaktalohar30pl-svg](https://github.com/prajaktalohar30pl-svg)

---

⭐ If you find this project useful, consider giving this repository a star!

**Project: Customer Churn Prediction System**
