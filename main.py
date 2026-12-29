
import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


# --------------------------------
# 1. Page Configuration
# --------------------------------

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="👥",
    layout="wide"
)

st.title("👥 Customer Churn Prediction System")

st.write(
    "Predict whether a bank customer will stay "
    "or leave using Machine Learning."
)


# --------------------------------
# 2. Load and Train Model
# --------------------------------

@st.cache_resource
def train_model():

    df = pd.read_csv("Churn_Modelling.csv")

    # Remove unnecessary columns
    df = df.drop(
        columns=["RowNumber", "CustomerId", "Surname"],
        errors="ignore"
    )

    # Target column
    X = df.drop("Exited", axis=1)
    y = df["Exited"]

    # Identify numerical and categorical columns
    numeric_features = X.select_dtypes(
        include=np.number
    ).columns.tolist()

    categorical_features = X.select_dtypes(
        exclude=np.number
    ).columns.tolist()

    # Numerical preprocessing
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median"))
    ])

    # Categorical preprocessing
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    # Combine preprocessing
    preprocessor = ColumnTransformer(transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ])

    # Random Forest Classification Model
    model = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=100,
            max_depth=12,
            min_samples_leaf=2,
            random_state=42,
            class_weight="balanced",
            n_jobs=-1
        ))
    ])

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Train model
    model.fit(X_train, y_train)

    # Predict test data
    y_pred = model.predict(X_test)

    # Model evaluation
    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test, y_pred, zero_division=0
    )

    recall = recall_score(
        y_test, y_pred, zero_division=0
    )

    f1 = f1_score(
        y_test, y_pred, zero_division=0
    )

    cm = confusion_matrix(y_test, y_pred)

    return (
        model, df, X, y_test, y_pred,
        accuracy, precision, recall, f1,
        cm, numeric_features, categorical_features
    )


# --------------------------------
# 3. Train Model
# --------------------------------

try:

    (
        model, df, X, y_test, y_pred,
        accuracy, precision, recall, f1,
        cm, numeric_features, categorical_features
    ) = train_model()

except Exception as e:

    st.error(f"Error loading dataset or training model: {e}")
    st.stop()


st.success("Machine Learning Model Trained Successfully!")


# --------------------------------
# 4. Sidebar Navigation
# --------------------------------

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Page",
    [
        "Home",
        "Dataset",
        "Model Performance",
        "Predict Customer Churn"
    ]
)


# --------------------------------
# 5. Home Page
# --------------------------------

if page == "Home":

    st.subheader("Welcome to Customer Churn Prediction")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Customers",
        f"{len(df):,}"
    )

    col2.metric(
        "Total Features",
        len(X.columns)
    )

    col3.metric(
        "Churned Customers",
        int(df["Exited"].sum())
    )

    st.divider()

    st.subheader("About This Project")

    st.write(
        """
        This project predicts whether a bank customer
        is likely to leave the bank or continue using
        its services.

        **Algorithm:** Random Forest Classifier

        **Input:** Customer details such as age,
        credit score, geography, balance and salary.

        **Output:** Customer will Stay or Leave.
        """
    )

    st.subheader("Churn Distribution")

    churn_counts = df["Exited"].map({
        0: "Stayed",
        1: "Exited"
    }).value_counts()

    st.bar_chart(churn_counts)


# --------------------------------
# 6. Dataset Page
# --------------------------------

elif page == "Dataset":

    st.subheader("Customer Dataset Overview")

    st.write("First 10 Records")

    st.dataframe(
        df.head(10),
        use_container_width=True
    )

    col1, col2 = st.columns(2)

    with col1:

        st.write("Dataset Shape")

        st.write(df.shape)

    with col2:

        st.write("Missing Values")

        st.write(df.isnull().sum())

    st.subheader("Churn Statistics")

    st.write(
        df["Exited"].value_counts().rename({
            0: "Stayed",
            1: "Exited"
        })
    )


# --------------------------------
# 7. Model Performance
# --------------------------------

elif page == "Model Performance":

    st.subheader("Model Evaluation")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Accuracy",
        f"{accuracy * 100:.2f}%"
    )

    col2.metric(
        "Precision",
        f"{precision * 100:.2f}%"
    )

    col3.metric(
        "Recall",
        f"{recall * 100:.2f}%"
    )

    col4.metric(
        "F1 Score",
        f"{f1 * 100:.2f}%"
    )

    st.divider()

    st.subheader("Confusion Matrix")

    cm_df = pd.DataFrame(
        cm,
        index=["Actual Stay", "Actual Exit"],
        columns=["Predicted Stay", "Predicted Exit"]
    )

    st.dataframe(
        cm_df,
        use_container_width=True
    )

    st.subheader("Actual vs Predicted Results")

    results = pd.DataFrame({
        "Actual": np.asarray(y_test),
        "Predicted": y_pred
    })

    st.dataframe(
        results.head(20),
        use_container_width=True
    )

    st.subheader("Classification Report")

    report = classification_report(
        y_test,
        y_pred,
        target_names=["Stayed", "Exited"],
        output_dict=True,
        zero_division=0
    )

    st.dataframe(
        pd.DataFrame(report).transpose(),
        use_container_width=True
    )


# --------------------------------
# 8. Prediction Page
# --------------------------------

elif page == "Predict Customer Churn":

    st.subheader("Enter Customer Details")

    st.write(
        "Fill in the customer information "
        "to predict their churn status."
    )

    with st.form("churn_prediction_form"):

        input_data = {}

        col1, col2 = st.columns(2)

        # Numerical inputs
        with col1:

            st.write("### Numerical Details")

            for feature in numeric_features:

                median_value = X[feature].median()

                if pd.isna(median_value):
                    median_value = 0

                input_data[feature] = st.number_input(
                    feature,
                    value=float(median_value),
                    step=1.0
                )

        # Categorical inputs
        with col2:

            st.write("### Customer Information")

            for feature in categorical_features:

                options = sorted(
                    X[feature].dropna().unique().tolist()
                )

                if options:

                    input_data[feature] = st.selectbox(
                        feature,
                        options
                    )

        submit = st.form_submit_button(
            "Predict Customer Churn",
            use_container_width=True
        )

    if submit:

        new_customer = pd.DataFrame(
            [input_data],
            columns=X.columns
        )

        prediction = model.predict(new_customer)[0]

        probability = model.predict_proba(
            new_customer
        )[0][1]

        st.divider()

        st.subheader("Prediction Result")

        col1, col2 = st.columns(2)

        with col1:

            if prediction == 1:

                st.error("Customer is predicted to leave.")

            else:

                st.success("Customer is predicted to stay.")

        with col2:

            st.metric(
                "Predicted Churn Probability",
                f"{probability * 100:.2f}%"
            )

        st.progress(float(probability))

        st.caption(
            "Probability is the model's estimated likelihood "
            "of the customer belonging to the churn class."
        )


# --------------------------------
# 9. Footer
# --------------------------------

st.divider()

st.caption(
    "Customer Churn Prediction | "
    "Machine Learning Project"
)
