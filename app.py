import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import (
    RandomForestClassifier,
    AdaBoostClassifier,
    GradientBoostingClassifier,
    VotingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    roc_curve,
)

# ---------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------
st.set_page_config(
    page_title="Telecom Customer Churn Prediction",
    page_icon="📈",
    layout="wide",
)

st.title("📈 Telecom Customer Churn Prediction Capstone")
st.markdown(
    "Predict customer attrition and explore key churn drivers using the **IBM Telco Customer Churn** dataset "
    "and an 8-model Machine Learning benchmark."
)

# ---------------------------------------------------------
# 1. Load & Clean Dataset (Cached)
# ---------------------------------------------------------
@st.cache_data
def load_and_clean_data(csv_path: str = "Telco_Customer_Churn.csv") -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df = df.drop(["customerID"], axis=1)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df.drop(labels=df[df["tenure"] == 0].index, axis=0, inplace=True)
    df["TotalCharges"].fillna(df["TotalCharges"].mean(), inplace=True)
    df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})

    # 6-month tenure buckets (matching your notebook feature engineering)
    df["tenure_bucket"] = pd.cut(
        df["tenure"],
        bins=range(0, 73, 6),
        labels=[f"{i+1}-{i+6}m" for i in range(0, 72, 6)],
    )
    return df.reset_index(drop=True)


# ---------------------------------------------------------
# 2. Preprocess & Train All 8 Models (Cached)
# ---------------------------------------------------------
@st.cache_resource
def train_all_models(df: pd.DataFrame):
    df_encoded = df.copy()
    encoders = {}
    for col in df_encoded.select_dtypes(include=["object", "category", "string"]).columns:
        le = LabelEncoder()
        df_encoded[col] = le.fit_transform(df_encoded[col].astype(str))
        encoders[col] = le

    X = df_encoded.drop(columns=["Churn"])
    y = df_encoded["Churn"].to_numpy().ravel()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, random_state=40, stratify=y
    )

    num_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
    scaler = StandardScaler()
    X_train[num_cols] = scaler.fit_transform(X_train[num_cols])
    X_test[num_cols] = scaler.transform(X_test[num_cols])

    clf1 = GradientBoostingClassifier(random_state=40)
    clf2 = LogisticRegression()
    clf3 = AdaBoostClassifier(random_state=40)

    models = {
        "Voting Classifier (GBC+LR+AdaBoost)": VotingClassifier(
            estimators=[("gbc", clf1), ("lr", clf2), ("abc", clf3)],
            voting="soft",
        ),
        "AdaBoost": AdaBoostClassifier(random_state=40),
        "Random Forest": RandomForestClassifier(
            n_estimators=500,
            oob_score=True,
            n_jobs=-1,
            random_state=50,
            max_features="sqrt",
            max_leaf_nodes=30,
        ),
        "Gradient Boosting": GradientBoostingClassifier(random_state=40),
        "Logistic Regression": LogisticRegression(),
        "SVC": SVC(random_state=1, probability=True),
        "KNN (k=11)": KNeighborsClassifier(n_neighbors=11),
        "Decision Tree": DecisionTreeClassifier(random_state=40),
    }

    results = []
    trained_models = {}
    predictions_store = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

        trained_models[name] = model
        predictions_store[name] = (y_pred, y_prob)

        results.append(
            {
                "Model": name,
                "Accuracy": round(accuracy_score(y_test, y_pred), 4),
                "Precision": round(precision_score(y_test, y_pred), 4),
                "Recall": round(recall_score(y_test, y_pred), 4),
                "F1-Score": round(f1_score(y_test, y_pred), 4),
                "ROC-AUC": round(roc_auc_score(y_test, y_prob), 4),
            }
        )

    comparison_df = pd.DataFrame(results).sort_values(by="Accuracy", ascending=False).reset_index(drop=True)
    return (
        trained_models,
        comparison_df,
        encoders,
        scaler,
        X.columns.tolist(),
        num_cols,
        y_test,
        predictions_store,
    )


try:
    df = load_and_clean_data()
    (
        trained_models,
        comparison_df,
        encoders,
        scaler,
        feature_cols,
        num_cols,
        y_test,
        predictions_store,
    ) = train_all_models(df)
except FileNotFoundError:
    st.error("`Telco_Customer_Churn.csv` was not found in the repository root. Please upload it alongside `app.py`.")
    st.stop()

# ---------------------------------------------------------
# Top KPI Summary Metrics
# ---------------------------------------------------------
col1, col2, col3, col4 = st.columns(4)
col1.metric("Cleaned Customers", f"{len(df):,}")
col2.metric("Overall Churn Rate", f"{(df['Churn'] == 'Yes').mean() * 100:.2f}%")
col3.metric("Best Model", "Soft Voting Classifier")
col4.metric("Best Test Accuracy / AUC", f"{comparison_df.loc[0, 'Accuracy']*100:.2f}% / {comparison_df.loc[0, 'ROC-AUC']:.3f}")

st.divider()

# ---------------------------------------------------------
# Main Navigation Tabs
# ---------------------------------------------------------
tab_predict, tab_eda, tab_models = st.tabs(
    ["🔮 Live Churn Predictor", "📊 EDA & Visualizations", "🏆 Model Evaluation & Comparison"]
)

# =========================================================
# TAB 1: LIVE CHURN PREDICTOR
# =========================================================
with tab_predict:
    st.subheader("Predict Churn Probability for an Individual Customer")

    selected_model_name = st.selectbox(
        "Select Classification Model",
        options=list(trained_models.keys()),
        index=0,
    )

    with st.form("churn_prediction_form"):
        c1, c2, c3 = st.columns(3)

        with c1:
            st.markdown("**Demographics**")
            gender = st.selectbox("Gender", ["Female", "Male"])
            senior_citizen = st.selectbox("Senior Citizen", ["No", "Yes"])
            partner = st.selectbox("Partner", ["Yes", "No"])
            dependents = st.selectbox("Dependents", ["No", "Yes"])
            tenure = st.slider("Tenure (Months)", min_value=1, max_value=72, value=12)

        with c2:
            st.markdown("**Subscribed Services**")
            phone_service = st.selectbox("Phone Service", ["Yes", "No"])
            multiple_lines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
            internet_service = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
            online_security = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
            online_backup = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])
            device_protection = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])

        with c3:
            st.markdown("**Support, Streaming & Billing**")
            tech_support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
            streaming_tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
            streaming_movies = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])
            contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
            paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
            payment_method = st.selectbox(
                "Payment Method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)",
                ],
            )
            monthly_charges = st.number_input("Monthly Charges ($)", min_value=18.0, max_value=120.0, value=70.0, step=0.5)
            total_charges = st.number_input(
                "Total Charges ($)",
                min_value=18.0,
                max_value=9000.0,
                value=float(round(tenure * monthly_charges, 2)),
                step=10.0,
            )

        submitted = st.form_submit_button("Predict Customer Churn", use_container_width=True)

    if submitted:
        bucket_idx = (tenure - 1) // 6
        tenure_bucket = f"{bucket_idx * 6 + 1}-{bucket_idx * 6 + 6}m"

        input_dict = {
            "gender": gender,
            "SeniorCitizen": senior_citizen,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone_service,
            "MultipleLines": multiple_lines,
            "InternetService": internet_service,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device_protection,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
            "Contract": contract,
            "PaperlessBilling": paperless_billing,
            "PaymentMethod": payment_method,
            "MonthlyCharges": monthly_charges,
            "TotalCharges": total_charges,
            "tenure_bucket": tenure_bucket,
        }

        input_df = pd.DataFrame([input_dict])[feature_cols]

        for col in feature_cols:
            if col in encoders:
                input_df[col] = encoders[col].transform(input_df[col].astype(str))

        input_df[num_cols] = scaler.transform(input_df[num_cols])

        model = trained_models[selected_model_name]
        pred_class = model.predict(input_df)[0]
        churn_prob = model.predict_proba(input_df)[0][1]

        st.markdown("### Prediction Result")
        r1, r2 = st.columns(2)
        with r1:
            if pred_class == 1:
                st.error(f"⚠️ **High Risk: Customer is Likely to CHURN** (Probability: {churn_prob*100:.1f}%)")
            else:
                st.success(f"✅ **Low Risk: Customer is Likely to STAY** (Churn Probability: {churn_prob*100:.1f}%)")
        with r2:
            st.progress(float(churn_prob))
            if churn_prob >= 0.50:
                st.info(
                    "**Recommended Retention Action:** Offer a discounted 1-year contract upgrade, "
                    "auto-pay bill credit, or complimentary Online Security / Tech Support trial."
                )

# =========================================================
# TAB 2: EDA & VISUALIZATIONS
# =========================================================
with tab_eda:
    st.subheader("Exploratory Data Analysis (Cleaned Dataset, n = 7,032)")

    row1_col1, row1_col2 = st.columns(2)

    with row1_col1:
        fig1, ax1 = plt.subplots(figsize=(6, 4))
        sns.countplot(
            data=df,
            x="Contract",
            hue="Churn",
            order=["Month-to-month", "One year", "Two year"],
            palette=["#2b8cbe", "#e34a33"],
            ax=ax1,
        )
        ax1.set_title("Customer Count by Contract & Churn")
        ax1.set_xlabel("Contract Type")
        ax1.set_ylabel("Customers")
        st.pyplot(fig1)

    with row1_col2:
        fig2, ax2 = plt.subplots(figsize=(6, 4))
        sns.countplot(
            data=df,
            x="InternetService",
            hue="Churn",
            order=["Fiber optic", "DSL", "No"],
            palette=["#2b8cbe", "#e34a33"],
            ax=ax2,
        )
        ax2.set_title("Customer Count by Internet Service & Churn")
        ax2.set_xlabel("Internet Service")
        ax2.set_ylabel("Customers")
        st.pyplot(fig2)

    row2_col1, row2_col2 = st.columns(2)

    with row2_col1:
        fig3, ax3 = plt.subplots(figsize=(6, 4))
        sns.kdeplot(data=df, x="tenure", hue="Churn", fill=True, palette=["#2b8cbe", "#e34a33"], ax=ax3)
        ax3.set_title("Tenure (Months) Density by Churn")
        ax3.set_xlabel("Tenure (Months)")
        st.pyplot(fig3)

    with row2_col2:
        fig4, ax4 = plt.subplots(figsize=(6, 4))
        sns.boxplot(data=df, x="Churn", y="MonthlyCharges", palette=["#2b8cbe", "#e34a33"], ax=ax4)
        ax4.set_title("Monthly Charges ($) by Churn")
        ax4.set_ylabel("Monthly Charges ($)")
        st.pyplot(fig4)

    with st.expander("Preview Cleaned Dataset (First 20 Rows)"):
        st.dataframe(df.head(20), use_container_width=True)

# =========================================================
# TAB 3: MODEL EVALUATION & COMPARISON
# =========================================================
with tab_models:
    st.subheader("Benchmark Comparison Across All 8 Classification Models")
    st.dataframe(
        comparison_df.style.highlight_max(
            subset=["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"],
            color="#d1e7dd",
        ),
        use_container_width=True,
    )

    m_col1, m_col2 = st.columns(2)

    with m_col1:
        inspect_model = st.selectbox(
            "Inspect Confusion Matrix for Model:",
            options=comparison_df["Model"].tolist(),
            index=0,
        )
        y_pred_sel, _ = predictions_store[inspect_model]
        cm = confusion_matrix(y_test, y_pred_sel)

        fig_cm, ax_cm = plt.subplots(figsize=(5, 4))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=["No Churn (0)", "Churn (1)"],
            yticklabels=["No Churn (0)", "Churn (1)"],
            ax=ax_cm,
        )
        ax_cm.set_title(f"Confusion Matrix — {inspect_model}")
        ax_cm.set_xlabel("Predicted Label")
        ax_cm.set_ylabel("True Label")
        st.pyplot(fig_cm)

    with m_col2:
        fig_roc, ax_roc = plt.subplots(figsize=(6, 4.5))
        for name in comparison_df["Model"]:
            _, y_prob_m = predictions_store[name]
            fpr, tpr, _ = roc_curve(y_test, y_prob_m)
            auc_val = roc_auc_score(y_test, y_prob_m)
            ax_roc.plot(fpr, tpr, label=f"{name} (AUC={auc_val:.3f})")

        ax_roc.plot([0, 1], [0, 1], "k--", label="Random Baseline")
        ax_roc.set_title("ROC Curves — All 8 Models")
        ax_roc.set_xlabel("False Positive Rate")
        ax_roc.set_ylabel("True Positive Rate")
        ax_roc.legend(loc="lower right", fontsize=8)
        st.pyplot(fig_roc)