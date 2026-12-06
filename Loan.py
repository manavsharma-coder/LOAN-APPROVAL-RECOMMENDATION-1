import streamlit as st
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Page settings
st.set_page_config(
    page_title="Loan Approval Prediction",
    page_icon="🏦",
    layout="centered"
)

# Design and colors
st.markdown("""
<style>
.stApp {
    background:#f4f7fb !important;
    color:#1e293b !important;
}

.block-container {
    max-width:850px;
    padding-top:2rem;
    padding-bottom:3rem;
}

h1,h2,h3,h4,p,label {
    color:#1e293b !important;
}

/* Header */
.title-box {
    background:linear-gradient(120deg,#102a43,#2563eb);
    padding:25px;
    border-radius:15px;
    margin-bottom:25px;
}

.title-box h1,.title-box p {
    color:white !important;
}

/* Form */
div[data-testid="stForm"] {
    background:white !important;
    padding:20px;
    border-radius:15px;
    border:1px solid #dbe3ee;
}

/* Input fields */
div[data-testid="stNumberInput"] input {
    background:white !important;
    color:#1e293b !important;
    -webkit-text-fill-color:#1e293b !important;
}

/* Labels */
div[data-testid="stWidgetLabel"] p {
    color:#334155 !important;
    font-weight:600 !important;
}

/* Metrics */
div[data-testid="stMetric"] {
    background:white !important;
    border:1px solid #dbe3ee;
    border-radius:12px;
    padding:15px;
}

div[data-testid="stMetricLabel"] p {
    color:#475569 !important;
}

div[data-testid="stMetricValue"] {
    color:#1d4ed8 !important;
}

/* Submit button */
div[data-testid="stFormSubmitButton"] button {
    background:#2563eb !important;
    color:white !important;
    border-radius:10px;
    height:45px;
}

div[data-testid="stFormSubmitButton"] button p {
    color:white !important;
}

/* Success message */
div[data-testid="stAlert"]:has([data-testid="stAlertContentSuccess"]) {
    background:#166534 !important;
}

div[data-testid="stAlert"]:has([data-testid="stAlertContentSuccess"]) p,
div[data-testid="stAlert"]:has([data-testid="stAlertContentSuccess"]) svg {
    color:white !important;
    fill:white !important;
}

/* Error message */
div[data-testid="stAlert"]:has([data-testid="stAlertContentError"]) {
    background:#991b1b !important;
}

div[data-testid="stAlert"]:has([data-testid="stAlertContentError"]) p,
div[data-testid="stAlert"]:has([data-testid="stAlertContentError"]) svg {
    color:white !important;
    fill:white !important;
}

/* Info message */
div[data-testid="stAlert"]:has([data-testid="stAlertContentInfo"]) {
    background:#1e3a8a !important;
}

div[data-testid="stAlert"]:has([data-testid="stAlertContentInfo"]) p,
div[data-testid="stAlert"]:has([data-testid="stAlertContentInfo"]) svg {
    color:white !important;
    fill:white !important;
}

/* Expander */
div[data-testid="stExpander"] {
    background:white !important;
    border-radius:12px;
}

div[data-testid="stExpander"] summary,
div[data-testid="stExpander"] summary span {
    color:#1e293b !important;
}
</style>
""", unsafe_allow_html=True)

# Header
st.markdown("""
<div class="title-box">
    <h1>Loan Approval Prediction</h1>
    <p>Loan approval and repayment calculator</p>
</div>
""", unsafe_allow_html=True)

# Load dataset
@st.cache_data
def load_data():
    df = pd.read_csv("Loan.csv")
    df.columns = df.columns.str.strip()

    unwanted = [
        "index",
        "residential_assets_value",
        "commercial_assets_value",
        "luxury_assets_value",
        "bank_asset_value"
    ]

    df.drop(columns=unwanted, errors="ignore", inplace=True)
    df["loan_status"] = df["loan_status"].str.strip().str.title()

    return df

data = load_data()

# Prepare model
X = data.drop(columns=["loan_id", "loan_status"])
y = data["loan_status"]

numeric = X.select_dtypes(include="number").columns
categorical = X.select_dtypes(include="object").columns

preprocessor = ColumnTransformer([
    ("num", SimpleImputer(strategy="median"), numeric),
    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]), categorical)
])

model = Pipeline([
    ("prep", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000))
])

# Train and test model
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

model.fit(X_train, y_train)
accuracy = accuracy_score(y_test, model.predict(X_test))

# Information cards
col1, col2 = st.columns(2)
col1.metric("Model Accuracy", f"{accuracy*100:.0f}%")
col2.metric("Dataset Records", len(data))

st.subheader("Applicant Details")

# Applicant form
with st.form("loan_form"):
    left, right = st.columns(2)

    with left:
        dependents = st.number_input(
            "Number of Dependents", 0, 20, 2
        )

        education = st.selectbox(
            "Education", ["Graduate", "Not Graduate"]
        )

        employed = st.selectbox(
            "Self Employed", ["No", "Yes"]
        )

        income = st.number_input(
            "Annual Income (₹)", min_value=0, value=500000
        )

    with right:
        amount = st.number_input(
            "Loan Amount (₹)", min_value=1, value=1000000
        )

        term = st.selectbox(
            "Loan Duration (Years)",
            [1, 2, 3, 5, 10, 15, 20, 25, 30]
        )

        cibil = st.number_input(
            "CIBIL Score", 300, 900, 700
        )

    st.markdown("### Interest Details")

    interest = st.number_input(
        "Annual Interest Rate (%)",
        min_value=0.0,
        max_value=30.0,
        value=7.0,
        step=0.1
    )

    submit = st.form_submit_button(
        "Calculate & Predict",
        use_container_width=True
    )

# Prediction and EMI calculation
if submit:
    applicant = pd.DataFrame([{
        "no_of_dependents": dependents,
        "education": education,
        "self_employed": employed,
        "income_annum": income,
        "loan_amount": amount,
        "loan_term": term,
        "cibil_score": cibil
    }])

    applicant = applicant[X.columns]

    # EMI calculation
    months = term * 12
    monthly_rate = interest / 100 / 12

    if monthly_rate == 0:
        emi = amount / months
    else:
        emi = (
            amount * monthly_rate *
            (1 + monthly_rate) ** months
        ) / ((1 + monthly_rate) ** months - 1)

    monthly_income = income / 12

    # Financial eligibility check
    if monthly_income == 0 or emi > monthly_income * 0.40:
        result = "Rejected"
    else:
        result = model.predict(applicant)[0]

    total_payment = emi * months
    total_interest = total_payment - amount

    # Display result
    if result == "Approved":
        st.success("✓ Loan Approved")
    else:
        st.error("✕ Loan Rejected")

    st.subheader("Loan Repayment Details")

    st.metric("Monthly EMI", f"₹{emi:,.2f}")
    st.metric("Monthly Income", f"₹{monthly_income:,.2f}")
    st.metric("Total Interest", f"₹{total_interest:,.2f}")
    st.metric("Total Repayment", f"₹{total_payment:,.2f}")

    st.info(f"Loan Duration: {term} Years ({months} Months)")
    st.info(f"Annual Interest Rate: {interest:.2f}%")

# Dataset preview
with st.expander("View Dataset"):
    st.dataframe(data, use_container_width=True)

st.caption("Loan Approval Prediction | Machine Learning Project")
