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

# Premium design and readable text
st.markdown("""
<style>
.stApp {
    background-color: #f4f7fb !important;
    color: #1e293b !important;
}

.block-container {
    max-width: 850px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

h1, h2, h3, h4, p, label {
    color: #1e293b !important;
}

.title-box {
    background: linear-gradient(120deg, #102a43, #2563eb);
    padding: 25px;
    border-radius: 15px;
    margin-bottom: 25px;
}

.title-box h1,
.title-box p {
    color: white !important;
}

div[data-testid="stForm"] {
    background: white !important;
    padding: 20px;
    border-radius: 15px;
    border: 1px solid #dbe3ee;
}

div[data-testid="stNumberInput"] input {
    background: white !important;
    color: #1e293b !important;
}

div[data-testid="stWidgetLabel"] p {
    color: #334155 !important;
    font-weight: 600 !important;
}

div[data-testid="stMetric"] {
    background: white !important;
    border: 1px solid #dbe3ee;
    border-radius: 12px;
    padding: 15px;
}

div[data-testid="stMetricLabel"] p {
    color: #475569 !important;
}

div[data-testid="stMetricValue"] {
    color: #1d4ed8 !important;
}

div[data-testid="stFormSubmitButton"] button {
    background: #2563eb !important;
    color: white !important;
    border-radius: 10px;
    height: 45px;
}

div[data-testid="stFormSubmitButton"] button p {
    color: white !important;
}

div[data-testid="stExpander"] {
    background: white !important;
    border-radius: 12px;
}

div[data-testid="stExpander"] summary,
div[data-testid="stExpander"] summary span {
    color: #1e293b !important;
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
col1.metric("Model Accuracy", f"{accuracy * 100:.0f}%")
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

    result = model.predict(applicant)[0]

    # Loan duration
    months = term * 12

    # EMI calculation
    monthly_rate = interest / 100 / 12

    if monthly_rate == 0:
        emi = amount / months
    else:
        emi = (
            amount * monthly_rate *
            (1 + monthly_rate) ** months
        ) / ((1 + monthly_rate) ** months - 1)

    # Total repayment and interest
    total_payment = emi * months
    total_interest = total_payment - amount

    st.write("")

    # Approval result
    if result == "Approved":
        st.markdown("""
        <div style="
            background:#166534;
            color:white;
            padding:20px;
            border-radius:12px;
            text-align:center;
            font-size:22px;
            font-weight:bold;
        ">
            ✓ Loan Approved
        </div>
        """, unsafe_allow_html=True)

    else:
        st.markdown("""
        <div style="
            background:#991b1b;
            color:white;
            padding:20px;
            border-radius:12px;
            text-align:center;
            font-size:22px;
            font-weight:bold;
        ">
            ✕ Loan Rejected
        </div>
        """, unsafe_allow_html=True)

    st.write("")

    # Loan duration with white text
    st.markdown(f"""
    <div style="
        background:#1e3a8a;
        color:white;
        padding:18px;
        border-radius:12px;
        font-size:18px;
        font-weight:bold;
    ">
        Loan Duration: {term} Years ({months} Months)
    </div>
    """, unsafe_allow_html=True)

    st.write("")
    st.subheader("Loan Repayment Details")

    st.metric("Monthly EMI", f"₹{emi:,.2f}")
    st.metric("Total Interest", f"₹{total_interest:,.2f}")
    st.metric("Total Repayment Amount", f"₹{total_payment:,.2f}")

    # Annual interest rate with white text
    st.markdown(f"""
    <div style="
        background:#1e3a8a;
        color:white;
        padding:18px;
        border-radius:12px;
        font-size:18px;
        font-weight:bold;
    ">
        Annual Interest Rate: {interest:.2f}%
    </div>
    """, unsafe_allow_html=True)

# Dataset preview
with st.expander("View Dataset"):
    st.dataframe(data, use_container_width=True)

st.caption("Loan Approval Prediction | Machine Learning Project")