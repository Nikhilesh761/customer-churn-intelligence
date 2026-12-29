"""Churn command centre. Run: python -m streamlit run app.py"""
import os
import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

DATA = "WA_Fn-UseC_-Telco-Customer-Churn.csv"
AI_MODEL = "gemini-3.8-flash"
RED, AMBER, TEAL = "#ff5d73", "#ffb454", "#2dd4bf"

st.set_page_config(page_title="Churn Command Centre",
                   page_icon=":material/monitoring:", layout="wide")
st.markdown("""<style>
[data-testid="stMetric"] {border-left: 4px solid #2dd4bf; padding: .6rem 1rem;
  background: rgba(45,212,191,.08); border-radius: 6px;}
</style>""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    return joblib.load("model.joblib")


pipe, threshold = load_model()
FEATURES = list(pipe.feature_names_in_)


def score(frame):
    frame = frame.copy()
    frame["TotalCharges"] = pd.to_numeric(
        frame["TotalCharges"], errors="coerce").fillna(0)
    frame["risk"] = pipe.predict_proba(frame[FEATURES])[:, 1]
    frame["at_risk"] = frame["risk"] >= threshold
    return frame


def ask_ai(prompt):
    if not api_key:
        st.info("Add your Gemini API key in the sidebar to use AI features.",
                icon=":material/key:")
        return None
    try:
        from google import genai
        client = genai.Client(api_key=api_key)
        with st.spinner("Thinking..."):
            return client.models.generate_content(
                model=AI_MODEL, contents=prompt).text
    except Exception as e:
        st.error(f"AI request failed: {e}", icon=":material/error:")


with st.sidebar:
    st.header(":material/settings: Setup")
    upload = st.file_uploader("Customer data (CSV)", type="csv")
    api_key = st.text_input("Gemini API key", type="password",
                            value=os.getenv("GEMINI_API_KEY", ""))
    st.caption("Free key from Google AI Studio. Free-tier prompts may be used "
               "by Google, so don't send real customer data.")

source = upload or (DATA if os.path.exists(DATA) else None)
st.title(":material/monitoring: Churn Command Centre")
if source is None:
    st.info("Upload a customer CSV in the sidebar.", icon=":material/upload_file:")
    st.stop()
try:
    raw = pd.read_csv(source)
except Exception:
    st.error("This file couldn't be read. Upload a valid CSV.")
    st.stop()
missing = set(FEATURES + ["customerID"]) - set(raw.columns)
if missing:
    st.error(f"Missing columns: {', '.join(sorted(missing))}")
    st.stop()
if raw.empty:
    st.error("The file has no customer rows.")
    st.stop()
try:
    df = score(raw)
except (ValueError, TypeError):
    st.error("Some values are the wrong type. Numeric columns must contain numbers.")
    st.stop()
lost = df.loc[df["at_risk"], "MonthlyCharges"].sum()

overview, check, people, assistant, about = st.tabs([
    ":material/dashboard: Dashboard", ":material/person_search: Check a customer",
    ":material/group: Priority list", ":material/smart_toy: AI assistant",
    ":material/info: About"])

with overview:
    a, b, c, d = st.columns(4)
    a.metric(":material/group: Customers", f"{len(df):,}")
    b.metric(":material/warning: At risk", f"{df['at_risk'].sum():,}")
    c.metric(":material/percent: Share at risk", f"{df['at_risk'].mean():.0%}")
    d.metric(":material/payments: Monthly revenue at risk", f"{lost:,.0f}")
    left, right = st.columns(2)
    by = left.selectbox("Compare risk by",
                        ["Contract", "InternetService", "PaymentMethod", "TechSupport"])
    share = df.groupby(by, as_index=False)["risk"].mean()
    fig = px.bar(share, x=by, y="risk", color_discrete_sequence=[TEAL])
    fig.update_layout(yaxis_tickformat=".0%", yaxis_title="Average churn risk")
    left.plotly_chart(fig)
    right.write("Tenure and monthly charge (sample of customers)")
    pts = df.sample(min(1500, len(df)), random_state=1)
    right.plotly_chart(px.scatter(
        pts, x="tenure", y="MonthlyCharges", color="risk",
        color_continuous_scale=[TEAL, AMBER, RED]))

with check:
    form, result = st.columns([3, 2])
    with form:
        x, y, z = st.columns(3)
        row = {
            "gender": x.radio("Gender", ["Female", "Male"], horizontal=True),
            "SeniorCitizen": int(x.toggle("Senior citizen")),
            "Partner": x.selectbox("Partner", ["No", "Yes"]),
            "Dependents": x.selectbox("Dependents", ["No", "Yes"]),
            "tenure": y.slider("Months as customer", 0, 72, 6),
            "MonthlyCharges": y.number_input("Monthly charge", 0.0, 200.0, 75.0),
            "Contract": y.selectbox("Contract", ["Month-to-month", "One year", "Two year"]),
            "PaymentMethod": y.selectbox("Payment method", [
                "Electronic check", "Mailed check",
                "Bank transfer (automatic)", "Credit card (automatic)"]),
            "PaperlessBilling": z.selectbox("Paperless billing", ["Yes", "No"]),
            "PhoneService": z.selectbox("Phone service", ["Yes", "No"]),
            "InternetService": z.selectbox("Internet", ["Fiber optic", "DSL", "No"]),
        }
        row["MultipleLines"] = (
            ("Yes" if z.toggle("Multiple lines") else "No")
            if row["PhoneService"] == "Yes" else "No phone service")
        st.write("Add-ons")
        cols = st.columns(3)
        addons = ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
                  "TechSupport", "StreamingTV", "StreamingMovies"]
        for i, name in enumerate(addons):
            if row["InternetService"] == "No":
                row[name] = "No internet service"
            else:
                row[name] = "Yes" if cols[i % 3].checkbox(name) else "No"
        row["TotalCharges"] = row["tenure"] * row["MonthlyCharges"]

    risk = score(pd.DataFrame([row]))["risk"].iloc[0]
    with result:
        colour = RED if risk >= threshold else TEAL
        gauge = go.Figure(go.Indicator(
            mode="gauge+number", value=risk * 100, number={"suffix": "%"},
            gauge={"axis": {"range": [0, 100]}, "bar": {"color": colour},
                   "threshold": {"value": threshold * 100,
                                 "line": {"color": AMBER, "width": 4}}}))
        gauge.update_layout(height=260, margin=dict(t=30, b=10))
        st.plotly_chart(gauge)
        if risk >= threshold:
            st.error("Likely to leave. Contact this customer.", icon=":material/warning:")
        else:
            st.success("Likely to stay.", icon=":material/check_circle:")

        options = {"Move to a one-year contract": {"Contract": "One year"},
                   "Move to a two-year contract": {"Contract": "Two year"}}
        if row["InternetService"] != "No":
            options["Add tech support"] = {"TechSupport": "Yes"}
            options["Add online security"] = {"OnlineSecurity": "Yes"}
        st.write("What the model predicts if you change one thing")
        for label, change in options.items():
            new = score(pd.DataFrame([{**row, **change}]))["risk"].iloc[0]
            if new < risk - 0.005:
                st.write(f":material/trending_down: {label}: {new:.0%}")
        st.caption("These are model estimates, not proof the change will work.")

        if st.button("Write a retention plan", icon=":material/auto_awesome:"):
            answer = ask_ai(
                "You advise a telecom retention team. Give 3 short actions and "
                f"a friendly message to send. Churn risk {risk:.0%}. "
                f"Customer: {row}. Do not invent discounts or prices.")
            if answer:
                st.markdown(answer)

with people:
    low = st.slider("Show customers with risk of at least", 0, 100,
                    int(threshold * 100)) / 100
    cols = ["customerID", "risk", "tenure", "Contract", "MonthlyCharges"]
    top = df[df["risk"] >= low].sort_values("risk", ascending=False)[cols]
    st.dataframe(top, hide_index=True, column_config={
        "risk": st.column_config.ProgressColumn("Churn risk", min_value=0, max_value=1)})
    st.download_button("Download list", top.to_csv(index=False), "priority.csv",
                       icon=":material/download:")

with assistant:
    question = st.chat_input("Ask about your churn numbers")
    if question:
        st.chat_message("user").write(question)
        summary = {c: df.groupby(c)["risk"].mean().round(2).to_dict()
                   for c in ["Contract", "InternetService", "PaymentMethod", "TechSupport"]}
        answer = ask_ai(
            "Answer briefly using only these figures. Say if they can't answer. "
            f"Customers {len(df)}, at risk {int(df['at_risk'].sum())}, monthly "
            f"revenue at risk {lost:.0f}, average risk by group {summary}. "
            f"Question: {question}")
        if answer:
            st.chat_message("assistant").write(answer)

with about:
    st.markdown(f"""
### What this does
It estimates which telecom customers are likely to leave, so a team knows whom to contact first.

### What we measure
- **Churn risk:** the model's estimate that a customer leaves.
- **At risk:** risk of {threshold:.0%} or higher.
- **Monthly revenue at risk:** total monthly charges of at-risk customers.

### How it works
Logistic regression, random forest and XGBoost were compared with 5-fold cross-validation.
XGBoost scored highest, though only slightly. It was then tested on 20% of customers
held back from training.

### How well it did on those held-back customers
- **AUC 0.845:** how well it ranks leavers above stayers (0.5 is guessing, 1 is perfect).
- **Recall 77%:** share of actual leavers it caught.
- **Precision 53%:** share of flagged customers who actually left.

### Are the percentages believable?
On held-back customers they tracked reality closely: the group scored 60% to 80% left 70% of the time.
The model was overconfident above 80%, where 78% actually left.

### Limits
This uses IBM's public sample dataset, not a live business. It has not been tested on newer
data or another company. What-if results show model behaviour, not proven cause and effect.
""")
