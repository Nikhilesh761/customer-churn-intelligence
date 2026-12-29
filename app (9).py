"""Churn command centre. Run: python -m streamlit run app.py"""
import os
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

DATA = "WA_Fn-UseC_-Telco-Customer-Churn.csv"
AI_MODEL = "gemini-3.8-flash"
RED, AMBER, TEAL = "#ff5d73", "#ffb454", "#2dd4bf"

st.set_page_config(page_title="Churn Command Centre",
                   page_icon=":material/monitoring:", layout="wide")
st.markdown("""<style>
[data-testid="stMetric"] {border-left: 4px solid #2dd4bf; padding: .6rem 1rem;
  background: rgba(45,212,191,.08); border-radius: 6px;}
</style>""", unsafe_allow_html=True)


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



@st.cache_resource(show_spinner="Training and comparing three models...", max_entries=5)
def train(X, y):
    nums = X.select_dtypes("number").columns.tolist()
    cats = [c for c in X.columns if c not in nums]
    prep = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), nums),
        ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                              OneHotEncoder(handle_unknown="ignore")), cats)])
    models = {
        "Logistic regression": LogisticRegression(max_iter=3000),
        "Random forest": RandomForestClassifier(
            n_estimators=200, min_samples_leaf=5, random_state=42),
        "XGBoost": XGBClassifier(
            n_estimators=200, max_depth=3, learning_rate=0.05, random_state=42)}
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    results = {}
    for name, model in models.items():
        p = Pipeline([("prep", prep), ("model", model)])
        oof = cross_val_predict(p, X_tr, y_tr, cv=cv, method="predict_proba")[:, 1]
        results[name] = (roc_auc_score(y_tr, oof), p, oof)
    best = max(results, key=lambda n: results[n][0])
    _, pipe, oof = results[best]
    prec, rec, cuts = precision_recall_curve(y_tr, oof)
    f1 = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-9)
    cut = float(cuts[np.argmax(f1)])
    test = pipe.fit(X_tr, y_tr).predict_proba(X_te)[:, 1]
    stats = {"model": best, "auc": roc_auc_score(y_te, test),
             "precision": precision_score(y_te, test >= cut, zero_division=0),
             "recall": recall_score(y_te, test >= cut)}
    # Each known customer is scored by a model that did not train on them
    honest = cross_val_predict(pipe, X, y, cv=cv, method="predict_proba")[:, 1]
    return pipe.fit(X, y), cut, stats, honest


def guess(columns, words):
    return next((c for w in words for c in columns if w in c.lower()), None)


with st.sidebar:
    st.header(":material/settings: Setup")
    upload = st.file_uploader("Customer data (CSV)", type="csv")

st.title(":material/monitoring: Churn Command Centre")
source = upload or (DATA if os.path.exists(DATA) else None)
if source is None:
    st.info("Upload a customer CSV in the sidebar.", icon=":material/upload_file:")
    st.stop()
try:
    raw = pd.read_csv(source, sep=None, engine="python")
except Exception:
    st.error("This file couldn't be read. Upload a valid CSV.")
    st.stop()

with st.sidebar:
    names = list(raw.columns)
    found = guess(names, ["churn", "exited", "attrition", "left", "cancel"])
    target = st.selectbox("Which column says who left?", names,
                          index=names.index(found) if found else None)
if target is None:
    st.info("Choose the churn column in the sidebar.")
    st.stop()
values = sorted(raw[target].dropna().unique().tolist(), key=str)
if len(values) != 2:
    st.error("The churn column must have exactly two values, such as Yes/No or 1/0.")
    st.stop()

with st.sidebar:
    yes = [i for i, v in enumerate(values)
           if str(v).strip().lower() in ("1", "1.0", "yes", "true", "churned", "left")]
    positive = st.selectbox("Which value means they left?", values,
                            index=yes[0] if yes else 1)
    others = [c for c in names if c != target]
    ids = [c for c in others if c.lower().endswith("id")]
    id_col = st.selectbox("Customer ID column (optional)", ["None"] + others,
                          index=others.index(ids[0]) + 1 if ids else 0)
    money = guess(others, ["monthlycharge", "monthly", "revenue", "charge", "amount"])
    money_col = st.selectbox("Monthly revenue column (optional)", ["None"] + others,
                             index=others.index(money) + 1 if money else 0)
    skip = st.multiselect("Columns to ignore", [c for c in others if c != id_col],
                          help="Remove anything only known after a customer leaves.")
    api_key = st.text_input("Gemini API key (for AI features)", type="password",
                            value=os.getenv("GEMINI_API_KEY", ""))
    st.caption("Free-tier prompts may be used by Google. Don't send real customer data.")

X = raw.drop(columns=[target, *skip] + ([id_col] if id_col != "None" else []))
for c in X.select_dtypes(exclude="number").columns:
    number = pd.to_numeric(X[c], errors="coerce")
    if number.notna().mean() > 0.95:
        X[c] = number
    else:
        X[c] = X[c].astype(object).where(X[c].notna(), np.nan)
        X[c] = X[c].map(lambda v: v if pd.isna(v) else str(v))
drop = [c for c in X.columns if X[c].nunique() < 2
        or (X[c].dtype == object and X[c].nunique() > 50)]
X = X.drop(columns=drop)
known = raw[target].notna()
y = (raw.loc[known, target] == positive).astype(int)
if X.shape[1] == 0 or y.value_counts().min() < 20 or y.nunique() < 2:
    st.error("Not enough data. You need usable columns and at least 20 customers "
             "who left and 20 who stayed.")
    st.stop()

pipe, cut, stats, honest = train(X[known], y)
risk = pd.Series(0.0, index=raw.index)
risk[known] = honest
if (~known).any():
    risk[~known] = pipe.predict_proba(X[~known])[:, 1]

df = X.copy()
df.insert(0, "customer", raw[id_col] if id_col != "None" else raw.index + 1)
df["risk"] = risk
# Priority list covers only customers who have not already left
current = df[~(raw[target] == positive)]
flagged = current[current["risk"] >= cut]
if stats["auc"] > 0.98:
    st.warning("The score is suspiciously high. A column may reveal the answer. "
               "Check 'Columns to ignore'.")
if drop:
    st.caption(f"Ignored (no useful variation or too many text values): {', '.join(drop)}")

overview, check, people, assistant, about = st.tabs([
    ":material/dashboard: Dashboard", ":material/person_search: Check a customer",
    ":material/group: Priority list", ":material/smart_toy: AI assistant",
    ":material/info: About"])

with overview:
    a, b, c, d = st.columns(4)
    a.metric(":material/group: Current customers", f"{len(current):,}")
    b.metric(":material/warning: At risk", f"{len(flagged):,}")
    c.metric(":material/logout: Already left", f"{int(y.sum()):,}")
    if money_col != "None":
        amount = pd.to_numeric(raw.loc[flagged.index, money_col], errors="coerce").sum()
        d.metric(":material/payments: Revenue at risk", f"{amount:,.0f}")
    left, right = st.columns(2)
    by = left.selectbox("Actual churn rate by", list(X.columns))
    group = X.loc[known, by]
    if group.dtype != object and group.nunique() > 8:
        group = pd.qcut(group, 5, duplicates="drop").astype(str)
    share = y.groupby(group).mean().rename("rate").reset_index()
    fig = px.bar(share, x=by, y="rate", color_discrete_sequence=[TEAL])
    fig.update_layout(yaxis_tickformat=".0%")
    left.plotly_chart(fig)
    fig = px.histogram(current, x="risk", nbins=20, color_discrete_sequence=[AMBER],
                       title="Current customers by risk")
    right.plotly_chart(fig)

with check:
    st.write("Enter a customer's details.")
    cols, row = st.columns(3), {}
    for i, name in enumerate(X.columns):
        s, box = X[name].dropna(), cols[i % 3]
        if s.dtype == object or s.nunique() <= 10:
            options = sorted(s.unique().tolist())
            row[name] = box.selectbox(name, options, index=options.index(s.mode()[0]))
        else:
            kind = int if s.dtype.kind in "iu" else float
            row[name] = box.number_input(name, value=kind(s.median()))
    one = pipe.predict_proba(pd.DataFrame([row]))[0, 1]
    st.metric("Churn risk", f"{one:.0%}")
    if one >= cut:
        st.error("Likely to leave. Contact this customer.", icon=":material/warning:")
    else:
        st.success("Likely to stay.", icon=":material/check_circle:")
    effects = {}
    for name in X.columns:
        s = X[name].dropna()
        typical = s.mode()[0] if s.dtype == object or s.nunique() <= 10 else s.median()
        effects[name] = one - pipe.predict_proba(
            pd.DataFrame([{**row, name: typical}]))[0, 1]
    push = pd.Series(effects).sort_values(ascending=False).head(3)
    push = push[push > 0.01]
    if len(push):
        st.write("Raising this customer's risk compared with a typical value:")
        for name, value in push.items():
            st.write(f":material/trending_up: {name} = {row[name]} (+{value * 100:.0f} points)")
    if st.button("Write a retention plan", icon=":material/auto_awesome:"):
        answer = ask_ai("Give 3 short retention actions and a friendly message. "
                        f"Do not invent offers or prices. Churn risk {one:.0%}. "
                        f"Customer: {row}")
        if answer:
            st.markdown(answer)

with people:
    top = current.sort_values("risk", ascending=False)
    low = st.slider("Show customers with risk of at least", 0, 100, int(cut * 100)) / 100
    top = top[top["risk"] >= low]
    st.dataframe(top[["customer", "risk", *X.columns]], hide_index=True, column_config={
        "risk": st.column_config.ProgressColumn("Churn risk", min_value=0, max_value=1)})
    st.download_button("Download list", top.to_csv(index=False), "priority.csv",
                       icon=":material/download:")

with assistant:
    question = st.chat_input("Ask about your churn numbers")
    if question:
        st.chat_message("user").write(question)
        averages = X[known].select_dtypes("number").groupby(y).mean().round(2).to_dict()
        answer = ask_ai(
            "Answer briefly using only these figures. Say if they can't answer. "
            f"Churn rate {y.mean():.1%}. Current customers at risk {len(flagged)}. "
            f"Averages for stayed (0) and left (1): {averages}. Question: {question}")
        if answer:
            st.chat_message("assistant").write(answer)

with about:
    st.markdown(f"""
### What this does
It learns from customers who left and ranks current customers by their risk of leaving.

### How it works
It compares logistic regression, random forest and XGBoost on your data.
The winner here is **{stats['model']}**.

### Test results on customers held back from training
- **AUC {stats['auc']:.3f}:** ranking quality (0.5 is guessing, 1 is perfect).
- **Recall {stats['recall']:.0%}:** share of leavers caught.
- **Precision {stats['precision']:.0%}:** share of flagged customers who left.
- **Cut-off {cut:.0%}:** customers at or above this are marked at risk.

### Limits
It needs past examples of who left. Results depend on your data, and the listed
factors describe the model, not proven causes.
""")
