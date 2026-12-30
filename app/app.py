import streamlit as st
import pandas as pd

st.set_page_config(
    page_title="Customer Retention",
    layout="wide"
)

st.title("Customer Retention Targeting")

d = pd.read_csv("outputs/test_scores.csv")

if "Customer ID" not in d.columns:
    d = d.rename(columns={d.columns[0]: "Customer ID"})

budget = st.slider(
    "Budget",
    500,
    10000,
    5000,
    500
)

cost = st.slider(
    "Offer cost",
    5,
    50,
    15,
    1
)

margin = st.slider(
    "Margin",
    0.05,
    0.60,
    0.30,
    0.05
)

save = st.slider(
    "Save rate",
    0.05,
    0.50,
    0.25,
    0.05
)

k = int(budget // cost)

d["expected_value"] = (
    d["p_churn"]
    * save
    * margin
    * d["spend90"]
    - cost
)

def get_policy(name):
    if name == "A. Recency":
        return d.sort_values(
            "recency",
            ascending=False
        ).head(k)

    if name == "B. Churn-only":
        return d.sort_values(
            "p_churn",
            ascending=False
        ).head(k)

    return d[d["expected_value"] > 0].sort_values(
        "expected_value",
        ascending=False
    ).head(k)

rows = []

for name in [
    "A. Recency",
    "B. Churn-only",
    "C. Expected value"
]:
    t = get_policy(name)

    spent = len(t) * cost

    profit = (
        t["churn"]
        * save
        * margin
        * t["spend90"]
    ).sum() - spent

    roi = profit / spent if spent else 0

    rows.append({
        "Policy": name,
        "Customers": len(t),
        "Cost": spent,
        "Net Profit": round(profit, 2),
        "ROI": round(roi, 3)
    })

result = pd.DataFrame(rows)

st.subheader("Policy comparison")

result["ROI"] = result["ROI"].map(lambda x: f"{x:.2%}")

st.dataframe(
    result,
    use_container_width=True,
    hide_index=True
)

st.subheader("Customer lookup")

customer = st.selectbox(
    "Customer ID",
    sorted(d["Customer ID"].unique())
)

c = d[d["Customer ID"] == customer].iloc[0]

st.write("Customer ID:", customer)
st.write("Chance of leaving:", round(c["p_churn"], 3))
st.write("Expected value:", round(c["expected_value"], 2))

if c["expected_value"] > 0:
    st.success("TARGET")
else:
    st.warning("SKIP")