import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import average_precision_score, roc_auc_score

 
# PAGE CONFIG
 
st.set_page_config(
    page_title="Customer Retention Targeting",
    page_icon="📊",
    layout="wide"
)


 
# LOAD DATA

d = pd.read_csv("outputs/test_scores.csv")

if "Customer ID" not in d.columns:
    d = d.rename(columns={d.columns[0]: "Customer ID"})


 
# HEADER
 
st.title("Customer Retention Targeting")

st.caption(
    "Churn prediction, budget-constrained targeting, and "
    "retention policy analysis"
)


 
# CONTROLS
 
st.subheader("Campaign assumptions")

col1, col2, col3, col4 = st.columns(4)

with col1:
    budget = st.slider(
        "Budget",
        500,
        10000,
        5000,
        500,
        format="$%d"
    )

with col2:
    cost = st.slider(
        "Offer cost",
        5,
        50,
        15,
        1,
        format="$%d"
    )

with col3:
    margin_pct = st.slider(
        "Margin",
        min_value=5,
        max_value=100,
        value=30,
        step=5,
        format="%d%%"
    )

with col4:
    save_pct = st.slider(
        "Save rate",
        min_value=5,
        max_value=100,
        value=25,
        step=5,
        format="%d%%"
    )

# Convert percentage to decimal for calculations
margin = margin_pct / 100
save = save_pct / 100

k = int(budget // cost)


# EXPECTED VALUE

d["expected_value"] = (
    d["p_churn"]
    * save
    * margin
    * d["spend90"]
    - cost
)


 
# POLICY FUNCTIONS
 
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

    return d[
        d["expected_value"] > 0
    ].sort_values(
        "expected_value",
        ascending=False
    ).head(k)


 
# POLICY EVALUATION
 
rows = []
selected_customers = {}

for name in [
    "A. Recency",
    "B. Churn-only",
    "C. Expected value"
]:

    t = get_policy(name)

    selected_customers[name] = t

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
        "Net Profit": profit,
        "ROI": roi
    })

result = pd.DataFrame(rows)

 
# BOOTSTRAP
def bootstrap_profit_ci(
    customers,
    save_rate,
    margin_rate,
    offer_cost,
    n_bootstrap=2000
):

    if len(customers) == 0:
        return np.nan, np.nan

    contributions = (
        customers["churn"]
        * save_rate
        * margin_rate
        * customers["spend90"]
        - offer_cost
    ).to_numpy()

    rng = np.random.default_rng(42)

    bootstrap_profits = []

    for _ in range(n_bootstrap):

        sample = rng.choice(
            contributions,
            size=len(contributions),
            replace=True
        )

        bootstrap_profits.append(
            sample.sum()
        )

    lower = np.percentile(
        bootstrap_profits,
        2.5
    )

    upper = np.percentile(
        bootstrap_profits,
        97.5
    )

    return lower, upper


ci_lower = []
ci_upper = []

for name in result["Policy"]:

    lower, upper = bootstrap_profit_ci(
        selected_customers[name],
        save,
        margin,
        cost
    )

    ci_lower.append(lower)
    ci_upper.append(upper)

result["95% CI Lower"] = ci_lower
result["95% CI Upper"] = ci_upper


 
# POLICY RESULTS
st.subheader("Policy results")

# Three headline cards
m1, m2, m3 = st.columns(3)

for col, (_, row) in zip(
    [m1, m2, m3],
    result.iterrows()
):

    with col:

        st.metric(
            row["Policy"],
            f"${row['Net Profit']:,.0f}",
            f"{row['ROI']:.1%} ROI"
        )

        st.caption(
            f"{row['Customers']:,} customers targeted"
        )


# Detailed table
display_result = result.copy()

display_result["Cost"] = display_result[
    "Cost"
].map(lambda x: f"${x:,.0f}")

display_result["Net Profit"] = display_result[
    "Net Profit"
].map(lambda x: f"${x:,.2f}")

display_result["ROI"] = display_result[
    "ROI"
].map(lambda x: f"{x:.2%}")

display_result["95% CI"] = [
    f"${lo:,.0f} to ${hi:,.0f}"
    for lo, hi in zip(
        result["95% CI Lower"],
        result["95% CI Upper"]
    )
]

display_result = display_result[
    [
        "Policy",
        "Customers",
        "Cost",
        "Net Profit",
        "ROI",
        "95% CI"
    ]
]

st.dataframe(
    display_result,
    use_container_width=True,
    hide_index=True
)


 
# TABS
 

tab1, tab2, tab3 = st.tabs([
    "📈 Sensitivity Analysis",
    "🔍 Model Audit",
    "👤 Customer Lookup"
])
 
# TAB 1 — SENSITIVITY
 
with tab1:

    st.subheader("Save-rate × Margin Sensitivity")

    save_rates = np.arange(
    0.05,
    1.01,
    0.05
    )

    margins = np.arange(
    0.05,
    1.01,
    0.05
    )

    profits = np.zeros(
        (len(save_rates), len(margins))
    )

    for i, save_rate in enumerate(save_rates):

        for j, margin_rate in enumerate(margins):

            scenario_ev = (
                d["p_churn"]
                * save_rate
                * margin_rate
                * d["spend90"]
                - cost
            )

            positive_ev = scenario_ev[
                scenario_ev > 0
            ].sort_values(
                ascending=False
            )

            selected = d.loc[
                positive_ev.index[:k]
            ]

            spent = len(selected) * cost

            profit = (
                selected["churn"]
                * save_rate
                * margin_rate
                * selected["spend90"]
            ).sum() - spent

            profits[i, j] = profit

    fig, ax = plt.subplots(
        figsize=(10, 5.5)
    )

    im = ax.imshow(
        profits,
        aspect="auto",
        origin="lower"
    )

    ax.set_xticks(
        range(len(margins))
    )

    ax.set_xticklabels(
        [f"{x:.0%}" for x in margins],
        rotation=45
    )

    ax.set_yticks(
        range(len(save_rates))
    )

    ax.set_yticklabels(
        [f"{x:.0%}" for x in save_rates]
    )

    ax.set_xlabel("Margin")
    ax.set_ylabel("Save rate")

    ax.set_title(
        "Expected Value Policy — Net Profit Sensitivity"
    )

    fig.colorbar(
        im,
        ax=ax,
        label="Net Profit ($)"
    )

    current_i = np.argmin(
        np.abs(save_rates - save)
    )

    current_j = np.argmin(
        np.abs(margins - margin)
    )

    ax.scatter(
        current_j,
        current_i,
        marker="x",
        s=100
    )

    st.pyplot(
        fig,
        use_container_width=True
    )

    plt.close(fig)

    # Break-even calculation
    valid_break_even_rates = []

    for save_rate in save_rates:

        scenario_ev = (
            d["p_churn"]
            * save_rate
            * margin
            * d["spend90"]
            - cost
        )

        selected = d[
            scenario_ev > 0
        ].sort_values(
            "p_churn",
            ascending=False
        ).head(k)

        if len(selected) == 0:
            continue

        profit = (
            selected["churn"]
            * save_rate
            * margin
            * selected["spend90"]
        ).sum() - len(selected) * cost

        if profit >= 0:
            valid_break_even_rates.append(
                save_rate
            )

    if valid_break_even_rates:

        break_even_rate = valid_break_even_rates[0]

        st.info(
            f"At {margin:.0%} margin, the campaign becomes "
            f"profitable at approximately a "
            f"{break_even_rate:.0%} save rate "
            f"on this sensitivity grid."
        )

    else:

        st.warning(
            f"At {margin:.0%} margin, the campaign does not "
            "become profitable within the tested save-rate range."
        )


 
# TAB 2 — MODEL AUDIT
with tab2:

    st.subheader("Model Slice Audit")

    slices = {
        "UK": d["is_uk"] == 1,
        "Non-UK": d["is_uk"] == 0,
        "Single-order": d["single"] == 1,
        "Repeat": d["single"] == 0,
        "Wholesale": d["wholesale"] == 1,
        "Non-wholesale": d["wholesale"] == 0
    }

    slice_rows = []

    for name, mask in slices.items():

        s = d[mask].copy()

        if (
            len(s) == 0
            or s["churn"].nunique() < 2
        ):
            continue

        pr_auc = average_precision_score(
            s["churn"],
            s["p_churn"]
        )

        roc_auc = roc_auc_score(
            s["churn"],
            s["p_churn"]
        )

        slice_rows.append({
            "Segment": name,
            "Customers": len(s),
            "Churn Rate": s["churn"].mean(),
            "PR-AUC": pr_auc,
            "ROC-AUC": roc_auc
        })

    slice_result = pd.DataFrame(
        slice_rows
    )

    display_slice = slice_result.copy()

    display_slice["Churn Rate"] = display_slice[
        "Churn Rate"
    ].map(lambda x: f"{x:.1%}")

    display_slice["PR-AUC"] = display_slice[
        "PR-AUC"
    ].map(lambda x: f"{x:.3f}")

    display_slice["ROC-AUC"] = display_slice[
        "ROC-AUC"
    ].map(lambda x: f"{x:.3f}")

    st.dataframe(
        display_slice,
        use_container_width=True,
        hide_index=True
    )

    st.info(
        "The wholesale segment has only 52 customers, "
        "so its lower PR-AUC should be interpreted cautiously."
    )


 
# TAB 3 — CUSTOMER LOOKUP
with tab3:

    st.subheader("Customer Lookup")

    customer_options = sorted(
        d["Customer ID"].unique()
    )

    customer = st.selectbox(
        "Customer ID",
        customer_options
    )

    c = d[
        d["Customer ID"] == customer
    ].iloc[0]

    a, b, c_col = st.columns(3)

    with a:
        st.metric(
            "Chance of leaving",
            f"{c['p_churn']:.1%}"
        )

    with b:
        st.metric(
            "Expected value",
            f"${c['expected_value']:,.2f}"
        )

    with c_col:
        if c["expected_value"] > 0:
            st.success("TARGET")
        else:
            st.warning("SKIP")

    st.divider()

    st.write(
        f"**Customer ID:** {customer}"
    )

    st.write(
        "The customer is targeted when the estimated "
        "economic value of the retention offer is positive."
    )