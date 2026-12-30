import pandas as pd

H = pd.Timedelta(days=90)

FEATURES = [
    "recency",
    "frequency",
    "monetary",
    "spend90",
    "aov",
    "tenure",
    "cancel_rate",
    "is_uk",
    "n_countries",
    "single",
    "wholesale"
]


def features(tx, cutoff):
    past = tx[tx["InvoiceDate"] < cutoff]

    sales = past[~past["is_cancel"]]

    grouped = sales.groupby("Customer ID")

    f = pd.DataFrame({
        "last": grouped["InvoiceDate"].max(),
        "first": grouped["InvoiceDate"].min(),
        "frequency": grouped["Invoice"].nunique(),
        "country": grouped["Country"].agg(lambda x: x.mode().iloc[0]),
        "n_countries": grouped["Country"].nunique()
    })

    f["monetary"] = (
        past.groupby("Customer ID")["revenue"]
        .sum()
        .reindex(f.index)
    )

    recent = past[past["InvoiceDate"] >= cutoff - H]

    f["spend90"] = (
        recent.groupby("Customer ID")["revenue"]
        .sum()
        .reindex(f.index)
        .fillna(0)
        .clip(lower=0)
    )

    cancels = (
        past[past["is_cancel"]]
        .groupby("Customer ID")["Invoice"]
        .nunique()
    )

    f["cancel_rate"] = (
        cancels.reindex(f.index).fillna(0)
        / f["frequency"]
    )

    f["recency"] = (cutoff - f["last"]).dt.days
    f["tenure"] = (cutoff - f["first"]).dt.days
    f["aov"] = f["monetary"] / f["frequency"]

    f["is_uk"] = (f["country"] == "United Kingdom").astype(int)
    f["single"] = (f["frequency"] == 1).astype(int)

    f["wholesale"] = (
        f["monetary"] > f["monetary"].quantile(0.99)
    ).astype(int)

    return f.drop(columns=["last", "first"])


def snapshot(tx, cutoff):
    f = features(tx, cutoff)

    f = f[
        (f["recency"] <= 365) &
        (f["monetary"] > 0)
    ].copy()

    future = tx[
        (tx["InvoiceDate"] >= cutoff) &
        (tx["InvoiceDate"] < cutoff + H) &
        (~tx["is_cancel"])
    ]

    f["churn"] = (
        ~f.index.isin(future["Customer ID"])
    ).astype(int)

    f["cutoff"] = cutoff

    return f