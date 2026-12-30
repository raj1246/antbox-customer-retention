import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from src.policy import evaluate

from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, FunctionTransformer

from src.clean import load, clean
from src.features import features, snapshot, FEATURES, H


def signed_log(x):
    x = np.clip(x, -1e10, 1e10)
    return np.sign(x) * np.log1p(np.abs(x))


def main():
    tx = clean(load())

    end = tx["InvoiceDate"].max() + pd.Timedelta(seconds=1)

    features(tx, end).to_csv(
        "outputs/customers.csv"
    )

    test_cut = pd.Timestamp("2011-09-09")

    cuts = [
        test_cut - H * k
        for k in (4, 3, 2, 1, 0)
    ]

    snaps = [
        snapshot(tx, c)
        for c in cuts
    ]

    results = []

    for i in range(1, len(cuts)):
        train = pd.concat(snaps[:i])
        test = snaps[i].copy()

        model = make_pipeline(
            FunctionTransformer(signed_log),
            StandardScaler(),
            LogisticRegression(
                C=1.0,
                max_iter=2000,
                solver="liblinear"
            )
        )

        model.fit(
            train[FEATURES],
            train["churn"]
        )

        bins = [-1, 30, 60, 90, 180, 10000]

        rate = (
            train.groupby(
                pd.cut(
                    train["recency"],
                    bins
                ),
                observed=False
            )["churn"]
            .mean()
        )

        base = (
            pd.cut(
                test["recency"],
                bins
            )
            .map(rate)
            .astype(float)
            .fillna(train["churn"].mean())
        )

        test["p_churn"] = model.predict_proba(
            test[FEATURES]
        )[:, 1]

        for name, p in [
            ("recency rule", base),
            ("logistic", test["p_churn"])
        ]:
            results.append({
                "cutoff": cuts[i].date(),
                "model": name,
                "churn_rate": test["churn"].mean(),
                "pr_auc": average_precision_score(
                    test["churn"], p
                ),
                "roc_auc": roc_auc_score(
                    test["churn"], p
                ),
                "brier": brier_score_loss(
                    test["churn"], p
                )
            })

    res = pd.DataFrame(results)

    res.to_csv(
        "outputs/backtest.csv",
        index=False
    )

    test.to_csv(
        "outputs/test_scores.csv"
    )

    plt.figure(figsize=(5, 5))

    plt.plot(
        [0, 1],
        [0, 1],
        "k--"
    )

    for name, p in [
        ("recency rule", base),
        ("logistic", test["p_churn"])
    ]:
        y, x = calibration_curve(
            test["churn"],
            p,
            n_bins=10,
            strategy="quantile"
        )

        plt.plot(
            x,
            y,
            "o-",
            label=name
        )

    plt.xlabel("Predicted churn")
    plt.ylabel("Observed churn")
    plt.legend()

    plt.savefig(
        "outputs/reliability.png",
        dpi=150,
        bbox_inches="tight"
    )

    policy = pd.DataFrame(evaluate(test)[0])
    policy.to_csv("outputs/policy.csv", index=False)
    print(policy.to_string(index=False))

    print(res.to_string(index=False))


if __name__ == "__main__":
    main()