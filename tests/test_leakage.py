import pandas as pd
from src.features import features


def row(inv, date, qty, cancel=False):
    return {
        "Invoice": inv,
        "InvoiceDate": pd.Timestamp(date),
        "Customer ID": 1,
        "Country": "United Kingdom",
        "revenue": qty * 10.0,
        "is_cancel": cancel
    }


def test_future_rows_cannot_change_features():
    cutoff = pd.Timestamp("2011-06-01")

    past = pd.DataFrame([
        row("1", "2011-05-01", 5)
    ])

    future = pd.DataFrame([
        row("C2", "2011-06-10", -5, True),
        row("3", "2011-06-01", 9)
    ])

    pd.testing.assert_frame_equal(
        features(past, cutoff),
        features(pd.concat([past, future], ignore_index=True), cutoff)
    )