from pathlib import Path
import pandas as pd

def load():
    f = r"/Users/ikshanraj/Desktop/ANTBOX/data/online_retail_II.xlsx"
    df = pd.concat(pd.read_excel(f, sheet_name=None).values(), ignore_index=True)
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    df["Invoice"] = df["Invoice"].astype(str)
    df["StockCode"] = df["StockCode"].astype(str)
    return df 

def clean(raw):
    df = raw.copy()

    df["revenue"] = df["Quantity"] * df["Price"]

    df = df.drop_duplicates()
    df = df.dropna(subset=["Customer ID"])
    df = df[df["Price"] > 0]

    df["is_cancel"] = (
        df["Invoice"].str.startswith("C") |
        (df["Quantity"] < 0)
    )

    df["Customer ID"] = df["Customer ID"].astype(int)
    df = df.reset_index(drop=True)

    return df

if __name__ == "__main__":
    data = load()
    tx = clean(data)

    print(tx.head())
    print(tx["InvoiceDate"].min())
    print(tx["InvoiceDate"].max())
    print(tx["Customer ID"].nunique())