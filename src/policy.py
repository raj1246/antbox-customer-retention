import numpy as np

def evaluate(d, budget=5000, cost=15, margin=0.30, save=0.25):
    ev = d.p_churn * save * margin * d.spend90 - cost
    k = int(budget // cost)

    def top(s):
        return s.sort_values(ascending=False, kind="stable").index[:k]

    picks = {
        "A. Recency": top(d.recency),
        "B. Churn-only": top(d.p_churn),
        "C. Expected value": top(ev[ev > 0]),
    }

    rows = []

    for name, idx in picks.items():
        t = d.loc[idx]
        spent = len(t) * cost

        net = (
            (t.churn * save * margin * t.spend90).sum()
            - spent
        )

        rows.append({
            "policy": name,
            "targeted": len(t),
            "cost": spent,
            "net_profit": round(net, 2),
            "roi": net / spent if spent else np.nan
        })

    return rows, ev, picks