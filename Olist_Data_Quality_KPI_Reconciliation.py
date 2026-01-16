import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

os.makedirs("outputs", exist_ok=True)

orders = pd.read_csv(
    "data/olist_orders_dataset.csv",
    parse_dates=[
        "order_purchase_timestamp",
        "order_approved_at",
        "order_delivered_carrier_date",
        "order_delivered_customer_date",
        "order_estimated_delivery_date",
    ]
)
order_items = pd.read_csv("data/olist_order_items_dataset.csv")

# ---------------------------
# KPI baseline (raw)
# ---------------------------
items_agg = (order_items.groupby("order_id")
            .agg(gmv=("price", "sum"),
                 freight=("freight_value", "sum"),
                 items=("order_item_id", "count"))
            .reset_index())

df_raw = orders.merge(items_agg, on="order_id", how="left")

def kpis(df):
    delivered = df[df["order_delivered_customer_date"].notna()].copy()
    delivered["late"] = (delivered["order_delivered_customer_date"] >
                         delivered["order_estimated_delivery_date"]).astype(int)
    return {
        "orders_total": len(df),
        "orders_delivered": len(delivered),
        "deliver_rate": len(delivered) / max(len(df), 1),
        "avg_gmv_delivered": delivered["gmv"].mean(),
        "avg_items_delivered": delivered["items"].mean(),
        "late_rate_delivered": delivered["late"].mean()
    }

kpi_before = kpis(df_raw)

# ---------------------------
# Data Quality Profile
# ---------------------------
dq = []
for col in ["gmv", "freight", "items",
            "order_purchase_timestamp",
            "order_delivered_customer_date",
            "order_estimated_delivery_date"]:
    dq.append({
        "column": col,
        "missing_rate": df_raw[col].isna().mean(),
        "n_missing": int(df_raw[col].isna().sum()),
        "dtype": str(df_raw[col].dtype)
    })

# duplicates (order_id should be unique in orders dataset)
dup_rate = df_raw["order_id"].duplicated().mean()
dq.append({"column": "order_id_duplicates",
           "missing_rate": np.nan,
           "n_missing": int(df_raw["order_id"].duplicated().sum()),
           "dtype": f"dup_rate={dup_rate:.6f}"})

dq_df = pd.DataFrame(dq)
dq_df.to_csv("outputs/dq_profile.csv", index=False)

# ---------------------------
# Cleaning rules (simple + defensible)
# ---------------------------
df_clean = df_raw.copy()

# Rule 1: Remove rows with missing purchase timestamp
df_clean = df_clean.dropna(subset=["order_purchase_timestamp"])

# Rule 2: Remove negative/zero GMV anomalies (should not exist, but safe)
df_clean = df_clean[df_clean["gmv"].fillna(0) >= 0]

# Rule 3: Remove delivered dates earlier than purchase dates (invalid timeline)
mask_invalid_timeline = (
    df_clean["order_delivered_customer_date"].notna() &
    (df_clean["order_delivered_customer_date"] < df_clean["order_purchase_timestamp"])
)
df_clean = df_clean[~mask_invalid_timeline]

# Rule 4: Cap extreme GMV outliers (winsorize) to reduce KPI distortion
p99 = df_clean["gmv"].quantile(0.99)
df_clean["gmv_winsor"] = df_clean["gmv"].clip(upper=p99)

kpi_after = kpis(df_clean.assign(gmv=df_clean["gmv_winsor"]))

# ---------------------------
# KPI Before/After table
# ---------------------------
kpi_table = pd.DataFrame([
    {"metric": k, "before": kpi_before[k], "after": kpi_after[k]}
    for k in kpi_before.keys()
])

kpi_table["delta"] = kpi_table["after"] - kpi_table["before"]
kpi_table["pct_change"] = np.where(
    kpi_table["before"] != 0,
    (kpi_table["delta"] / kpi_table["before"]) * 100,
    np.nan
)

kpi_table.to_csv("outputs/kpi_before_after.csv", index=False)

# Plot key KPIs
plot_metrics = ["deliver_rate", "avg_gmv_delivered", "late_rate_delivered"]
plt.figure(figsize=(8, 4))
x = np.arange(len(plot_metrics))
before_vals = [kpi_before[m] for m in plot_metrics]
after_vals = [kpi_after[m] for m in plot_metrics]

plt.bar(x - 0.2, before_vals, width=0.4, label="Before")
plt.bar(x + 0.2, after_vals, width=0.4, label="After")
plt.xticks(x, plot_metrics, rotation=15)
plt.title("KPI Before vs After Data Quality Rules")
plt.tight_layout()
plt.savefig("outputs/kpi_before_after.png")
plt.close()

# Summary narrative
with open("outputs/dq_impact_summary.txt", "w") as f:
    f.write("Data Quality Impact & KPI Reconciliation\n\n")
    f.write("Cleaning rules applied:\n")
    f.write("- Drop missing purchase timestamps\n")
    f.write("- Remove invalid timelines (delivered < purchased)\n")
    f.write("- Winsorize GMV at 99th percentile\n\n")
    f.write("KPI before vs after:\n")
    f.write(kpi_table.to_string(index=False))
    f.write("\n")

print("✅ Project 2 Completed")
print("Saved outputs/dq_profile.csv")
print("Saved outputs/kpi_before_after.csv")
print("Saved outputs/kpi_before_after.png")
print("Saved outputs/dq_impact_summary.txt")
print("\nKPI Table:\n", kpi_table)
