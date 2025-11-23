"""
02_eda.py
Exploratory Data Analysis for GDOT traffic data.

This script:
- Loads clean_hourly.csv (DD/MM/YY format)
- Fixes date parsing using dayfirst=True
- Produces all EDA plots:
    * Hourly Weekday vs Weekend
    * Hourly by Day of Week
    * Daily Totals by Day of Week (Boxplot)
    * Daily Time-Series Plot
Outputs written to: eda_figures/
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# -------------------------------
# Setup
# -------------------------------

BASE_DIR = Path(__file__).resolve().parent
CLEAN_FILE = BASE_DIR / "clean_hourly.csv"
OUTPUT_DIR = BASE_DIR / "eda_figures"
OUTPUT_DIR.mkdir(exist_ok=True)

print("\n============================")
print(" RUNNING EDA SCRIPT")
print("============================")
print("Loading:", CLEAN_FILE)

# -------------------------------
# Load + correct date parsing
# -------------------------------

df = pd.read_csv(CLEAN_FILE)

# Fix timestamp and date parsing (your data is DD/MM/YY)
df["Date"] = pd.to_datetime(df["Date"], dayfirst=True)
df["Timestamp"] = pd.to_datetime(df["Timestamp"], dayfirst=True)

# Additional fields
df["Hour"] = df["HourNum"]
df["DOW"] = df["Date"].dt.day_name()
df["DOWNum"] = df["Date"].dt.dayofweek
df["Weekend"] = df["DOWNum"].isin([5, 6]).astype(int)

print("Rows loaded:", len(df))
print("Date range:", df["Date"].min(), "to", df["Date"].max())


# -------------------------------------------------------
# 1. Hourly Profile: Weekday vs Weekend
# -------------------------------------------------------

fig1 = OUTPUT_DIR / "hourly_weekday_weekend.png"
print("Saving:", fig1)

profile = df.groupby(["Hour", "Weekend"])["Count"].mean().reset_index()

plt.figure(figsize=(10,5))
for wknd, label in [(0, "Weekday"), (1, "Weekend")]:
    sub = profile[profile["Weekend"] == wknd]
    plt.plot(sub["Hour"], sub["Count"], label=label, linewidth=2)

plt.xlabel("Hour of Day")
plt.ylabel("Average Hourly Volume")
plt.title("Hourly Traffic Profile: Weekday vs Weekend")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(fig1, dpi=200)
plt.close()


# -------------------------------------------------------
# 2. Hourly Profile by Day of Week
# -------------------------------------------------------

fig2 = OUTPUT_DIR / "hourly_by_dayofweek.png"
print("Saving:", fig2)

by_dow = df.groupby(["Hour", "DOW"])["Count"].mean().reset_index()
order = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]

plt.figure(figsize=(12,6))
for day in order:
    sub = by_dow[by_dow["DOW"] == day]
    plt.plot(sub["Hour"], sub["Count"], label=day, linewidth=2)

plt.xlabel("Hour of Day")
plt.ylabel("Average Hourly Volume")
plt.title("Hourly Traffic Profile by Day of Week")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(fig2, dpi=200)
plt.close()


# -------------------------------------------------------
# 3. Daily Traffic Totals by Day of Week (Boxplot)
# -------------------------------------------------------

fig3 = OUTPUT_DIR / "daily_totals_boxplot.png"
print("Saving:", fig3)

daily = df.groupby(["Date","DOW"])["Count"].sum().reset_index()
daily["DOW"] = pd.Categorical(daily["DOW"], ordered=True, categories=order)

plt.figure(figsize=(11,6))
sns.boxplot(data=daily, x="DOW", y="Count")
plt.ylabel("Daily Traffic Volume")
plt.title("Daily Traffic Totals by Day of Week")
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig(fig3, dpi=200)
plt.close()


# -------------------------------------------------------
# 4. Daily Time-Series Plot
# -------------------------------------------------------

fig4 = OUTPUT_DIR / "daily_timeseries.png"
print("Saving:", fig4)

ts = daily.sort_values("Date")

plt.figure(figsize=(12,5))
plt.plot(ts["Date"], ts["Count"], marker="o", alpha=0.7)
plt.xlabel("Date")
plt.ylabel("Total Daily Volume")
plt.title("Daily Traffic Volume Over Time")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(fig4, dpi=200)
plt.close()


# -------------------------------------------------------
# Done
# -------------------------------------------------------

print("\nEDA Complete!")
print("Figures saved in:", OUTPUT_DIR)