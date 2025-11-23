"""
04_bootstrap.py — Bootstrap + Visualizations

Generates:
    - bootstrap_mean_ci.txt
    - bootstrap_weekday_weekend_ci.txt
    - bootstrap_dow_pairs_ci.txt
    - bootstrap_figures/
          mean_bootstrap.png
          weekday_weekend_bootstrap.png
          (optional) dow_pair_difference_*.png
"""

import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns

# -------------------------------------
# Setup
# -------------------------------------

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "clean_hourly.csv"
FIG_DIR = BASE_DIR / "bootstrap_figures"
FIG_DIR.mkdir(exist_ok=True)

print("\n============================")
print(" BOOTSTRAP ANALYSIS + PLOTS")
print("============================")

df = pd.read_csv(DATA_FILE)
df["Date"] = pd.to_datetime(df["Date"], dayfirst=True)

daily = df.groupby("Date")["Count"].sum().reset_index()
daily["DOW"] = daily["Date"].dt.day_name()
daily["DOWNum"] = daily["Date"].dt.dayofweek
daily["Weekend"] = daily["DOWNum"].isin([5,6]).astype(int)

order = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
daily["DOW"] = pd.Categorical(daily["DOW"], order, ordered=True)

print("Daily observations:", len(daily))


# -------------------------------------
# Bootstrap helper
# -------------------------------------

def bootstrap_dist(data, func=np.mean, n_boot=5000):
    """Return bootstrap distribution of func(data)."""
    n = len(data)
    boot_samples = []
    for _ in range(n_boot):
        samp = np.random.choice(data, size=n, replace=True)
        boot_samples.append(func(samp))
    return np.array(boot_samples)


def ci_from_dist(boot_dist):
    return np.percentile(boot_dist, [2.5, 97.5])


# -------------------------------------
# 1. Mean daily traffic CI
# -------------------------------------

boot_mean = bootstrap_dist(daily["Count"].values)
mean_lower, mean_upper = ci_from_dist(boot_mean)

# Save text results
with open(BASE_DIR / "bootstrap_mean_ci.txt", "w") as f:
    f.write("Bootstrap 95% CI for Mean Daily Traffic\n")
    f.write("========================================\n")
    f.write(f"Lower: {mean_lower:.2f}\n")
    f.write(f"Upper: {mean_upper:.2f}\n")

# Plot distribution
plt.figure(figsize=(10,5))
sns.histplot(boot_mean, kde=True, bins=40)
plt.axvline(mean_lower, color='red', linestyle='--', label="Lower 95%")
plt.axvline(mean_upper, color='red', linestyle='--', label="Upper 95%")
plt.title("Bootstrap Distribution: Mean Daily Traffic Volume")
plt.xlabel("Mean Daily Traffic")
plt.ylabel("Frequency")
plt.legend()
plt.tight_layout()
plt.savefig(FIG_DIR / "mean_bootstrap.png", dpi=200)
plt.close()


# -------------------------------------
# 2. Weekday – Weekend difference
# -------------------------------------

wkday_vals = daily[daily["Weekend"] == 0]["Count"].values
wkend_vals = daily[daily["Weekend"] == 1]["Count"].values

boot_diff = []
for _ in range(5000):
    b1 = np.random.choice(wkday_vals, size=len(wkday_vals), replace=True)
    b2 = np.random.choice(wkend_vals, size=len(wkend_vals), replace=True)
    boot_diff.append(np.mean(b1) - np.mean(b2))

boot_diff = np.array(boot_diff)
lower_diff, upper_diff = ci_from_dist(boot_diff)

# Save text
with open(BASE_DIR / "bootstrap_weekday_weekend_ci.txt", "w") as f:
    f.write("Bootstrap 95% CI for Weekday - Weekend Mean Difference\n")
    f.write("=======================================================\n")
    f.write(f"Lower: {lower_diff:.2f}\n")
    f.write(f"Upper: {upper_diff:.2f}\n")

# Plot
plt.figure(figsize=(10,5))
sns.histplot(boot_diff, kde=True, bins=40)
plt.axvline(lower_diff, color='red', linestyle='--')
plt.axvline(upper_diff, color='red', linestyle='--')
plt.title("Bootstrap Distribution: Weekday – Weekend Difference")
plt.xlabel("Difference (Weekday – Weekend)")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig(FIG_DIR / "weekday_weekend_bootstrap.png", dpi=200)
plt.close()


# -------------------------------------
# 3. Pairwise day-of-week differences (optional plots)
# -------------------------------------

pairs_path = BASE_DIR / "bootstrap_dow_pairs_ci.txt"
with open(pairs_path, "w") as f:
    f.write("Bootstrap 95% CIs for Day-of-Week Mean Differences\n")
    f.write("===================================================\n")

    for i in range(len(order)):
        for j in range(i+1, len(order)):
            d1 = order[i]
            d2 = order[j]

            vals1 = daily[daily["DOW"] == d1]["Count"].values
            vals2 = daily[daily["DOW"] == d2]["Count"].values

            if len(vals1) == 0 or len(vals2) == 0:
                continue

            boot_pairs = []
            for _ in range(3000):
                s1 = np.random.choice(vals1, size=len(vals1), replace=True)
                s2 = np.random.choice(vals2, size=len(vals2), replace=True)
                boot_pairs.append(np.mean(s1) - np.mean(s2))

            boot_pairs = np.array(boot_pairs)
            low, high = ci_from_dist(boot_pairs)

            f.write(f"{d1} - {d2}:  [{low:.2f}, {high:.2f}]\n")
            
            # Comment out if too many plots
            plt.figure(figsize=(8,4))
            sns.histplot(boot_pairs, kde=True, bins=30)
            plt.axvline(low, color='red', linestyle='--')
            plt.axvline(high, color='red', linestyle='--')
            plt.title(f"Bootstrap: {d1} – {d2}")
            plt.xlabel("Mean Difference")
            plt.tight_layout()
            plt.savefig(FIG_DIR / f"{d1}_{d2}_bootstrap.png", dpi=150)
            plt.close()

print("\nBootstrap analysis COMPLETE!")
print("Text results saved in project folder.")
print("Visualizations saved in:", FIG_DIR)