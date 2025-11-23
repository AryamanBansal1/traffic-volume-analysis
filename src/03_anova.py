"""
03_anova.py
Performs ANOVA + Tukey HSD tests on daily traffic totals.

Input: clean_hourly.csv
Output:
    - anova_results.txt
    - tukey_results.txt
"""

import pandas as pd
from pathlib import Path
from statsmodels.stats.multicomp import pairwise_tukeyhsd
import statsmodels.api as sm
from statsmodels.formula.api import ols

# --------------------------
# Setup
# --------------------------

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "clean_hourly.csv"

print("\n============================")
print(" RUNNING ANOVA + TUKEY")
print("============================")

df = pd.read_csv(DATA_FILE)

# Fix dates (your data uses DD/MM/YY format)
df["Date"] = pd.to_datetime(df["Date"], dayfirst=True)

# --------------------------
# Daily totals
# --------------------------

daily = df.groupby(["Date"])["Count"].sum().reset_index()
daily["DOW"] = daily["Date"].dt.day_name()

# Order days properly
order = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
daily["DOW"] = pd.Categorical(daily["DOW"], categories=order, ordered=True)

print("Daily totals computed.")
print("Observations:", len(daily))


# --------------------------
# 1. ANOVA test
# --------------------------

print("\nPerforming ANOVA...")

model = ols("Count ~ C(DOW)", data=daily).fit()
anova_table = sm.stats.anova_lm(model, typ=2)

# Save ANOVA results
anova_path = BASE_DIR / "anova_results.txt"
with open(anova_path, "w") as f:
    f.write("ANOVA Results\n")
    f.write("=====================\n")
    f.write(str(anova_table))

print("ANOVA saved to:", anova_path)


# --------------------------
# 2. Tukey HSD post-hoc
# --------------------------

print("\nPerforming Tukey HSD...")

tukey = pairwise_tukeyhsd(
    endog=daily["Count"],
    groups=daily["DOW"],
    alpha=0.05
)

tukey_path = BASE_DIR / "tukey_results.txt"
with open(tukey_path, "w") as f:
    f.write("Tukey HSD Results\n")
    f.write("=====================\n")
    f.write(str(tukey.summary()))

print("Tukey results saved to:", tukey_path)


print("\nAll statistical tests complete!")