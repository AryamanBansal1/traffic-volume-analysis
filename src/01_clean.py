"""
FINAL CLEANING SCRIPT — FLAT VERSION WITH PRINT STATEMENTS
Drop this file in the same folder as your .xlsx files and run:
    python 01_clean.py

It will produce: clean_hourly.csv in the same folder.
"""

import os
from pathlib import Path
import pandas as pd
import numpy as np


# ------------------------------------------------------------
# SETUP
# ------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
OUT_FILE = BASE_DIR / "clean_hourly.csv"

print("\n==============================")
print(" RUNNING CLEANING SCRIPT")
print("==============================")
print("Working directory:", BASE_DIR)


# ------------------------------------------------------------
# FUNCTION: READ ONE MONTH FILE (ROWS 13–37 ONLY)
# ------------------------------------------------------------

def read_month_file(path: Path):
    print(f"\nReading file: {path.name}")

    # Load rows 13–37 (skiprows=12, nrows=25)
    df = pd.read_excel(
        path,
        engine="openpyxl",
        skiprows=12,
        nrows=25,
        usecols="A:AF",
    )

    # Rename first column to Hour
    df = df.rename(columns={df.columns[0]: "Hour"})

    # Keep rows where Hour looks like time
    df["Hour"] = df["Hour"].astype(str).str.strip()
    df = df[df["Hour"].str.contains(":")].copy()

    # Convert Hour to 0..23
    df["HourNum"] = pd.to_datetime(df["Hour"], format="%H:%M:%S", errors="coerce").dt.hour
    df = df.dropna(subset=["HourNum"])
    df["HourNum"] = df["HourNum"].astype(int)

    # Keep only real date columns (YYYY-MM-DD)
    date_cols = []
    for c in df.columns:
        if c in ["Hour", "HourNum"]:
            continue
        parsed = pd.to_datetime(str(c).strip(), errors="coerce")
        if pd.notna(parsed):
            date_cols.append(c)

    print(f"  - Valid date columns detected: {len(date_cols)}")

    # Melt wide → long
    long = df.melt(
        id_vars=["HourNum"],
        value_vars=date_cols,
        var_name="Date",
        value_name="Count"
    )

    # Parse date column
    long["Date"] = pd.to_datetime(long["Date"], errors="coerce")
    long = long.dropna(subset=["Date"])

    # Build full timestamp
    long["Timestamp"] = long["Date"] + pd.to_timedelta(long["HourNum"], unit="h")
    long["Count"] = pd.to_numeric(long["Count"], errors="coerce")

    return long[["Timestamp", "Date", "HourNum", "Count"]]


# ------------------------------------------------------------
# FUNCTION: CLEAN COMBINED DATA
# ------------------------------------------------------------

def clean_combined(df):
    df = df.sort_values("Timestamp").reset_index(drop=True)

    print("Cleaning combined data...")
    print("Initial rows:", len(df))

    # Remove negatives
    df = df[df["Count"].isna() | (df["Count"] >= 0)]
    print("After removing negatives:", len(df))

    # Drop partial days
    hours_per_day = df.groupby("Date")["HourNum"].nunique()
    good_days = hours_per_day[hours_per_day == 24].index
    df = df[df["Date"].isin(good_days)]
    print("After dropping partial days:", len(df))

    # Outlier removal
    q1, q3 = df["Count"].quantile([0.25, 0.75])
    iqr = q3 - q1
    lo, hi = q1 - 3 * iqr, q3 + 3 * iqr
    df = df[df["Count"].isna() | ((df["Count"] >= lo) & (df["Count"] <= hi))]
    print("After outlier removal:", len(df))

    # Imputation
    df["Count"] = df["Count"].interpolate(method="linear", limit=3)

    df["DOWNum"] = df["Date"].dt.dayofweek
    df["DOW"] = df["Date"].dt.day_name()
    df["Weekend"] = df["DOWNum"].isin([5, 6]).astype(int)

    df["Count"] = df.groupby(["DOWNum", "HourNum"])["Count"].transform(
        lambda x: x.fillna(x.mean())
    )

    print("Final cleaned rows:", len(df))
    return df


# ------------------------------------------------------------
# MAIN
# ------------------------------------------------------------

def main():
    print("\nSearching for XLSX files...")

    files = sorted(BASE_DIR.glob("*.xlsx"))
    if not files:
        print("❌ No .xlsx files found!")
        return

    print("Found XLSX files:")
    for f in files:
        print("  -", f.name)

    # Load monthly files
    frames = [read_month_file(f) for f in files]

    # Combine
    combined = pd.concat(frames, ignore_index=True)
    print("\nCombined rows across months:", len(combined))

    # Clean
    cleaned = clean_combined(combined)

    # Save
    cleaned.to_csv(OUT_FILE, index=False)
    print("\n==============================")
    print(" CLEANING COMPLETE")
    print("==============================")
    print("Saved cleaned data →", OUT_FILE)
    print("\nPreview of cleaned data:")
    print(cleaned.head(10))


if __name__ == "__main__":
    main()