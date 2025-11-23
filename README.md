# 📊 Traffic Volume Analysis & Predictive Modeling  
*Statistical + ML Modeling Pipeline for Georgia Traffic Count Data*

This project performs **cleaning, exploratory analysis, statistical testing, bootstrapping, and predictive modeling** on hourly traffic volume data for Station **121-9013** (June–August 2025).  
The workflow mirrors a full data-science pipeline with clear separation between data, code, results, and the final report.

---

# 🚀 Project Structure

```
Traffic project/
│
├── data/
│   ├── raw/               # Original XLSX files (June, July, August)
│   └── processed/         # Cleaned CSV (clean_hourly.csv)
│
├── src/                   # All Python scripts
│   ├── 01_clean.py
│   ├── 02_eda.py
│   ├── 03_anova.py
│   ├── 04_bootstrap.py
│   └── 05_models.py
│
├── results/
│   ├── eda/               # Time series, boxplots, hourly patterns
│   │
│   ├── bootstrap/         # CI estimates + all bootstrap visualizations
│   │   ├── bootstrap_mean_ci.txt
│   │   ├── bootstrap_dow_pairs_ci.txt
│   │   ├── bootstrap_weekday_weekend_ci.txt
│   │   └── bootstrap_figures/
│   │
│   ├── stat_tests/        # Hypothesis testing results
│   │   ├── anova_results.txt
│   │   └── tukey_results.txt
│   │
│   └── models/            # ML outputs + plots
│       ├── model_results.txt
│       └── model_figures/
│
├── report/
│   └── final_overleaf_project/   # LaTeX report with figures
│
└── README.md
```

---

# 🧹 1. Data Cleaning

Run:

```
python src/01_clean.py
```

This script:
- Extracts the valid data block (rows 13–37, date columns only)
- Handles 30 vs. 31 day months
- Converts wide date columns into long format
- Generates `clean_hourly.csv`

Output saved in:

```
data/processed/
```

---

# 📈 2. Exploratory Data Analysis (EDA)

Run:

```
python src/02_eda.py
```

This creates:
- Daily traffic time series  
- Daily totals by weekday  
- Hourly average traffic profiles  
- Weekday vs weekend comparison  

Saved to:

```
results/eda/
```

---

# 🧪 3. Statistical Testing (ANOVA + Tukey)

Run:

```
python src/03_anova.py
```

Outputs:

```
results/stat_tests/anova_results.txt
results/stat_tests/tukey_results.txt
```

---

# 🎯 4. Bootstrapping

Run:

```
python src/04_bootstrap.py
```

Computes bootstrapped confidence intervals for:
- Mean daily volume  
- Weekday vs weekend  
- All day-of-week pairs  

Saved to:

```
results/bootstrap/
```

---

# 🤖 5. Predictive Modeling

Run:

```
python src/05_models.py
```

Models included:
- OLS Regression  
- Poisson GLM  
- Random Forest  
- XGBoost  

Outputs:
```
results/models/model_results.txt
results/models/model_figures/
```

---

# 📄 6. Final LaTeX Report

Located in:

```
report/final_overleaf_project/
```

Includes:
- All figures embedded  
- Interpretations  
- Model comparison  
- Conclusions  

---

