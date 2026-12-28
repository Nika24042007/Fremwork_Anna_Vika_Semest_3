import pandas as pd
from scipy.stats import ks_2samp, mannwhitneyu

REAL_PATH = "Life Expectancy Data.csv"
SYN_PATH  = "synthetic_combined.csv"
ALPHA = 0.05


def load_clean(path):
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip().str.replace(r"\s+", " ", regex=True)
    return df


real = load_clean(REAL_PATH)
syn  = load_clean(SYN_PATH)

if "Country" in real.columns:
    real = real.drop(columns="Country")

num_cols = [c for c in real.columns
            if c in syn.columns
            and pd.api.types.is_numeric_dtype(real[c])
            and pd.api.types.is_numeric_dtype(syn[c])]

rows = []
for col in num_cols:
    a = real[col].dropna()
    b = syn[col].dropna()
    ks = ks_2samp(a, b)
    mw = mannwhitneyu(a, b, alternative="two-sided")
    similar = ks.pvalue >= ALPHA and mw.pvalue >= ALPHA
    rows.append({
        "Признак": col,
        "KS D": round(ks.statistic, 3),
        "KS p-value": round(ks.pvalue, 4),
        "MW p-value": round(mw.pvalue, 4),
        "Вывод": "сходны" if similar else "различаются",
    })

report = pd.DataFrame(rows)
print(report.to_string(index=False))
n_ok = (report["Вывод"] == "сходны").sum()
print(f"\nИтог: {n_ok} из {len(report)} числовых признаков статистически сходны "
      f"с реальными (alpha={ALPHA})")
report.to_csv("quality_report.csv", index=False)
print("Отчёт сохранён: quality_report.csv")