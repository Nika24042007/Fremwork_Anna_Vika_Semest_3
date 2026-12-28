import inspect
import random
import numpy as np
import pandas as pd
import torch
from scipy.stats import ks_2samp
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sdv.metadata import Metadata
from sdv.single_table import TVAESynthesizer

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

CSV_PATH    = "Life Expectancy Data.csv"
TARGET      = "Life expectancy"
N_NOISE     = 1500
N_TVAE      = 1500
NOISE_SCALE = 0.03
EPOCHS      = 300
TEST_SIZE   = 0.2

LOG_COLS = ["infant deaths", "under-five deaths", "Measles", "HIV/AIDS",
            "GDP", "Population", "percentage expenditure"]
INT_COLS = ["Adult Mortality", "infant deaths", "under-five deaths", "Measles",
            "Hepatitis B", "Polio", "Diphtheria", "Population"]
DECIMALS = {"Life expectancy": 1, "BMI": 1, "thinness 1-19 years": 1,
            "thinness 5-9 years": 1, "Schooling": 1, "HIV/AIDS": 1,
            "Alcohol": 2, "Total expenditure": 2,
            "Income composition of resources": 3}

df = pd.read_csv(CSV_PATH)
df.columns = df.columns.str.strip().str.replace(r"\s+", " ", regex=True)
print("Исходные данные:", df.shape)

train_raw, test_raw = train_test_split(df, test_size=TEST_SIZE, random_state=SEED)
train_raw = train_raw.reset_index(drop=True)
test_raw  = test_raw.reset_index(drop=True)

NUM_COLS = [c for c in df.columns if c not in ("Country", "Year", "Status")]
country_med = train_raw.groupby("Country")[NUM_COLS].median()
global_med  = train_raw[NUM_COLS].median()

def impute(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    for col in NUM_COLS:
        by_country = out["Country"].map(country_med[col])              
        out[col] = out[col].fillna(by_country).fillna(global_med[col]) 
    return out

train = impute(train_raw).drop(columns="Country") 
test  = impute(test_raw).drop(columns="Country")
assert not train.isna().any().any() and not test.isna().any().any()

LO = train[NUM_COLS].min()     
HI = train[NUM_COLS].max()

train_work = train.copy()
train_work[LOG_COLS] = np.log1p(train_work[LOG_COLS])

def postprocess(gen: pd.DataFrame) -> pd.DataFrame:
    out = gen.copy()
    out[LOG_COLS] = np.expm1(out[LOG_COLS])
    for col in NUM_COLS:
        out[col] = out[col].clip(LO[col], HI[col])
    out["under-five deaths"] = np.maximum(out["under-five deaths"], out["infant deaths"])
    for col in INT_COLS:
        out[col] = out[col].round().astype(int)
    for col, d in DECIMALS.items():
        out[col] = out[col].round(d)
    out["Year"] = out["Year"].astype(int)
    out["Status"] = out["Status"].astype(str)
    return out[train.columns]

rng = np.random.default_rng(SEED)
def make_noise(n: int) -> pd.DataFrame:
    parents = train_work.iloc[rng.integers(0, len(train_work), n)].reset_index(drop=True)
    noisy = parents.copy()
    sigma = NOISE_SCALE * train_work[NUM_COLS].std(ddof=0)
    for col in NUM_COLS:      
        if sigma[col] > 0:
            noisy[col] = parents[col] + rng.normal(0.0, sigma[col], n)
    return postprocess(noisy)

syn_noise = make_noise(N_NOISE)

def make_tvae(n: int):
    table_name = "life_expectancy"
    if hasattr(Metadata, "detect_from_dataframe"):
        metadata = Metadata.detect_from_dataframe(data=train_work)
        fit_data = train_work
    else:
        metadata = Metadata.detect_from_dataframes(
            data={table_name: train_work}, infer_keys=None)
        fit_data = {table_name: train_work}
    metadata.update_column(column_name="Year", sdtype="categorical")

    params = dict(epochs=EPOCHS, batch_size=500, verbose=True,
                  enforce_min_max_values=True, enforce_rounding=True)
    if "enable_gpu" in inspect.signature(TVAESynthesizer.__init__).parameters:
        params["enable_gpu"] = False
    else:
        params["cuda"] = False
    synth = TVAESynthesizer(metadata, **params)
    synth.fit(fit_data)

    sampled = synth.sample(num_rows=n)
    if isinstance(sampled, dict):
        sampled = next(iter(sampled.values()))
    return postprocess(sampled), synth

syn_tvae, tvae_model = make_tvae(N_TVAE)

syn_all = pd.concat([syn_noise, syn_tvae], ignore_index=True)
assert len(syn_all) >= len(df), "Объём синтетики < 100% исходных данных"
for name, part in [("noise", syn_noise), ("tvae", syn_tvae)]:
    assert not part.isna().any().any(), f"NaN в {name}"
    assert (part[NUM_COLS] >= LO - 1e-9).all().all(), f"нижние границы в {name}"
    assert (part[NUM_COLS] <= HI + 1e-9).all().all(), f"верхние границы в {name}"
    assert (part["under-five deaths"] >= part["infant deaths"]).all()
    assert set(part["Year"]).issubset(set(train["Year"]))
    assert set(part["Status"]).issubset(set(train["Status"]))
print(f"OK: синтетики {len(syn_all)} строк ({len(syn_all)/len(df):.0%} от {len(df)} исходных)")

print("\nKS-тест (p-value): train vs синтетика, по колонкам")
ks = pd.DataFrame({
    "noise": {c: ks_2samp(train[c], syn_noise[c]).pvalue for c in NUM_COLS},
    "tvae":  {c: ks_2samp(train[c], syn_tvae[c]).pvalue for c in NUM_COLS},
}).round(3)
print(ks.to_string())

corr_train = train[NUM_COLS].corr().to_numpy()
for name, part in [("noise", syn_noise), ("tvae", syn_tvae)]:
    diff = np.linalg.norm(corr_train - part[NUM_COLS].corr().to_numpy(), ord="fro")
    print(f"||corr_train - corr_{name}||_F = {diff:.3f}")

mu = train[NUM_COLS].mean()
sd = train[NUM_COLS].std(ddof=0).replace(0, 1)
nn = NearestNeighbors(n_neighbors=1).fit(((train[NUM_COLS] - mu) / sd).to_numpy())
d, _ = nn.kneighbors(((syn_tvae[NUM_COLS] - mu) / sd).to_numpy())
print(f"TVAE -> ближайший реальный сосед: min={d.min():.4f}, median={np.median(d):.4f}; "
      f"точных копий: {(d.min(axis=1) < 1e-8).sum()}")

def xy(frame):
    X = pd.get_dummies(frame.drop(columns=TARGET), columns=["Status"], drop_first=True)
    return X, frame[TARGET]

X_tr, y_tr = xy(train)
X_te, y_te = xy(test)
X_te = X_te.reindex(columns=X_tr.columns, fill_value=0)

configs = {"baseline (real)": train,
           "real + noise":   pd.concat([train, syn_noise], ignore_index=True),
           "real + tvae":    pd.concat([train, syn_tvae],  ignore_index=True),
           "real + both":    pd.concat([train, syn_all],   ignore_index=True)}
rows = []
for name, data in configs.items():
    X, y = xy(data)
    X = X.reindex(columns=X_tr.columns, fill_value=0)
    m = RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=-1).fit(X, y)
    pred = m.predict(X_te)
    rows.append({"config": name, "n_train": len(data),
                 "RMSE": np.sqrt(mean_squared_error(y_te, pred)),
                 "MAE": mean_absolute_error(y_te, pred),
                 "R2": r2_score(y_te, pred)})
print("\n", pd.DataFrame(rows).round(3).to_string(index=False))

syn_noise.to_csv("synthetic_noise.csv", index=False)
syn_tvae.to_csv("synthetic_tvae.csv", index=False)
syn_all.to_csv("synthetic_combined.csv", index=False)
pd.concat([train, syn_all], ignore_index=True).to_csv("train_augmented.csv", index=False)
test.to_csv("test_real.csv", index=False)
print("\nСохранено: synthetic_noise.csv, synthetic_tvae.csv, synthetic_combined.csv, "
      "train_augmented.csv, test_real.csv")
