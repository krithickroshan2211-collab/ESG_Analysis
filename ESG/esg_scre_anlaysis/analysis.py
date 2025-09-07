import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor
from scipy import stats
import os


# Utility functions
def safe_mkdir(path):
    os.makedirs(path, exist_ok=True)


def winsorize_series(s, lower_quant=0.01, upper_quant=0.99):
    lower = s.quantile(lower_quant)
    upper = s.quantile(upper_quant)
    return s.clip(lower, upper)


# 1. Load and Clean ESG Data
esg_raw = pd.read_excel("Esg score.xlsx", sheet_name="Sheet1", header=None)
print("ESG Raw Shape:", esg_raw.shape)
print("ESG Raw Head:\n", esg_raw.head())

# Extract companies from row 2 (0-indexed row 2, column 1)
companies = esg_raw.iloc[2:, 1].dropna().tolist()
if len(companies) == 0:
    raise ValueError("No companies found in row 2, column 1. Check Excel structure.")

# Years 2018-2024, each block of 8 columns: Env,,Soc,Gov,,ESG,,
esg_long = []
n_cols = esg_raw.shape[1]
for i, year in enumerate(range(2018, 2025)):
    col_start = 3 + i * 8  # Starting column for each year
    if col_start + 5 >= n_cols:
        print(
            f"Warning: Column range for {year} exceeds data. Stopping at column {n_cols-1}"
        )
        break
    env = esg_raw.iloc[2:, col_start].replace("nil", np.nan)
    soc = esg_raw.iloc[2:, col_start + 2].replace("nil", np.nan)
    gov = esg_raw.iloc[2:, col_start + 3].replace("nil", np.nan)
    esg_score = esg_raw.iloc[2:, col_start + 5].replace("nil", np.nan)
    env = pd.to_numeric(env, errors="coerce")
    soc = pd.to_numeric(soc, errors="coerce")
    gov = pd.to_numeric(gov, errors="coerce")
    esg_score = pd.to_numeric(esg_score, errors="coerce")
    df_year = pd.DataFrame(
        {
            "Company": companies,
            "Year": year,
            "Environmental": env,
            "Social": soc,
            "Governance": gov,
            "ESG_Score": esg_score,
        }
    )
    esg_long.append(df_year)

esg_df = pd.concat(esg_long, ignore_index=True)
esg_df = esg_df.dropna(subset=["ESG_Score"])

# Company to Ticker mapping
ticker_map = {
    "BPL": "BP.L",
    "Doc Shell": "SHEL.L",
    "Pnn": "PNN.L",
    "Can": "CNA.L",
    "Sse": "SSE.L",
    "Ng.l": "NG.L",
    "Svt": "SVT.L",
    "Enq": "ENQ.L",
    "Sqz": "SQZ.L",
    "Dec": "DEC.L",
    "Itm": "ITM.L",
    "Afc": "AFC.L",
    "Genl": "GENL.L",
    "Thar": "PHAR.L",
    "Tga": "TGA.L",
    "Beg": "BEG.L",
    "Uu.l": "UU.L",
    "Trig.": "TRIG.L",
    "Tlw": "TLW.L",
}

esg_df["Ticker"] = esg_df["Company"].map(ticker_map)
esg_df = esg_df.dropna(subset=["Ticker"])

# 2. Load Prices and Compute Annual Metrics
prices = pd.read_csv("ftse_energy_prices_clean.csv", parse_dates=["Date"])

prices["Year"] = prices["Date"].dt.year
annual_data = []
for ticker in esg_df["Ticker"].unique():
    if ticker in prices.columns:
        df_ticker = prices[["Date", "Year", ticker]].copy().dropna()
        df_ticker["Daily_Return"] = df_ticker[ticker].pct_change()
        grouped = df_ticker.groupby("Year")
        for year, group in grouped:
            if len(group) > 1:
                first_price = group[ticker].iloc[0]
                last_price = group[ticker].iloc[-1]
                annual_return = (last_price - first_price) / first_price
                volatility = df_ticker["Daily_Return"].std() * np.sqrt(252)
                size = np.log(last_price) if last_price > 0 else np.nan
                annual_data.append(
                    {
                        "Ticker": ticker,
                        "Year": year,
                        "Annual_Return": annual_return,
                        "Volatility": volatility,
                        "Size": size,
                    }
                )

annual_df = pd.DataFrame(annual_data)

# 3. Merge ESG and Annual Data
data = pd.merge(esg_df, annual_df, on=["Ticker", "Year"], how="inner")
data = data.dropna(subset=["Annual_Return", "Volatility", "Size"])

# 4. Winsorize Variables
data["ESG_wins"] = winsorize_series(data["ESG_Score"])
data["Return_wins"] = winsorize_series(data["Annual_Return"])
data["Env_wins"] = winsorize_series(data["Environmental"])
data["Soc_wins"] = winsorize_series(data["Social"])
data["Gov_wins"] = winsorize_series(data["Governance"])
data["Volatility_wins"] = winsorize_series(data["Volatility"])
data["Size_wins"] = winsorize_series(data["Size"])

# 5. Descriptive Stats
print("Descriptive Statistics:")
print(data.describe())
data.to_csv("output_improved/merged_data_improved.csv", index=False)

# 6. Visualizations
safe_mkdir("output_improved")
sns.set_context("talk")

# Scatter
plt.figure()
sns.scatterplot(x="ESG_wins", y="Return_wins", data=data)
sns.regplot(x="ESG_wins", y="Return_wins", data=data, scatter=False, color="red")
plt.title("Scatter: ESG Score vs Annual Return with OLS Line")
plt.savefig("output_improved/scatter_esg_return.png")

# Histograms
fig, axs = plt.subplots(1, 2, figsize=(12, 5))
sns.histplot(data["ESG_Score"], ax=axs[0], kde=True)
axs[0].set_title("Histogram: ESG Scores")
sns.histplot(data["Annual_Return"], ax=axs[1], kde=True)
axs[1].set_title("Histogram: Annual Returns")
plt.savefig("output_improved/histograms.png")

# Correlation Heatmap
corr_cols = [
    "ESG_Score",
    "Environmental",
    "Social",
    "Governance",
    "Annual_Return",
    "Volatility",
    "Size",
]
sns.heatmap(data[corr_cols].corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.savefig("output_improved/correlation_heatmap.png")

# Average by Year
avg_by_year = data.groupby("Year")[["ESG_Score", "Annual_Return"]].mean().reset_index()
fig, ax1 = plt.subplots()
ax1.plot(
    avg_by_year["Year"], avg_by_year["ESG_Score"], color="blue", label="Avg ESG Score"
)
ax1.set_ylabel("ESG Score")
ax2 = ax1.twinx()
ax2.plot(
    avg_by_year["Year"],
    avg_by_year["Annual_Return"],
    color="orange",
    label="Avg Annual Return",
)
ax2.set_ylabel("Annual Return")
plt.title("Average ESG Score vs Average Annual Return by Year")
plt.savefig("output_improved/avg_by_year.png")

# 7. Pooled OLS with Controls
X = data[["ESG_wins", "Volatility_wins", "Size_wins"]]
X = sm.add_constant(X)
y = data["Return_wins"]
mod_pooled = sm.OLS(y, X).fit(cov_type="HC1")
print("\nPooled OLS with Controls Summary:")
print(mod_pooled.summary())

# Breusch-Pagan for heteroskedasticity
bp_test = het_breuschpagan(mod_pooled.resid, mod_pooled.model.exog)
print(f"\nBreusch-Pagan Test: LM={bp_test[0]:.2f}, p={bp_test[1]:.2f}")

# 8. Sub-Pillar Regressions
for pillar in ["Env_wins", "Soc_wins", "Gov_wins"]:
    data_p = data.dropna(subset=[pillar, "Volatility_wins", "Size_wins"])
    if len(data_p) < 2:
        print(f"\nWarning: Insufficient data for {pillar} regression. Skipping.")
        continue
    X_p = data_p[[pillar, "Volatility_wins", "Size_wins"]]
    X_p = sm.add_constant(X_p)
    y_p = data_p["Return_wins"]
    mod_p = sm.OLS(y_p, X_p).fit(cov_type="HC1")
    print(f"\n{pillar} Pooled OLS Summary (n={len(data_p)}):")
    print(mod_p.summary())

# 9. Fixed Effects (Entity Dummies)
print("\nChecking Ticker column integrity:")
print("Unique Tickers:", data["Ticker"].unique())
print("Ticker dtype:", data["Ticker"].dtype)
print("Sample of data['Ticker']:", data["Ticker"].head())

dummies = pd.get_dummies(data["Ticker"], drop_first=True)
dummies = dummies.astype(int)  # Explicitly convert to integer
print("\nDummies DataFrame Head:\n", dummies.head())
print("Dummies dtypes:\n", dummies.dtypes)

X_fe = pd.concat([data[["ESG_wins", "Volatility_wins", "Size_wins"]], dummies], axis=1)
X_fe = sm.add_constant(X_fe)

# Debug: Check for NaN or inf in X_fe
print("\nChecking X_fe for NaN or inf:")
print("NaN in X_fe:", X_fe.isna().sum().sum())
print("Inf in X_fe:", np.isinf(X_fe).sum().sum())

mod_fe = sm.OLS(y, X_fe).fit(cov_type="HC1")
print("\nFixed Effects (Entity Dummies) Summary:")
print(mod_fe.summary())

# 10. Robustness: Lagged ESG
data["ESG_lag"] = data.groupby("Ticker")["ESG_wins"].shift(1)
data_lag = data.dropna(subset=["ESG_lag"])
X_lag = data_lag[["ESG_lag", "Volatility_wins", "Size_wins"]]
X_lag = sm.add_constant(X_lag)
mod_lag = sm.OLS(data_lag["Return_wins"], X_lag).fit(cov_type="HC1")
print("\nLagged ESG OLS Summary:")
print(mod_lag.summary())

# 11. VIF for Multicollinearity
X_vif = sm.add_constant(data[["ESG_wins", "Volatility_wins", "Size_wins"]])
vif_df = pd.DataFrame(
    {
        "variable": X_vif.columns,
        "VIF": [
            variance_inflation_factor(X_vif.values, i) for i in range(X_vif.shape[1])
        ],
    }
)
print("\nVIFs:")
print(vif_df)

# Save summaries to text files
with open("output_improved/pooled_ols_summary.txt", "w") as f:
    f.write(mod_pooled.summary().as_text())

with open("output_improved/fe_summary.txt", "w") as f:
    f.write(mod_fe.summary().as_text())

print(
    "\nAll outputs saved to 'output_improved' folder. Review the plots, summaries, and CSV."
)
