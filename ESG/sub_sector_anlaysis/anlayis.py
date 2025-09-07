import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm

# Load data
obj1_df = pd.read_csv(
    "/Users/sivagar/Desktop/project_reshma/esg_scre_anlaysis/output_improved/merged_data_improved.csv"
)  # ESG, returns, size from Objective 1
obj2_df = pd.read_csv(
    "/Users/sivagar/Desktop/project_reshma/news_sentiment_analysis/sentiment_vol_analysis.csv"
)  # Sentiment, volatility from Objective 2

# Aggregate sentiment per firm-year
obj2_df["year"] = pd.to_datetime(obj2_df["date"]).dt.year
annual_sentiment = obj2_df.groupby(["symbol", "year"])["sentiment"].mean().reset_index()

# Merge data
obj1_df["Year"] = obj1_df["Year"].astype(int)
annual_sentiment["year"] = annual_sentiment["year"].astype(int)
merged = obj1_df.merge(
    annual_sentiment,
    left_on=["Ticker", "Year"],
    right_on=["symbol", "year"],
    how="left",
)
merged["sentiment"] = merged["sentiment"].fillna(0)  # Neutral for no news


# Define sub-sectors based on ticker
def assign_subsector(ticker):
    oil_gas = [
        "BP.L",
        "SHEL.L",
        "TLW.L",
        "ENQ.L",
        "GENL.L",
        "PHAR.L",
        "TGA.L",
    ]  # Oil/Gas majors and explorers
    renewables_util = [
        "SSE.L",
        "NG.L",
        "SVT.L",
        "UU.L",
        "PNN.L",
        "TRIG.L",
    ]  # Renewables and utilities
    if ticker in oil_gas:
        return "Oil_Gas"
    elif ticker in renewables_util:
        return "Renewables_Util"
    else:
        return "Other"  # For unclassified (e.g., ITM.L, AFC.L)


merged["Subsector"] = merged["Ticker"].apply(assign_subsector)

# Prepare data for regression
X = merged[["ESG_Score", "sentiment", "Size", "Volatility", "Subsector"]]
X = pd.get_dummies(
    X, columns=["Subsector"], drop_first=True
)  # Drop_first to avoid multicollinearity
X = X.rename(
    columns={"Subsector_Renewables_Util": "Renewables_Util"}
)  # Rename for clarity

# Convert all columns to numeric, filling NaN with 0 (or drop rows with NaN if preferred)
X = X.astype(float).fillna(0)  # Ensure numeric dtype
X = sm.add_constant(X)  # Add intercept

# Target variable
y = merged["Annual_Return"]
y = y.astype(float).fillna(0)  # Ensure numeric, fill NaN

# Fit OLS regression with robust standard errors
model = sm.OLS(y, X).fit(cov_type="HC1")

# Print summary
print(model.summary())

# Visualizations
# 1. Boxplot of Returns by Subsector
plt.figure(figsize=(8, 6))
sns.boxplot(x="Subsector", y="Annual_Return", data=merged)
plt.title("Annual Returns by Subsector")
plt.savefig("returns_by_subsector.png")

# 2. Scatter with ESG and Subsector
plt.figure(figsize=(10, 6))
sns.scatterplot(x="ESG_Score", y="Annual_Return", hue="Subsector", data=merged, s=100)
plt.title("ESG Score vs Annual Return by Subsector")
plt.savefig("esg_return_by_subsector.png")

# Save results
merged.to_csv("subsector_analysis.csv", index=False)
