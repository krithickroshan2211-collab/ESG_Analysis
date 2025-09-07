import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.svm import SVR
import matplotlib.pyplot as plt

# Load data
obj1_df = pd.read_csv(
    "/Users/sivagar/Desktop/ESG/esg_scre_anlaysis/output_improved/merged_data_improved.csv"
)  # ESG, returns, size
obj2_df = pd.read_csv(
    "/Users/sivagar/Desktop/ESG/news_sentiment_analysis/sentiment_vol_analysis.csv"
)  # Sentiment, volatility

# Aggregate sentiment per firm-year (mean)
obj2_df["year"] = pd.to_datetime(obj2_df["date"]).dt.year
annual_sentiment = obj2_df.groupby(["symbol", "year"])["sentiment"].mean().reset_index()

# Merge on ticker/year
obj1_df["Year"] = obj1_df["Year"].astype(int)
annual_sentiment["year"] = annual_sentiment["year"].astype(int)
merged = obj1_df.merge(
    annual_sentiment,
    left_on=["Ticker", "Year"],
    right_on=["symbol", "year"],
    how="left",
)
merged["sentiment"] = merged["sentiment"].fillna(0)  # Neutral for no news

# Features: ESG, sentiment, controls; Target: Annual_Return
X = merged[["ESG_Score", "sentiment", "Size", "Volatility"]]  # Add ROE if fetched
y = merged["Annual_Return"]

# Split/train RF
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
rf = RandomForestRegressor(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
y_pred = rf.predict(X_test)
print(f"Random Forest R2: {r2_score(y_test, y_pred)}")
# Try Gradient Boosting Regressor

gbr = GradientBoostingRegressor(n_estimators=100, random_state=42)
gbr.fit(X_train, y_train)
y_pred_gbr = gbr.predict(X_test)
print(f"Gradient Boosting R2: {r2_score(y_test, y_pred_gbr)}")

# Try Support Vector Regressor

svr = SVR(kernel="rbf")
svr.fit(X_train, y_train)
y_pred_svr = svr.predict(X_test)
print(f"Support Vector Regressor R2: {r2_score(y_test, y_pred_svr)}")
# Feature Importance
importances = pd.Series(rf.feature_importances_, index=X.columns)
importances.sort_values().plot(kind="barh")
plt.title("Feature Importance for Return Prediction")
plt.savefig("feature_import.png")
