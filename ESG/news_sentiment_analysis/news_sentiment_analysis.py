import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import nltk
from nltk.sentiment import SentimentAnalyzer
from nltk.sentiment.util import *
from datetime import timedelta

nltk.download("vader_lexicon")

# Load data
news_df = pd.read_csv("improved_esg_news_2018_2024.csv")
prices = pd.read_csv("ftse_energy_prices_clean.csv", parse_dates=["Date"])

# 1. NLP Sentiment Scoring
analyzer = SentimentIntensityAnalyzer()


def get_sentiment(text):
    if pd.isna(text) or not text:
        return 0.0
    vader_score = analyzer.polarity_scores(text)["compound"]
    return vader_score


news_df["sentiment"] = news_df["summary"].apply(get_sentiment)

# Aggregate sentiment per firm-day
news_df["date"] = pd.to_datetime(news_df["published_date"])
daily_sentiment = news_df.groupby(["symbol", "date"])["sentiment"].mean().reset_index()


# 2. Volatility Calculation
def calculate_volatility(ticker, event_date, window=3):
    df_ticker = prices[["Date", ticker]].copy()
    df_ticker["return"] = df_ticker[ticker].pct_change()
    start_date = event_date - timedelta(days=window)
    end_date = event_date + timedelta(days=window)
    event_window = df_ticker[
        (df_ticker["Date"] >= start_date) & (df_ticker["Date"] <= end_date)
    ]
    if len(event_window) < 2:
        return np.nan
    return event_window["return"].std() * np.sqrt(252)


daily_sentiment["volatility"] = daily_sentiment.apply(
    lambda row: calculate_volatility(row["symbol"], row["date"]), axis=1
)
daily_sentiment = daily_sentiment.dropna(subset=["volatility"])

# Merge with ESG/controls (assume Year is int in CSV, no to_datetime)
merged_obj1 = pd.read_csv(
    "/Users/sivagar/Desktop/project_reshma/new_grok/output_improved/merged_data_improved.csv"
)
daily_sentiment["year"] = daily_sentiment["date"].dt.year
daily_sentiment = daily_sentiment.merge(
    merged_obj1[["Ticker", "Year", "ESG_Score", "Size"]],
    left_on=["symbol", "year"],
    right_on=["Ticker", "Year"],
    how="left",
)

# 3. Regression
X = daily_sentiment[["sentiment", "Size", "ESG_Score"]]
X = sm.add_constant(X.fillna(0))
y = daily_sentiment["volatility"]
model = sm.OLS(y, X).fit(cov_type="HC1")
print(model.summary())

# 4. Visuals
plt.figure(figsize=(10, 6))
sns.scatterplot(x="sentiment", y="volatility", data=daily_sentiment)
plt.title("Sentiment vs Volatility")
plt.savefig("sentiment_vol.png")

daily_sentiment["sent_group"] = pd.cut(
    daily_sentiment["sentiment"],
    bins=[-1, -0.5, 0.5, 1],
    labels=["Negative", "Neutral", "Positive"],
)
sns.boxplot(x="sent_group", y="volatility", data=daily_sentiment)
plt.title("Volatility by Sentiment Group")
plt.savefig("vol_by_sent.png")

# Save
daily_sentiment.to_csv("sentiment_vol_analysis.csv", index=False)
