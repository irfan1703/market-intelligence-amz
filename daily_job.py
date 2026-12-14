import json, urllib.parse
import feedparser, pandas as pd, yfinance as yf
from xgboost import XGBClassifier
from features import add_features, score_headlines, FEATURES, FEATURES2

# 1. latest prices and features
df = yf.download("AMZN", period="6mo", auto_adjust=True)
df.columns = df.columns.get_level_values(0)
df = add_features(df)

# 2. news from the last day, scored by FinBERT
q = urllib.parse.quote("Amazon AMZN stock when:1d")
feed = feedparser.parse(f"https://news.google.com/rss/search?q={q}&hl=en-US&gl=US&ceid=US:en")
heads = [e.title.rsplit(" - ", 1)[0] for e in feed.entries]
sentiment = float(pd.Series(score_headlines(heads)).mean()) if heads else 0.0

# 3. predict the next trading day
latest = df.dropna(subset=FEATURES).iloc[[-1]].copy()
latest["Sentiment"] = sentiment
model = XGBClassifier()
model.load_model("xgb.json")
prob_up = float(model.predict_proba(latest[FEATURES2])[0, 1])

result = {"date": str(latest.index[0].date()),
          "close": float(latest["Close"].iloc[0]),
          "sentiment": sentiment,
          "prob_up": prob_up,
          "prediction": "UP" if prob_up >= 0.5 else "DOWN",
          "headlines": heads[:5]}
json.dump(result, open("latest.json", "w"), indent=2)

# 4. keep a history of predictions
row = pd.DataFrame([{k: result[k] for k in ["date", "close", "sentiment", "prob_up", "prediction"]}])
try:
    hist = pd.concat([pd.read_csv("history.csv"), row]).drop_duplicates("date", keep="last")
except FileNotFoundError:
    hist = row
hist.to_csv("history.csv", index=False)
print(result)
