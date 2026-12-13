import ta

FEATURES  = ["Return", "Price_vs_SMA", "Volatility", "RSI", "MACD"]
FEATURES2 = FEATURES + ["Sentiment"]

def add_features(df):
    df = df.copy()
    df["Return"]       = df["Close"].pct_change()
    df["Price_vs_SMA"] = df["Close"] / df["Close"].rolling(10).mean() - 1
    df["Volatility"]   = df["Return"].rolling(10).std()
    df["RSI"]          = ta.momentum.RSIIndicator(df["Close"]).rsi()
    df["MACD"]         = ta.trend.MACD(df["Close"]).macd()
    return df

def score_headlines(headlines):
    import torch
    from transformers import pipeline
    clf = pipeline("sentiment-analysis", model="ProsusAI/finbert",
                   device=0 if torch.cuda.is_available() else -1)
    out = clf(list(headlines), truncation=True, batch_size=16)
    scores = []
    for r in out:
        if r["label"] == "positive":   scores.append(r["score"])
        elif r["label"] == "negative": scores.append(-r["score"])
        else:                          scores.append(0.0)
    return scores
