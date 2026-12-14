import json
import pandas as pd, streamlit as st, yfinance as yf

st.set_page_config(page_title="Market Intelligence Platform", layout="wide")
st.title("Market Intelligence Platform: Amazon (AMZN)")
st.caption("Educational project. Not financial advice.")

latest = json.load(open("latest.json"))
c1, c2, c3 = st.columns(3)
c1.metric("Prediction for next trading day", latest["prediction"])
c2.metric("Probability of UP", f'{latest["prob_up"]:.0%}')
c3.metric("News sentiment (-1 to +1)", f'{latest["sentiment"]:.2f}')
st.write("Based on data up to", latest["date"])

@st.cache_data(ttl=3600)
def load_prices():
    p = yf.download("AMZN", period="6mo", auto_adjust=True)
    p.columns = p.columns.get_level_values(0)
    return p

st.subheader("Closing price, last 6 months")
st.line_chart(load_prices()["Close"])

st.subheader("Latest headlines")
for h in latest["headlines"]:
    st.write("•", h)

st.subheader("Prediction history")
st.dataframe(pd.read_csv("history.csv"))
