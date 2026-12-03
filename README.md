---
title: AI Trading Simulator
emoji: 📈
colorFrom: purple
colorTo: cyan
sdk: gradio
sdk_version: 5.49.1
app_file: app.py
python_version: "3.12"
pinned: false
---

# AI Trading Simulator

Educational research project that trains an LSTM Transformer ensemble on historical OHLCV data and evaluates BUY/HOLD/SELL signals with an out of sample backtest.

This simulator does not execute trades and is not investment advice.

## CSV format

Date, Open, High, Low, Close, Volume

## Run with Python 3.12

```bash
python3.12 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python app.py
```
