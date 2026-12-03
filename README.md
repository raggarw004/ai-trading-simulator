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

This project combines an LSTM and a Transformer to generate buy, hold and sell signals from historical price and volume data. It then backtests those signals on data held out from training.

It is built for learning and research. It does not place real trades or provide investment advice.

## CSV format

Upload a CSV with at least 350 rows and these columns

```csv
Date,Open,High,Low,Close,Volume
```

## Run locally

Use Python 3.12 to set up and run the app

```bash
python3.12 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python app.py
```
