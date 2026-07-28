from __future__ import annotations

import math
import tempfile
import os
from dataclasses import dataclass
from pathlib import Path

import gradio as gr
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import torch
from plotly.subplots import make_subplots
from sklearn.metrics import confusion_matrix
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, Dataset

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

FEATURE_COLUMNS = [
    "return_1", "return_5", "volatility_10", "ma_gap_10", "ma_gap_30",
    "rsi_14", "volume_change", "range_pct", "close_location",
]

@dataclass
class PreparedData:
    frame: pd.DataFrame
    features: np.ndarray
    targets: np.ndarray
    dates: np.ndarray
    closes: np.ndarray
    scaler: StandardScaler

class SequenceDataset(Dataset):
    def __init__(self, x: np.ndarray, y: np.ndarray) -> None:
        self.x = torch.tensor(x, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, index: int):
        return self.x[index], self.y[index]

class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512) -> None:
        super().__init__()
        position = torch.arange(max_len).unsqueeze(1)
        scale = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        encoding = torch.zeros(max_len, d_model)
        encoding[:, 0::2] = torch.sin(position * scale)
        encoding[:, 1::2] = torch.cos(position * scale)
        self.register_buffer("encoding", encoding.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.encoding[:, :x.size(1)]

class LSTMTransformerEnsemble(nn.Module):
    def __init__(self, input_size: int, hidden_size: int = 64) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.20,
        )
        d_model = 64
        self.input_projection = nn.Linear(input_size, d_model)
        self.position = PositionalEncoding(d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=4,
            dim_feedforward=128,
            dropout=0.20,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=2)
        self.fusion = nn.Sequential(
            nn.Linear(hidden_size * 2 + d_model, 128),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(128, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lstm_output, _ = self.lstm(x)
        lstm_representation = lstm_output[:, -1, :]
        transformer_input = self.position(self.input_projection(x))
        transformer_output = self.transformer(transformer_input)
        transformer_representation = transformer_output.mean(dim=1)
        combined = torch.cat([lstm_representation, transformer_representation], dim=1)
        return self.fusion(combined).squeeze(-1)

def generate_demo_data(rows: int = 1300) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    dates = pd.bdate_range("2021-01-01", periods=rows)
    regimes = np.zeros(rows)
    regime = 0
    for i in range(rows):
        if rng.random() < 0.02:
            regime = rng.choice([-1, 0, 1])
        regimes[i] = regime
    drift = 0.00025 + regimes * 0.00055
    volatility = 0.009 + np.abs(regimes) * 0.004
    returns = rng.normal(drift, volatility) + 0.0025 * np.sin(np.arange(rows) / 18)
    close = 100 * np.exp(np.cumsum(returns))
    open_price = close * np.exp(rng.normal(0, 0.0025, rows))
    high = np.maximum(open_price, close) * (1 + rng.uniform(0.001, 0.012, rows))
    low = np.minimum(open_price, close) * (1 - rng.uniform(0.001, 0.012, rows))
    volume = 1_000_000 * (1 + np.abs(returns) * 35) * rng.lognormal(0, 0.22, rows)
    return pd.DataFrame({"Date": dates, "Open": open_price, "High": high, "Low": low, "Close": close, "Volume": volume})

def load_csv(file_path: str | None) -> pd.DataFrame:
    if not file_path:
        return generate_demo_data()
    frame = pd.read_csv(file_path)
    required = ["Date", "Open", "High", "Low", "Close", "Volume"]
    missing = set(required).difference(frame.columns)
    if missing:
        raise ValueError("CSV is missing columns: " + ", ".join(sorted(missing)))
    frame = frame[required].copy()
    frame["Date"] = pd.to_datetime(frame["Date"], errors="coerce")
    for column in required[1:]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.dropna().sort_values("Date").drop_duplicates("Date").reset_index(drop=True)
    if len(frame) < 350:
        raise ValueError("Use at least 350 rows of data.")
    return frame

def calculate_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    change = close.diff()
    gains = change.clip(lower=0)
    losses = -change.clip(upper=0)
    avg_gain = gains.ewm(alpha=1 / period, adjust=False).mean()
    avg_loss = losses.ewm(alpha=1 / period, adjust=False).mean()
    rs = avg_gain / (avg_loss + 1e-9)
    return 100 - (100 / (1 + rs))

def engineer_features(frame: pd.DataFrame) -> pd.DataFrame:
    data = frame.copy()
    data["return_1"] = np.log(data["Close"]).diff()
    data["return_5"] = np.log(data["Close"]).diff(5)
    data["volatility_10"] = data["return_1"].rolling(10).std()
    ma_10 = data["Close"].rolling(10).mean()
    ma_30 = data["Close"].rolling(30).mean()
    data["ma_gap_10"] = data["Close"] / ma_10 - 1
    data["ma_gap_30"] = data["Close"] / ma_30 - 1
    data["rsi_14"] = calculate_rsi(data["Close"]) / 100
    data["volume_change"] = np.log1p(data["Volume"]).diff()
    data["range_pct"] = (data["High"] - data["Low"]) / data["Close"]
    data["close_location"] = (data["Close"] - data["Low"]) / (data["High"] - data["Low"] + 1e-9)
    data["target_return"] = np.log(data["Close"].shift(-1) / data["Close"])
    return data.replace([np.inf, -np.inf], np.nan).dropna()

def prepare_sequences(frame: pd.DataFrame, lookback: int, train_fraction: float) -> tuple[PreparedData, int]:
    data = engineer_features(frame)
    split_row = int(len(data) * train_fraction)
    scaler = StandardScaler()
    scaler.fit(data.iloc[:split_row][FEATURE_COLUMNS])
    scaled = scaler.transform(data[FEATURE_COLUMNS])
    targets = data["target_return"].to_numpy(np.float32)
    sequences, ys, dates, closes = [], [], [], []
    for end in range(lookback, len(data)):
        sequences.append(scaled[end - lookback:end])
        ys.append(targets[end])
        dates.append(data.iloc[end]["Date"])
        closes.append(data.iloc[end]["Close"])
    prepared = PreparedData(
        frame=data,
        features=np.asarray(sequences, dtype=np.float32),
        targets=np.asarray(ys, dtype=np.float32),
        dates=np.asarray(dates),
        closes=np.asarray(closes, dtype=np.float32),
        scaler=scaler,
    )
    return prepared, max(1, split_row - lookback)

def train_model(x_train: np.ndarray, y_train: np.ndarray, epochs: int, progress=gr.Progress()) -> LSTMTransformerEnsemble:
    model = LSTMTransformerEnsemble(x_train.shape[-1]).to(DEVICE)
    loader = DataLoader(SequenceDataset(x_train, y_train), batch_size=64, shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=1e-4)
    loss_function = nn.SmoothL1Loss(beta=0.003)
    for epoch in range(epochs):
        model.train()
        total = 0.0
        for features, targets in loader:
            features, targets = features.to(DEVICE), targets.to(DEVICE)
            optimizer.zero_grad()
            predictions = model(features)
            loss = loss_function(predictions, targets)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.item() * len(targets)
        progress((epoch + 1) / epochs, desc=f"Epoch {epoch + 1}/{epochs} — loss {total / len(loader.dataset):.5f}")
    return model

def model_predict(model: LSTMTransformerEnsemble, features: np.ndarray) -> np.ndarray:
    model.eval()
    predictions = []
    loader = DataLoader(torch.tensor(features, dtype=torch.float32), batch_size=128)
    with torch.inference_mode():
        for batch in loader:
            predictions.append(model(batch.to(DEVICE)).cpu().numpy())
    return np.concatenate(predictions)

def annualized_sharpe(returns: np.ndarray) -> float:
    if len(returns) < 2 or np.std(returns) < 1e-12:
        return 0.0
    return float(np.sqrt(252) * np.mean(returns) / np.std(returns, ddof=1))

def maximum_drawdown(equity: np.ndarray) -> float:
    peak = np.maximum.accumulate(equity)
    return float(np.min(equity / peak - 1))

def create_plot(results: pd.DataFrame) -> go.Figure:
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.10, row_heights=[0.62, 0.38], subplot_titles=("Historical price and simulated signals", "Out-of-sample equity curves"))
    fig.add_trace(go.Scatter(x=results["Date"], y=results["Close"], name="Close", mode="lines"), row=1, col=1)
    buys = results[results["Signal"] == "BUY"]
    sells = results[results["Signal"] == "SELL"]
    fig.add_trace(go.Scatter(x=buys["Date"], y=buys["Close"], name="BUY", mode="markers", marker_symbol="triangle-up", marker_size=9), row=1, col=1)
    fig.add_trace(go.Scatter(x=sells["Date"], y=sells["Close"], name="SELL", mode="markers", marker_symbol="triangle-down", marker_size=9), row=1, col=1)
    fig.add_trace(go.Scatter(x=results["Date"], y=results["Strategy Equity"], name="Model strategy", mode="lines"), row=2, col=1)
    fig.add_trace(go.Scatter(x=results["Date"], y=results["Buy and Hold"], name="Buy and hold", mode="lines"), row=2, col=1)
    fig.update_layout(template="plotly_dark", height=720, margin=dict(l=30, r=20, t=65, b=30), hovermode="x unified", legend_orientation="h")
    return fig

def run_simulation(csv_file, lookback, epochs, train_percent, threshold_bps, transaction_cost_bps, progress=gr.Progress()):
    try:
        frame = load_csv(csv_file)
        prepared, split = prepare_sequences(frame, int(lookback), train_percent / 100)
        if len(prepared.features) - split < 60:
            raise ValueError("The test period is too short. Upload more rows or reduce the training percentage.")
        x_train, y_train = prepared.features[:split], prepared.targets[:split]
        x_test, y_test = prepared.features[split:], prepared.targets[split:]
        test_dates, test_closes = prepared.dates[split:], prepared.closes[split:]
        model = train_model(x_train, y_train, int(epochs), progress)
        predicted = model_predict(model, x_test)
        threshold = threshold_bps / 10_000
        cost = transaction_cost_bps / 10_000
        positions = np.where(predicted > threshold, 1, np.where(predicted < -threshold, -1, 0))
        changes = np.abs(np.diff(np.insert(positions, 0, 0)))
        strategy_returns = positions * y_test - cost * changes
        strategy_equity = np.exp(np.cumsum(strategy_returns))
        benchmark_equity = np.exp(np.cumsum(y_test))
        signals = np.select([positions == 1, positions == -1], ["BUY", "SELL"], default="HOLD")
        actual_classes = np.select([y_test > threshold, y_test < -threshold], [1, -1], default=0)
        matrix = confusion_matrix(actual_classes, positions, labels=[-1, 0, 1])
        hit_rate = float(np.mean(np.sign(predicted) == np.sign(y_test)))
        results = pd.DataFrame({
            "Date": pd.to_datetime(test_dates),
            "Close": test_closes,
            "Predicted Return": predicted,
            "Actual Return": y_test,
            "Signal": signals,
            "Strategy Equity": strategy_equity,
            "Buy and Hold": benchmark_equity,
        })
        metrics_html = f"""
        <div class='metrics-grid'>
          <div class='metric-card'><span>Out-of-sample strategy return</span><strong>{(strategy_equity[-1]-1)*100:.2f}%</strong></div>
          <div class='metric-card'><span>Buy-and-hold return</span><strong>{(benchmark_equity[-1]-1)*100:.2f}%</strong></div>
          <div class='metric-card'><span>Annualized Sharpe</span><strong>{annualized_sharpe(strategy_returns):.2f}</strong></div>
          <div class='metric-card'><span>Maximum drawdown</span><strong>{maximum_drawdown(strategy_equity)*100:.2f}%</strong></div>
          <div class='metric-card'><span>Directional hit rate</span><strong>{hit_rate*100:.1f}%</strong></div>
          <div class='metric-card'><span>Position changes</span><strong>{int(np.sum(changes>0))}</strong></div>
        </div>"""
        confusion_frame = pd.DataFrame(matrix, index=["Actual SELL", "Actual HOLD", "Actual BUY"], columns=["Predicted SELL", "Predicted HOLD", "Predicted BUY"]).reset_index(names="Class")
        latest = results.iloc[-1]
        latest_signal = f"Latest simulated signal: **{latest['Signal']}**  \nPredicted next-period return: **{latest['Predicted Return']*100:.3f}%**  \n\nHistorical simulation only—not a recommendation."
        output_file = Path(tempfile.gettempdir()) / "trading_simulation_results.csv"
        results.to_csv(output_file, index=False)
        return metrics_html, create_plot(results), results.tail(100), confusion_frame, latest_signal, str(output_file)
    except Exception as exc:
        raise gr.Error(str(exc)) from exc

CUSTOM_CSS = """
body { background: radial-gradient(circle at 10% 0%, rgba(79,70,229,.28), transparent 32%), radial-gradient(circle at 90% 0%, rgba(6,182,212,.20), transparent 30%), #070b16; }
.gradio-container { max-width: 1220px !important; margin: auto !important; }
.hero { padding: 34px; border-radius: 28px; border: 1px solid rgba(255,255,255,.12); background: linear-gradient(145deg, rgba(24,34,60,.92), rgba(10,16,31,.86)); box-shadow: 0 24px 70px rgba(0,0,0,.30); }
.hero h1 { margin: 0 0 12px; font-size: clamp(42px,7vw,72px); line-height: 1; letter-spacing: -3px; background: linear-gradient(90deg,#fff,#c4b5fd,#67e8f9); -webkit-background-clip: text; color: transparent; }
.hero p { color:#aebad0; max-width:900px; line-height:1.7; }
.panel { border-radius:22px !important; border:1px solid rgba(255,255,255,.10) !important; background:rgba(17,24,39,.76) !important; padding:20px !important; }
.metrics-grid { display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:13px; margin:14px 0 20px; }
.metric-card { padding:18px; border-radius:17px; border:1px solid rgba(255,255,255,.10); background:rgba(255,255,255,.045); }
.metric-card span { display:block; color:#9facbf; font-size:13px; margin-bottom:7px; }
.metric-card strong { font-size:24px; color:white; }
.run-button { min-height:56px !important; border-radius:15px !important; background:linear-gradient(100deg,#7c3aed,#06b6d4) !important; font-weight:800 !important; }
.warning { margin-top:18px; padding:16px 18px; border-radius:15px; color:#e6d5ad; border:1px solid rgba(245,158,11,.25); background:rgba(245,158,11,.08); }
@media(max-width:760px) { .metrics-grid { grid-template-columns:1fr; } }
"""

with gr.Blocks(title="AI Trading Simulator", css=CUSTOM_CSS, theme=gr.themes.Base(primary_hue="violet", secondary_hue="cyan", neutral_hue="slate")) as demo:
    gr.HTML("""
    <div class='hero'>
      <h1>AI Trading Simulator</h1>
      <p>Train a bidirectional LSTM and Transformer ensemble on historical OHLCV sequences, generate BUY/HOLD/SELL signals, and evaluate them with an out-of-sample backtest.</p>
      <div class='warning'><strong>Educational simulator:</strong> This tool does not execute trades and does not provide investment advice. Backtests and synthetic data do not predict future results.</div>
    </div>""")
    with gr.Row():
        with gr.Column(scale=1, elem_classes=["panel"]):
            csv_input = gr.File(label="Historical OHLCV CSV (optional)", file_types=[".csv"], type="filepath")
            gr.Markdown("Leave empty to use the bundled synthetic demo. Required columns: `Date, Open, High, Low, Close, Volume`.")
            lookback = gr.Slider(20, 120, value=60, step=5, label="Lookback window")
            epochs = gr.Slider(2, 30, value=8, step=1, label="Training epochs")
            train_percent = gr.Slider(60, 85, value=75, step=5, label="Chronological training percentage")
            threshold_bps = gr.Slider(0, 50, value=8, step=1, label="Signal threshold (basis points)")
            transaction_cost_bps = gr.Slider(0, 30, value=5, step=1, label="Transaction cost per position change (basis points)")
            run_button = gr.Button("Train Model and Run Backtest", variant="primary", elem_classes=["run-button"])
        with gr.Column(scale=2, elem_classes=["panel"]):
            metrics = gr.HTML()
            latest_signal = gr.Markdown()
            chart = gr.Plot()
    with gr.Tabs():
        with gr.Tab("Recent Predictions"):
            predictions_table = gr.Dataframe(interactive=False, wrap=True)
        with gr.Tab("Confusion Matrix"):
            confusion_table = gr.Dataframe(interactive=False)
        with gr.Tab("Download Results"):
            download_file = gr.File(label="Backtest results CSV")
    run_button.click(
        fn=run_simulation,
        inputs=[csv_input, lookback, epochs, train_percent, threshold_bps, transaction_cost_bps],
        outputs=[metrics, chart, predictions_table, confusion_table, latest_signal, download_file],
    )

if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", 7860))
    ) 
