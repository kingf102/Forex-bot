import MetaTrader5 as mt5
import pandas as pd
from datetime import datetime, timedelta
import time
import logging
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

# -------------------------
# Logging
# -------------------------
logging.basicConfig(
    filename="bot.log",
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

# -------------------------
# Init MT5
# -------------------------
if not mt5.initialize():
    logging.error("MT5 failed to initialize")
    quit()

symbol = "EURUSD"
csv_file = "data.csv"
MAX_ROWS = 1000

model = None
last_train_time = 0
TRAIN_INTERVAL = 300  # 5 minutes

# -------------------------
# Check Open Position
# -------------------------
def has_open_position(symbol):
    positions = mt5.positions_get(symbol=symbol)
    return positions is not None and len(positions) > 0

# -------------------------
# Lot Size (Improved)
# -------------------------
def get_lot_size(symbol, risk_percent=1, stop_loss_pips=20):
    account = mt5.account_info()
    symbol_info = mt5.symbol_info(symbol)

    balance = account.balance
    risk_amount = balance * (risk_percent / 100)

    pip_value = symbol_info.trade_tick_value
    lot = risk_amount / (stop_loss_pips * pip_value)

    return round(max(lot, 0.01), 2)

# -------------------------
# Indicators
# -------------------------
def calculate_signals(df):
    if len(df) < 50:
        return df

    df['MA10'] = df['close'].rolling(10).mean()
    df['MA50'] = df['close'].rolling(50).mean()

    df['MA_signal'] = 0
    df.loc[df['MA10'] > df['MA50'], 'MA_signal'] = 1
    df.loc[df['MA10'] < df['MA50'], 'MA_signal'] = -1

    delta = df['close'].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    rs = gain.rolling(14).mean() / loss.rolling(14).mean()
    df['RSI'] = 100 - (100 / (1 + rs))

    df['RSI_signal'] = 0
    df.loc[df['RSI'] < 30, 'RSI_signal'] = 1
    df.loc[df['RSI'] > 70, 'RSI_signal'] = -1

    ema12 = df['close'].ewm(span=12).mean()
    ema26 = df['close'].ewm(span=26).mean()

    df['MACD'] = ema12 - ema26
    df['Signal_line'] = df['MACD'].ewm(span=9).mean()

    df['MACD_signal'] = 0
    df.loc[df['MACD'] > df['Signal_line'], 'MACD_signal'] = 1
    df.loc[df['MACD'] < df['Signal_line'], 'MACD_signal'] = -1

    df['Final_signal'] = df[['MA_signal','RSI_signal','MACD_signal']].sum(axis=1)
    df['Final_signal'] = df['Final_signal'].apply(lambda x: 1 if x>0 else (-1 if x<0 else 0))

    return df

# -------------------------
# Train AI (Periodic)
# -------------------------
def train_model(df):
    df = df.dropna()
    if len(df) < 100:
        return None

    df['target'] = (df['close'].shift(-1) > df['close']).astype(int)

    X = df[['open','high','low','close','MA10','MA50','RSI','MACD']]
    y = df['target']

    X_train, X_test, y_train, y_test = train_test_split(X, y, shuffle=False)

    model = RandomForestClassifier(n_estimators=100)
    model.fit(X_train, y_train)

    logging.info("AI model trained")
    return model

# -------------------------
# Trade Execution
# -------------------------
def place_trade(signal, lot):
    tick = mt5.symbol_info_tick(symbol)
    price = tick.ask if signal == "BUY" else tick.bid

    request = {
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": symbol,
        "volume": lot,
        "type": mt5.ORDER_TYPE_BUY if signal=="BUY" else mt5.ORDER_TYPE_SELL,
        "price": price,
        "sl": price - 0.002 if signal=="BUY" else price + 0.002,
        "tp": price + 0.004 if signal=="BUY" else price - 0.004,
        "deviation": 20,
        "magic": 123456,
        "comment": "AI bot",
        "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": mt5.ORDER_FILLING_IOC
    }

    result = mt5.order_send(request)
    logging.info(f"Trade {signal} executed: {result}")

# -------------------------
# Performance Tracking
# -------------------------
def analyze_performance():
    deals = mt5.history_deals_get(datetime.now() - timedelta(days=7), datetime.now())if deals is None or len(deals) == 0:
        return

    df = pd.DataFrame(list(deals), columns=deals[0]._asdict().keys())

    profits = df['profit']
    wins = profits[profits > 0]
    losses = profits[profits < 0]

    total = len(profits)
    win_rate = (len(wins)/total)*100 if total>0 else 0

    logging.info(f"Performance: Trades={total}, WinRate={round(win_rate,2)}%, Profit={round(profits.sum(),2)}")

# -------------------------
# Main Loop
# -------------------------
while True:
    rates = mt5.copy_rates_from_pos(symbol, mt5.TIMEFRAME_M1, 0, 1)

    if rates is not None:
        r = rates[0]

        new_row = pd.DataFrame([{
            'time': datetime.fromtimestamp(r[0]),
            'open': r[1],
            'high': r[2],
            'low': r[3],
            'close': r[4]
        }])

        try:
            df = pd.read_csv(csv_file)
        except:
            df = pd.DataFrame()

        df = pd.concat([df, new_row], ignore_index=True)

        if len(df) > MAX_ROWS:
            df = df.iloc[-MAX_ROWS:]

        df = calculate_signals(df)

        # Train AI periodically
        if time.time() - last_train_time > TRAIN_INTERVAL:
            model = train_model(df)
            last_train_time = time.time()

        signal = "HOLD"
        if model is not None and len(df) > 50:
            features = df[['open','high','low','close','MA10','MA50','RSI','MACD']].iloc[-1:]
            pred = model.predict(features)[0]
            signal = "BUY" if pred == 1 else "SELL"

        logging.info(f"Signal: {signal}")

        # Execute Trade
        if signal != "HOLD" and not has_open_position(symbol):
            lot = get_lot_size(symbol)
            place_trade(signal, lot)

        # Save data
        df.to_csv(csv_file, index=False)

        # Analyze performance every 5 minutes
        if int(time.time()) % 300 == 0:
            analyze_performance()

        print(f"{datetime.now()} | Signal: {signal}")

    time.sleep(60) 
