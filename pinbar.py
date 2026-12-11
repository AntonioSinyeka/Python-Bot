"""
Trend Pullback Alert Bot (signal-only)

Strategy (H1):
  - Trend filter: price vs 200 EMA
  - Entry trigger: RSI(7) pulls back then turns back with the trend
      BUY : close > EMA200 and RSI crosses UP through 40
      SELL: close < EMA200 and RSI crosses DOWN through 60
  - Boom = SELL only, Crash = BUY only
  - Checks the last CLOSED candle only, so an hourly run never repeats an alert
  - Suggested stop = recent swing +/- 1 ATR, target = 2R (info only, no trading)

Env vars: DERIV_APP_ID, TELEGRAM_TOKEN, TELEGRAM_CHAT_ID
"""
import json
import os

import requests
import websocket  # pip install websocket-client

APP_ID = os.getenv("DERIV_APP_ID", "1089")
TG_TOKEN = os.getenv("TELEGRAM_TOKEN")
TG_CHAT = os.getenv("TELEGRAM_CHAT_ID")

GRANULARITY = 3600  # H1
CANDLES = 300
EMA_PERIOD = 200
RSI_PERIOD = 7
ATR_PERIOD = 14
RSI_BUY_LEVEL = 40
RSI_SELL_LEVEL = 60
SWING_LOOKBACK = 5
RR = 2.0

# symbol -> allowed direction ("both", "buy", "sell")
SYMBOLS = {
    "CRASH300N": "buy",
    "CRASH500": "buy",
    "CRASH900": "buy",
    "CRASH1000": "buy",
    "BOOM300N": "sell",
    "BOOM500": "sell",
    "BOOM900": "sell",
    "BOOM1000": "sell",
    "R_10": "both",
    "R_25": "both",
    "R_50": "both",
    "R_75": "both",
    "R_100": "both",
    "frxXAUUSD": "both",
    "frxEURUSD": "both",
    "frxGBPUSD": "both",
    "frxUSDJPY": "both",
    "frxUSDCAD": "both",
}


# ---------- indicators ----------
def ema(values, period):
    k = 2 / (period + 1)
    out = [values[0]]
    for v in values[1:]:
        out.append(v * k + out[-1] * (1 - k))
    return out


def rsi(closes, period=14):
    out = [None] * len(closes)
    if len(closes) <= period:
        return out
    gains = losses = 0.0
    for i in range(1, period + 1):
        d = closes[i] - closes[i - 1]
        gains += max(d, 0)
        losses += max(-d, 0)
    avg_g, avg_l = gains / period, losses / period
    out[period] = 100 - 100 / (1 + avg_g / avg_l) if avg_l else 100
    for i in range(period + 1, len(closes)):
        d = closes[i] - closes[i - 1]
        avg_g = (avg_g * (period - 1) + max(d, 0)) / period
        avg_l = (avg_l * (period - 1) + max(-d, 0)) / period
        out[i] = 100 - 100 / (1 + avg_g / avg_l) if avg_l else 100
    return out


def atr(candles, period=14):
    trs = []
    for i in range(1, len(candles)):
        h, l, pc = candles[i]["high"], candles[i]["low"], candles[i - 1]["close"]
        trs.append(max(h - l, abs(h - pc), abs(l - pc)))
    if len(trs) < period:
        return None
    a = sum(trs[:period]) / period
    for tr in trs[period:]:
        a = (a * (period - 1) + tr) / period
    return a


# ---------- data ----------
def fetch_candles(symbol):
    ws = websocket.create_connection(
        f"wss://ws.derivws.com/websockets/v3?app_id={APP_ID}", timeout=20
    )
    try:
        ws.send(json.dumps({
            "ticks_history": symbol,
            "adjust_start_time": 1,
            "count": CANDLES,
            "end": "latest",
            "granularity": GRANULARITY,
            "style": "candles",
        }))
        data = json.loads(ws.recv())
    finally:
        ws.close()
    if "error" in data:
        raise RuntimeError(data["error"]["message"])
    candles = [
        {k: float(c[k]) for k in ("open", "high", "low", "close")} | {"epoch": c["epoch"]}
        for c in data["candles"]
    ]
    return candles[:-1]  # drop the still-forming candle


# ---------- strategy ----------
def check_signal(symbol, direction_rule):
    candles = fetch_candles(symbol)
    if len(candles) < EMA_PERIOD + 5:
        return None

    closes = [c["close"] for c in candles]
    ema200 = ema(closes, EMA_PERIOD)
    rsi_vals = rsi(closes, RSI_PERIOD)
    r_now, r_prev = rsi_vals[-1], rsi_vals[-2]
    if r_now is None or r_prev is None:
        return None

    price, trend = closes[-1], ema200[-1]
    side = None
    if price > trend and r_prev < RSI_BUY_LEVEL <= r_now and direction_rule in ("both", "buy"):
        side = "BUY"
    elif price < trend and r_prev > RSI_SELL_LEVEL >= r_now and direction_rule in ("both", "sell"):
        side = "SELL"
    if not side:
        return None

    a = atr(candles, ATR_PERIOD) or 0
    recent = candles[-SWING_LOOKBACK:]
    if side == "BUY":
        sl = min(c["low"] for c in recent) - a
        tp = price + RR * (price - sl)
    else:
        sl = max(c["high"] for c in recent) + a
        tp = price - RR * (sl - price)

    return {"symbol": symbol, "side": side, "price": price, "rsi": r_now,
            "ema": trend, "sl": sl, "tp": tp}


# ---------- alerts ----------
def send_telegram(text):
    if not TG_TOKEN or not TG_CHAT:
        print("Telegram not configured:\n" + text)
        return
    r = requests.post(
        f"https://api.telegram.org/bot{TG_TOKEN}/sendMessage",
        data={"chat_id": TG_CHAT, "text": text}, timeout=15,
    )
    r.raise_for_status()


def format_signal(s):
    return (
        f"{'🟢' if s['side'] == 'BUY' else '🔴'} {s['side']} {s['symbol']} (H1)\n"
        f"Price: {s['price']:.5f}\n"
        f"RSI: {s['rsi']:.1f} | EMA200: {s['ema']:.5f}\n"
        f"Suggested SL: {s['sl']:.5f}\n"
        f"Suggested TP (2R): {s['tp']:.5f}\n"
        f"Signal only. Check the chart before entering."
    )


def main():
    found = 0
    for symbol, rule in SYMBOLS.items():
        try:
            sig = check_signal(symbol, rule)
        except Exception as e:
            print(f"{symbol}: error - {e}")
            continue
        if sig:
            found += 1
            send_telegram(format_signal(sig))
            print(f"{symbol}: {sig['side']}")
        else:
            print(f"{symbol}: no signal")
    print(f"Done. {found} signal(s).")


if __name__ == "__main__":
    main()
