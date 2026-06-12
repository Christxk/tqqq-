import json
import os
import pickle
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import yfinance as yf
from flask import Flask, jsonify, render_template, request

app = Flask(__name__)

CACHE_FILE = "tqqq_price_cache.pkl"
INITIAL_CAPITAL = 100000
MIN_TRADE = 500.0

# TQQQ simulation parameters
QQQ_EARLIEST_FETCH = "1999-01-01"   # fetch QQQ from this date
TQQQ_REAL_FIRST = "2010-02-11"      # first real TQQQ trading day
ANNUAL_LEV_DRAG = 0.045             # 4.5% annual drag (fitted from 2010-2025 real TQQQ vs QQQ data)

# QLD simulation parameters
QLD_REAL_FIRST = "2006-06-21"       # first real QLD trading day
QLD_ANNUAL_LEV_DRAG = 0.0305        # 3.05% annual drag (fitted from 2006-2025 real QLD vs QQQ data)


def simulate_tqqq_from_qqq(qqq_close, real_tqqq):
    """Generate simulated TQQQ prices from QQQ data using 3x daily leverage.

    qqq_close: pd.Series of QQQ closing prices (index=datetime)
    real_tqqq: pd.DataFrame with real TQQQ data (column 'tqqq')

    Returns pd.DataFrame with 'tqqq' column combining simulated + real data.
    """
    qqq_returns = qqq_close.pct_change()
    daily_drag = ANNUAL_LEV_DRAG / 252
    sim_ret = 3.0 * qqq_returns.fillna(0) - daily_drag

    # Compound from seed price 100
    sim_raw = pd.Series(100.0 * (1 + sim_ret).cumprod(), index=qqq_close.index)

    # Scale to match real TQQQ at the connection point
    tqqq_first_date = real_tqqq.index[0]
    if tqqq_first_date in sim_raw.index:
        real_first_price = float(real_tqqq["tqqq"].iloc[0])
        sim_at_conn = float(sim_raw.loc[tqqq_first_date])
        scale = real_first_price / sim_at_conn
        sim_scaled = sim_raw * scale
    else:
        sim_scaled = sim_raw

    # Extract pre-real portion and combine with real data
    pre_mask = sim_scaled.index < real_tqqq.index[0]
    sim_df = pd.DataFrame({"tqqq": sim_scaled[pre_mask]})
    combined = pd.concat([sim_df, real_tqqq])
    combined = combined[~combined.index.duplicated(keep="last")].sort_index()
    return combined


def simulate_qld_from_qqq(qqq_close, real_qld):
    """Generate simulated QLD prices from QQQ data using 2x daily leverage.

    qqq_close: pd.Series of QQQ closing prices (index=datetime)
    real_qld: pd.DataFrame with real QLD data (column 'qld')

    Returns pd.DataFrame with 'qld' column combining simulated + real data.
    """
    qqq_returns = qqq_close.pct_change()
    daily_drag = QLD_ANNUAL_LEV_DRAG / 252
    sim_ret = 2.0 * qqq_returns.fillna(0) - daily_drag

    sim_raw = pd.Series(100.0 * (1 + sim_ret).cumprod(), index=qqq_close.index)

    qld_first_date = real_qld.index[0]
    if qld_first_date in sim_raw.index:
        real_first_price = float(real_qld["qld"].iloc[0])
        sim_at_conn = float(sim_raw.loc[qld_first_date])
        scale = real_first_price / sim_at_conn
        sim_scaled = sim_raw * scale
    else:
        sim_scaled = sim_raw

    pre_mask = sim_scaled.index < real_qld.index[0]
    sim_df = pd.DataFrame({"qld": sim_scaled[pre_mask]})
    combined = pd.concat([sim_df, real_qld])
    combined = combined[~combined.index.duplicated(keep="last")].sort_index()
    return combined


def get_price_data(start_date, end_date):
    """Fetch QQQ, TQQQ, and QLD data.

    TQQQ is extended with simulation before 2010.
    QLD is extended with simulation before 2006.
    Returns (qqq_df, tqqq_extended_df, qld_extended_df).
    """
    start_ts = pd.Timestamp(start_date)
    end_ts = pd.Timestamp(end_date)

    # Always fetch QQQ from earliest date for simulation
    qqq_fetch_start = QQQ_EARLIEST_FETCH

    if os.path.exists(CACHE_FILE):
        with open(CACHE_FILE, "rb") as f:
            cached = pickle.load(f)
        qqq_cached = cached.get("qqq_full")
        tqqq_cached = cached.get("tqqq_real")
        qld_cached = cached.get("qld_real")
        if qqq_cached is not None and tqqq_cached is not None and qld_cached is not None:
            cache_q_end = qqq_cached.index.max()
            cache_t_end = tqqq_cached.index.max()
            cache_ld_end = qld_cached.index.max()
            if (cache_q_end >= end_ts and cache_t_end >= end_ts
                    and cache_ld_end >= end_ts):
                qqq_lookback = start_ts - pd.DateOffset(days=365)
                mask_qqq = (qqq_cached.index >= qqq_lookback) & (qqq_cached.index <= end_ts)
                qqq_out = qqq_cached[mask_qqq]

                if start_ts < pd.Timestamp(TQQQ_REAL_FIRST):
                    tqqq_extended = simulate_tqqq_from_qqq(
                        qqq_cached["qqq"], tqqq_cached)
                else:
                    tqqq_extended = tqqq_cached

                if start_ts < pd.Timestamp(QLD_REAL_FIRST):
                    qld_extended = simulate_qld_from_qqq(
                        qqq_cached["qqq"], qld_cached)
                else:
                    qld_extended = qld_cached

                mask_t = (tqqq_extended.index >= start_ts) & (tqqq_extended.index <= end_ts)
                mask_l = (qld_extended.index >= start_ts) & (qld_extended.index <= end_ts)
                return qqq_out, tqqq_extended[mask_t], qld_extended[mask_l]

    # Fetch data
    # Ensure TQQQ/QLD fetch end is past their inception dates so yfinance returns data
    fetch_end = max(end_date, datetime.now().strftime("%Y-%m-%d"))
    print("Downloading QQQ data from " + qqq_fetch_start + "...")
    qqq = yf.download("QQQ", start=qqq_fetch_start, end=end_date, auto_adjust=True, progress=False)
    print("Downloading TQQQ data...")
    tqqq = yf.download("TQQQ", start=qqq_fetch_start, end=fetch_end, auto_adjust=True, progress=False)
    print("Downloading QLD data...")
    qld = yf.download("QLD", start=qqq_fetch_start, end=fetch_end, auto_adjust=True, progress=False)

    if isinstance(qqq.columns, pd.MultiIndex):
        qqq.columns = qqq.columns.droplevel(1)
        tqqq.columns = tqqq.columns.droplevel(1)
        qld.columns = qld.columns.droplevel(1)

    qqq = qqq[["Open", "Close", "Volume"]].rename(
        columns={"Open": "qqq_open", "Close": "qqq", "Volume": "qqq_vol"}
    )
    tqqq = tqqq[["Close"]].rename(columns={"Close": "tqqq"})
    qld = qld[["Close"]].rename(columns={"Close": "qld"})

    # Merge with existing cache
    if os.path.exists(CACHE_FILE):
        with open(CACHE_FILE, "rb") as f:
            cached = pickle.load(f)
        if cached.get("qqq_full") is not None:
            old_qqq = cached["qqq_full"]
            qqq = pd.concat([old_qqq, qqq[~qqq.index.isin(old_qqq.index)]])
            qqq = qqq[~qqq.index.duplicated(keep="last")].sort_index()
        if cached.get("tqqq_real") is not None:
            old_tqqq = cached["tqqq_real"]
            tqqq = pd.concat([old_tqqq, tqqq[~tqqq.index.isin(old_tqqq.index)]])
            tqqq = tqqq[~tqqq.index.duplicated(keep="last")].sort_index()
        if cached.get("qld_real") is not None:
            old_qld = cached["qld_real"]
            qld = pd.concat([old_qld, qld[~qld.index.isin(old_qld.index)]])
            qld = qld[~qld.index.duplicated(keep="last")].sort_index()

    with open(CACHE_FILE, "wb") as f:
        pickle.dump({"qqq_full": qqq, "tqqq_real": tqqq, "qld_real": qld}, f)

    tqqq_extended = simulate_tqqq_from_qqq(qqq["qqq"], tqqq)
    qld_extended = simulate_qld_from_qqq(qqq["qqq"], qld)

    qqq_lookback = start_ts - pd.DateOffset(days=365)
    mask_qqq = (qqq.index >= qqq_lookback) & (qqq.index <= end_ts)
    mask_t = (tqqq_extended.index >= start_ts) & (tqqq_extended.index <= end_ts)
    mask_l = (qld_extended.index >= start_ts) & (qld_extended.index <= end_ts)
    return qqq[mask_qqq], tqqq_extended[mask_t], qld_extended[mask_l]


def rolling_mean(series, window):
    """Simple rolling mean without look-ahead bias."""
    result = pd.Series(np.nan, index=series.index)
    if len(series) < window:
        return result
    rolling = series.rolling(window=window)
    result.iloc[window - 1:] = rolling.mean().iloc[window - 1:].values
    return result


class TqqqPortfolio:
    """Portfolio tracking QQQ and TQQQ positions with cash."""

    def __init__(self):
        self.cash = 0.0
        self.qqq_shares = 0.0
        self.tqqq_shares = 0.0

    def total_value(self, qqq_price, tqqq_price):
        return self.cash + self.qqq_shares * qqq_price + self.tqqq_shares * tqqq_price

    def buy_qqq(self, amount, price):
        if price > 0 and amount > 0:
            self.qqq_shares += amount / price
            self.cash -= amount

    def buy_tqqq(self, amount, price):
        if price > 0 and amount > 0:
            self.tqqq_shares += amount / price
            self.cash -= amount

    def sell_qqq(self, amount, price):
        """Sell QQQ shares worth amount. Returns actual proceeds."""
        if price <= 0:
            return 0
        shares = min(amount / price, self.qqq_shares)
        proceeds = shares * price
        self.qqq_shares -= shares
        self.cash += proceeds
        return proceeds

    def sell_tqqq(self, amount, price):
        """Sell TQQQ shares worth amount. Returns actual proceeds."""
        if price <= 0:
            return 0
        shares = min(amount / price, self.tqqq_shares)
        proceeds = shares * price
        self.tqqq_shares -= shares
        self.cash += proceeds
        return proceeds

    def to_dict(self, date_str, qqq_price, tqqq_price):
        return {
            "date": date_str,
            "total": round(self.total_value(qqq_price, tqqq_price), 2),
            "qqq": round(self.qqq_shares * qqq_price, 2),
            "tqqq": round(self.tqqq_shares * tqqq_price, 2),
            "cash": round(self.cash, 2),
            "qqq_shares": round(self.qqq_shares, 4),
            "tqqq_shares": round(self.tqqq_shares, 4),
        }


def run_tqqq_strategy(qqq_df, tqqq_df, trading_dates):
    """Run the TQQQ state-machine strategy.

    Returns list of daily snapshots, state timeline, and trade log.
    """
    pf = TqqqPortfolio()
    pf.cash = INITIAL_CAPITAL
    snapshots = []
    state_timeline = []
    trade_log = []

    # Strategy parameters
    ma_long = 200
    ma_short = 20
    vol_window = 60
    vol_factor = 2.0
    high_zone = 0.95
    min_risk_off_days = 2

    # State tracking
    state_label = "INIT"
    ath_price = 0.0
    risk_off_days = 0
    pending_buy = False
    pending_target_q = 0.0
    pending_target_t = 0.0

    # Pre-calculate MAs
    close_series = qqq_df["qqq"]
    ma200_series = rolling_mean(close_series, ma_long)
    ma20_series = rolling_mean(close_series, ma_short)

    # Pre-calculate volume MA
    vol_series = qqq_df.get("qqq_vol", pd.Series(0, index=qqq_df.index))
    vol_ma_series = rolling_mean(vol_series, vol_window)

    def get_target_allocations(state):
        if state == "ZONE_DESPAIR_TQQQ":
            return 0.0, 0.99
        elif state == "ZONE_BATTLE_ATTACK":
            return 0.0, 0.99
        elif state == "ZONE_BATTLE_DEFEND":
            return 0.90, 0.0
        elif state == "BEAR_CASH":
            return 0.0, 0.0
        elif state == "TOP_ESCAPE":
            return 0.90, 0.0
        elif state == "NORMAL":
            return 0.45, 0.45
        return 0.0, 0.0

    def add_log(date_str, event_type, detail, **kwargs):
        entry = {
            "date": date_str,
            "type": event_type,
            "detail": detail,
            "state": state_label,
            "qqq_price": round(kwargs.get("qqq_price", 0), 2),
            "tqqq_price": round(kwargs.get("tqqq_price", 0), 4),
            "total_value": round(kwargs.get("total_value", 0), 0),
        }
        for k in ["old_state", "new_state", "qqq_target", "tqqq_target",
                   "sell_qqq_val", "sell_tqqq_val", "buy_qqq_val", "buy_tqqq_val",
                   "block_reason", "drawdown", "ma200", "ma20", "deviation"]:
            if k in kwargs:
                entry[k] = kwargs[k]
        trade_log.append(entry)

    risk_off_states = {"BEAR_CASH", "ZONE_BATTLE_DEFEND", "TOP_ESCAPE"}
    risk_on_states = {"ZONE_BATTLE_ATTACK", "NORMAL"}

    for i, d in enumerate(trading_dates):
        date_str = d.strftime("%Y-%m-%d")

        close_q = float(close_series.loc[d]) if d in close_series.index else None
        close_t = float(tqqq_df["tqqq"].loc[d]) if d in tqqq_df.index else None

        if close_q is None or close_t is None or close_q <= 0 or close_t <= 0:
            snapshots.append(pf.to_dict(date_str, close_q or 0, close_t or 0))
            state_timeline.append({"date": date_str, "state": state_label})
            continue

        open_q = float(qqq_df["qqq_open"].loc[d]) if d in qqq_df.index and "qqq_open" in qqq_df.columns else close_q
        if open_q is None or np.isnan(open_q):
            open_q = close_q

        vol_q = float(vol_series.loc[d]) if d in vol_series.index else 0.0
        if np.isnan(vol_q):
            vol_q = 0.0

        total_val = pf.total_value(close_q, close_t)

        # Handle pending buy from previous day's sells (T+1)
        if pending_buy:
            tg_q, tg_t = pending_target_q, pending_target_t
            equity = pf.total_value(close_q, close_t)
            target_val_q = equity * tg_q
            target_val_t = equity * tg_t
            curr_val_q = pf.qqq_shares * close_q
            curr_val_t = pf.tqqq_shares * close_t

            need_q = max(0, target_val_q - curr_val_q)
            need_t = max(0, target_val_t - curr_val_t)

            buy_q_val = 0
            buy_t_val = 0
            if need_q >= MIN_TRADE:
                buy_q_val = min(need_q, pf.cash)
                pf.buy_qqq(buy_q_val, close_q)
            if need_t >= MIN_TRADE:
                buy_t_val = min(need_t, pf.cash)
                pf.buy_tqqq(buy_t_val, close_t)

            add_log(date_str, "t1_buy",
                    f"T+1 买入执行: QQQ ${buy_q_val:,.0f}, TQQQ ${buy_t_val:,.0f}",
                    qqq_price=close_q, tqqq_price=close_t,
                    total_value=pf.total_value(close_q, close_t),
                    old_state=state_label, new_state=state_label,
                    buy_qqq_val=buy_q_val, buy_tqqq_val=buy_t_val,
                    qqq_target=tg_q, tqqq_target=tg_t)

            pending_buy = False
            pending_target_q = 0.0
            pending_target_t = 0.0

            snapshots.append(pf.to_dict(date_str, close_q, close_t))
            state_timeline.append({"date": date_str, "state": state_label})
            continue

        # Update ATH
        if close_q > ath_price:
            ath_price = close_q

        # Calculate drawdown
        drawdown = (close_q / ath_price - 1.0) if ath_price > 0 else 0.0

        # Get indicators
        ma200 = float(ma200_series.loc[d]) if d in ma200_series.index and not pd.isna(ma200_series.loc[d]) else None
        ma20 = float(ma20_series.loc[d]) if d in ma20_series.index and not pd.isna(ma20_series.loc[d]) else None
        prev_ma20 = None
        if i > 0:
            prev_d = trading_dates[i - 1]
            pv = ma20_series.loc[prev_d] if prev_d in ma20_series.index else np.nan
            if not pd.isna(pv):
                prev_ma20 = float(pv)

        # Update risk_off_days based on CURRENT state
        if state_label in risk_off_states:
            risk_off_days += 1
        else:
            risk_off_days = 0

        # TOP_ESCAPE detection
        is_top_signal = False
        if ath_price > 0 and close_q >= ath_price * high_zone:
            vol_ma = float(vol_ma_series.loc[d]) if d in vol_ma_series.index and not pd.isna(vol_ma_series.loc[d]) else None
            if vol_ma is not None and vol_ma > 0:
                if vol_q > vol_ma * vol_factor:
                    if close_q < open_q:
                        is_top_signal = True

        # State determination
        raw_next = state_label

        if is_top_signal:
            raw_next = "TOP_ESCAPE"
        elif ma200 is not None and close_q < ma200:
            if drawdown <= -0.30:
                raw_next = "ZONE_DESPAIR_TQQQ"
            elif drawdown <= -0.10:
                if ma20 is not None and close_q > ma20:
                    raw_next = "ZONE_BATTLE_ATTACK"
                else:
                    raw_next = "ZONE_BATTLE_DEFEND"
            else:
                raw_next = "BEAR_CASH"
        else:
            if drawdown < -0.10:
                raw_next = "ZONE_BATTLE_ATTACK"
            else:
                raw_next = "NORMAL"

        # Anti-V reversal filter
        next_state = raw_next
        blocked = False
        block_reasons = []

        if state_label in risk_off_states and raw_next in risk_on_states:
            if risk_off_days < min_risk_off_days:
                blocked = True
                block_reasons.append(f"冷静期不足({risk_off_days}/{min_risk_off_days}天)")
            if ma20 is None:
                blocked = True
                block_reasons.append("MA20数据不足")
            elif prev_ma20 is not None and ma20 <= prev_ma20:
                blocked = True
                block_reasons.append(f"MA20斜率向下(MA20={ma20:.2f} prev={prev_ma20:.2f})")

        if blocked:
            next_state = state_label
            add_log(date_str, "filter_blocked",
                    f"Anti-V过滤: {state_label} → {raw_next} 被阻止({'; '.join(block_reasons)})",
                    qqq_price=close_q, tqqq_price=close_t, total_value=total_val,
                    old_state=state_label, new_state=raw_next,
                    block_reason="; ".join(block_reasons))

        # State change detection
        state_changed = (next_state != state_label)

        # For NORMAL state, check if rebalance is needed from drift
        need_rebalance = False
        if not state_changed and next_state == "NORMAL":
            val_q = pf.qqq_shares * close_q
            val_t = pf.tqqq_shares * close_t
            total_pos = val_q + val_t
            if total_pos > 0:
                deviation = abs(val_q - val_t) / total_pos
                if deviation > 0.20:
                    need_rebalance = True

        need_action = state_changed or need_rebalance

        if need_action:
            old_state = state_label
            state_label = next_state
            tg_q, tg_t = get_target_allocations(state_label)
            equity = pf.total_value(close_q, close_t)

            # Log state change
            if state_changed:
                reason_parts = []
                if is_top_signal:
                    reason_parts.append("高位放量下跌逃顶信号")
                if ma200 is not None:
                    reason_parts.append(f"QQQ${close_q:.1f} vs MA200${ma200:.1f}")
                reason_parts.append(f"回撤{drawdown*100:.1f}%")
                reason_parts.append(f"目标: QQQ{tg_q*100:.0f}% TQQQ{tg_t*100:.0f}%")

                add_log(date_str, "state_change",
                        f"{old_state} → {state_label}: {'; '.join(reason_parts)}",
                        qqq_price=close_q, tqqq_price=close_t, total_value=total_val,
                        old_state=old_state, new_state=state_label,
                        qqq_target=tg_q, tqqq_target=tg_t,
                        drawdown=round(drawdown*100, 1),
                        ma200=round(ma200, 1) if ma200 else None,
                        ma20=round(ma20, 2) if ma20 else None)

            if need_rebalance:
                add_log(date_str, "rebalance",
                        f"NORMAL状态再平衡: QQQ/TQQQ偏离>{20}%触发",
                        qqq_price=close_q, tqqq_price=close_t, total_value=total_val,
                        old_state=old_state, new_state=state_label,
                        qqq_target=tg_q, tqqq_target=tg_t,
                        deviation=round(float(deviation)*100, 1) if need_rebalance else None)

            target_val_q = equity * tg_q
            target_val_t = equity * tg_t
            curr_val_q = pf.qqq_shares * close_q
            curr_val_t = pf.tqqq_shares * close_t
            diff_q = target_val_q - curr_val_q
            diff_t = target_val_t - curr_val_t

            sold_any = False
            sell_q_val = 0
            sell_t_val = 0

            # Sell over-allocated
            if diff_q < -MIN_TRADE and close_q > 0:
                sell_q_val = abs(diff_q)
                pf.sell_qqq(sell_q_val, close_q)
                sold_any = True
            if diff_t < -MIN_TRADE and close_t > 0:
                sell_t_val = abs(diff_t)
                pf.sell_tqqq(sell_t_val, close_t)
                sold_any = True

            if sold_any:
                # T+1: defer buys to next day
                pending_buy = True
                pending_target_q = tg_q
                pending_target_t = tg_t
                add_log(date_str, "sell",
                        f"卖出: QQQ ${sell_q_val:,.0f}, TQQQ ${sell_t_val:,.0f} → T+1买入目标 QQQ{tg_q*100:.0f}% TQQQ{tg_t*100:.0f}%",
                        qqq_price=close_q, tqqq_price=close_t,
                        total_value=pf.total_value(close_q, close_t),
                        old_state=old_state, new_state=state_label,
                        sell_qqq_val=sell_q_val, sell_tqqq_val=sell_t_val,
                        qqq_target=tg_q, tqqq_target=tg_t)
            else:
                # Buy under-allocated
                buy_q_val = 0
                buy_t_val = 0
                if diff_q >= MIN_TRADE:
                    buy_q_val = min(diff_q, pf.cash)
                    pf.buy_qqq(buy_q_val, close_q)
                if diff_t >= MIN_TRADE:
                    buy_t_val = min(diff_t, pf.cash)
                    pf.buy_tqqq(buy_t_val, close_t)

                if buy_q_val > 0 or buy_t_val > 0:
                    add_log(date_str, "buy",
                            f"买入: QQQ ${buy_q_val:,.0f}, TQQQ ${buy_t_val:,.0f}",
                            qqq_price=close_q, tqqq_price=close_t,
                            total_value=pf.total_value(close_q, close_t),
                            old_state=old_state, new_state=state_label,
                            buy_qqq_val=buy_q_val, buy_tqqq_val=buy_t_val,
                            qqq_target=tg_q, tqqq_target=tg_t)

        snapshots.append(pf.to_dict(date_str, close_q, close_t))
        state_timeline.append({"date": date_str, "state": state_label})

    return snapshots, state_timeline, trade_log


def run_optimized_strategy(qqq_df, tqqq_df, trading_dates):
    """Optimized TQQQ strategy with MA10 confirmation and delta hedging.

    Improvements over original:
    1. ZONE_DESPAIR_TQQQ requires close > MA10 (bounce confirmation) to enter
    2. Delta hedging: only trade the difference between target and current,
       same-day execution, no T+1 delay.
    """
    pf = TqqqPortfolio()
    pf.cash = INITIAL_CAPITAL
    snapshots = []
    state_timeline = []
    trade_log = []

    ma_long = 200
    ma_short = 20
    ma_bounce = 10     # MA10 for ZONE_DESPAIR confirmation
    vol_window = 60
    vol_factor = 2.0
    high_zone = 0.95
    min_risk_off_days = 2

    state_label = "INIT"
    ath_price = 0.0
    risk_off_days = 0

    close_series = qqq_df["qqq"]
    ma200_series = rolling_mean(close_series, ma_long)
    ma20_series = rolling_mean(close_series, ma_short)
    ma10_series = rolling_mean(close_series, ma_bounce)

    vol_series = qqq_df.get("qqq_vol", pd.Series(0, index=qqq_df.index))
    vol_ma_series = rolling_mean(vol_series, vol_window)

    def get_target_allocations(state):
        if state == "ZONE_DESPAIR_TQQQ":
            return 0.0, 0.99
        elif state == "ZONE_BATTLE_ATTACK":
            return 0.0, 0.99
        elif state == "ZONE_BATTLE_DEFEND":
            return 0.90, 0.0
        elif state == "BEAR_CASH":
            return 0.0, 0.0
        elif state == "TOP_ESCAPE":
            return 0.90, 0.0
        elif state == "NORMAL":
            return 0.45, 0.45
        return 0.0, 0.0

    def add_log(date_str, event_type, detail, **kwargs):
        entry = {"date": date_str, "type": event_type, "detail": detail,
                 "state": state_label,
                 "qqq_price": round(kwargs.get("qqq_price", 0), 2),
                 "tqqq_price": round(kwargs.get("tqqq_price", 0), 4),
                 "total_value": round(kwargs.get("total_value", 0), 0)}
        for k in ["old_state", "new_state", "qqq_target", "tqqq_target",
                   "sell_qqq_val", "sell_tqqq_val", "buy_qqq_val", "buy_tqqq_val",
                   "block_reason", "drawdown", "ma200", "ma20", "ma10", "deviation"]:
            if k in kwargs: entry[k] = kwargs[k]
        trade_log.append(entry)

    risk_off_states = {"BEAR_CASH", "ZONE_BATTLE_DEFEND", "TOP_ESCAPE"}
    risk_on_states = {"ZONE_BATTLE_ATTACK", "NORMAL"}

    for i, d in enumerate(trading_dates):
        date_str = d.strftime("%Y-%m-%d")
        close_q = float(close_series.loc[d]) if d in close_series.index else None
        close_t = float(tqqq_df["tqqq"].loc[d]) if d in tqqq_df.index else None

        if close_q is None or close_t is None or close_q <= 0 or close_t <= 0:
            snapshots.append(pf.to_dict(date_str, close_q or 0, close_t or 0))
            state_timeline.append({"date": date_str, "state": state_label})
            continue

        open_q = float(qqq_df["qqq_open"].loc[d]) if d in qqq_df.index and "qqq_open" in qqq_df.columns else close_q
        if open_q is None or np.isnan(open_q): open_q = close_q
        vol_q = float(vol_series.loc[d]) if d in vol_series.index else 0.0
        if np.isnan(vol_q): vol_q = 0.0

        total_val = pf.total_value(close_q, close_t)

        # Update ATH and drawdown
        if close_q > ath_price: ath_price = close_q
        drawdown = (close_q / ath_price - 1.0) if ath_price > 0 else 0.0

        # Indicators
        ma200 = float(ma200_series.loc[d]) if d in ma200_series.index and not pd.isna(ma200_series.loc[d]) else None
        ma20 = float(ma20_series.loc[d]) if d in ma20_series.index and not pd.isna(ma20_series.loc[d]) else None
        ma10 = float(ma10_series.loc[d]) if d in ma10_series.index and not pd.isna(ma10_series.loc[d]) else None
        prev_ma20 = None
        if i > 0:
            prev_d = trading_dates[i - 1]
            pv = ma20_series.loc[prev_d] if prev_d in ma20_series.index else np.nan
            if not pd.isna(pv): prev_ma20 = float(pv)

        # Update risk_off_days
        if state_label in risk_off_states: risk_off_days += 1
        else: risk_off_days = 0

        # TOP_ESCAPE detection
        is_top_signal = False
        if ath_price > 0 and close_q >= ath_price * high_zone:
            vol_ma = float(vol_ma_series.loc[d]) if d in vol_ma_series.index and not pd.isna(vol_ma_series.loc[d]) else None
            if vol_ma is not None and vol_ma > 0:
                if vol_q > vol_ma * vol_factor and close_q < open_q:
                    is_top_signal = True

        # --- State determination with MA10 confirmation for ZONE_DESPAIR ---
        raw_next = state_label

        if is_top_signal:
            raw_next = "TOP_ESCAPE"
        elif ma200 is not None and close_q < ma200:
            if drawdown <= -0.30:
                # V2: require MA10 bounce confirmation before entering ZONE_DESPAIR_TQQQ
                if ma10 is not None and close_q > ma10:
                    raw_next = "ZONE_DESPAIR_TQQQ"
                else:
                    raw_next = "ZONE_BATTLE_DEFEND"  # wait for bounce signal
            elif drawdown <= -0.10:
                if ma20 is not None and close_q > ma20:
                    raw_next = "ZONE_BATTLE_ATTACK"
                else:
                    raw_next = "ZONE_BATTLE_DEFEND"
            else:
                raw_next = "BEAR_CASH"
        else:
            if drawdown < -0.10:
                raw_next = "ZONE_BATTLE_ATTACK"
            else:
                raw_next = "NORMAL"

        # Anti-V reversal filter
        next_state = raw_next
        blocked = False
        block_reasons = []

        if state_label in risk_off_states and raw_next in risk_on_states:
            if risk_off_days < min_risk_off_days:
                blocked = True
                block_reasons.append(f"冷静期不足({risk_off_days}/{min_risk_off_days}天)")
            if ma20 is None:
                blocked = True
                block_reasons.append("MA20数据不足")
            elif prev_ma20 is not None and ma20 <= prev_ma20:
                blocked = True
                block_reasons.append(f"MA20斜率向下(MA20={ma20:.2f} prev={prev_ma20:.2f})")

        if blocked:
            next_state = state_label
            add_log(date_str, "filter_blocked",
                    f"Anti-V过滤: {state_label} -> {raw_next} 被阻止({'; '.join(block_reasons)})",
                    qqq_price=close_q, tqqq_price=close_t, total_value=total_val,
                    old_state=state_label, new_state=raw_next,
                    block_reason="; ".join(block_reasons))

        state_changed = (next_state != state_label)

        need_rebalance = False
        if not state_changed and next_state == "NORMAL":
            val_q = pf.qqq_shares * close_q
            val_t = pf.tqqq_shares * close_t
            total_pos = val_q + val_t
            if total_pos > 0:
                deviation = abs(val_q - val_t) / total_pos
                if deviation > 0.20: need_rebalance = True

        need_action = state_changed or need_rebalance

        if need_action:
            old_state = state_label
            state_label = next_state
            tg_q, tg_t = get_target_allocations(state_label)
            equity = pf.total_value(close_q, close_t)

            if state_changed:
                reason_parts = []
                if is_top_signal: reason_parts.append("高位放量下跌逃顶")
                if ma200 is not None: reason_parts.append(f"QQQ${close_q:.1f} vs MA200${ma200:.1f}")
                reason_parts.append(f"回撤{drawdown*100:.1f}%")
                if ma10 is not None: reason_parts.append(f"MA10=${ma10:.2f}")
                reason_parts.append(f"目标QQQ{tg_q*100:.0f}% TQQQ{tg_t*100:.0f}%")
                add_log(date_str, "state_change",
                        f"{old_state} -> {state_label}: {'; '.join(reason_parts)}",
                        qqq_price=close_q, tqqq_price=close_t, total_value=total_val,
                        old_state=old_state, new_state=state_label,
                        qqq_target=tg_q, tqqq_target=tg_t,
                        drawdown=round(drawdown*100, 1),
                        ma200=round(ma200, 1) if ma200 else None,
                        ma10=round(ma10, 2) if ma10 else None,
                        ma20=round(ma20, 2) if ma20 else None)

            if need_rebalance:
                add_log(date_str, "rebalance",
                        f"NORMAL状态再平衡: QQQ/TQQQ偏离>{20}%",
                        qqq_price=close_q, tqqq_price=close_t, total_value=total_val,
                        old_state=old_state, new_state=state_label,
                        qqq_target=tg_q, tqqq_target=tg_t,
                        deviation=round(float(deviation)*100, 1) if need_rebalance else None)

            # --- Delta hedging: same-day execution, only trade the difference ---
            target_val_q = equity * tg_q
            target_val_t = equity * tg_t
            curr_val_q = pf.qqq_shares * close_q
            curr_val_t = pf.tqqq_shares * close_t
            diff_q = target_val_q - curr_val_q
            diff_t = target_val_t - curr_val_t

            sell_q_val = 0
            sell_t_val = 0
            buy_q_val = 0
            buy_t_val = 0

            # Sell over-allocated portions
            if diff_q < -MIN_TRADE and close_q > 0:
                sell_q_val = abs(diff_q)
                pf.sell_qqq(sell_q_val, close_q)
            if diff_t < -MIN_TRADE and close_t > 0:
                sell_t_val = abs(diff_t)
                pf.sell_tqqq(sell_t_val, close_t)

            # Buy under-allocated portions (same day, using available cash)
            if diff_q >= MIN_TRADE:
                buy_q_val = min(diff_q, pf.cash)
                pf.buy_qqq(buy_q_val, close_q)
            if diff_t >= MIN_TRADE:
                buy_t_val = min(diff_t, pf.cash)
                pf.buy_tqqq(buy_t_val, close_t)

            if sell_q_val > 0 or sell_t_val > 0 or buy_q_val > 0 or buy_t_val > 0:
                parts = []
                if sell_q_val > 0: parts.append(f"卖QQQ ${sell_q_val:,.0f}")
                if sell_t_val > 0: parts.append(f"卖TQQQ ${sell_t_val:,.0f}")
                if buy_q_val > 0: parts.append(f"买QQQ ${buy_q_val:,.0f}")
                if buy_t_val > 0: parts.append(f"买TQQQ ${buy_t_val:,.0f}")
                add_log(date_str, "delta_trade",
                        f"Delta调仓: {'; '.join(parts)}",
                        qqq_price=close_q, tqqq_price=close_t,
                        total_value=pf.total_value(close_q, close_t),
                        old_state=old_state, new_state=state_label,
                        sell_qqq_val=sell_q_val, sell_tqqq_val=sell_t_val,
                        buy_qqq_val=buy_q_val, buy_tqqq_val=buy_t_val,
                        qqq_target=tg_q, tqqq_target=tg_t)

        snapshots.append(pf.to_dict(date_str, close_q, close_t))
        state_timeline.append({"date": date_str, "state": state_label})

    return snapshots, state_timeline, trade_log


def run_benchmark_qqq_bh(qqq_df, trading_dates):
    """QQQ buy & hold benchmark."""
    pf = TqqqPortfolio()
    pf.cash = INITIAL_CAPITAL
    if trading_dates:
        first_d = trading_dates[0]
        first_price = float(qqq_df["qqq"].loc[first_d])
        pf.buy_qqq(INITIAL_CAPITAL, first_price)

    snapshots = []
    for d in trading_dates:
        date_str = d.strftime("%Y-%m-%d")
        close_q = float(qqq_df["qqq"].loc[d]) if d in qqq_df.index else 0
        close_t = float(qqq_df["qqq"].loc[d]) if d in qqq_df.index else 0
        snapshots.append(pf.to_dict(date_str, close_q, 0))
    return snapshots


def run_benchmark_tqqq_bh(tqqq_df, trading_dates):
    """TQQQ buy & hold benchmark."""
    pf = TqqqPortfolio()
    pf.cash = INITIAL_CAPITAL
    if trading_dates:
        first_d = trading_dates[0]
        first_price = float(tqqq_df["tqqq"].loc[first_d])
        pf.buy_tqqq(INITIAL_CAPITAL, first_price)

    snapshots = []
    for d in trading_dates:
        date_str = d.strftime("%Y-%m-%d")
        close_q = 0
        close_t = float(tqqq_df["tqqq"].loc[d]) if d in tqqq_df.index else 0
        snapshots.append(pf.to_dict(date_str, close_q or 0, close_t))
    return snapshots


def run_benchmark_qld_bh(qld_df, trading_dates):
    """QLD (2x leveraged Nasdaq) buy & hold benchmark.

    If QLD data starts after the backtest start, holds cash until QLD becomes
    available, then buys at the first available price.
    """
    pf = TqqqPortfolio()
    pf.cash = INITIAL_CAPITAL
    last_close = 0
    bought = False

    snapshots = []
    for d in trading_dates:
        date_str = d.strftime("%Y-%m-%d")
        close = last_close

        if d in qld_df.index:
            close = float(qld_df["qld"].loc[d])
            last_close = close
            if not bought and close > 0:
                pf.buy_qqq(pf.cash, close)
                bought = True

        snapshots.append(pf.to_dict(date_str, close, 0))
    return snapshots


def run_benchmark_ma200_switch(qqq_df, tqqq_df, trading_dates):
    """MA200 switch: QQQ > MA200 → all-in TQQQ, QQQ < MA200 → all cash.

    On the day QQQ crosses above MA200, buy TQQQ with all cash.
    On the day QQQ crosses below MA200, sell all TQQQ to cash.
    When MA200 is unavailable (first ~200 days), hold cash.
    """
    pf = TqqqPortfolio()
    pf.cash = INITIAL_CAPITAL
    snapshots = []

    ma200_series = rolling_mean(qqq_df["qqq"], 200)
    close_series = qqq_df["qqq"]

    current_position = "cash"

    for d in trading_dates:
        date_str = d.strftime("%Y-%m-%d")
        close_q = float(close_series.loc[d]) if d in close_series.index else 0
        close_t = float(tqqq_df["tqqq"].loc[d]) if d in tqqq_df.index else 0

        if close_q <= 0 or close_t <= 0:
            snapshots.append(pf.to_dict(date_str, close_q, close_t))
            continue

        ma200 = float(ma200_series.loc[d]) if d in ma200_series.index and not pd.isna(ma200_series.loc[d]) else None

        if ma200 is not None:
            above_ma200 = close_q > ma200

            if above_ma200 and current_position == "cash":
                pf.buy_tqqq(pf.cash, close_t)
                current_position = "tqqq"
            elif not above_ma200 and current_position == "tqqq":
                pf.sell_tqqq(pf.tqqq_shares * close_t, close_t)
                current_position = "cash"

        snapshots.append(pf.to_dict(date_str, close_q, close_t))

    return snapshots


def calculate_metrics(snapshots):
    """Calculate risk/return metrics from daily snapshots."""
    if len(snapshots) < 2:
        return {"max_drawdown": 0, "volatility": 0, "sharpe": 0, "annual_return": 0, "total_return": 0}

    totals = np.array([s["total"] for s in snapshots])
    daily_returns = np.diff(totals) / totals[:-1]
    daily_returns = np.where(np.isfinite(daily_returns), daily_returns, 0)

    # Max drawdown
    peak = np.maximum.accumulate(totals)
    drawdowns = (totals - peak) / peak
    max_dd = float(np.min(drawdowns))

    # Annualized volatility
    annual_vol = float(np.std(daily_returns, ddof=1) * np.sqrt(252))

    # Annualized return
    total_return = (totals[-1] - totals[0]) / totals[0]
    years = len(totals) / 252
    if years > 0 and totals[-1] > 0 and totals[0] > 0:
        annual_return = (totals[-1] / totals[0]) ** (1 / years) - 1
    else:
        annual_return = 0

    sharpe = float((annual_return - 0.02) / annual_vol) if annual_vol > 0.0001 else 0

    return {
        "max_drawdown": round(max_dd * 100, 2),
        "volatility": round(annual_vol * 100, 2),
        "sharpe": round(sharpe, 2),
        "annual_return": round(annual_return * 100, 2),
        "total_return": round(total_return * 100, 2),
    }


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/backtest")
def backtest():
    start = request.args.get("start", "2015-01-01")
    end = request.args.get("end", "2025-12-31")

    try:
        qqq_data, tqqq_data, qld_data = get_price_data(start, end)

        if qqq_data.empty or tqqq_data.empty:
            return jsonify({"error": "No data available for the selected date range"}), 400

        all_dates = sorted(set(qqq_data.index.tolist()) & set(tqqq_data.index.tolist()))
        start_ts = pd.Timestamp(start)
        end_ts = pd.Timestamp(end)
        trading_dates = [d for d in all_dates if start_ts <= d <= end_ts]

        if not trading_dates:
            return jsonify({"error": "No trading dates in range"}), 400

        # Run TQQQ strategy
        strategy_snapshots, state_timeline, trade_log = run_tqqq_strategy(qqq_data, tqqq_data, trading_dates)
        opt_snapshots, opt_timeline, opt_trade_log = run_optimized_strategy(qqq_data, tqqq_data, trading_dates)

        # Run benchmarks
        qqq_bh = run_benchmark_qqq_bh(qqq_data, trading_dates)
        tqqq_bh = run_benchmark_tqqq_bh(tqqq_data, trading_dates)
        ma200_switch = run_benchmark_ma200_switch(qqq_data, tqqq_data, trading_dates)
        qld_bh = run_benchmark_qld_bh(qld_data, trading_dates)

        results = {
            "strategy": strategy_snapshots,
            "strategy_opt": opt_snapshots,
            "qqq_bh": qqq_bh,
            "tqqq_bh": tqqq_bh,
            "ma200_switch": ma200_switch,
            "qld_bh": qld_bh,
        }

        metrics = {
            "strategy": calculate_metrics(strategy_snapshots),
            "strategy_opt": calculate_metrics(opt_snapshots),
            "qqq_bh": calculate_metrics(qqq_bh),
            "tqqq_bh": calculate_metrics(tqqq_bh),
            "ma200_switch": calculate_metrics(ma200_switch),
            "qld_bh": calculate_metrics(qld_bh),
        }

        # Find first valid TQQQ date
        tqqq_valid_start = None
        for d in trading_dates:
            if d in tqqq_data.index and not pd.isna(tqqq_data.loc[d, "tqqq"]):
                tqqq_valid_start = d.strftime("%Y-%m-%d")
                break

        return jsonify({
            "results": results,
            "metrics": metrics,
            "state_timeline": state_timeline,
            "trade_log": trade_log,
            "state_timeline_opt": opt_timeline,
            "trade_log_opt": opt_trade_log,
            "total_invested": INITIAL_CAPITAL,
            "qqq_data": [
                {"date": d.strftime("%Y-%m-%d"), "price": round(float(qqq_data.loc[d, "qqq"]), 2)}
                for d in trading_dates if d in qqq_data.index
            ],
            "tqqq_data": [
                {"date": d.strftime("%Y-%m-%d"), "price": round(float(tqqq_data.loc[d, "tqqq"]), 2)}
                for d in trading_dates if d in tqqq_data.index
            ],
            "tqqq_valid_start": tqqq_valid_start,
        })
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    os.makedirs("templates", exist_ok=True)
    app.run(debug=True, port=5001)
