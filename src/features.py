import logging
import numpy as np
import pandas as pd

from config.config import MONTHS, TX_TYPES, CATEGORICAL_COLS

logger = logging.getLogger(__name__)


def available(df, cols):
    # only keep columns that actually exist — the dataset might not have all of them
    return [c for c in cols if c in df.columns]


def add_rollups(dfs, name, cols):
    found = available(dfs[0], cols)
    if not found:
        return
    for df in dfs:
        df[f"total_6m_{name}"] = df[found].sum(axis=1)
        df[f"mean_6m_{name}"]  = df[found].mean(axis=1)
        df[f"std_6m_{name}"]   = df[found].std(axis=1).fillna(0)
        df[f"max_6m_{name}"]   = df[found].max(axis=1)


def add_trends(dfs, name, cols):
    found = available(dfs[0], cols)
    if len(found) < 2:
        return

    # split into early (m1-m3) and recent (m4-m6)
    early  = found[:3]
    recent = found[3:]

    # for the slope we use a simple vectorised OLS over the 6 time points
    x    = np.arange(len(found), dtype=float)
    x_dm = x - x.mean()
    var  = (x_dm ** 2).sum()

    for df in dfs:
        if early and recent:
            em = df[early].mean(axis=1)
            rm = df[recent].mean(axis=1)
            df[f"trend_delta_{name}"] = rm - em
            df[f"trend_ratio_{name}"] = rm / (em.abs() + 1e-9)

        vals = df[found].values.astype(float)
        df[f"slope_{name}"] = (vals * x_dm).sum(axis=1) / var


def engineer_features(train_df, test_df):
    logger.info("Building features...")
    train_eng = train_df.copy()
    test_eng  = test_df.copy()
    dfs = [train_eng, test_eng]

    # rollups and trends across all 7 tx types and their sub-columns
    for tx, subs in TX_TYPES.items():
        for sub in subs:
            name = f"{tx}_{sub}"
            cols = [f"{m}_{tx}_{sub}" for m in MONTHS]
            add_rollups(dfs, name, cols)
            add_trends(dfs, name, cols)

    # balance is a single column per month, not structured like the tx types
    bal_cols = available(train_eng, [f"{m}_daily_avg_bal" for m in MONTHS])
    if bal_cols:
        add_rollups(dfs, "daily_avg_bal", bal_cols)
        add_trends(dfs, "daily_avg_bal", bal_cols)
        for df in dfs:
            df["bal_start"]      = df[bal_cols[0]]
            df["bal_end"]        = df[bal_cols[-1]]
            df["bal_change_abs"] = df[bal_cols[-1]] - df[bal_cols[0]]
            df["bal_change_pct"] = df["bal_change_abs"] / (df[bal_cols[0]].abs() + 1e-9)
            df["bal_min_6m"]     = df[bal_cols].min(axis=1)
            df["bal_range_6m"]   = df[bal_cols].max(axis=1) - df[bal_cols].min(axis=1)

    # total money out vs total money in over 6 months
    outflow_cols = available(train_eng, [
        f"{m}_{tx}_total_value"
        for m in MONTHS
        for tx in ["paybill", "merchantpay", "mm_send", "withdraw", "transfer_from_bank"]
    ])
    inflow_cols = available(train_eng, [
        f"{m}_{tx}_total_value"
        for m in MONTHS
        for tx in ["deposit", "received"]
    ])
    if outflow_cols and inflow_cols:
        for df in dfs:
            out = df[outflow_cols].sum(axis=1)
            inc = df[inflow_cols].sum(axis=1)
            df["6m_outflow_total"]     = out
            df["6m_inflow_total"]      = inc
            df["6m_net_flow"]          = inc - out
            df["6m_outflow_to_inflow"] = out / (inc + 1e-9)

    # month-by-month withdraw to deposit ratio — useful for spotting cash squeeze patterns
    wd_ratio_cols = []
    for m in MONTHS:
        wv = f"{m}_withdraw_total_value"
        dv = f"{m}_deposit_total_value"
        rv = f"{m}_received_total_value"
        if wv in train_eng.columns and dv in train_eng.columns:
            col = f"{m}_wd_dep_ratio"
            for df in dfs:
                inflow = df[[c for c in [dv, rv] if c in df.columns]].sum(axis=1)
                df[col] = df[wv] / (inflow + 1e-9)
            wd_ratio_cols.append(col)
    if wd_ratio_cols:
        for df in dfs:
            df["mean_6m_wd_dep_ratio"] = df[wd_ratio_cols].mean(axis=1)
            df["max_6m_wd_dep_ratio"]  = df[wd_ratio_cols].max(axis=1)
            df["trend_wd_dep_ratio"]   = df[wd_ratio_cols[-1]] - df[wd_ratio_cols[0]]

    # how many unique companies/merchants a customer pays — a proxy for spending breadth
    for tx, div_col in [("paybill", "companies"), ("merchantpay", "merchants")]:
        div_cols = available(train_eng, [f"{m}_{tx}_{div_col}" for m in MONTHS])
        if div_cols:
            for df in dfs:
                df[f"mean_6m_{tx}_diversity"] = df[div_cols].mean(axis=1)
                df[f"max_6m_{tx}_diversity"]  = df[div_cols].max(axis=1)

    # label encode categoricals — mapping is learned from train only to avoid leakage
    for col in CATEGORICAL_COLS:
        if col not in train_eng.columns:
            continue
        mapping = {v: i for i, v in enumerate(train_eng[col].astype(str).unique())}
        train_eng[col] = train_eng[col].astype(str).map(mapping)
        if col in test_eng.columns:
            test_eng[col] = test_eng[col].astype(str).map(mapping).fillna(-1).astype(int)

    # one last pass to catch any stray inf/nan from ratio calculations
    train_eng = train_eng.replace([np.inf, -np.inf], np.nan).fillna(0)
    test_eng  = test_eng.replace([np.inf, -np.inf], np.nan).fillna(0)

    n_new = train_eng.shape[1] - train_df.shape[1]
    logger.info(f"Done. Added {n_new} features. Train: {train_eng.shape} | Test: {test_eng.shape}")
    return train_eng, test_eng
