#!/usr/bin/env python3
"""
ot_ics_security_analysis.py — Unsupervised ML analysis + EDA on Zeek conn.log

Real OT/ICS connection logs have no attack/normal labels, so this is an
*unsupervised* analysis: characterize the network, profile OT traffic, and score
connections for how anomalous they are (Isolation Forest) — no labels required.

Produces:
  - console summary
  - figures/  (EDA + anomaly charts)
  - analysis_results.json  (machine-readable summary the dashboard renders as a report)

Method notes (kept honest, same discipline as a supervised baseline):
  - features are scaled on the data being analyzed; anomaly scores are relative
  - "anomaly" here means "statistically unusual vs the rest of THIS capture",
    not "confirmed malicious" — outliers are leads for a human to review
  - reproducible (fixed seed)

Public data only · defensive/detection only.

Run:  python ot_ics_security_analysis.py conn.log
  or  python ot_ics_security_analysis.py --demo
"""
from __future__ import annotations
import os, json, argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

# reuse the tested Zeek reader + OT maps from the alert layer (one source of truth)
from alert_layer import (read_zeek_conn, make_demo, OT_PORTS, protocol_of,
                         is_ot, infer_asset_roles)

SEED = 42
np.random.seed(SEED)
OUTDIR = "figures"
TEAL, RED, GREY, AMBER = "#0E7C86", "#C0392B", "#95A5A6", "#D98A2B"
FEATURES = ["duration", "orig_bytes", "resp_bytes", "orig_pkts", "resp_pkts"]


# EDA 
def basic_profile(df: pd.DataFrame) -> dict:
    span = float(df["ts"].max() - df["ts"].min()) if len(df) > 1 else 0.0
    ot_mask = df["id.resp_p"].apply(is_ot)
    prof = {
        "connections": int(len(df)),
        "unique_sources": int(df["id.orig_h"].nunique()),
        "unique_destinations": int(df["id.resp_h"].nunique()),
        "unique_pairs": int((df["id.orig_h"] + "→" + df["id.resp_h"]).nunique()),
        "time_span_sec": round(span, 1),
        "time_span_human": (f"{span/3600:.1f} h" if span >= 3600
                            else f"{span/60:.1f} min" if span >= 60 else f"{span:.0f} s"),
        "ot_connections": int(ot_mask.sum()),
        "ot_fraction": round(float(ot_mask.mean()), 3) if len(df) else 0.0,
        "total_bytes": int((df["orig_bytes"] + df["resp_bytes"]).sum()),
    }
    return prof


def ot_protocol_breakdown(df: pd.DataFrame) -> dict:
    out = {}
    for port, cnt in df["id.resp_p"].value_counts().items():
        if pd.isna(port):
            continue
        name = protocol_of(port)
        if name not in ("non-OT/unknown", "unknown"):
            out[f"{name} ({int(port)})"] = int(cnt)
    return out


def top_talkers(df: pd.DataFrame, n=10) -> dict:
    pairs = (df["id.orig_h"].astype(str) + " → " + df["id.resp_h"].astype(str))
    return {k: int(v) for k, v in pairs.value_counts().head(n).items()}


# Unsupervised anomaly scoring 
def score_anomalies(df: pd.DataFrame, contamination=0.02) -> pd.DataFrame:
    # Isolation Forest on log-scaled connection features. Returns df + anomaly cols.
    d = df.copy()
    X = pd.DataFrame(index=d.index)
    X["duration"] = d["duration"]
    for c in ["orig_bytes", "resp_bytes", "orig_pkts", "resp_pkts"]:
        X[c] = np.log1p(d[c])
    Xs = StandardScaler().fit_transform(X)
    iso = IsolationForest(contamination=contamination, random_state=SEED, n_estimators=200)
    iso.fit(Xs)
    d["anomaly_score"] = -iso.score_samples(Xs)         # higher = more anomalous
    d["is_outlier"] = iso.predict(Xs) == -1
    d["protocol"] = d["id.resp_p"].apply(protocol_of)
    return d


def outlier_table(scored: pd.DataFrame, roles: dict, n=15) -> list[dict]:
    cols = scored[scored["is_outlier"]].sort_values("anomaly_score", ascending=False).head(n)
    rows = []
    for r in cols.itertuples():
        rows.append({
            "time": str(pd.to_datetime(r.ts, unit="s", errors="coerce")),
            "source": getattr(r, "_2"),        # id.orig_h (positional after itertuples rename)
            "pair": f'{getattr(r, "_2")} → {getattr(r, "_3")}:{int(r._4) if pd.notna(r._4) else "?"}',
            "protocol": r.protocol,
            "resp_role": roles.get(getattr(r, "_3"), "host"),
            "orig_bytes": int(r.orig_bytes), "resp_bytes": int(r.resp_bytes),
            "duration": round(float(r.duration), 3),
            "anomaly_score": round(float(r.anomaly_score), 3),
        })
    return rows


# Figures
def make_figures(df, scored, prof, proto_bd):
    os.makedirs(OUTDIR, exist_ok=True)
    saved = []

    # 1. OT vs non-OT
    fig, ax = plt.subplots(figsize=(5, 3))
    ot = prof["ot_connections"]; non = prof["connections"] - ot
    ax.bar(["OT", "non-OT"], [ot, non], color=[RED, GREY])
    ax.set_title("OT vs non-OT connections"); ax.set_ylabel("count")
    plt.tight_layout(); p = f"{OUTDIR}/01_ot_vs_nonot.png"; plt.savefig(p, dpi=130); plt.close()
    saved.append(p)

    # 2. OT protocol breakdown
    if proto_bd:
        fig, ax = plt.subplots(figsize=(6, 3.2))
        ks = list(proto_bd.keys()); vs = list(proto_bd.values())
        ax.barh(range(len(ks)), vs, color=RED); ax.set_yticks(range(len(ks)))
        ax.set_yticklabels(ks, fontsize=8); ax.invert_yaxis()
        ax.set_title("OT protocol usage"); ax.set_xlabel("connections")
        plt.tight_layout(); p = f"{OUTDIR}/02_ot_protocols.png"; plt.savefig(p, dpi=130); plt.close()
        saved.append(p)

    # 3. anomaly score distribution
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.hist(scored["anomaly_score"], bins=50, color=TEAL)
    thr = scored[scored["is_outlier"]]["anomaly_score"].min() if scored["is_outlier"].any() else None
    if thr is not None:
        ax.axvline(thr, color=RED, ls="--", lw=1, label="outlier threshold"); ax.legend()
    ax.set_title("Anomaly score distribution"); ax.set_xlabel("score (higher = more unusual)")
    ax.set_ylabel("connections")
    plt.tight_layout(); p = f"{OUTDIR}/03_anomaly_scores.png"; plt.savefig(p, dpi=130); plt.close()
    saved.append(p)

    # 4. traffic over time (OT highlighted)
    if len(df) > 1:
        fig, ax = plt.subplots(figsize=(10, 2.8))
        rel = df["ts"] - df["ts"].min()
        ax.hist(rel, bins=50, color=GREY, label="all")
        ot_rel = rel[df["id.resp_p"].apply(is_ot)]
        if len(ot_rel):
            ax.hist(ot_rel, bins=50, color=RED, alpha=0.8, label="OT")
        ax.set_title("Connections over time"); ax.set_xlabel("seconds since start")
        ax.set_ylabel("connections"); ax.legend()
        plt.tight_layout(); p = f"{OUTDIR}/04_timeline.png"; plt.savefig(p, dpi=130); plt.close()
        saved.append(p)

    return saved


# Orchestration
def analyze(df: pd.DataFrame, contamination=0.02, save_json="analysis_results.json") -> dict:
    roles = infer_asset_roles(df)
    prof = basic_profile(df)
    proto_bd = ot_protocol_breakdown(df)
    talkers = top_talkers(df)
    scored = score_anomalies(df, contamination=contamination)
    outliers = outlier_table(scored, roles)
    figs = make_figures(df, scored, prof, proto_bd)

    results = {
        "profile": prof,
        "ot_protocols": proto_bd,
        "top_talkers": talkers,
        "n_outliers": int(scored["is_outlier"].sum()),
        "outliers": outliers,
        "figures": figs,
        "notes": ("Unsupervised analysis: 'anomaly' = statistically unusual within "
                  "this capture, not confirmed malicious. Outliers are leads for review."),
    }
    Path(save_json).write_text(json.dumps(results, indent=2, default=str))
    return results


def print_report(res: dict):
    p = res["profile"]
    print("=" * 70)
    print("OT/ICS NETWORK ANALYSIS")
    print("=" * 70)
    print(f"Connections     : {p['connections']:,}")
    print(f"Sources / Dests : {p['unique_sources']} / {p['unique_destinations']}")
    print(f"Time span       : {p['time_span_human']}")
    print(f"OT connections  : {p['ot_connections']:,}  ({p['ot_fraction']*100:.1f}%)")
    print(f"Total bytes     : {p['total_bytes']:,}")
    if res["ot_protocols"]:
        print("\nOT protocols:")
        for k, v in res["ot_protocols"].items():
            print(f"  {k:<28} {v:,}")
    print(f"\nOutliers (Isolation Forest): {res['n_outliers']}")
    for i, o in enumerate(res["outliers"][:10], 1):
        print(f"  [{i}] score={o['anomaly_score']}  {o['pair']}  "
              f"({o['protocol']}, resp {o['resp_bytes']:,} B)")
    print("\n[saved] analysis_results.json + figures/*.png")
    print("Note:", res["notes"])
    print("=" * 70)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Unsupervised ML analysis + EDA on Zeek conn.log")
    ap.add_argument("conn_log", nargs="?")
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--contamination", type=float, default=0.02)
    args = ap.parse_args()

    if args.demo or not args.conn_log:
        path = make_demo(); print(f"[demo] sample data written to {path}\n")
        df = read_zeek_conn(path)
    else:
        df = read_zeek_conn(args.conn_log)

    print_report(analyze(df, contamination=args.contamination))
