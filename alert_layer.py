#!/usr/bin/env python3
"""
alert_layer.py — OT/ICS anomaly detection on Zeek conn.log

Detects, on connection metadata:
  - NEW talker-pairs         (a source→dest:port/service never seen in the baseline)
  - BEHAVIOR anomalies        (a known pair whose bytes/packets/duration shift)
  - OFF-CADENCE traffic       (a pair breaking its normal timing rhythm)
Each alert is enriched with an OT protocol/asset-role guess, ranked by a triage
score, and mapped to MITRE ATT&CK for ICS. Periodicity is used both as a signal
(bursts/scans) and as a false-positive reducer.

Method: temporal split (learn "normal" from the earlier window, judge the later
window) — no data leakage. Alerts are for a human to review; nothing is blocked.

Run:  python alert_layer.py conn.log
  or  python alert_layer.py --demo
"""
from __future__ import annotations
import json, argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

SEED = 42
np.random.seed(SEED)

WANT = ["ts", "id.orig_h", "id.resp_h", "id.resp_p", "proto", "service",
        "duration", "orig_bytes", "resp_bytes", "orig_pkts", "resp_pkts"]
NUMERIC = ["duration", "orig_bytes", "resp_bytes", "orig_pkts", "resp_pkts"]


# Ingest
def read_zeek_conn(path: str) -> pd.DataFrame:
    """Read a Zeek conn.log (JSON or TSV) into a normalized DataFrame."""
    text = Path(path).read_text(errors="replace").splitlines()
    json_rows = [ln for ln in text if ln.strip().startswith("{")]
    if json_rows:
        df = pd.DataFrame([json.loads(ln) for ln in json_rows])
    else:
        header, data = None, []
        for ln in text:
            if ln.startswith("#fields"):
                header = ln.split("\t")[1:]
            elif not ln.startswith("#") and ln.strip():
                data.append(ln.split("\t"))
        if header is None:
            raise ValueError("No #fields header found in the TSV conn.log")
        df = pd.DataFrame(data, columns=header)
    return _normalize(df)


def read_from_opensearch(url: str, index: str = "arkime_sessions3-*",
                         size: int = 10000) -> pd.DataFrame:
    """Optional: read Zeek conn records from an OpenSearch store (read-only).

    Requires: pip install opensearch-py
    """
    try:
        from opensearchpy import OpenSearch
    except ImportError:
        raise SystemExit("Install first: pip install opensearch-py")
    client = OpenSearch(url, verify_certs=False, ssl_show_warn=False)
    body = {"size": size, "query": {"exists": {"field": "id.resp_p"}},
            "sort": [{"ts": "asc"}]}
    resp = client.search(index=index, body=body)
    hits = [h["_source"] for h in resp["hits"]["hits"]]
    if not hits:
        raise SystemExit("No data in OpenSearch — check the index name / that it has data")
    return _normalize(pd.DataFrame(hits))


def _normalize(df: pd.DataFrame) -> pd.DataFrame:
    """Select expected columns and coerce types (shared by both readers)."""
    for c in WANT:
        if c not in df.columns:
            df[c] = pd.NA
    df = df[WANT].copy()
    df["ts"] = pd.to_numeric(df["ts"], errors="coerce")
    df["id.resp_p"] = pd.to_numeric(df["id.resp_p"], errors="coerce").astype("Int64")
    for c in NUMERIC:
        df[c] = pd.to_numeric(df[c].replace("-", 0), errors="coerce").fillna(0.0)
    df = df.dropna(subset=["ts", "id.orig_h", "id.resp_h"]).reset_index(drop=True)
    return df.sort_values("ts").reset_index(drop=True)


def pair_key(row) -> str:
    svc = row["service"] if pd.notna(row["service"]) and row["service"] != "-" else str(row["proto"])
    return f'{row["id.orig_h"]} → {row["id.resp_h"]}:{row["id.resp_p"]}/{svc}'


# Enrichment: OT port → protocol + asset role
OT_PORTS = {502:"Modbus", 20000:"DNP3", 44818:"EtherNet/IP", 2222:"EtherNet/IP (I/O)",
            102:"S7 (Siemens)", 2404:"IEC 60870-5-104", 4840:"OPC UA", 47808:"BACnet"}

def protocol_of(port) -> str:
    try:
        return OT_PORTS.get(int(port), "non-OT/unknown")
    except (TypeError, ValueError):
        return "unknown"

def is_ot(port) -> bool:
    return protocol_of(port) not in ("non-OT/unknown", "unknown")

def infer_asset_roles(df: pd.DataFrame) -> dict:
    roles = {}
    resp_ot = df[df["id.resp_p"].apply(is_ot)]
    for h in resp_ot["id.resp_h"].unique():
        roles[h] = "field device (PLC/RTU?)"
    for h, n in resp_ot.groupby("id.orig_h")["id.resp_h"].nunique().items():
        roles[h] = "controller/HMI?" if n >= 2 else roles.get(h, "host")
    return roles


# Periodicity: per-pair cadence
# OT traffic beats on a rhythm (an HMI polls a PLC every ~1s). Learn each pair's
# normal cadence from the baseline, then measure how off-rhythm the test window is.
def cadence_baseline(train: pd.DataFrame) -> dict:
    stats = {}
    for pair, g in train.sort_values("ts").groupby("pair"):
        iat = g["ts"].diff().dropna()
        if len(iat) >= 3:
            stats[pair] = (float(iat.mean()), float(iat.std(ddof=0)) or 1e-6)
    return stats

def cadence_z(row, prev_ts: dict, base: dict) -> float:
    pair = row["pair"]
    last = prev_ts.get(pair)
    prev_ts[pair] = row["ts"]
    if last is None or pair not in base:
        return 0.0
    gap = row["ts"] - last
    mean, std = base[pair]
    return abs(gap - mean) / std


# MITRE ATT&CK for ICS mapping (guidance, not a verdict)
def map_mitre(kind, row, cad_z) -> list[str]:
    techniques = []
    resp_bytes = row["resp_bytes"]; orig_bytes = row["orig_bytes"]
    ot = is_ot(row["id.resp_p"])
    if kind == "NEW PAIR":
        techniques.append("T0886 Remote Services")
        if ot:
            techniques.append("T0859 Valid Accounts")
    else:  # Behavioral Anomaly
        if resp_bytes > 10 * (orig_bytes + 1):
            techniques.append("T0882 Theft of Operational Information")
        if orig_bytes > 10 * (resp_bytes + 1) and ot:
            techniques.append("T0836 Modify Parameter")
            techniques.append("T0855 Unauthorized Command Message")
        if cad_z >= 4:
            techniques.append("T0846 Remote System Discovery")
    return techniques or ["(unclear — review manually)"]


# Run: new-pair + anomaly + periodicity + FP reduction + MITRE + triage 
def run(df: pd.DataFrame, train_frac=0.6, contamination=0.02):
    df = df.copy()
    df["pair"] = df.apply(pair_key, axis=1)
    roles = infer_asset_roles(df)

    split = int(len(df) * train_frac)
    train, test = df.iloc[:split].copy(), df.iloc[split:].copy()
    base_pairs = set(train["pair"].unique())
    cad_base = cadence_baseline(train)

    def feats(d, prev):
        F = pd.DataFrame(index=d.index)
        F["duration"]   = d["duration"]
        F["orig_bytes"] = np.log1p(d["orig_bytes"]); F["resp_bytes"] = np.log1p(d["resp_bytes"])
        F["orig_pkts"]  = np.log1p(d["orig_pkts"]);  F["resp_pkts"]  = np.log1p(d["resp_pkts"])
        F["cad_z"] = [cadence_z(r, prev, cad_base) for _, r in d.iterrows()]
        return F

    Xtr = feats(train, {})
    scaler = StandardScaler().fit(Xtr)                       # fit on train only
    iso = IsolationForest(contamination=contamination, random_state=SEED, n_estimators=200)
    iso.fit(scaler.transform(Xtr))

    prev_ts = {}
    Xte = feats(test, prev_ts)
    test["anom"] = -iso.score_samples(scaler.transform(Xte))
    test["is_anom"] = iso.predict(scaler.transform(Xte)) == -1
    test["cad_z"] = Xte["cad_z"].values

    alerts, agg = [], {}
    for _, r in test.iterrows():
        new_pair = r["pair"] not in base_pairs
        anom = bool(r["is_anom"]) and not new_pair
        if not (new_pair or anom):
            continue
        kind = "NEW PAIR" if new_pair else "BEHAVIOR ANOMALY"
        proto = protocol_of(r["id.resp_p"])
        cad = float(r["cad_z"])

        # FP reduction: known pair, cadence still normal, weak byte anomaly → drop
        if (not new_pair) and cad < 2.0 and r["anom"] < 0.62:
            continue

        score = (2.0 if new_pair else r["anom"])
        score += 1.5 if is_ot(r["id.resp_p"]) else 0
        score += 1.0 if "field device" in roles.get(r["id.resp_h"], "") else 0
        score += 1.0 if cad >= 4 else 0

        mitre = map_mitre(kind, r, cad)
        gkey = (r["pair"], kind)                 # collapse a burst into one alert
        if gkey not in agg:
            agg[gkey] = {
                "time": pd.to_datetime(r["ts"], unit="s", errors="coerce"),
                "kind": kind, "pair": r["pair"], "protocol": proto,
                "resp_role": roles.get(r["id.resp_h"], "host"),
                "anom": float(r["anom"]), "cadence_z": cad,
                "triage": float(score), "mitre": set(mitre), "count": 1,
                "why": ("This pair never appeared in the baseline" if new_pair
                        else "Existing pair, but behavior/cadence differs from what was seen"),
            }
        else:
            a = agg[gkey]
            a["count"] += 1
            a["anom"] = max(a["anom"], float(r["anom"]))
            a["cadence_z"] = max(a["cadence_z"], cad)
            a["triage"] = max(a["triage"], float(score))
            a["mitre"] |= set(mitre)

    for a in agg.values():
        a["anom"] = round(a["anom"], 3); a["cadence_z"] = round(a["cadence_z"], 2)
        a["triage"] = round(a["triage"], 2); a["mitre"] = "; ".join(sorted(a["mitre"]))
        alerts.append(a)

    out = pd.DataFrame(alerts)
    if not out.empty:
        out = out.sort_values("triage", ascending=False).reset_index(drop=True)
    return out


# Report (console)
def report(alerts: pd.DataFrame):
    print("=" * 74)
    if alerts.empty:
        print("Nothing abnormal (after FP reduction via periodicity)")
        print("=" * 74); return
    print(f"⚠️  Found {len(alerts)} item(s) (ordered by triage; FP-filtered by cadence):\n")
    for i, a in enumerate(alerts.itertuples(), 1):
        burst = f"  (x{a.count} conns)" if a.count > 1 else ""
        print(f"[{i}] triage={a.triage}  «{a.kind}»{burst}  {a.pair}")
        print(f"    protocol: {a.protocol} | target: {a.resp_role} | "
              f"anomaly={a.anom} | cadence z={a.cadence_z}")
        print(f"    MITRE ATT&CK (ICS): {a.mitre}")
        print(f"    time: {a.time}  |  {a.why}")
        print(f"    suggestion: confirm whether intended (new asset? maintenance? or a real threat?)\n")
    print("Note: alert for a human to review, no auto-block · MITRE = guidance, not a verdict")
    print("=" * 74)
    alerts.to_csv("alerts.csv", index=False)
    print("[saved] alerts.csv")


# Demo data: 3 scenarios (new pair · big transfer · scan burst) + FP check
def make_demo(path="demo_conn.log"):
    import random
    random.seed(SEED)
    def c(o,r,p,s,ts,ob=120,rb=140,op=4,rp=4,dur=0.05):
        return {"ts":round(ts,3),"id.orig_h":o,"id.resp_h":r,"id.resp_p":p,"proto":"tcp",
                "service":s,"duration":dur,"orig_bytes":ob,"resp_bytes":rb,
                "orig_pkts":op,"resp_pkts":rp}
    rows, t0 = [], 1_700_000_000.0
    streams = [("10.0.0.10","10.0.0.21",502,"modbus",0.00),
               ("10.0.0.10","10.0.0.22",502,"modbus",0.33),
               ("10.0.0.10","10.0.0.30",44818,"enip",0.66)]
    for si,(o,r,p,s,off) in enumerate(streams):
        for k in range(80):
            jit = random.uniform(-0.03, 0.03)
            ob, rb = 120+random.randint(-3,3), 140+random.randint(-3,3)
            if si == 0 and k == 60:            # big data transfer, on-cadence
                ob, rb = 200, 950_000
            if si == 2 and k == 60:            # mild deviation, on-cadence → should be filtered
                ob, rb = 134, 163
            rows.append(c(o,r,p,s, t0 + off + k*1.0 + jit, ob=ob, rb=rb,
                          op=(2600 if (si==0 and k==60) else 4),
                          rp=(20 if (si==0 and k==60) else 4),
                          dur=(40.0 if (si==0 and k==60) else 0.05)))
    rows.append(c("10.0.0.99","10.0.0.21",502,"modbus", t0 + 60.5))   # new pair
    for k in range(9):                                                 # scan burst
        rows.append(c("10.0.0.10","10.0.0.22",502,"modbus", t0 + 61.4 + k*0.02))
    rows.sort(key=lambda x: x["ts"])
    Path(path).write_text("\n".join(json.dumps(x) for x in rows))
    return path


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="OT/ICS anomaly detection on Zeek conn.log")
    ap.add_argument("conn_log", nargs="?")
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--opensearch", help="OpenSearch URL (optional, e.g. http://localhost:9200)")
    ap.add_argument("--train-frac", type=float, default=0.6)
    ap.add_argument("--contamination", type=float, default=0.02)
    args = ap.parse_args()

    if args.opensearch:
        df = read_from_opensearch(args.opensearch)
    elif args.demo or not args.conn_log:
        p = make_demo(); print(f"[demo] sample data written to {p}\n")
        df = read_zeek_conn(p)
    else:
        df = read_zeek_conn(args.conn_log)

    report(run(df, train_frac=args.train_frac, contamination=args.contamination))
