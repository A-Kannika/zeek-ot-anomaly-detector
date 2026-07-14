#!/usr/bin/env python3
# ot_dashboard.py — Zeek OT Anomaly Detector · dashboard
#
# Three tabs:
#   1. EXPLORE   — browse ANY Zeek .log with filters (OT-only, IP, protocol, time)
#   2. DETECT    — purpose-built detectors: conn.log alert layer + modbus read/write
#   3. ANALYSIS  — unsupervised ML analysis report (from ot_ics_security_analysis.py)
#
# Reads `zeek -r capture.pcap` output directly. Alert, don't block (human-in-the-loop).
# Detection + analysis logic live in alert_layer.py / ot_ics_security_analysis.py
# (one source of truth). File reads and model runs are cached for speed on large logs.
#
# Run:      streamlit run ot_dashboard.py
# Requires: pip install streamlit pandas scikit-learn numpy matplotlib

from __future__ import annotations
import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    from alert_layer import read_zeek_conn, run, make_demo
    CONN_ENGINE = True
except Exception:
    CONN_ENGINE = False
try:
    from alert_layer import read_from_opensearch
    HAS_OPENSEARCH = True
except Exception:
    HAS_OPENSEARCH = False
try:
    from ot_ics_security_analysis import analyze
    ANALYSIS_ENGINE = True
except Exception:
    ANALYSIS_ENGINE = False

# palette 
INK, TEAL, RED, GREY, AMBER = "#14203A", "#0E7C86", "#C0392B", "#95A5A6", "#D98A2B"
OT_PORTS = {502:"Modbus", 20000:"DNP3", 44818:"EtherNet/IP", 2222:"EtherNet/IP (I/O)",
            102:"S7 (Siemens)", 2404:"IEC 60870-5-104", 4840:"OPC UA", 47808:"BACnet"}

def modbus_class(func: str) -> str:
    if not isinstance(func, str):
        return "OTHER"
    f = func.upper()
    if "WRITE" in f or "MASK_WRITE" in f: return "WRITE"
    if f.startswith("READ"): return "READ"
    if any(d in f for d in ("DIAGNOSTIC","REPORT","ENCAPSULATED","GET_","SET_")): return "DIAGNOSTIC"
    return "OTHER"


# cached loaders (speed)
@st.cache_data(show_spinner=False)
def cached_read_log(path: str, mtime: float):
    """Read any Zeek log; cache keyed on path + mtime so it re-reads only on change."""
    text = Path(path).read_text(errors="replace").splitlines()
    json_rows = [ln for ln in text if ln.strip().startswith("{")]
    if json_rows:
        return pd.DataFrame([json.loads(ln) for ln in json_rows]), None
    header, data, path_name = None, [], None
    for ln in text:
        if ln.startswith("#path"): path_name = ln.split("\t")[-1].strip()
        elif ln.startswith("#fields"): header = ln.split("\t")[1:]
        elif not ln.startswith("#") and ln.strip(): data.append(ln.split("\t"))
    if header is None:
        raise ValueError("No #fields header found — is this a valid Zeek TSV log?")
    return pd.DataFrame(data, columns=header), path_name

@st.cache_data(show_spinner=False)
def cached_conn(path: str, mtime: float):
    return read_zeek_conn(path)

@st.cache_data(show_spinner=False)
def cached_run(path: str, mtime: float, tf: float, cont: float):
    return run(read_zeek_conn(path), train_frac=tf, contamination=cont)

@st.cache_data(show_spinner=False)
def cached_analyze(path: str, mtime: float, cont: float):
    return analyze(read_zeek_conn(path), contamination=cont)

def mtime(path: str) -> float:
    try: return Path(path).stat().st_mtime
    except OSError: return 0.0

def read_log(path):
    return cached_read_log(path, mtime(path))


def list_log_files(folder: str):
    p = Path(folder)
    return sorted(str(f.name) for f in p.glob("*.log")) if p.is_dir() else []

def log_kind(name, zeek_path):
    return (zeek_path or name.replace(".log", "")).lower()

def coerce_numeric(df):
    out = df.copy()
    for c in out.columns:
        conv = pd.to_numeric(out[c].replace("-", np.nan), errors="coerce")
        if conv.notna().mean() > 0.6: out[c] = conv
    return out


def detect_modbus(df, train_frac=0.5):
    src = "source_h" if "source_h" in df.columns else "id.orig_h"
    dst = "destination_h" if "destination_h" in df.columns else "id.resp_h"
    d = pd.DataFrame({
        "ts": pd.to_numeric(df.get("ts"), errors="coerce"),
        "src": df.get(src), "dst": df.get(dst), "func": df.get("func"),
        "exception": df["exception"] if "exception" in df.columns else pd.NA,
    }).dropna(subset=["ts","src","dst"]).sort_values("ts").reset_index(drop=True)
    d["class"] = d["func"].apply(modbus_class)
    writes = d[d["class"] == "WRITE"].reset_index(drop=True)
    alerts = []
    if not writes.empty:
        split = int(len(writes) * train_frac)
        known = set(zip(writes["src"][:split], writes["dst"][:split])); seen = set()
        for _, r in writes.iloc[split:].iterrows():
            key = (r["src"], r["dst"])
            if key not in known and key not in seen:
                seen.add(key)
                alerts.append({"time": pd.to_datetime(r["ts"], unit="s", errors="coerce"),
                               "src": r["src"], "dst": r["dst"], "func": r["func"],
                               "why": "New source issuing WRITE commands to this device "
                                      "(not seen writing in the baseline window)"})
    exc = d["exception"].dropna().astype(str)
    exc = exc[~exc.isin(["-","","NONE","nan"])]
    return {"data": d, "alerts": pd.DataFrame(alerts),
            "n_read": int((d["class"]=="READ").sum()), "n_write": int((d["class"]=="WRITE").sum()),
            "exceptions": exc.value_counts()}


######
st.set_page_config(page_title="Zeek OT Anomaly Detector", layout="wide", page_icon="🛡️")

st.markdown(f"""<style>
.block-container {{padding-top: 2.2rem;}}
.hero {{background: linear-gradient(100deg,{INK},#243456); color:#EDF1F6;
 border-radius:14px; padding:20px 26px; margin-bottom:8px;}}
.hero h1 {{margin:0; font-size:1.7rem; font-weight:700;}}
.hero p {{margin:.35rem 0 0; color:#B9C3D6; font-size:.9rem;}}
.pill {{display:inline-block; background:#ffffff18; border:1px solid #ffffff2a;
 border-radius:999px; padding:2px 11px; font-size:.72rem; margin-right:6px; color:#dfe6f2;}}
.alert-card {{border-left:5px solid var(--c); background:#0e1a2b08; border-radius:8px;
 padding:11px 15px; margin:7px 0;}}
.badge {{display:inline-block; padding:2px 9px; border-radius:12px; color:#fff;
 font-size:12px; font-weight:600;}}
.mono {{font-family:ui-monospace,monospace;}}
.sec {{font-family:var(--font); font-weight:600; color:{INK}; font-size:.8rem;
 letter-spacing:.06em; text-transform:uppercase; margin:6px 0 2px;}}
.credit {{color:#6b7787; font-size:12px; line-height:1.7; border-top:1px solid #d5dbe3;
 margin-top:26px; padding-top:14px;}}
.credit a {{color:{TEAL}; text-decoration:none;}}
div[data-testid="stMetricValue"] {{font-size:1.5rem;}}
</style>""", unsafe_allow_html=True)

st.markdown("""<div class='hero'>
<h1>🛡️ Zeek OT Anomaly Detector</h1>
<p>ICS/OT network threat detection on Zeek logs — explore · detect · analyze.
Alert, don't block (human-in-the-loop).</p>
<div style='margin-top:10px'>
<span class='pill'>temporal-split baseline</span>
<span class='pill'>MITRE ATT&CK for ICS</span>
<span class='pill'>unsupervised</span>
<span class='pill'>retrospective / batch</span>
</div></div>""", unsafe_allow_html=True)

with st.sidebar:
    st.header("📁 Zeek logs folder")
    folder = st.text_input("Folder with .log files", ".")
    files = list_log_files(folder)
    if files:
        st.success(f"Found {len(files)} .log file(s)")
        with st.expander("Files in folder", expanded=False):
            st.write(", ".join(files))
    else:
        st.warning("No .log files found")
    st.markdown("---")
    st.caption("Generate logs first:  `zeek -r capture.pcap`  then point this here.")
    st.caption("💡 Large file? Reads and model runs are cached — the first run is the "
               "slow one; changing a filter afterward is fast.")

tab_explore, tab_detect, tab_analysis = st.tabs(
    ["🔎  Explore", "🚨  Detect", "📊  Analysis Report"])


# TAB 1: Explore data
with tab_explore:
    if not files:
        st.info("Enter a folder containing Zeek `.log` files in the sidebar to begin.")
    else:
        chosen = st.selectbox("Log file", files, key="expl")
        try:
            df, zpath = read_log(str(Path(folder) / chosen))
        except Exception as e:
            st.error(f"Could not read {chosen}: {e}"); st.stop()
        kind = log_kind(chosen, zpath)
        total_rows = len(df)

        # ilter bar
        st.markdown("<div class='sec'>Filters</div>", unsafe_allow_html=True)
        f1, f2, f3, f4 = st.columns([1, 1.4, 1.2, 1])
        has_port = "id.resp_p" in df.columns
        has_hosts = {"id.orig_h", "id.resp_h"} <= set(df.columns)
        with f1:
            ot_only = st.toggle("OT ports only", value=False, disabled=not has_port,
                                help="Keep only Modbus/DNP3/EtherNet-IP/… traffic")
        with f2:
            ip_q = st.text_input("IP contains", "", placeholder="e.g. 192.168.1",
                                 disabled=not has_hosts)
        with f3:
            proto_opts = ["(all)"]
            if "proto" in df.columns: proto_opts += sorted(df["proto"].dropna().astype(str).unique())
            proto_sel = st.selectbox("proto", proto_opts, disabled="proto" not in df.columns)
        with f4:
            row_cap = st.selectbox("Show rows", [200, 1000, 5000, "All"], index=1)

        # time window (if ts present)
        fdf = df.copy()
        if "ts" in df.columns:
            ts = pd.to_numeric(df["ts"], errors="coerce")
            if ts.notna().sum() > 1:
                t0, t1 = float(ts.min()), float(ts.max())
                span = t1 - t0
                lo, hi = st.slider("Time window (seconds since start)", 0.0,
                                   round(span, 1), (0.0, round(span, 1)), step=max(span/200, 0.1))
                mask = (ts - t0 >= lo) & (ts - t0 <= hi)
                fdf = fdf[mask.fillna(False)]

        # apply filters
        if ot_only and has_port:
            p = pd.to_numeric(fdf["id.resp_p"], errors="coerce")
            fdf = fdf[p.isin(OT_PORTS.keys())]
        if ip_q and has_hosts:
            m = (fdf["id.orig_h"].astype(str).str.contains(ip_q, na=False) |
                 fdf["id.resp_h"].astype(str).str.contains(ip_q, na=False))
            fdf = fdf[m]
        if proto_sel != "(all)" and "proto" in fdf.columns:
            fdf = fdf[fdf["proto"].astype(str) == proto_sel]

        num = coerce_numeric(fdf)

        # metrics 
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Log type", kind)
        c2.metric("Rows (filtered)", f"{len(fdf):,}",
                  delta=(f"{len(fdf)-total_rows:,} vs all" if len(fdf) != total_rows else None),
                  delta_color="off")
        c3.metric("Fields", len(df.columns))
        if "ts" in fdf.columns and len(fdf) > 1:
            t = pd.to_numeric(fdf["ts"], errors="coerce").dropna()
            sp = (t.max() - t.min()) if len(t) > 1 else 0
            c4.metric("Span shown", f"{sp/60:.1f} min" if sp >= 60 else f"{sp:.0f} s")

        if has_port and len(fdf):
            ports = pd.to_numeric(fdf["id.resp_p"], errors="coerce").dropna().astype(int)
            found = sorted({OT_PORTS[p] for p in ports.unique() if p in OT_PORTS})
            if found:
                st.success(f"⚙️ OT traffic: {int(ports.isin(OT_PORTS).sum()):,} records — "
                           f"{', '.join(found)}")

        # table (row-capped)
        cap = len(fdf) if row_cap == "All" else min(int(row_cap), len(fdf))
        if row_cap != "All" and len(fdf) > int(row_cap):
            st.caption(f"Showing first {cap:,} of {len(fdf):,} filtered rows "
                       f"(raise “Show rows” to see more).")
        st.dataframe(fdf.head(cap), use_container_width=True, height=300)
        st.download_button(f"⬇ Download filtered {chosen} as CSV",
                           fdf.to_csv(index=False).encode("utf-8"),
                           chosen.replace(".log", "_filtered.csv"), "text/csv")

        # visuals (use filtered data) 
        st.markdown("<div class='sec'>Quick look</div>", unsafe_allow_html=True)
        left, right = st.columns(2)
        with left:
            if has_hosts and len(fdf):
                st.caption("**Top talker pairs** (source → dest)")
                pairs = fdf["id.orig_h"].astype(str) + "  →  " + fdf["id.resp_h"].astype(str)
                st.dataframe(pairs.value_counts().head(10).rename("count"), use_container_width=True)
            elif "query" in fdf.columns:
                st.caption("**Top DNS queries**")
                st.dataframe(fdf["query"].astype(str).value_counts().head(10).rename("count"),
                             use_container_width=True)
        with right:
            cats = [c for c in ("id.resp_p","proto","service","func","qtype_name",
                                "method","status_code","version") if c in fdf.columns]
            cats = cats or [c for c in fdf.columns if num[c].isna().all()][:5]
            if cats and len(fdf):
                cat = st.selectbox("Bar chart of", cats, key="expl_cat")
                vc = fdf[cat].astype(str).value_counts().head(12)
                fig, ax = plt.subplots(figsize=(5, 3.2))
                colors = TEAL
                if cat == "id.resp_p":
                    colors = [RED if str(int(float(x))) in {str(p) for p in OT_PORTS} else GREY
                              for x in vc.index]
                elif cat == "func":
                    cmap = {"READ":TEAL,"WRITE":RED,"DIAGNOSTIC":AMBER,"OTHER":GREY}
                    colors = [cmap[modbus_class(x)] for x in vc.index]
                ax.barh(range(len(vc)), vc.values, color=colors)
                ax.set_yticks(range(len(vc))); ax.set_yticklabels(vc.index, fontsize=8)
                ax.invert_yaxis(); ax.set_xlabel("count", fontsize=9)
                ax.set_title(f"{cat} — top {len(vc)}", fontsize=10)
                plt.tight_layout(); st.pyplot(fig)

        if "ts" in fdf.columns and len(fdf) > 1:
            t = pd.to_numeric(fdf["ts"], errors="coerce").dropna()
            if len(t) > 1:
                st.caption("**Records over time**")
                fig2, ax2 = plt.subplots(figsize=(10, 2.4))
                ax2.hist(t - t.min(), bins=40, color=TEAL)
                ax2.set_xlabel("seconds since start", fontsize=9); ax2.set_ylabel("records", fontsize=9)
                plt.tight_layout(); st.pyplot(fig2)


# TAB 2: Detect 
def render_conn_alerts(alerts):
    if alerts.empty:
        st.success("Nothing abnormal (after periodicity-based FP reduction)."); return
    for a in alerts.itertuples():
        c = RED if a.triage >= 4 else (AMBER if a.triage >= 2.5 else TEAL)
        burst = f" ×{a.count}" if getattr(a, "count", 1) > 1 else ""
        st.markdown(
            f"<div class='alert-card' style='--c:{c}'>"
            f"<span class='badge' style='background:{c}'>triage {a.triage}</span> "
            f"<b>{a.kind}</b>{burst} &nbsp; <span class='mono'>{a.pair}</span><br>"
            f"<small>protocol: <b>{a.protocol}</b> · target: {a.resp_role} · "
            f"anomaly {a.anom} · cadence z {a.cadence_z}<br>"
            f"MITRE ATT&CK (ICS): <span class='mono'>{a.mitre}</span><br>"
            f"{a.why}</small></div>", unsafe_allow_html=True)

with tab_detect:
    conn_files = [f for f in files if "conn" in f.lower()]
    modbus_files = [f for f in files if "modbus" in f.lower()]
    detector = st.radio("Detector", ["conn.log → Alert Layer", "modbus.log → Read/Write"],
                        horizontal=True,
                        help="Each detector is purpose-built: 'suspicious' means something "
                             "different per data type.")

    if detector.startswith("conn"):
        if not CONN_ENGINE:
            st.error("Place `alert_layer.py` beside this dashboard."); st.stop()
        st.caption("Detects **new talker-pairs · behavioral anomaly · off-cadence traffic**, "
                   "ranked by triage and mapped to MITRE ATT&CK for ICS → runs on **conn.log**.")
        opts = (["conn.log from folder"] if conn_files else []) + ["Demo data"] + \
               (["OpenSearch"] if HAS_OPENSEARCH else [])
        cc, cs = st.columns([2, 1])
        with cc:
            mode = st.radio("Data", opts, horizontal=True, key="conn_mode")
        with cs:
            tf = st.slider("Baseline fraction", 0.3, 0.8, 0.6, 0.05,
                           help="Share of the capture used to learn 'normal' (earlier = baseline).")
            cont = st.slider("Contamination", 0.005, 0.10, 0.02, 0.005,
                             help="Expected outlier rate for the anomaly model.")
        try:
            if mode == "Demo data":
                p = make_demo(); dfc = read_zeek_conn(p)
                alerts = run(dfc, train_frac=tf, contamination=cont)
                st.info("Demo: simulated OT + 3 scenarios (new pair · big transfer · scan burst)")
            elif mode == "OpenSearch":
                os_url = st.text_input("OpenSearch URL", "http://localhost:9200")
                dfc = read_from_opensearch(os_url)
                alerts = run(dfc, train_frac=tf, contamination=cont)
            else:
                pick = st.selectbox("conn.log", conn_files)
                fp = str(Path(folder) / pick)
                with st.spinner("Running detection…"):
                    dfc = cached_conn(fp, mtime(fp))
                    alerts = cached_run(fp, mtime(fp), tf, cont)
        except Exception as e:
            st.error(f"Could not load connection data: {e}"); st.stop()

        m1, m2, m3 = st.columns(3)
        m1.metric("Connections", f"{len(dfc):,}"); m2.metric("Alerts", len(alerts))
        m3.metric("High priority (≥4)", int((alerts["triage"] >= 4).sum()) if not alerts.empty else 0)

        # filter alerts for readability
        if not alerts.empty:
            fc1, fc2 = st.columns([1, 2])
            with fc1:
                only_high = st.toggle("High priority only (≥4)", value=False)
            with fc2:
                kinds = ["(all)"] + sorted(alerts["kind"].unique())
                ksel = st.selectbox("Alert type", kinds)
            shown = alerts.copy()
            if only_high: shown = shown[shown["triage"] >= 4]
            if ksel != "(all)": shown = shown[shown["kind"] == ksel]
            st.caption(f"Showing {len(shown)} of {len(alerts)} alerts")
            render_conn_alerts(shown)
            st.download_button("⬇ Download all alerts (CSV)",
                               alerts.to_csv(index=False).encode("utf-8"),
                               "conn_alerts.csv", "text/csv")
            st.caption("Alerts for a human to review, not an auto-block · MITRE = guidance.")
        else:
            render_conn_alerts(alerts)
    else:
        st.caption("Detects **read vs write** (WRITE changes the physical process) and "
                   "**new sources writing to a PLC** → runs on **modbus.log**.")
        if not modbus_files:
            st.warning("No modbus.log in the folder.")
        else:
            mpick = st.selectbox("modbus.log", modbus_files)
            try:
                mdf, _ = read_log(str(Path(folder) / mpick)); res = detect_modbus(mdf)
            except Exception as e:
                st.error(f"Could not analyze modbus.log: {e}"); st.stop()
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Messages", f"{len(res['data']):,}"); m2.metric("READ", f"{res['n_read']:,}")
            m3.metric("WRITE", f"{res['n_write']:,}", help="Changes the process — high stakes")
            m4.metric("Write alerts", len(res["alerts"]))
            fig, ax = plt.subplots(figsize=(6, 2.4))
            vc = res["data"]["class"].value_counts()
            cmap = {"READ":TEAL,"WRITE":RED,"DIAGNOSTIC":AMBER,"OTHER":GREY}
            ax.bar(vc.index, vc.values, color=[cmap.get(k, GREY) for k in vc.index])
            ax.set_ylabel("messages", fontsize=9)
            ax.set_title("Modbus function classes (WRITE = red = process change)", fontsize=10)
            plt.tight_layout(); st.pyplot(fig)
            if res["alerts"].empty:
                st.success("No new source started writing to a device in the later window.")
            else:
                st.markdown("**⚠️ WRITE alerts — new source writing to a device**")
                for a in res["alerts"].itertuples():
                    st.markdown(f"<div class='alert-card' style='--c:{RED}'>"
                        f"<span class='badge' style='background:{RED}'>WRITE</span> "
                        f"<span class='mono'>{a.src} → {a.dst}</span> &nbsp; func: <b>{a.func}</b>"
                        f"<br><small>{a.time} · {a.why}</small></div>", unsafe_allow_html=True)
                st.download_button("⬇ Download write alerts (CSV)",
                                   res["alerts"].to_csv(index=False).encode("utf-8"),
                                   "modbus_write_alerts.csv", "text/csv")
            if len(res["exceptions"]):
                st.markdown("**Modbus exceptions** (errors can indicate probing/scanning)")
                st.dataframe(res["exceptions"].rename("count"), use_container_width=True)


# TAB 3: Analysis reports
with tab_analysis:
    st.subheader("Unsupervised ML analysis report")
    st.caption("Characterizes the capture and scores every connection for how unusual it is "
               "(Isolation Forest) — no labels needed. 'Anomaly' = statistically unusual within "
               "this capture, a lead for review, not a confirmed threat.")
    if not (ANALYSIS_ENGINE and CONN_ENGINE):
        st.error("Needs `ot_ics_security_analysis.py` and `alert_layer.py` beside this dashboard.")
        st.stop()

    a1, a2 = st.columns([2, 1])
    with a1:
        amode = st.radio("Data", (["conn.log from folder"] if conn_files else []) + ["Demo data"],
                         horizontal=True, key="an_mode")
    with a2:
        acont = st.slider("Contamination (outlier rate)", 0.005, 0.10, 0.02, 0.005, key="an_cont")

    try:
        if amode == "Demo data":
            p = make_demo(); res = analyze(read_zeek_conn(p), contamination=acont)
            st.info("Demo data (simulated OT with injected anomalies).")
        else:
            apick = st.selectbox("conn.log", conn_files, key="an_pick")
            fp = str(Path(folder) / apick)
            with st.spinner("Analyzing…"):
                res = cached_analyze(fp, mtime(fp), acont)
    except Exception as e:
        st.error(f"Could not analyze: {e}"); st.stop()

    p = res["profile"]
    st.markdown("<div class='sec'>Network profile</div>", unsafe_allow_html=True)
    r1 = st.columns(4)
    r1[0].metric("Connections", f"{p['connections']:,}")
    r1[1].metric("Sources / Dests", f"{p['unique_sources']} / {p['unique_destinations']}")
    r1[2].metric("Time span", p["time_span_human"])
    r1[3].metric("OT traffic", f"{p['ot_fraction']*100:.0f}%")

    cL, cR = st.columns(2)
    with cL:
        st.markdown("<div class='sec'>OT protocols</div>", unsafe_allow_html=True)
        if res["ot_protocols"]:
            st.dataframe(pd.Series(res["ot_protocols"], name="connections"), use_container_width=True)
        else:
            st.info("No recognized OT protocols found.")
    with cR:
        st.markdown("<div class='sec'>Top talkers</div>", unsafe_allow_html=True)
        if res.get("top_talkers"):
            st.dataframe(pd.Series(res["top_talkers"], name="connections"), use_container_width=True)

    st.markdown(f"<div class='sec'>Anomaly outliers — {res['n_outliers']} flagged</div>",
                unsafe_allow_html=True)
    if res["outliers"]:
        odf = pd.DataFrame(res["outliers"])[
            ["anomaly_score","pair","protocol","resp_role","orig_bytes","resp_bytes","duration"]]
        st.dataframe(odf, use_container_width=True, hide_index=True)
        st.download_button("⬇ Download analysis (JSON)",
                           json.dumps(res, indent=2, default=str).encode("utf-8"),
                           "analysis_results.json", "application/json")
    else:
        st.success("No statistical outliers at this contamination setting.")

    figs = [f for f in res.get("figures", []) if Path(f).exists()]
    if figs:
        st.markdown("<div class='sec'>Figures</div>", unsafe_allow_html=True)
        cols = st.columns(2)
        for i, fp2 in enumerate(figs):
            cols[i % 2].image(fp2, use_container_width=True)
    st.caption(res["notes"])


# Credits
st.markdown(f"""<div class='credit'>
<b>Zeek OT Anomaly Detector</b> — defensive ICS/OT network threat detection.<br>
<b>Data:</b> 4SICS ICS Lab PCAP, published by
<a href='https://www.netresec.com/?page=PCAP4SICS' target='_blank'>Netresec</a>
(4SICS-GeekLounge captures). ·
<b>Tooling:</b> <a href='https://zeek.org/' target='_blank'>Zeek</a>,
scikit-learn, pandas, Streamlit.<br>
Analysis &amp; detection only · public data · human-in-the-loop (no automated blocking).
Anomaly scores and MITRE ATT&amp;CK for ICS tags are guidance for an analyst, not verdicts.
</div>""", unsafe_allow_html=True)