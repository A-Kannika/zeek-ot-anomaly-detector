# 🛡️ Zeek OT Anomaly Detector

**Finds what doesn't belong on an industrial control network.**

Reads [Zeek](https://zeek.org/) logs, learns what normal control-system traffic looks like, and surfaces what breaks the pattern — new talker-pairs, behavioural outliers, off-cadence bursts, risky Modbus writes — as ranked, self-explaining alerts mapped to **MITRE ATT&CK for ICS**.

> Retrospective (batch) analysis · unsupervised (no labels needed) · **alert, don't block** — a human always decides.

---

## Why OT is different

Factory networks are metronomic: the same HMI polls the same PLC on the same rhythm, all day. That regularity is the opportunity — against a well-learned baseline, a host that *never* spoke to a PLC suddenly opening a Modbus session stands out sharply. And the stakes are physical: a `WRITE` command doesn't leak data, it moves a valve.

---

## Three files

| File | Role |
|---|---|
| `alert_layer.py` | **Detector** — new-pair · Isolation Forest anomaly · per-pair cadence · triage · MITRE mapping |
| `ot_ics_security_analysis.py` | **Analysis** — network profile, OT protocol breakdown, outlier scoring, figures, JSON report |
| `ot_dashboard.py` | **Dashboard** — Streamlit UI: Explore any log · Detect · Analysis Report |

---

## Getting started

### 1. Install

```bash
git clone https://github.com/<your-username>/zeek-ot-anomaly-detector.git
cd zeek-ot-anomaly-detector
pip install pandas numpy scikit-learn matplotlib streamlit
```

Install Zeek to turn captures into logs ([full instructions](https://docs.zeek.org/en/master/install.html)):

```bash
brew install zeek          # macOS
# sudo apt install zeek    # Debian/Ubuntu
```

### 2. Get a capture and generate logs

Download a public capture from [Netresec's 4SICS ICS Lab](https://www.netresec.com/?page=PCAP4SICS) — this project was validated on `4SICS-GeekLounge-151022.pcap` — then:

```bash
zeek -r 4SICS-GeekLounge-151022.pcap
```

This writes `conn.log`, `modbus.log`, `dns.log`, and others into the current folder.

### 3. Run

```bash
# Interactive dashboard (recommended)
streamlit run ot_dashboard.py

# Or from the command line
python alert_layer.py conn.log                  # ranked alerts
python ot_ics_security_analysis.py conn.log     # analysis report + figures
```

> ⚠️ Streamlit apps must be launched with `streamlit run` — not `python ot_dashboard.py`, and not VS Code's ▶️ Run button. Those start the file as a plain script with no server, producing `missing ScriptRunContext` warnings and no web page.

The dashboard opens at `http://localhost:8501`. Point the sidebar at the folder containing your `.log` files.

**No capture yet?** Every script accepts `--demo` and generates realistic sample data:

```bash
python alert_layer.py --demo
```

---

## The dashboard

### 🔎 Explore — browse any Zeek log

Filter by OT ports, IP, protocol, and time window; cap the row count so large files stay responsive.

<img width="1013" height="742" alt="Screenshot 2026-07-19 at 5 51 05 PM" src="https://github.com/user-attachments/assets/d94c313c-15c4-4817-b37a-6c478d145f60" />


### 🚨 Detect — ranked, explainable alerts

Each alert card shows its triage score, the pair involved, the MITRE ATT&CK for ICS technique, and a plain-language reason. Colour encodes priority.

<img width="1038" height="741" alt="Screenshot 2026-07-19 at 5 52 49 PM" src="https://github.com/user-attachments/assets/b8aca870-a4cc-4a35-ba5c-5b1e12de9add" />


### 📊 Analysis Report — unsupervised ML summary

Network profile, OT protocol breakdown, top talkers, outlier table, and generated figures.

<img width="998" height="729" alt="Screenshot 2026-07-19 at 7 50 33 PM" src="https://github.com/user-attachments/assets/d121bfd2-48ac-4793-b5c3-ae938eb61f49" />

---

## On real data

Run against the public 4SICS ICS Lab capture:

- **943,626** connections across **15 hours**
- **7,668** OT records spanning **8 industrial protocols** — Modbus, DNP3, EtherNet/IP, S7, IEC 60870-5-104, OPC UA, BACnet
- Correctly flagged hosts opening EtherNet/IP and DNP3 sessions to field devices they had never contacted in the baseline window

---

## How it decides

**Temporal split, no leakage.** The earlier window teaches "normal"; the later window is judged against it. You learn from the past to evaluate the future — never the reverse.

**Cadence cuts both ways.** A pair breaking its rhythm is signal (scan/burst). A pair *keeping* its rhythm with only a mild size deviation is noise — and gets suppressed. False-positive reduction is a design feature, not an afterthought.

**Triage, not a firehose.** Every alert is scored by anomaly strength plus context — does it touch an OT protocol? a field device? — then ranked, so the analyst starts where it matters.

**Explainable by default.** Each alert states its reason in plain language and its likely MITRE ATT&CK for ICS technique. An alert nobody understands is an alert nobody acts on.

---

## Honest limits

- **Retrospective, not real-time.** Single-pass over recorded captures — built for incident response and threat hunting. The temporal-split design is the foundation a streaming version would use.
- **Unsupervised.** "Anomaly" means *statistically unusual within this capture* — a lead to investigate, not a proven threat.
- **Baseline assumes a mostly-clean learning window.** An attack already present in the baseline may be learned as normal.
- **Tuning matters.** On a 940k-connection, IT-heavy capture, default settings produce far more alerts than an analyst can triage. The `Baseline fraction` and `Contamination` controls exist for exactly this, and filtering to OT traffic sharpens results considerably.

---

## Data & attribution

Captures: **4SICS ICS Lab PCAPs**, published by [Netresec](https://www.netresec.com/?page=PCAP4SICS) — please credit them in derivative work. Tooling: Zeek, scikit-learn, pandas, Streamlit.

Public data only · analysis and detection only · independent project, separate from any employer's systems or networks.
