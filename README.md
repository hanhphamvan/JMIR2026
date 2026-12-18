# Specimen Dispatch Optimization for Outpatient Laboratory Turnaround Time: Retrospective Fork/Join Simulation Study With 2 Temporal Validation Waves

Public reproducibility repository (`v1.4.1`) accompanying the JMIR manuscript evaluating a **3-layer data-calibrated offline simulation core (HIS-LIS operational data, Fork–Join discrete-event simulation [DES], and Memetic Digital Twin–Genetic Algorithm [Memetic DT-GA] policy optimizer)** for outpatient clinical laboratory turnaround time (TAT) and >120-minute service-level agreement (SLA) compliance across 2 temporal validation waves over 10 months.

---

## 1. Repository Layout & Zero-PHI Data Policy

This repository contains the complete simulation and optimization source code, standalone diagnostic analysis scripts (`01` through `06`), and a **purely synthetic, non-clinical 304-day schema-matched benchmark dataset** (`data/synthetic_demo_orders.csv.gz`; 15,349 rows generated with PRNG seed `202611`, containing zero patient records):

```text
├── algorithm/
│   ├── 01_extract_raw_from_sql.py         # SQL Server extractor (env-var credentials + keyed HMAC-SHA256)
│   ├── 02_calibrate_twin_parameters.py    # Wave 1 (Jan–Feb) & Wave 2 (June) parameter calibration
│   ├── 03_optimize_policies.py            # 6-seed optimization (Memetic DT-GA, No-Var, DE, RS, Std Linear, ablations)
│   ├── 04_evaluate_heldout_and_stress.py  # Held-out replay (May 31d + Jul–Oct 123d), ablations, capacity scenarios
│   ├── 05_statistical_benchmark_report.py # Paired daily contrasts, 7-day circular MBB 95% CIs, Holm adjustment
│   ├── des_engine.py                      # Core Fork–Join DES engine & deterministic dispatch decoder
│   ├── generate_synthetic_benchmark.py    # De novo synthetic 304-day dataset generator (seed 202611)
│   └── run_all_from_scratch.py            # End-to-end pipeline runner
├── analysis_scripts/
│   ├── 01_audit_start_time_invariance.py            # Start-time invariance (Eq. 13) & information checks
│   ├── 02_audit_wilcoxon_permutation.py             # Sign-flip permutation Wilcoxon tests & 2-level bootstrap CIs
│   ├── 03_audit_calibration_lag_sensitivity.py      # Analytic T2–T4 vs T2–T5 replay vs calibration-period lag draws
│   ├── 04_audit_received_scan_and_tight_capacity.py # T2 vs RECEIVED scan-in, T3–T4 peaks, May 11 exclusion, tight caps (c_m<=10,6)
│   ├── 05_comprehensive_reviewer_audits_A1_to_A8.py # Stage/section/monthly error decomposition (A1), dynamic calibration & ex-ante forecast (A2), causal delay predictor r_hat_i (A3), history-constrained routing (A4), unidirectional occupancy bounds (A5), 3D Pareto & Eq. 10 loss (A6), exact HiGHS MILP oracle (A7), and patient-level thresholds (A8)
│   ├── 06_v7_strictly_causal_and_reliability_audits.py # Unified V7.1 single-source-of-truth pipeline: strictly causal r_hat_i (cumulative arrivals + prior-day volume), 30-draw calibration lag pools (all 11 policies, 6 seeds, subgroups), strictly causal dynamic cadence & full ex-ante forecast, bidirectional T3 masking (pool-median & random-draw MAE), per-device unidirectional table (A16), 30-rep duration resampling, exact relaxed vs post-hoc MILP + HiGHS LP lower bound (May & Jul–Oct), exact Memetic GA breach-only 6-seed reoptimization, action-level decision disagreement (>=2 waiting jobs), 4-day Wave-2 trace, and MBB block-length sensitivity
│   └── README.md
├── data/
│   └── synthetic_demo_orders.csv.gz       # Synthetic 304-day benchmark dataset (15,349 rows; zero PHI)
├── outputs/
│   └── .gitkeep
├── CITATION.cff
├── LICENSE
└── requirements.txt
```

---

## 2. Environment & Execution

- **Python**: `3.13.3` (`PYTHONHASHSEED=0`)
- **Packages**: `numpy==2.2.4`, `pandas==2.2.3`, `scipy==1.17.1`, `openpyxl==3.1.5`

```bash
pip install -r requirements.txt
export PYTHONHASHSEED=0
python algorithm/run_all_from_scratch.py
python analysis_scripts/05_comprehensive_reviewer_audits_A1_to_A8.py
python analysis_scripts/06_v7_strictly_causal_and_reliability_audits.py
```
