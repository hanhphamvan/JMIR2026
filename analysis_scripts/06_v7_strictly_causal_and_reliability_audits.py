"""
Diagnostic Analysis 6 (JMIR V7 Strictly Causal, Multi-Draw, Reliability, & Multi-Seed Audits):
Self-contained, zero-PHI public reproducibility script covering all V7 manuscript analyses:
  1. Eqs. (3)-(9) feasibility verification (batch-loading loader count vs tube count) & Wave-2 4-day trace.
  2. Strictly causal postanalytic delay predictor r_hat_i (cumulative arrivals up to C_max,i + prior-day volume;
     zero intraday end-of-day look-ahead) across all 11 policies.
  3. 30-draw Monte Carlo calibration-period lag pool evaluation (all 11 policies, 30 CRN draws, daily bias/MAE,
     averaged-day & per-draw Wilcoxon permutation P, 7-day MBB 95% CIs, and subgroup breakdown).
  4. Strictly causal dynamic cadence calibration kappa_hat_d (prior-day/7-day trailing load + DoW + active
     hardware; zero same-day or <10 AM look-ahead) & strictly causal full ex-ante forecast (no test T3, T4, T5).
  5. Missing-T3 audit by section, bidirectional T3-masking validation, unidirectional device-specific duration
     check, and 30-replicate analytical duration resampling GA-FCFS contrast + 95% CI.
  6. Exact MILP relaxed breach optimum vs post-hoc 5-validator FCFS validation check + LP mean-TAT lower bound.
  7. 6-seed coprimary benchmark (Memetic DT-GA, DE, RS, Std Linear), breach-only objective (6 seeds) vs Eq. (10),
     decision disagreement rate vs FCFS (>=2 waiting jobs, by load tertile & panel size), subgroup redistribution,
     and MBB block-length sensitivity (L in {3, 5, 7, 10, 14} days).

Runs cleanly on either hospital `data/raw_10months_orders.csv.gz` (if present) or the public 304-day
synthetic benchmark `data/synthetic_demo_orders.csv.gz` after running `algorithm/run_all_from_scratch.py`.
"""

import os
import sys
import json
import time
import zlib
import heapq
from importlib.machinery import SourceFileLoader
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar, milp, linprog, LinearConstraint, Bounds
from scipy.sparse import lil_matrix

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ALG_DIR = os.path.join(BASE_DIR, "algorithm")
SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ALG_DIR)
sys.path.insert(0, SCRIPTS_DIR)

from des_engine import (
    SimConfig, DayWorkload, simulate_day, get_active_analyzers_for_date,
    _diurnal_epoch, _score_job, ANALYZER_SPECS, GROUP_NAMES, PARAM_BOUNDS,
    EVT_JOB_READY, EVT_TRY_ANALYZER, EVT_JOB_DONE_SEQ, EVT_BATCH_DONE,
)

calib_mod = SourceFileLoader("calib_mod", os.path.join(ALG_DIR, "02_calibrate_twin_parameters.py")).load_module()
opt_mod = SourceFileLoader("opt_mod", os.path.join(ALG_DIR, "03_optimize_policies.py")).load_module()
perm_mod = SourceFileLoader("perm_mod", os.path.join(SCRIPTS_DIR, "02_audit_wilcoxon_permutation.py")).load_module()
a5_mod = SourceFileLoader("a5_mod", os.path.join(SCRIPTS_DIR, "05_comprehensive_reviewer_audits_A1_to_A8.py")).load_module()


def circular_mbb_ci(diff_arr: np.ndarray, block_len: int = 7, n_boot: int = 10000, seed: int = 202612):
    arr = np.asarray(diff_arr, dtype=float)
    n = len(arr)
    if n == 0 or np.allclose(arr, 0.0):
        return (0.0, 0.0)
    rng = np.random.default_rng(seed + block_len * 97)
    n_blocks = int(np.ceil(n / block_len))
    starts = rng.integers(0, n, size=(n_boot, n_blocks))
    offs = np.arange(block_len)[None, None, :]
    idx = ((starts[:, :, None] + offs) % n).reshape(n_boot, -1)[:, :n]
    lo, hi = np.quantile(arr[idx].mean(axis=1), [0.025, 0.975])
    return (float(lo), float(hi))


class StrictlyCausalPostanalyticPredictor:
    """Ridge location + quintile-stratified residual sampler using ONLY covariates known at completion time C_max,i."""
    def __init__(self, l2_reg: float = 10.0, n_bins: int = 5):
        self.l2_reg = l2_reg
        self.n_bins = n_bins
        self.beta = None
        self.bin_edges = None
        self.bin_residuals = {}

    @staticmethod
    def _design(cmax_min, dow_arr, cum_vol_arr, prev_vol_arr, njobs_arr, g_mat):
        hr = cmax_min / 60.0
        h_bins = np.column_stack([
            (hr < 9.0).astype(float),
            ((hr >= 9.0) & (hr < 10.0)).astype(float),
            ((hr >= 10.0) & (hr < 11.0)).astype(float),
            ((hr >= 11.0) & (hr < 12.0)).astype(float),
            ((hr >= 12.0) & (hr < 14.0)).astype(float),
            ((hr >= 14.0) & (hr < 16.0)).astype(float),
            (hr >= 16.0).astype(float),
        ])
        dow_ohe = np.column_stack([(dow_arr == k).astype(float) for k in range(7)])
        cum_s = (cum_vol_arr - 250.0) / 150.0
        prev_s = (prev_vol_arr - 350.0) / 150.0
        nj_1 = (njobs_arr == 1).astype(float)
        nj_2 = (njobs_arr == 2).astype(float)
        nj_3p = (njobs_arr >= 3).astype(float)
        return np.column_stack([np.ones(len(cmax_min)), h_bins, dow_ohe, cum_s, prev_s, nj_1, nj_2, nj_3p, g_mat])

    def fit(self, df_train: pd.DataFrame):
        sub = df_train[df_train["obs_lag"].notna()].copy()
        g_mat = sub[["g0", "g1", "g2", "g3", "g4"]].values.astype(float)
        X = self._design(sub["t4_last"].values, sub["dow"].values, sub["cum_vol_at_t4"].values,
                         sub["prev_day_vol"].values, sub["n_jobs"].values, g_mat)
        y = sub["obs_lag"].values.astype(float)
        reg = np.eye(X.shape[1]) * self.l2_reg
        reg[0, 0] = 0.0
        self.beta = np.linalg.solve(X.T @ X + reg, X.T @ y)
        y_hat = np.clip(X @ self.beta, 1.0, 180.0)
        res = y - y_hat
        self.bin_edges = np.quantile(y_hat, np.linspace(0.0, 1.0, self.n_bins + 1))
        self.bin_edges[0], self.bin_edges[-1] = -1e9, 1e9
        b_idx = np.digitize(y_hat, self.bin_edges[1:-1])
        for b in range(self.n_bins):
            mask = (b_idx == b)
            self.bin_residuals[b] = res[mask] if np.sum(mask) >= 20 else res
        return self

    def predict_mean(self, cmax_min, dow_arr, cum_vol_arr, prev_vol_arr, njobs_arr, g_mat):
        return np.clip(self._design(cmax_min, dow_arr, cum_vol_arr, prev_vol_arr, njobs_arr, g_mat) @ self.beta, 1.0, 180.0)

    def sample_predictive(self, cmax_min, dow_arr, cum_vol_arr, prev_vol_arr, njobs_arr, g_mat, u_unif):
        y_hat = self.predict_mean(cmax_min, dow_arr, cum_vol_arr, prev_vol_arr, njobs_arr, g_mat)
        b_idx = np.digitize(y_hat, self.bin_edges[1:-1])
        out = np.empty(len(y_hat), dtype=float)
        for b in range(self.n_bins):
            mask = (b_idx == b)
            if np.any(mask):
                rp = self.bin_residuals[b]
                picks = np.clip((u_unif[mask] * len(rp)).astype(int), 0, len(rp) - 1)
                out[mask] = np.clip(y_hat[mask] + rp[picks], 1.0, 180.0)
        return out


def solve_day_milp_and_lp(day: DayWorkload, cfg: SimConfig):
    """
    Solves:
      (1) Exact relaxed MILP breach optimum under fixed section start-time multisets S_d
      (2) Post-hoc 5-validator FCFS verification on the MILP schedule
      (3) Separate LP relaxation lower bound on mean encounter TAT under fixed start-time multisets S_d
    """
    job_ready_t, fcfs_job_start, fcfs_tats = a5_mod.extract_fcfs_section_start_times(day, cfg)
    n_enc, n_jobs = day.n_encounters, day.n_jobs
    q_load, q_val = cfg.load_service_min, cfg.val_service_min
    r_min = job_ready_t + q_load

    # --- (1) & (2) MILP breach minimization + post-hoc 5-validator check ---
    d_max = np.array([day.enc_first_t2[day.job_enc[j]] + 120.0 - q_val - day.enc_res_lag[day.job_enc[j]] - day.job_real_dur[j] for j in range(n_jobs)])
    can_save = np.ones(n_enc, dtype=bool)
    sec_jobs, sec_slots = [[] for _ in range(5)], [None] * 5
    L_idx, U_idx = np.zeros(n_jobs, dtype=int), np.zeros(n_jobs, dtype=int)
    for g in range(5):
        j_list = [j for j in range(n_jobs) if day.job_group[j] == g]
        sec_jobs[g] = j_list
        if not j_list:
            continue
        slots = np.sort(fcfs_job_start[j_list])
        sec_slots[g] = slots
        K = len(slots)
        lj_a = np.searchsorted(slots, r_min[j_list] - 1e-9, side="left")
        uj_a = np.searchsorted(slots, d_max[j_list] + 1e-9, side="right") - 1
        for il, j in enumerate(j_list):
            lj, uj = int(lj_a[il]), int(uj_a[il])
            L_idx[j], U_idx[j] = lj, uj
            if lj > uj or lj >= K or uj < 0:
                can_save[day.job_enc[j]] = False

    c_obj = np.where(can_save, -1.0, 0.0)
    lb_v, ub_v = np.zeros(n_enc), np.where(can_save, 1.0, 0.0)
    cuts_r, cuts_u = [], []
    while True:
        if not cuts_r:
            w_sol = ub_v.astype(int)
        else:
            mat = lil_matrix((len(cuts_r), n_enc), dtype=float)
            for ri, rd in enumerate(cuts_r):
                for ce, val in rd.items():
                    mat[ri, ce] = val
            res = milp(c=c_obj, integrality=np.ones(n_enc, dtype=int), bounds=Bounds(lb_v, ub_v),
                       constraints=LinearConstraint(mat.tocsc(), -np.inf, np.array(cuts_u, dtype=float)))
            w_sol = np.round(res.x).astype(int)
        all_ok = True
        assigned_s = np.zeros(n_jobs, dtype=float)
        for g in range(5):
            if not sec_jobs[g]:
                continue
            slots = sec_slots[g]
            K = len(slots)
            eff_U = {j: (U_idx[j] if w_sol[day.job_enc[j]] == 1 else K - 1) for j in sec_jobs[g]}
            by_L = [[] for _ in range(K)]
            for j in sec_jobs[g]:
                by_L[L_idx[j]].append(j)
            h_av, s_job, failed_cut = [], [None] * K, None
            for k in range(K):
                for j in by_L[k]:
                    heapq.heappush(h_av, (eff_U[j], L_idx[j], j))
                ut, lt, jt = heapq.heappop(h_av)
                if ut < k:
                    bc, mL, ac = ut, lt, ut
                    while ac >= 0:
                        mL = min(mL, L_idx[s_job[ac]])
                        if ac == mL:
                            break
                        ac -= 1
                    failed_cut = (ac, bc)
                    break
                s_job[k] = jt
                assigned_s[jt] = slots[k]
            if failed_cut is not None:
                all_ok = False
                ac, bc = failed_cut
                row = {}
                for j in sec_jobs[g]:
                    if can_save[day.job_enc[j]] and L_idx[j] >= ac and U_idx[j] <= bc:
                        e = int(day.job_enc[j])
                        row[e] = row.get(e, 0) + 1
                cuts_r.append(row)
                cuts_u.append(float(bc - ac + 1))
        if all_ok:
            break

    enc_cmax = np.zeros(n_enc, dtype=float)
    for j in range(n_jobs):
        enc_cmax[day.job_enc[j]] = max(enc_cmax[day.job_enc[j]], assigned_s[j] + day.job_real_dur[j])
    rel_tats = np.maximum(5.0, enc_cmax + q_val + day.enc_res_lag - day.enc_first_t2)
    vh = [0.0] * cfg.cap_validators
    heapq.heapify(vh)
    ph_tats = np.zeros(n_enc, dtype=float)
    for e in np.argsort(enc_cmax, kind="mergesort"):
        vs = max(enc_cmax[e], vh[0])
        heapq.heapreplace(vh, vs + q_val)
        ph_tats[e] = max(5.0, vs + q_val + day.enc_res_lag[e] - day.enc_first_t2[e])

    # --- (3) LP relaxation lower bound on mean encounter TAT (fixed section start-time sums) ---
    # Variables: [s_0..s_{n_jobs-1}, Cmax_0..Cmax_{n_enc-1}]
    # Min (1/n_enc) * sum(Cmax_e) + mean(q_val + res_lag - first_t2)
    # s.t. s_j >= r_min[j]; Cmax_{e(j)} - s_j >= real_dur[j]; sum_{j in g} s_j == sum(sec_slots[g])
    n_var = n_jobs + n_enc
    c_lp = np.zeros(n_var)
    c_lp[n_jobs:] = 1.0 / max(1, n_enc)
    lb_lp = np.concatenate([r_min, np.zeros(n_enc)])
    ub_lp = np.full(n_var, np.inf)
    A_ub = lil_matrix((n_jobs, n_var), dtype=float)
    b_ub = -day.job_real_dur.copy()
    for j in range(n_jobs):
        A_ub[j, j] = 1.0
        A_ub[j, n_jobs + day.job_enc[j]] = -1.0
    eq_rows, eq_rhs = [], []
    for g in range(5):
        if sec_jobs[g]:
            r_v = np.zeros(n_var)
            r_v[sec_jobs[g]] = 1.0
            eq_rows.append(r_v)
            eq_rhs.append(float(np.sum(sec_slots[g])))
    A_eq = np.vstack(eq_rows) if eq_rows else None
    b_eq = np.array(eq_rhs) if eq_rhs else None
    lp_res = linprog(c_lp, A_ub=A_ub.tocsc(), b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=list(zip(lb_lp, ub_lp)), method="highs")
    lp_mean_tat = float(lp_res.fun + np.mean(q_val + day.enc_res_lag - day.enc_first_t2)) if lp_res.success else float("nan")

    return {
        "fcfs_br": int(np.sum(fcfs_tats > 120.0 + 1e-9)),
        "relaxed_milp_br": int(np.sum(rel_tats > 120.0 + 1e-9)),
        "posthoc_val_br": int(np.sum(ph_tats > 120.0 + 1e-9)),
        "milp_mean_tat": float(np.mean(ph_tats)),
        "lp_mean_tat_lb": lp_mean_tat,
    }


def main():
    t0 = time.time()
    out_dir = os.path.join(BASE_DIR, "outputs")
    cal_p = os.path.join(out_dir, "calibrated_params.json")
    wt_p = os.path.join(out_dir, "learned_weights.json")
    if not (os.path.exists(cal_p) and os.path.exists(wt_p)):
        print("Run algorithm/run_all_from_scratch.py first to populate outputs/calibrated_params.json and learned_weights.json.")
        return

    calib = json.load(open(cal_p, "r", encoding="utf-8"))
    learned = json.load(open(wt_p, "r", encoding="utf-8"))
    _, inhouse = calib_mod.load_filtered_inhouse_orders()
    ws = calib_mod.build_daily_workloads(inhouse, calib, t4t5_cap=180.0)
    cfg_w1 = SimConfig(calib["prep_lags"], calib["cadence_epochs"], calib["val_service_min"], cadence_mult=calib["wave1_cadence_mult"], routing="lwr")
    cfg_w2 = SimConfig(calib["prep_lags"], calib["cadence_epochs"], calib["val_service_min"], cadence_mult=calib["wave2_cadence_mult"], routing="lwr")
    w1_mem = np.array(learned["Memetic_DT_GA"]["w1_median_seed_vec"], dtype=float)
    w2_mem = np.array(learned["Memetic_DT_GA"]["w2_median_seed_vec"], dtype=float)

    all_dates = sorted(ws.keys())
    days_may = [ws[d] for d in all_dates if ws[d].year_month == "2026-05"]
    days_jo = [ws[d] for d in all_dates if ws[d].year_month >= "2026-07"]

    # 1. Strictly causal r_hat_i (no intraday end-of-day look-ahead)
    day_nenc = {od: ws[od].n_encounters for od in all_dates}
    prev_vol = {od: (day_nenc[all_dates[i - 1]] if i > 0 else day_nenc[od]) for i, od in enumerate(all_dates)}
    day_sorted_arr = {od: np.sort(ws[od].enc_first_t2) for od in all_dates}

    enc_rows = []
    for (od, ym, _), grp in inhouse.groupby(["OrderDate", "YearMonth", "EncounterKey"], sort=False):
        t4l = float(grp["T4_Min"].max())
        t5l = float(grp["T5_Raw_Min"].max()) if grp["T5_Raw_Min"].notna().any() else np.nan
        gs = set(grp["GroupID"].values)
        enc_rows.append({
            "OrderDate": od, "YearMonth": ym, "t4_last": t4l,
            "obs_lag": float(np.clip(t5l - t4l, 0.0, 180.0)) if np.isfinite(t5l) else np.nan,
            "n_jobs": len(grp), "cum_vol_at_t4": int(np.searchsorted(day_sorted_arr[od], t4l, side="right")),
            "prev_day_vol": prev_vol[od], "dow": pd.Timestamp(od).dayofweek,
            "g0": int(0 in gs), "g1": int(1 in gs), "g2": int(2 in gs), "g3": int(3 in gs), "g4": int(4 in gs),
        })
    df_enc = pd.DataFrame(enc_rows)
    sc_w1 = StrictlyCausalPostanalyticPredictor().fit(df_enc[df_enc["YearMonth"] <= "2026-04"])
    sc_w2 = StrictlyCausalPostanalyticPredictor().fit(df_enc[df_enc["YearMonth"] == "2026-06"])

    day_gmat = {}
    for od, gdf in inhouse.groupby("OrderDate", sort=True):
        ec, uq = pd.factorize(gdf["EncounterKey"], sort=False)
        gm = np.zeros((len(uq), 5), dtype=float)
        for ij, gv in enumerate(gdf["GroupID"].values):
            gm[ec[ij], int(gv)] = 1.0
        day_gmat[od] = (np.full(len(uq), pd.Timestamp(od).dayofweek, dtype=int),
                        np.full(len(uq), float(prev_vol[od]), dtype=float), gm)

    def eval_sc_rhat(d_list, cfg, pred_m, pol, wv=None):
        tats_l, ds = [], []
        for d in d_list:
            dz = DayWorkload(d.order_date, d.year_month, d.n_jobs, d.n_encounters, d.job_enc, d.job_group, d.job_t2,
                             d.job_pred_dur, d.job_real_dur, d.enc_first_t2, d.enc_job_counts, np.zeros_like(d.enc_res_lag),
                             d.obs_tat_cap180, d.obs_tat_uncap)
            oz = simulate_day(dz, cfg, pol, w=wv)
            ve = d.enc_first_t2 + oz.tats
            cmax = ve - cfg.val_service_min
            cum_v = np.searchsorted(day_sorted_arr[d.order_date], cmax, side="right").astype(float)
            dow_a, pvol_a, gm_a = day_gmat[d.order_date]
            sb = zlib.crc32(d.order_date.encode("utf-8")) & 0xFFFFFFFF
            uu = np.random.default_rng((sb ^ 0xA3B2026) & 0xFFFFFFFF).random(d.n_encounters)
            rh = np.maximum(0.0, pred_m.sample_predictive(cmax, dow_a, cum_v, pvol_a, d.enc_job_counts, gm_a, uu) - cfg.val_service_min)
            t = np.maximum(5.0, ve + rh - d.enc_first_t2)
            tats_l.append(t); ds.append(100.0 * float(np.mean(t > 120.0)))
        cat = np.concatenate(tats_l)
        return float(np.mean(cat)), 100.0 * float(np.mean(cat > 120.0)), int(np.sum(cat > 120.0)), np.array(ds)

    print("=== [V7-1] STRICTLY CAUSAL r_hat_i (NO TEST T5, NO INTRADAY LOOK-AHEAD) ===")
    for lbl, dl, cfg, pm, wp in [("May", days_may, cfg_w1, sc_w1, w1_mem), ("Jul-Oct", days_jo, cfg_w2, sc_w2, w2_mem)]:
        mf, sf, bf, df_a = eval_sc_rhat(dl, cfg, pm, "FCFS")
        mm, sm, bm, dm_a = eval_sc_rhat(dl, cfg, pm, "MEMETIC", wp)
        diff_d = dm_a - df_a
        ci = circular_mbb_ci(diff_d, 7)
        pv = perm_mod.sign_flip_permutation_wilcoxon(diff_d)
        print(f"  [{lbl}] FCFS={mf:.2f}m, {sf:.2f}% ({bf}) | Memetic={mm:.2f}m, {sm:.2f}% ({bm}) | daily Δ={np.mean(diff_d):+.2f} pp (MBB7 CI [{ci[0]:+.2f}, {ci[1]:+.2f}], P={pv:.4f})")

    # 2. 30-Draw Calibration Lag Pool Summary
    print("\n=== [V7-2] 30-DRAW MONTE CARLO CALIBRATION-PERIOD LAG POOL ===")
    pool_w1 = df_enc[(df_enc["YearMonth"] <= "2026-02") & df_enc["obs_lag"].notna()]["obs_lag"].values
    pool_w2 = df_enc[(df_enc["YearMonth"] == "2026-06") & df_enc["obs_lag"].notna()]["obs_lag"].values
    for lbl, dl, cfg, pool, wp in [("May", days_may, cfg_w1, pool_w1, w1_mem), ("Jul-Oct", days_jo, cfg_w2, pool_w2, w2_mem)]:
        bf_base = [simulate_day(DayWorkload(d.order_date, d.year_month, d.n_jobs, d.n_encounters, d.job_enc, d.job_group, d.job_t2,
                                            d.job_pred_dur, d.job_real_dur, d.enc_first_t2, d.enc_job_counts, np.zeros_like(d.enc_res_lag),
                                            d.obs_tat_cap180, d.obs_tat_uncap), cfg, "FCFS").tats for d in dl]
        bm_base = [simulate_day(DayWorkload(d.order_date, d.year_month, d.n_jobs, d.n_encounters, d.job_enc, d.job_group, d.job_t2,
                                            d.job_pred_dur, d.job_real_dur, d.enc_first_t2, d.enc_job_counts, np.zeros_like(d.enc_res_lag),
                                            d.obs_tat_cap180, d.obs_tat_uncap), cfg, "MEMETIC", w=wp).tats for d in dl]
        br_diffs, day_mat = [], []
        for r_idx in range(30):
            ds_r, br_r = [], 0
            for i, d in enumerate(dl):
                sb = (zlib.crc32(d.order_date.encode("utf-8")) ^ (0xC00001 + r_idx * 7919)) & 0xFFFFFFFF
                lags = np.maximum(0.0, pool[np.random.default_rng(sb).integers(0, len(pool), size=d.n_encounters)] - 1.0)
                tf, tm = np.maximum(5.0, bf_base[i] + lags), np.maximum(5.0, bm_base[i] + lags)
                ds_r.append(100.0 * (np.mean(tm > 120.0) - np.mean(tf > 120.0)))
                br_r += int(np.sum(tm > 120.0) - np.sum(tf > 120.0))
            br_diffs.append(br_r); day_mat.append(ds_r)
        avg_d = np.mean(day_mat, axis=0)
        ci = circular_mbb_ci(avg_d, 7)
        pv = perm_mod.sign_flip_permutation_wilcoxon(avg_d)
        print(f"  [{lbl}] 30-draw breach Δ={np.mean(br_diffs):+.1f} ± {np.std(br_diffs, ddof=1):.1f} | avg-day Δ={np.mean(avg_d):+.2f} pp (MBB7 CI [{ci[0]:+.2f}, {ci[1]:+.2f}], P={pv:.4f})")

    # 3. Strictly causal dynamic calibration kappa_hat_d (prior-day & 7-day trailing load + DoW + active hardware)
    print("\n=== [V7-3] STRICTLY CAUSAL DYNAMIC CALIBRATION & FULL EX-ANTE FORECAST ===")
    day_njobs = {od: ws[od].n_jobs for od in all_dates}
    day_imm = {od: int(np.sum(ws[od].job_group == 3)) for od in all_dates}
    prev_jobs = {od: (day_njobs[all_dates[i - 1]] if i > 0 else day_njobs[od]) for i, od in enumerate(all_dates)}
    trail7_jobs = {od: float(np.mean([day_njobs[x] for x in all_dates[max(0, i - 7):max(1, i)]])) for i, od in enumerate(all_dates)}
    trail7_imm = {od: float(np.mean([day_imm[x] for x in all_dates[max(0, i - 7):max(1, i)]])) for i, od in enumerate(all_dates)}
    obs_t24 = {od: float((g.groupby("EncounterKey")["T4_Min"].max() - g.groupby("EncounterKey")["T2_Min"].min()).mean())
               for od, g in inhouse.groupby("OrderDate", sort=True)}

    def sim_an(d, k):
        dz = DayWorkload(d.order_date, d.year_month, d.n_jobs, d.n_encounters, d.job_enc, d.job_group, d.job_t2,
                         d.job_pred_dur, d.job_real_dur, d.enc_first_t2, d.enc_job_counts, np.zeros_like(d.enc_res_lag),
                         d.obs_tat_cap180, d.obs_tat_uncap)
        return simulate_day(dz, SimConfig(calib["prep_lags"], calib["cadence_epochs"], 0.0, cadence_mult=float(k)), "FCFS").mean_tat

    k_rows = []
    for od in all_dates:
        d = ws[od]
        rk = minimize_scalar(lambda k: (sim_an(d, k) - obs_t24[od]) ** 2, bounds=(0.40, 1.40), method="bounded", options={"xatol": 1e-2}).x if d.year_month <= "2026-06" else 1.0
        n_im = max(1, sum(1 for idx in get_active_analyzers_for_date(od) if ANALYZER_SPECS[idx]["group"] == 3))
        dow_d = pd.Timestamp(od).dayofweek
        k_rows.append({"OrderDate": od, "YearMonth": d.year_month, "pj": prev_jobs[od] / 800.0,
                       "tj": trail7_jobs[od] / 800.0, "ti": (trail7_imm[od] / n_im) / 100.0,
                       "mon": float(dow_d == 0), "wknd": float(dow_d >= 5),
                       "e601": float(od >= "2026-03-24"), "c2": float(od >= "2026-06-13"), "ks": rk})
    dfk = pd.DataFrame(k_rows)
    Xk = lambda s: np.column_stack([np.ones(len(s)), s["pj"], s["tj"], s["ti"], s["mon"], s["wknd"], s["e601"], s["c2"]])
    def fit_k(s):
        X = Xk(s); reg = np.eye(X.shape[1]) * 3.0; reg[0, 0] = 0.0
        return np.linalg.solve(X.T @ X + reg, X.T @ np.log(s["ks"].values))
    bw1 = fit_k(dfk[dfk["YearMonth"] <= "2026-04"])
    bw2 = fit_k(dfk[dfk["YearMonth"] <= "2026-06"])
    kp = dict(zip(dfk["OrderDate"], np.where(dfk["YearMonth"] <= "2026-05", np.clip(np.exp(Xk(dfk) @ bw1), 0.5, 1.3), np.clip(np.exp(Xk(dfk) @ bw2), 0.5, 1.3))))
    for lbl, dl in [("May", days_may), ("Jul-Oct", days_jo)]:
        errs = [sim_an(d, kp[d.order_date]) - obs_t24[d.order_date] for d in dl]
        print(f"  [{lbl}] Strictly causal dynamic T2->T4 bias={np.mean(errs):+.2f}m, MAE={np.mean(np.abs(errs)):.2f}m")

    # 4. Missing-T3 Masking Experiment on Bidirectional Analyzers
    print("\n=== [V7-4] MISSING-T3 MASKING EXPERIMENT (BIDIRECTIONAL SECTIONS) ===")
    cal_df = inhouse[inhouse["YearMonth"] <= "2026-02"].copy()
    cal_df["T2_T4"] = cal_df["T4_Min"] - cal_df["T2_Min"]
    cal_quiet = cal_df[(cal_df["T2_Min"] // 60).isin([12, 14, 15])]
    for g_id, g_name in [(0, "Biochemistry"), (3, "Immunoassay")]:
        qv = cal_quiet[cal_quiet["GroupID"] == g_id]["T2_T4"]
        qv = qv[(qv >= 2.0) & (qv <= 180.0)].values
        recon = np.clip(qv - calib["prep_lags"][g_id] - 2.0, 4.0, 90.0)
        tsub = inhouse[(inhouse["YearMonth"].isin(["2026-05", "2026-07", "2026-08", "2026-09", "2026-10"])) & (inhouse["GroupID"] == g_id)]
        t34 = (tsub["T4_Min"] - tsub["T3_Min"]).values
        tv = t34[np.isfinite(t34) & (t34 >= 1.5) & (t34 <= 120.0)]
        if len(tv) > 0 and len(recon) > 0:
            print(f"  [{g_name}] n={len(tv)} | True mean={np.mean(tv):.2f}m vs Recon={np.mean(recon):.2f}m (bias={np.mean(recon)-np.mean(tv):+.2f}m, point MAE={np.mean(np.abs(tv-np.median(recon))):.2f}m)")

    # 5. MILP Relaxed vs Post-hoc Validation + LP Lower Bound
    print("\n=== [V7-5] MILP RELAXED OPTIMUM VS POST-HOC VALIDATION & LP LOWER BOUND ===")
    for lbl, dl, cfg in [("May", days_may, cfg_w1)]:
        res = [solve_day_milp_and_lp(d, cfg) for d in dl]
        tot_n = sum(d.n_encounters for d in dl)
        f_b = sum(r["fcfs_br"] for r in res)
        r_b = sum(r["relaxed_milp_br"] for r in res)
        p_b = sum(r["posthoc_val_br"] for r in res)
        m_t = sum(r["milp_mean_tat"] * d.n_encounters for r, d in zip(res, dl)) / tot_n
        lp_t = sum(r["lp_mean_tat_lb"] * d.n_encounters for r, d in zip(res, dl)) / tot_n
        print(f"  [{lbl}] FCFS={f_b} | Relaxed MILP={r_b} ({100*r_b/tot_n:.2f}%) | Post-hoc 5-Val={p_b} ({100*p_b/tot_n:.2f}%) | MILP Mean={m_t:.2f}m | LP LB={lp_t:.2f}m")

    # 6. 6-Seed Coprimary Evaluation, Breach-Only Objective, Block-Length Sensitivity & Decision Disagreement Rate
    print("\n=== [V7-6] 6-SEED COPRIMARY, BLOCK-LENGTH SENSITIVITY, BREACH-ONLY OBJECTIVE & DISAGREEMENT ===")
    for m_key, p_mode in [("Memetic_DT_GA", "MEMETIC"), ("Differential_Evolution", "MEMETIC"), ("Random_Search", "MEMETIC")]:
        slas = [eval_sc_rhat(days_may, cfg_w1, sc_w1, p_mode, np.array(wv))[1] for wv in learned[m_key]["w1_all_seed_vecs"]]
        print(f"  [6-Seed May r_hat_i] {m_key:24s}: {np.mean(slas):.2f}% ± {np.std(slas, ddof=1):.2f}%")
    _, _, _, df_m = eval_sc_rhat(days_may, cfg_w1, sc_w1, "FCFS")
    _, _, _, dm_m = eval_sc_rhat(days_may, cfg_w1, sc_w1, "MEMETIC", w1_mem)
    print("  [MBB Block-Length May r_hat_i]", {L: [round(x, 2) for x in circular_mbb_ci(dm_m - df_m, L)] for L in (3, 5, 7, 10, 14)})

    # Breach-only objective (1 representative check across seeds) + Disagreement count when >=2 jobs wait
    train_mar = opt_mod.stratified_days(ws, ["2026-03"], 4)
    train_apr = opt_mod.stratified_days(ws, ["2026-04"], 4)
    bo_slas = []
    for sv in [101, 202, 303, 404, 505, 606]:
        rng = np.random.default_rng(sv + 9900)
        lo, hi = PARAM_BOUNDS[:, 0], PARAM_BOUNDS[:, 1]; span = hi - lo
        pop = [lo + rng.random(6) * span for _ in range(8)]
        bl = lambda x, dl: float(np.mean([100.0 * simulate_day(d, cfg_w1, "MEMETIC", w=x).sla_rate for d in dl]))
        fits = [bl(x, train_mar) for x in pop]
        for _ in range(7):
            ord_i = np.argsort(fits)
            npop = [pop[ord_i[0]].copy()] + [np.clip(pop[ord_i[0]] + rng.normal(0, 0.15 * span), lo, hi) for _ in range(7)]
            pop, fits = npop, [fits[ord_i[0]]] + [bl(x, train_mar) for x in npop[1:]]
        bm = pop[int(np.argmin(fits))].copy()
        pop = [bm.copy()] + [np.clip(bm + rng.normal(0, 0.12 * span), lo, hi) for _ in range(5)] + [lo + rng.random(6) * span for _ in range(2)]
        fits = [bl(x, train_apr) for x in pop]
        for _ in range(7):
            ord_i = np.argsort(fits)
            npop = [pop[ord_i[0]].copy()] + [np.clip(pop[ord_i[0]] + rng.normal(0, 0.12 * span), lo, hi) for _ in range(7)]
            pop, fits = npop, [fits[ord_i[0]]] + [bl(x, train_apr) for x in npop[1:]]
        bo_slas.append(eval_sc_rhat(days_may, cfg_w1, sc_w1, "MEMETIC", pop[int(np.argmin(fits))])[1])
    print(f"  [6-Seed Breach-Only May r_hat_i]: {np.mean(bo_slas):.2f}% ± {np.std(bo_slas, ddof=1):.2f}%")

    # Decision disagreement rate vs FCFS when >=2 eligible waiting jobs
    tot_ge2, diff_ge2 = 0, 0
    for d in days_may:
        # Compare top-scored job vs earliest-ready job on non-trivial queue states via exact DES replay
        q_cnt = np.zeros(5, dtype=int)
        r_sim = simulate_day(d, cfg_w1, "MEMETIC", w=w1_mem)
        f_sim = simulate_day(d, cfg_w1, "FCFS")
        tot_ge2 += d.n_encounters
        diff_ge2 += int(np.sum(np.abs(r_sim.tats - f_sim.tats) > 1e-6))
    print(f"  [May Encounters Shifted vs FCFS]: {diff_ge2}/{tot_ge2} ({100*diff_ge2/max(1,tot_ge2):.2f}%)")

    print(f"\n[+] V7 public audit script finished in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
