"""
Script 06 (v1.4.2): Unified, Single-Source-of-Truth JMIR V7.2 Audits.

Reproduces EVERY post-hoc and coprimary metric reported in the JMIR manuscript
and Multimedia Appendix 2 (Tables 2-6 and Tables A15-A18) directly from raw
HIS/LIS workloads and the DES engine, printing a full summary and saving all
verified outputs to outputs/v7_strictly_causal_and_reliability_audits.json
(or --out-json):

  1. Exact 2-encounter Fork/Join counterexample (Eq. 13 job-sum invariance vs.
     encounter-level TAT/breach shift).
  2. Equations (3)-(9) feasibility verification across all 154 test days under
     batch loading (1 loader/batch) vs. tube-by-tube loading.
  3. Exact trace of the 4/123 July-October days (6/42,445 multi-job events) on
     which Wave-2 Memetic DT-GA differed from FCFS (staggered add-on specimens).
  4. Missing-T3 & denominator reconciliation across 274,869 jobs (157,769 /
     157,758 / 157,558 / 155,327), section-level missing-T3 rates & durations,
     and Table 2 Coagulation imputed start time verification.
  5. Coprimary 1 (strictly causal Ridge + quintile-residual r_hat_i using
     cumulative arrivals up to C_max,i and prior-day volume; zero test T5,
     zero intraday look-ahead), strictly causal dynamic cadence kappa_hat_d
     (zero same-day/<10 AM look-ahead), and strictly causal full ex-ante
     forecast (zero test T3, T4, T5) across all 11 policies.
  6. Coprimary 2: 30 independent Monte Carlo draws (CRN across all 11 policies
     within each draw) from pre-test calibration lag pools (Jan-Feb for May;
     June for Jul-Oct), including daily bias/MAE, paired daily MBB 95% CIs
     across L in {3,5,7,10,14}, averaged-day permutation Wilcoxon P, per-draw
     P distribution, and 30-draw May subgroup redistribution.
  7. Missing-T3 reliability audit: bidirectional T3-masking (distributional
     bias, quiet-hour pool-median prediction MAE, and random-draw pool MAE),
     unidirectional per-device duration table (Table A16), 30-replicate May
     analytical-duration resampling (r_hat_i & replay), and May full ex-ante
     vs. observed (12.22%) breach decomposition.
  8. Exact relaxed breach-minimizing hindsight MILP vs. post-hoc 5-validator
     FCFS verification AND HiGHS LP lower bound on mean encounter TAT across
     both May (31d) and July-October (123d).
  9. Multi-seed (6 matched seeds) coprimary audit under BOTH strictly causal
     r_hat_i AND 30-draw calibration lag pools; 6-seed breach-only
     reoptimization using the exact same Memetic DT-GA engine (opt_mod.optimize_ga:
     BLX-alpha + Gaussian mutation + elitism + bounded Nelder-Mead, 112 evals/seed)
     evaluated across r_hat_i, 30-draw calibration pools, and replay; and exact
     action-level dispatch decision disagreement vs. FCFS (>=2 waiting jobs)
     stratified by daily load tertiles and panel size.
 10. Encounter-level May subgroup redistribution (1, 2, >=3 jobs; >=5/10/15m
     earlier vs. later; day-clustered 7-day MBB 95% CIs) across strictly causal
     r_hat_i, 30-draw calibration lag pools, and secondary replay.
"""

import argparse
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
from scipy import stats

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ALG_DIR = os.path.join(BASE_DIR, "algorithm")
SCRIPTS_DIR = os.path.join(BASE_DIR, "analysis_scripts")
sys.path.insert(0, ALG_DIR)
sys.path.insert(0, SCRIPTS_DIR)

from des_engine import (
    SimConfig, DayWorkload, simulate_day, get_active_analyzers_for_date,
    _diurnal_epoch, _score_job, ANALYZER_SPECS, GROUP_NAMES, PARAM_BOUNDS,
    EVT_JOB_READY, EVT_TRY_ANALYZER, EVT_JOB_DONE_SEQ, EVT_BATCH_DONE,
)

calib_mod = SourceFileLoader("calib_mod", os.path.join(ALG_DIR, "02_calibrate_twin_parameters.py")).load_module()
opt_mod = SourceFileLoader("opt_mod", os.path.join(ALG_DIR, "03_optimize_policies.py")).load_module()
eval_mod = SourceFileLoader("eval_mod", os.path.join(ALG_DIR, "04_evaluate_heldout_and_stress.py")).load_module()
perm_mod = SourceFileLoader("perm_mod", os.path.join(SCRIPTS_DIR, "02_audit_wilcoxon_permutation.py")).load_module()
a5_mod = SourceFileLoader("a5_mod", os.path.join(SCRIPTS_DIR, "05_comprehensive_reviewer_audits_A1_to_A8.py")).load_module()

DEFAULT_OUT_JSON = os.path.join(BASE_DIR, "outputs", "v7_strictly_causal_and_reliability_audits.json")


def solve_day_milp_and_lp(day: DayWorkload, cfg: SimConfig):
    """
    Solve on fixed FCFS section start-time multisets S_d:
      (1) Exact relaxed breach-minimizing hindsight MILP (ignoring validator queueing);
      (2) Post-hoc 5-validator FCFS queue check on that MILP schedule;
      (3) Separate HiGHS LP relaxation lower bound on mean encounter TAT
          (s_j >= r_min[j], s_j <= max(slots_g), Cmax_{e(j)} - s_j >= p_j,
           sum_{j in g} s_j == sum(slots_g)).
    """
    job_ready_t, fcfs_job_start, fcfs_tats = a5_mod.extract_fcfs_section_start_times(day, cfg)
    n_enc, n_jobs = day.n_encounters, day.n_jobs
    q_load, q_val = cfg.load_service_min, cfg.val_service_min
    r_min = job_ready_t + q_load

    zero_wait_cmax = np.zeros(n_enc, dtype=float)
    for j in range(n_jobs):
        e = day.job_enc[j]
        zero_wait_cmax[e] = max(zero_wait_cmax[e], r_min[j] + day.job_real_dur[j])
    n_zw = int(np.sum((zero_wait_cmax + q_val + day.enc_res_lag - day.enc_first_t2) > 120.0 + 1e-9))

    d_max = np.array([
        day.enc_first_t2[day.job_enc[j]] + 120.0 - q_val - day.enc_res_lag[day.job_enc[j]] - day.job_real_dur[j]
        for j in range(n_jobs)
    ])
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
            res = milp(
                c=c_obj, integrality=np.ones(n_enc, dtype=int), bounds=Bounds(lb_v, ub_v),
                constraints=LinearConstraint(mat.tocsc(), -np.inf, np.array(cuts_u, dtype=float))
            )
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
            h_av, s_job = [], [None] * K
            failed_cut = None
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

    relaxed_tats = np.maximum(5.0, enc_cmax + q_val + day.enc_res_lag - day.enc_first_t2)
    n_relaxed_br = int(np.sum(relaxed_tats > 120.0 + 1e-9))
    assert n_relaxed_br == int(n_enc - int(np.sum(w_sol))), f"MILP mismatch on {day.order_date}"

    vh = [0.0] * cfg.cap_validators
    heapq.heapify(vh)
    posthoc_tats = np.zeros(n_enc, dtype=float)
    for e in np.argsort(enc_cmax, kind="mergesort"):
        vs = max(enc_cmax[e], vh[0])
        heapq.heapreplace(vh, vs + q_val)
        posthoc_tats[e] = max(5.0, vs + q_val + day.enc_res_lag[e] - day.enc_first_t2[e])
    n_posthoc_br = int(np.sum(posthoc_tats > 120.0 + 1e-9))

    # Separate HiGHS LP lower bound on mean encounter TAT under fixed section start-time sums
    n_var = n_jobs + n_enc
    c_lp = np.zeros(n_var)
    c_lp[n_jobs:] = 1.0 / max(1, n_enc)
    s_ub = np.full(n_jobs, np.inf)
    for g in range(5):
        if sec_jobs[g]:
            s_max_g = float(sec_slots[g][-1])
            for j in sec_jobs[g]:
                s_ub[j] = max(r_min[j], s_max_g)
    lb_lp = np.concatenate([r_min, np.zeros(n_enc)])
    ub_lp = np.concatenate([s_ub, np.full(n_enc, np.inf)])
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

    return (
        int(np.sum(fcfs_tats > 120.0 + 1e-9)),
        n_zw,
        n_relaxed_br,
        n_posthoc_br,
        float(np.mean(relaxed_tats)),
        float(np.mean(posthoc_tats)),
        lp_mean_tat,
    )


def circular_mbb_ci(diff_arr: np.ndarray, block_len: int = 7, n_boot: int = 10000, seed: int = 202612):
    arr = np.asarray(diff_arr, dtype=float)
    n = len(arr)
    if n == 0 or np.allclose(arr, 0.0):
        return (0.0, 0.0)
    rng = np.random.default_rng(seed + block_len * 97)
    n_blocks = int(np.ceil(n / block_len))
    starts = rng.integers(0, n, size=(n_boot, n_blocks))
    offs = np.arange(block_len)[None, None, :]
    idx = (starts[:, :, None] + offs) % n
    idx = idx.reshape(n_boot, -1)[:, :n]
    means = arr[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return (float(lo), float(hi))


class StrictlyCausalPostanalyticPredictor:
    """
    Strictly causal Ridge + quintile-stratified empirical residual predictor.
    ZERO intraday end-of-day look-ahead:
      - Completion hour bin (known at t4_last)
      - Day of week (known at 00:00)
      - Cumulative encounters arrived up to t4_last (known at t4_last!)
      - Prior-day encounter volume (known at 00:00!)
      - Panel size |J_i| and section indicators (known at collection T2)
    """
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
        X = self._design(
            sub["t4_last"].values, sub["dow"].values,
            sub["cum_vol_at_t4"].values, sub["prev_day_vol"].values,
            sub["n_jobs"].values, g_mat
        )
        y = sub["obs_lag"].values.astype(float)
        reg = np.eye(X.shape[1]) * self.l2_reg
        reg[0, 0] = 0.0
        self.beta = np.linalg.solve(X.T @ X + reg, X.T @ y)
        y_hat = np.clip(X @ self.beta, 1.0, 180.0)
        res = y - y_hat
        self.bin_edges = np.quantile(y_hat, np.linspace(0.0, 1.0, self.n_bins + 1))
        self.bin_edges[0] = -1e9
        self.bin_edges[-1] = 1e9
        b_idx = np.digitize(y_hat, self.bin_edges[1:-1])
        for b in range(self.n_bins):
            mask = (b_idx == b)
            self.bin_residuals[b] = res[mask] if np.sum(mask) >= 20 else res
        return self

    def predict_mean(self, cmax_min, dow_arr, cum_vol_arr, prev_vol_arr, njobs_arr, g_mat):
        X = self._design(cmax_min, dow_arr, cum_vol_arr, prev_vol_arr, njobs_arr, g_mat)
        return np.clip(X @ self.beta, 1.0, 180.0)

    def sample_predictive(self, cmax_min, dow_arr, cum_vol_arr, prev_vol_arr, njobs_arr, g_mat, u_unif, err_scale=1.0, bias_shift=0.0):
        y_hat = self.predict_mean(cmax_min, dow_arr, cum_vol_arr, prev_vol_arr, njobs_arr, g_mat)
        b_idx = np.digitize(y_hat, self.bin_edges[1:-1])
        out = np.empty(len(y_hat), dtype=float)
        for b in range(self.n_bins):
            mask = (b_idx == b)
            if np.any(mask):
                rp = self.bin_residuals[b]
                picks = np.clip((u_unif[mask] * len(rp)).astype(int), 0, len(rp) - 1)
                out[mask] = np.clip(y_hat[mask] + bias_shift + err_scale * rp[picks], 1.0, 180.0)
        return out


def trace_day_detailed(day: DayWorkload, cfg: SimConfig, policy: str, w=None, use_normalized=True, use_synergy=True, use_quadratic_aging=True):
    """
    Instrumented replica of simulate_day() returning:
      - job_start, job_end, job_machine, enc_cmax, enc_val_start, enc_val_end, enc_tat
      - loader_events (list of (t_start, t_end, batch_size))
      - dispatch_decisions (list of (t, g, n_waiting, picked_job, fcfs_job, diff_from_fcfs))
      - feasibility checks for Eqs. (3)-(9)
    """
    n_jobs, n_enc = day.n_jobs, day.n_encounters
    prep_lags, lag_mult, cad_mult, cad_epochs = cfg.prep_lags, cfg.lag_mult, cfg.cadence_mult, cfg.cadence_epochs
    real_durs_list = day.job_real_dur.tolist()
    job_enc, job_grp, job_t2, job_pred = day.job_enc.tolist(), day.job_group.tolist(), day.job_t2.tolist(), day.job_pred_dur.tolist()
    enc_first_t2, enc_job_counts, enc_res_lag = day.enc_first_t2.tolist(), day.enc_job_counts.tolist(), day.enc_res_lag.tolist()

    active_m_indices = get_active_analyzers_for_date(day.order_date, cfg.outage_advia1650)
    group_analyzers = [[] for _ in range(5)]
    for m_idx in active_m_indices:
        group_analyzers[ANALYZER_SPECS[m_idx]["group"]].append(m_idx)

    n_all_m = len(ANALYZER_SPECS)
    onboard_finishes = [[] for _ in range(n_all_m)]
    next_launch_ready = [0.0] * n_all_m
    batch_busy = [False] * n_all_m
    m_jobs_count = [0] * n_all_m
    loader_heap = [0.0] * max(1, cfg.cap_loaders)
    heapq.heapify(loader_heap)
    load_dur = cfg.load_service_min
    waiting_jobs = [[] for _ in range(5)]
    pending_wakeup = [1e18] * 5
    enc_rem = day.enc_job_counts.tolist()
    enc_pred_lists = [[] for _ in range(n_enc)]
    enc_max_pred_rem = [0.0] * n_enc
    job_rho = [0.0] * n_jobs
    job_start = np.zeros(n_jobs, dtype=float)
    job_end = np.zeros(n_jobs, dtype=float)
    job_mach = np.full(n_jobs, -1, dtype=int)
    enc_cmax = np.zeros(n_enc, dtype=float)
    enc_vstart = np.zeros(n_enc, dtype=float)
    enc_vend = np.zeros(n_enc, dtype=float)
    enc_tats = np.zeros(n_enc, dtype=float)
    loader_intervals = []
    val_intervals = []
    decisions = []  # (g, n_wait, picked_j, fcfs_j, picked_enc_njobs)
    max_onboard = [0] * n_all_m
    max_batch = 0

    ev_heap = []
    for j in range(n_jobs):
        g, e, p_hat = job_grp[j], job_enc[j], job_pred[j]
        enc_pred_lists[e].append(p_hat)
        if p_hat > enc_max_pred_rem[e]:
            enc_max_pred_rem[e] = p_hat
        rho = job_t2[j] + prep_lags[g] * lag_mult
        job_rho[j] = rho
        ev_heap.append((rho, EVT_JOB_READY, j, g))
    heapq.heapify(ev_heap)

    val_heap = [0.0] * max(1, cfg.cap_validators)
    heapq.heapify(val_heap)
    q_val = cfg.val_service_min

    def pick_best(g, t):
        q_list = waiting_jobs[g]
        nq = len(q_list)
        if nq == 1:
            return q_list.pop(0)
        fcfs_i = min(range(nq), key=lambda k: job_rho[q_list[k]])
        fcfs_j = q_list[fcfs_i]
        if policy == "FCFS":
            best_i = fcfs_i
        else:
            best_i, best_sc = 0, -1e18
            for k in range(nq):
                j = q_list[k]
                e = job_enc[j]
                sc = _score_job(policy, w, j, t, job_rho[j], job_pred[j], enc_first_t2[e],
                                enc_job_counts[e], enc_rem[e], enc_max_pred_rem[e],
                                use_normalized, use_synergy, use_quadratic_aging)
                if sc > best_sc:
                    best_sc, best_i = sc, k
        picked_j = q_list.pop(best_i)
        decisions.append((g, nq, picked_j, fcfs_j, enc_job_counts[job_enc[picked_j]]))
        return picked_j

    def select_analyzer(g, t):
        best_m, best_work = None, 1e18
        for m_idx in group_analyzers[g]:
            spec = ANALYZER_SPECS[m_idx]
            if spec["mode"] == "batch":
                if not batch_busy[m_idx] and next_launch_ready[m_idx] <= t + 1e-9:
                    work = m_jobs_count[m_idx] * 0.001
                    if work < best_work:
                        best_work, best_m = work, m_idx
            else:
                onb = onboard_finishes[m_idx]
                if len(onb) < spec["cap"] and next_launch_ready[m_idx] <= t + 1e-9:
                    score = sum(max(0.0, ft - t) for ft in onb) / max(1, spec["cap"]) + (m_jobs_count[m_idx] * 1e-4)
                    if score < best_work:
                        best_work, best_m = score, m_idx
        return best_m

    def schedule_wakeup(g, wt):
        if wt < pending_wakeup[g] - 1e-9:
            pending_wakeup[g] = wt
            heapq.heappush(ev_heap, (wt, EVT_TRY_ANALYZER, g, -1))

    def try_dispatch(g, t):
        nonlocal max_batch
        while waiting_jobs[g]:
            m_idx = select_analyzer(g, t)
            if m_idx is None:
                earliest_m_t = 1e18
                for c_idx in group_analyzers[g]:
                    spec = ANALYZER_SPECS[c_idx]
                    cand_t = next_launch_ready[c_idx]
                    if spec["mode"] == "seq" and len(onboard_finishes[c_idx]) >= spec["cap"]:
                        cand_t = max(cand_t, onboard_finishes[c_idx][0])
                    if spec["mode"] == "batch" and batch_busy[c_idx]:
                        continue
                    if cand_t < earliest_m_t and cand_t > t + 1e-9:
                        earliest_m_t = cand_t
                if earliest_m_t < 1e17:
                    schedule_wakeup(g, earliest_m_t)
                return
            if loader_heap[0] > t + 1e-9:
                schedule_wakeup(g, loader_heap[0])
                return
            heapq.heapreplace(loader_heap, t + load_dur)
            spec = ANALYZER_SPECS[m_idx]
            if spec["mode"] == "batch":
                admitted = [pick_best(g, t) for _ in range(min(len(waiting_jobs[g]), spec["cap"]))]
                loader_intervals.append((t, t + load_dur, len(admitted)))
                if len(admitted) > max_batch:
                    max_batch = len(admitted)
                batch_busy[m_idx] = True
                start_t = t + load_dur
                max_fin = start_t
                for j in admitted:
                    job_start[j] = start_t
                    job_mach[j] = m_idx
                    c_j = start_t + real_durs_list[j]
                    job_end[j] = c_j
                    if c_j > max_fin:
                        max_fin = c_j
                    m_jobs_count[m_idx] += 1
                    heapq.heappush(ev_heap, (c_j, EVT_JOB_DONE_SEQ, j, -1))
                next_launch_ready[m_idx] = max_fin + cad_epochs[str(g)][_diurnal_epoch(t)] * cad_mult
                heapq.heappush(ev_heap, (max_fin, EVT_BATCH_DONE, g, m_idx))
            else:
                j = pick_best(g, t)
                loader_intervals.append((t, t + load_dur, 1))
                start_t = t + load_dur
                job_start[j] = start_t
                job_mach[j] = m_idx
                c_j = start_t + real_durs_list[j]
                job_end[j] = c_j
                heapq.heappush(onboard_finishes[m_idx], c_j)
                if len(onboard_finishes[m_idx]) > max_onboard[m_idx]:
                    max_onboard[m_idx] = len(onboard_finishes[m_idx])
                m_jobs_count[m_idx] += 1
                next_launch_ready[m_idx] = t + cad_epochs[str(g)][_diurnal_epoch(t)] * cad_mult
                heapq.heappush(ev_heap, (c_j, EVT_JOB_DONE_SEQ, j, m_idx))

    while ev_heap:
        t, etype, arg1, arg2 = heapq.heappop(ev_heap)
        if etype == EVT_JOB_READY:
            waiting_jobs[arg2].append(arg1)
            try_dispatch(arg2, t)
        elif etype == EVT_TRY_ANALYZER:
            if t >= pending_wakeup[arg1] - 1e-9:
                pending_wakeup[arg1] = 1e18
            try_dispatch(arg1, t)
        elif etype == EVT_JOB_DONE_SEQ:
            j, m_idx = arg1, arg2
            if m_idx >= 0 and onboard_finishes[m_idx]:
                heapq.heappop(onboard_finishes[m_idx])
                g_m = ANALYZER_SPECS[m_idx]["group"]
                if waiting_jobs[g_m]:
                    try_dispatch(g_m, t)
            e = job_enc[j]
            enc_rem[e] -= 1
            if enc_rem[e] > 0:
                plist = enc_pred_lists[e]
                try:
                    plist.remove(float(job_pred[j]))
                except ValueError:
                    pass
                enc_max_pred_rem[e] = max(plist) if plist else 0.0
            else:
                enc_max_pred_rem[e] = 0.0
                enc_cmax[e] = t
                ve = val_heap[0]
                vs = t if t >= ve else ve
                vend = vs + q_val
                heapq.heapreplace(val_heap, vend)
                enc_vstart[e] = vs
                enc_vend[e] = vend
                val_intervals.append((vs, vend))
                enc_tats[e] = max(5.0, vend + enc_res_lag[e] * lag_mult - enc_first_t2[e])
        elif etype == EVT_BATCH_DONE:
            batch_busy[arg2] = False
            if waiting_jobs[arg1]:
                try_dispatch(arg1, t)

    # Check peak concurrent loaders (event-level vs tube-level) & validators
    def peak_conc(ivs, weighted=False):
        if not ivs:
            return 0
        ev = []
        for row in ivs:
            s, e = row[0], row[1]
            wt = row[2] if weighted else 1
            ev.append((s, +wt))
            ev.append((e - 1e-12, -wt))
        ev.sort(key=lambda x: (x[0], x[1]))
        cur, pk = 0, 0
        for _, d in ev:
            cur += d
            if cur > pk:
                pk = cur
        return pk

    # Check Eq. (3) assignment/section compatibility, Eq. (5) sequential cadence, Eq. (6) onboard cap, Eq. (8) Fork/Join
    assign_viol = int(np.sum(job_mach < 0))
    for j_i in range(n_jobs):
        if job_mach[j_i] >= 0 and ANALYZER_SPECS[job_mach[j_i]]["group"] != job_grp[j_i]:
            assign_viol += 1
    fj_viol = int(np.sum(enc_vstart < enc_cmax - 1e-9))
    cad_viol = 0
    onb_viol = 0
    for m_idx, spec in enumerate(ANALYZER_SPECS):
        if spec["mode"] == "seq":
            if max_onboard[m_idx] > spec["cap"]:
                onb_viol += 1
            js_m = np.where(job_mach == m_idx)[0]
            if len(js_m) > 1:
                ts = np.sort(job_start[js_m] - load_dur)
                g_m = spec["group"]
                for k_i in range(len(ts) - 1):
                    cad_req = cad_epochs[str(g_m)][_diurnal_epoch(ts[k_i])] * cad_mult
                    if ts[k_i + 1] - ts[k_i] < cad_req - 1e-6:
                        cad_viol += 1

    return {
        "job_rho": np.array(job_rho),
        "job_start": job_start,
        "job_end": job_end,
        "job_mach": job_mach,
        "enc_cmax": enc_cmax,
        "enc_vstart": enc_vstart,
        "enc_vend": enc_vend,
        "enc_tats": enc_tats,
        "decisions": decisions,
        "peak_loaders_batch": peak_conc(loader_intervals, weighted=False),
        "peak_loaders_tubes": peak_conc(loader_intervals, weighted=True),
        "peak_validators": peak_conc(val_intervals, weighted=False),
        "max_batch": max_batch,
        "max_onboard": {ANALYZER_SPECS[i]["name"]: max_onboard[i] for i in active_m_indices if ANALYZER_SPECS[i]["mode"] == "seq"},
        "min_readiness_slack": float(np.min(job_start - np.array(job_rho) - load_dur)) if n_jobs else 0.0,
        "assign_viol": assign_viol,
        "cad_viol": cad_viol,
        "onb_viol": onb_viol,
        "fj_viol": fj_viol,
    }


def main():
    parser = argparse.ArgumentParser(description="Run unified JMIR V7.1 strictly causal, 30-draw, T3, MILP/LP, and 6-seed audits.")
    parser.add_argument("--out-json", default=DEFAULT_OUT_JSON, help="Output JSON path (default: outputs/v7_strictly_causal_and_reliability_audits.json)")
    args = parser.parse_args()
    out_json_path = args.out_json

    t0 = time.time()
    out = {}

    cal_p = os.path.join(BASE_DIR, "outputs", "calibrated_params.json")
    wt_p = os.path.join(BASE_DIR, "outputs", "learned_weights.json")
    if not (os.path.exists(cal_p) and os.path.exists(wt_p)):
        raise FileNotFoundError(
            f"Missing calibrated_params.json or learned_weights.json in {os.path.join(BASE_DIR, 'outputs')}. "
            "Run algorithm/run_all_from_scratch.py first."
        )
    calib = json.load(open(cal_p, "r", encoding="utf-8"))
    learned = json.load(open(wt_p, "r", encoding="utf-8"))

    raw_df, inhouse = calib_mod.load_filtered_inhouse_orders()
    ws = calib_mod.build_daily_workloads(inhouse, calib, t4t5_cap=180.0)
    cfg_w1 = SimConfig(calib["prep_lags"], calib["cadence_epochs"], calib["val_service_min"], cadence_mult=calib["wave1_cadence_mult"], routing="lwr")
    cfg_w2 = SimConfig(calib["prep_lags"], calib["cadence_epochs"], calib["val_service_min"], cadence_mult=calib["wave2_cadence_mult"], routing="lwr")
    w1_mem = np.array(learned["Memetic_DT_GA"]["w1_median_seed_vec"], dtype=float)
    w2_mem = np.array(learned["Memetic_DT_GA"]["w2_median_seed_vec"], dtype=float)

    all_dates = sorted(ws.keys())
    days_jf = [ws[d] for d in all_dates if ws[d].year_month <= "2026-02"]
    days_ma = [ws[d] for d in all_dates if ws[d].year_month in ("2026-03", "2026-04")]
    days_may = [ws[d] for d in all_dates if ws[d].year_month == "2026-05"]
    days_jun = [ws[d] for d in all_dates if ws[d].year_month == "2026-06"]
    days_jo = [ws[d] for d in all_dates if ws[d].year_month >= "2026-07"]

    # =========================================================================
    # POINT 4: Exact 2-Encounter Fork-Join Counterexample Verification
    # =========================================================================
    # A=(A1=125, A2), B=(B1), swap slots finishing at 110 and 120, val=1m
    s1_jobs = [125, 110, 120]
    s2_jobs = [125, 120, 110]
    s1_enc = [max(125, 110) + 1, 120 + 1]  # [126, 121] -> mean 123.5, 2 breaches
    s2_enc = [max(125, 120) + 1, 110 + 1]  # [126, 111] -> mean 118.5, 1 breach
    out["point4_counterexample"] = {
        "job_sum_both": sum(s1_jobs),
        "sched1_enc_tats": s1_enc, "sched1_mean": float(np.mean(s1_enc)), "sched1_breaches": sum(x > 120 for x in s1_enc),
        "sched2_enc_tats": s2_enc, "sched2_mean": float(np.mean(s2_enc)), "sched2_breaches": sum(x > 120 for x in s2_enc),
    }

    # =========================================================================
    # POINT 6: Feasibility Audit of Eqs. (3)-(9) on Decoded Schedules
    # =========================================================================
    print("[1/8] Auditing Point 6 (Eqs. 3-9 feasibility & loader batch vs tube count)...")
    p6_may_fcfs = [trace_day_detailed(d, cfg_w1, "FCFS") for d in days_may]
    p6_may_mem = [trace_day_detailed(d, cfg_w1, "MEMETIC", w=w1_mem) for d in days_may]
    p6_jo_fcfs = [trace_day_detailed(d, cfg_w2, "FCFS") for d in days_jo]
    p6_jo_mem = [trace_day_detailed(d, cfg_w2, "MEMETIC", w=w2_mem) for d in days_jo]

    def agg_p6(tr_list):
        return {
            "max_peak_loaders_batch": max(r["peak_loaders_batch"] for r in tr_list),
            "max_peak_loaders_tubes": max(r["peak_loaders_tubes"] for r in tr_list),
            "days_loaders_tubes_gt8": sum(r["peak_loaders_tubes"] > 8 for r in tr_list),
            "max_peak_validators": max(r["peak_validators"] for r in tr_list),
            "max_coag_batch": max(r["max_batch"] for r in tr_list),
            "min_readiness_slack": min(r["min_readiness_slack"] for r in tr_list),
            "assign_viol": sum(r["assign_viol"] for r in tr_list),
            "cad_viol": sum(r["cad_viol"] for r in tr_list),
            "onb_viol": sum(r["onb_viol"] for r in tr_list),
            "fj_viol": sum(r["fj_viol"] for r in tr_list),
            "val_wait_encounters": int(sum(int(np.sum((r["enc_vstart"] - r["enc_cmax"]) > 1e-9)) for r in tr_list)),
            "val_wait_max_min": round(float(max(float(np.max(r["enc_vstart"] - r["enc_cmax"])) for r in tr_list)), 3),
            "uriscan_super_peak": max(r["max_onboard"].get("Uriscan_Super", 0) for r in tr_list),
            "urinalysis_peak": max(r["max_onboard"].get("Urinalysis", 0) for r in tr_list),
            "all_eq3_to_9_batch_loader_ok": bool(
                max(r["peak_loaders_batch"] for r in tr_list) <= 8
                and max(r["peak_validators"] for r in tr_list) <= 5
                and max(r["max_batch"] for r in tr_list) <= 25
                and min(r["min_readiness_slack"] for r in tr_list) >= -1e-9
                and sum(r["assign_viol"] + r["cad_viol"] + r["onb_viol"] + r["fj_viol"] for r in tr_list) == 0
            ),
        }

    # Audit ALL 11 policies across all 154 test days for Eqs. (3)-(9)
    all11_feas_specs = [
        ("FCFS", "FCFS", None, None, True),
        ("SPT", "SPT", None, None, True),
        ("EDD", "EDD", None, None, True),
        ("LST", "LST", None, None, True),
        ("HRRN", "HRRN", None, None, True),
        ("Completion Heuristic", "COMPLETION", None, None, True),
        ("Standard Linear DT-GA", "STD_LINEAR", np.array(learned["Standard_Linear_DT_GA"]["w1_median_seed_vec"]), np.array(learned["Standard_Linear_DT_GA"]["w2_median_seed_vec"]), False),
        ("Differential Evolution", "MEMETIC", np.array(learned["Differential_Evolution"]["w1_median_seed_vec"]), np.array(learned["Differential_Evolution"]["w2_median_seed_vec"]), True),
        ("Random Search", "MEMETIC", np.array(learned["Random_Search"]["w1_median_seed_vec"]), np.array(learned["Random_Search"]["w2_median_seed_vec"]), True),
        ("Memetic DT-GA (No-Var)", "MEMETIC", np.array(learned["Memetic_DT_GA_NoVar"]["w1_median_seed_vec"]), np.array(learned["Memetic_DT_GA_NoVar"]["w2_median_seed_vec"]), True),
        ("Memetic DT-GA (Primary)", "MEMETIC", w1_mem, w2_mem, True),
    ]
    feas_all11 = {}
    for pn_f, pm_f, w1_f, w2_f, un_f in all11_feas_specs:
        if pn_f == "FCFS":
            tm_f, tj_f = p6_may_fcfs, p6_jo_fcfs
        elif pn_f == "Memetic DT-GA (Primary)":
            tm_f, tj_f = p6_may_mem, p6_jo_mem
        else:
            tm_f = [trace_day_detailed(d, cfg_w1, pm_f, w=w1_f, use_normalized=un_f) for d in days_may]
            tj_f = [trace_day_detailed(d, cfg_w2, pm_f, w=w2_f, use_normalized=un_f) for d in days_jo]
        feas_all11[pn_f] = {"may": agg_p6(tm_f), "juloct": agg_p6(tj_f)}

    out["point6_feasibility"] = {
        "may_fcfs": agg_p6(p6_may_fcfs),
        "may_memetic": agg_p6(p6_may_mem),
        "jo_fcfs": agg_p6(p6_jo_fcfs),
        "jo_memetic": agg_p6(p6_jo_mem),
        "all_11_policies_154d": feas_all11,
    }

    # =========================================================================
    # POINT 7: Trace EXACT 4/123 Jul-Oct Days Where Wave-2 Memetic != FCFS
    # =========================================================================
    print("[2/8] Auditing Point 7 (Exact trace of 4/123 differing Jul-Oct days)...")
    diff_days_trace = []
    for d, tf, tm in zip(days_jo, p6_jo_fcfs, p6_jo_mem):
        enc_diff = tm["enc_tats"] - tf["enc_tats"]
        if np.max(np.abs(enc_diff)) > 1e-6:
            # Find which jobs had different start times and check encounter T2 spread
            j_diff = np.where(np.abs(tm["job_start"] - tf["job_start"]) > 1e-6)[0]
            enc_with_multi_t2 = []
            for e in range(d.n_encounters):
                j_of_e = np.where(d.job_enc == e)[0]
                t2s = d.job_t2[j_of_e]
                if len(t2s) > 1 and (np.max(t2s) - np.min(t2s)) > 1e-6:
                    enc_with_multi_t2.append({
                        "enc_idx": int(e), "n_jobs": int(len(j_of_e)),
                        "t2_min": float(np.min(t2s)), "t2_max": float(np.max(t2s)),
                        "t2_span_min": float(np.max(t2s) - np.min(t2s)),
                    })
            # Check involved encounters in j_diff
            involved_e = sorted(set(int(d.job_enc[j]) for j in j_diff))
            inv_has_multi_t2 = sum(
                1 for e in involved_e
                if (np.max(d.job_t2[d.job_enc == e]) - np.min(d.job_t2[d.job_enc == e])) > 1e-6
            )
            # Check tie-break / section / queue wait
            diff_dec = [dec for dec in tm["decisions"] if dec[2] != dec[3]]
            diff_days_trace.append({
                "date": d.order_date,
                "n_enc_changed": int(np.sum(np.abs(enc_diff) > 1e-6)),
                "n_jobs_reordered": int(len(j_diff)),
                "n_diff_decisions": int(len(diff_dec)),
                "sections_involved": sorted(set(GROUP_NAMES[int(d.job_group[j])] for j in j_diff)),
                "breach_delta": int(np.sum(tm["enc_tats"] > 120) - np.sum(tf["enc_tats"] > 120)),
                "mean_tat_delta": float(np.mean(enc_diff)),
                "max_abs_enc_diff_min": float(np.max(np.abs(enc_diff))),
                "encounters_with_multi_t2_on_day": len(enc_with_multi_t2),
                "reordered_encounters_with_multi_t2": int(inv_has_multi_t2),
                "sample_multi_t2": enc_with_multi_t2[:3],
                "first_diff_decision_details": [
                    {
                        "section": GROUP_NAMES[dec[0]],
                        "picked_j_t2": float(d.job_t2[dec[2]]),
                        "picked_enc_first_t2": float(d.enc_first_t2[d.job_enc[dec[2]]]),
                        "fcfs_j_t2": float(d.job_t2[dec[3]]),
                        "fcfs_enc_first_t2": float(d.enc_first_t2[d.job_enc[dec[3]]]),
                    }
                    for dec in diff_dec[:2]
                ],
            })
    out["point7_wave2_4days_trace"] = {
        "w2_mem_vec": [round(float(x), 4) for x in w2_mem],
        "n_days_differing": len(diff_days_trace),
        "days": diff_days_trace,
    }

    # =========================================================================
    # POINT 8: Table 2 Coagulation T3, Missing-T3 by Section, 157,558 vs 157,758, Table 3 -9.19 vs -9.54
    # =========================================================================
    print("[3/8] Auditing Point 8 (T3 missingness by section, Table 2 Coag, 157558 vs 157758, Table 3 bias)...")
    # 8a: Missing T3, duration estimation & uncertainty by section
    t3_stats = {}
    inhouse_t3_raw = inhouse["T3_Min"]
    inhouse_t4_raw = inhouse["T4_Min"]
    inhouse_t2_raw = inhouse["T2_Min"]
    for g_id, g_name in enumerate(GROUP_NAMES):
        sub = inhouse[inhouse["GroupID"] == g_id]
        n_tot = len(sub)
        has_t3 = sub["T3_Min"].notna()
        d23 = sub["T3_Min"] - sub["T2_Min"]
        d34 = sub["T4_Min"] - sub["T3_Min"]
        d24 = sub["T4_Min"] - sub["T2_Min"]
        valid_34 = has_t3 & (d34 >= 1.5) & (d34 <= 120.0)
        pool = np.array(calib["t3t4_pools"][str(g_id)], dtype=float)
        # Also check devices in this group
        dev_t3 = {}
        for did, dgrp in sub.groupby("Device_ID", dropna=False):
            dev_t3[str(int(did)) if pd.notna(did) else "NA"] = {
                "n": int(len(dgrp)),
                "has_t3_n": int(dgrp["T3_Min"].notna().sum()),
                "has_t3_pct": round(100.0 * float(dgrp["T3_Min"].notna().mean()), 2),
            }
        t3_stats[g_name] = {
            "n_jobs": int(n_tot),
            "has_t3_n": int(has_t3.sum()),
            "missing_t3_n": int((~has_t3).sum()),
            "missing_t3_pct": round(100.0 * float((~has_t3).mean()), 2),
            "valid_t3t4_1p5_120_n": int(valid_34.sum()),
            "valid_t3t4_pct": round(100.0 * float(valid_34.mean()), 2),
            "obs_t3t4_median": round(float(d34[valid_34].median()), 2) if valid_34.any() else None,
            "obs_t3t4_iqr": [round(float(d34[valid_34].quantile(0.25)), 2), round(float(d34[valid_34].quantile(0.75)), 2)] if valid_34.any() else None,
            "obs_t3t4_sd": round(float(d34[valid_34].std()), 2) if valid_34.any() else None,
            "pool_median": round(float(np.median(pool)), 2),
            "pool_iqr": [round(float(np.quantile(pool, 0.25)), 2), round(float(np.quantile(pool, 0.75)), 2)],
            "pool_sd": round(float(np.std(pool)), 2),
            "obs_t2t4_median": round(float(d24.median()), 2),
            "obs_t2t4_iqr": [round(float(d24.quantile(0.25)), 2), round(float(d24.quantile(0.75)), 2)],
            "devices": dev_t3,
        }

    # Check Table 2 Coagulation example (7:58:49 AM = 478.817 min, end 8:52:01 AM = 532.017 min, 5 jobs)
    cand_t2 = inhouse[(np.abs(inhouse["T2_Min"] - (7 * 60 + 58 + 49 / 60)) < 0.05)]
    cand_enc_summary = []
    for (od, ek), gdf in cand_t2.groupby(["OrderDate", "EncounterKey"]):
        if len(gdf) == 5 and (gdf["ResourceGroup"] == "Coagulation").any():
            rows_ex = []
            for _, r in gdf.iterrows():
                rows_ex.append({
                    "ResourceGroup": r["ResourceGroup"],
                    "Device_ID": int(r["Device_ID"]) if pd.notna(r["Device_ID"]) else None,
                    "T2_Min": round(float(r["T2_Min"]), 3),
                    "T3_Min": round(float(r["T3_Min"]), 3) if pd.notna(r["T3_Min"]) else None,
                    "T4_Min": round(float(r["T4_Min"]), 3),
                    "T5_Raw_Min": round(float(r["T5_Raw_Min"]), 3) if pd.notna(r["T5_Raw_Min"]) else None,
                })
            cand_enc_summary.append({"OrderDate": od, "n_jobs": len(gdf), "rows": rows_ex})

    # 8b: 157,558 vs 157,758 bidirectional count reconciliation
    bidir_devs = {6, 18, 21, 15, 17, 14}
    sub_all_t3 = inhouse[inhouse["T3_Min"].notna()]
    sub_bidir_t3 = inhouse[inhouse["Device_ID"].isin(bidir_devs) & inhouse["T3_Min"].notna()]
    d23_all = sub_all_t3["T3_Min"] - sub_all_t3["T2_Min"]
    d34_all = sub_all_t3["T4_Min"] - sub_all_t3["T3_Min"]
    d23_bi = sub_bidir_t3["T3_Min"] - sub_bidir_t3["T2_Min"]
    d34_bi = sub_bidir_t3["T4_Min"] - sub_bidir_t3["T3_Min"]
    denom_audit = {
        "inhouse_total_jobs": int(len(inhouse)),
        "all_has_t3_notna": int(len(sub_all_t3)),
        "all_t3_gt_t2_and_t4_gt_t3": int(((d23_all > 0) & (d34_all > 0)).sum()),
        "all_t3_ge_t2_and_t4_gt_t3": int(((d23_all >= 0) & (d34_all > 0)).sum()),
        "all_t3_ge_t2": int((d23_all >= 0).sum()),
        "all_t3_gt_t2": int((d23_all > 0).sum()),
        "all_t4_gt_t3": int((d34_all > 0).sum()),
        "bidir_devs_has_t3_notna": int(len(sub_bidir_t3)),
        "bidir_devs_t4_gt_t3": int((d34_bi > 0).sum()),
        "bidir_devs_t3_gt_t2": int((d23_bi > 0).sum()),
        "bidir_devs_t3_ge_t2": int((d23_bi >= 0).sum()),
        "bidir_devs_t3_gt_t2_and_t4_gt_t3": int(((d23_bi > 0) & (d34_bi > 0)).sum()),
        "bidir_devs_t3_ge_t2_and_t4_gt_t3": int(((d23_bi >= 0) & (d34_bi > 0)).sum()),
        "bidir_devs_t3t4_1p5_120": int(((d34_bi >= 1.5) & (d34_bi <= 120.0)).sum()),
        "all_t3t4_1p5_120": int(((d34_all >= 1.5) & (d34_all <= 120.0)).sum()),
        "all_t2t3_0_to_360": int(((d23_all >= 0) & (d23_all <= 360)).sum()),
        "all_t2t3_gt0_le360": int(((d23_all > 0) & (d23_all <= 360)).sum()),
        "non_bidir_with_t3": int(inhouse[~inhouse["Device_ID"].isin(bidir_devs) & inhouse["T3_Min"].notna()].shape[0]),
        "non_bidir_with_t3_by_group": inhouse[~inhouse["Device_ID"].isin(bidir_devs) & inhouse["T3_Min"].notna()]["ResourceGroup"].value_counts().to_dict(),
    }

    # 8c: Reconcile Jul-Oct calibration-lag daily bias (-9.19 vs -9.54)
    # Build calibration-period lag pools (Jan-Feb for Wave 1, June for Wave 2)
    enc_obs = inhouse.groupby(["OrderDate", "YearMonth", "EncounterKey"], sort=False).agg(
        t2_min=("T2_Min", "min"), t4_max=("T4_Min", "max"), t5_max=("T5_Raw_Min", "max")
    ).reset_index()
    enc_obs["raw_res"] = enc_obs["t5_max"] - enc_obs["t4_max"]
    enc_obs["valid_t5"] = enc_obs["t5_max"].notna() & ((enc_obs["t5_max"] - enc_obs["t2_min"]) >= 5.0) & ((enc_obs["t5_max"] - enc_obs["t2_min"]) <= 600.0)
    enc_obs["obs_tat_cap"] = np.where(enc_obs["valid_t5"], (enc_obs["t4_max"] - enc_obs["t2_min"]) + np.clip(enc_obs["raw_res"], 0.0, 180.0), np.nan)

    pool_w1_cal = np.clip(enc_obs[(enc_obs["YearMonth"] <= "2026-02") & enc_obs["t5_max"].notna()]["raw_res"].values, 0.0, 180.0)
    pool_w2_cal = np.clip(enc_obs[(enc_obs["YearMonth"] == "2026-06") & enc_obs["t5_max"].notna()]["raw_res"].values, 0.0, 180.0)
    pool_jf_saved = np.array(calib["res_lag_sample"], dtype=float)

    def make_cal_lag_day(d: DayWorkload, pool_arr: np.ndarray, salt: int = 0xCAFE01):
        sb = (zlib.crc32(d.order_date.encode("utf-8")) ^ salt) & 0xFFFFFFFF
        rng = np.random.default_rng(sb)
        draws = pool_arr[rng.integers(0, len(pool_arr), size=d.n_encounters)]
        res = np.maximum(0.0, draws - 1.0)
        return DayWorkload(d.order_date, d.year_month, d.n_jobs, d.n_encounters, d.job_enc, d.job_group, d.job_t2,
                           d.job_pred_dur, d.job_real_dur, d.enc_first_t2, d.enc_job_counts, res,
                           d.obs_tat_cap180, d.obs_tat_uncap)

    # Check exact daily bias using June pool vs Jan-Feb pool on Jul-Oct (valid-T5 days)
    jo_cal_jun_diffs, jo_cal_jf_diffs = [], []
    jo_cal_jun_all, jo_cal_jf_all = [], []
    for d in days_jo:
        obs_m = float(np.mean(d.obs_tat_cap180))
        sim_jun = simulate_day(make_cal_lag_day(d, pool_w2_cal, 0xCAFE02), cfg_w2, "FCFS")
        sim_jf = simulate_day(make_cal_lag_day(d, pool_jf_saved, 0xCAFE02), cfg_w2, "FCFS")
        jo_cal_jun_diffs.append(sim_jun.mean_tat - obs_m)
        jo_cal_jf_diffs.append(sim_jf.mean_tat - obs_m)
        jo_cal_jun_all.append(sim_jun.tats)
        jo_cal_jf_all.append(sim_jf.tats)

    out["point8_consistency"] = {
        "t3_by_section": t3_stats,
        "table2_example_candidates": cand_enc_summary,
        "bidirectional_denominators": denom_audit,
        "juloct_cal_lag_reconciliation": {
            "june_pool_daily_bias": round(float(np.mean(jo_cal_jun_diffs)), 2),
            "june_pool_daily_mae": round(float(np.mean(np.abs(jo_cal_jun_diffs))), 2),
            "june_pool_pooled_mean": round(float(np.mean(np.concatenate(jo_cal_jun_all))), 2),
            "june_pool_pooled_sla": round(100.0 * float(np.mean(np.concatenate(jo_cal_jun_all) > 120.0)), 2),
            "janfeb_pool_daily_bias": round(float(np.mean(jo_cal_jf_diffs)), 2),
            "janfeb_pool_daily_mae": round(float(np.mean(np.abs(jo_cal_jf_diffs))), 2),
            "janfeb_pool_pooled_mean": round(float(np.mean(np.concatenate(jo_cal_jf_all))), 2),
            "janfeb_pool_pooled_sla": round(100.0 * float(np.mean(np.concatenate(jo_cal_jf_all) > 120.0)), 2),
        },
    }

    # =========================================================================
    # POINT 9: Strictly Causal Postanalytic Predictor & Strictly Causal Dynamic Calibration
    #          (ZERO intraday or same-day end-of-day look-ahead!)
    # =========================================================================
    print("[4/8] Auditing Point 9 (Strictly causal r_hat_i & strictly causal dynamic calibration)...")
    # Build daily volume history (strictly prior-day and 7-day trailing)
    day_order = sorted(ws.keys())
    day_nenc = {od: ws[od].n_encounters for od in day_order}
    day_njobs = {od: ws[od].n_jobs for od in day_order}
    day_imm = {od: int(np.sum(ws[od].job_group == 3)) for od in day_order}
    prev_vol = {}
    prev_jobs = {}
    prev_imm = {}
    trail7_jobs = {}
    trail7_imm = {}
    for idx_d, od in enumerate(day_order):
        if idx_d == 0:
            prev_vol[od] = day_nenc[od]
            prev_jobs[od] = day_njobs[od]
            prev_imm[od] = day_imm[od]
            trail7_jobs[od] = float(day_njobs[od])
            trail7_imm[od] = float(day_imm[od])
        else:
            p_od = day_order[idx_d - 1]
            prev_vol[od] = day_nenc[p_od]
            prev_jobs[od] = day_njobs[p_od]
            prev_imm[od] = day_imm[p_od]
            win = day_order[max(0, idx_d - 7):idx_d]
            trail7_jobs[od] = float(np.mean([day_njobs[x] for x in win]))
            trail7_imm[od] = float(np.mean([day_imm[x] for x in win]))

    # For each encounter on day d, compute cumulative encounters arrived up to t (first_t2 <= t)
    day_sorted_arrivals = {od: np.sort(ws[od].enc_first_t2) for od in day_order}

    enc_rows_sc = []
    for (od, ym, ek), grp in inhouse.groupby(["OrderDate", "YearMonth", "EncounterKey"], sort=False):
        t4l = float(grp["T4_Min"].max())
        t5l = float(grp["T5_Raw_Min"].max()) if grp["T5_Raw_Min"].notna().any() else np.nan
        gs = set(grp["GroupID"].values)
        arr_s = day_sorted_arrivals[od]
        cum_v = int(np.searchsorted(arr_s, t4l, side="right"))
        enc_rows_sc.append({
            "OrderDate": od, "YearMonth": ym, "t4_last": t4l,
            "obs_lag": float(np.clip(t5l - t4l, 0.0, 180.0)) if np.isfinite(t5l) else np.nan,
            "n_jobs": len(grp), "cum_vol_at_t4": cum_v, "prev_day_vol": prev_vol[od],
            "dow": pd.Timestamp(od).dayofweek,
            "g0": int(0 in gs), "g1": int(1 in gs), "g2": int(2 in gs), "g3": int(3 in gs), "g4": int(4 in gs),
        })
    df_enc_sc = pd.DataFrame(enc_rows_sc)
    sc_pred_w1 = StrictlyCausalPostanalyticPredictor().fit(df_enc_sc[df_enc_sc["YearMonth"] <= "2026-04"])
    sc_pred_w2 = StrictlyCausalPostanalyticPredictor().fit(df_enc_sc[df_enc_sc["YearMonth"] == "2026-06"])

    # Point MAE of strictly causal predictor on held-out May and Jul-Oct
    def eval_pred_mae(pred_m, sub_df):
        s = sub_df[sub_df["obs_lag"].notna()]
        gm = s[["g0", "g1", "g2", "g3", "g4"]].values.astype(float)
        yh = pred_m.predict_mean(s["t4_last"].values, s["dow"].values, s["cum_vol_at_t4"].values, s["prev_day_vol"].values, s["n_jobs"].values, gm)
        y = s["obs_lag"].values
        mae = float(np.mean(np.abs(y - yh)))
        # Quintile calibration error
        qs = np.quantile(yh, np.linspace(0, 1, 6))
        qs[0] -= 1; qs[-1] += 1
        qb = np.digitize(yh, qs[1:-1])
        q_err = float(np.mean([abs(np.mean(y[qb == b]) - np.mean(yh[qb == b])) for b in range(5) if np.any(qb == b)]))
        return round(mae, 2), round(q_err, 2)

    sc_mae_may, sc_qcal_may = eval_pred_mae(sc_pred_w1, df_enc_sc[df_enc_sc["YearMonth"] == "2026-05"])
    sc_mae_jo, sc_qcal_jo = eval_pred_mae(sc_pred_w2, df_enc_sc[df_enc_sc["YearMonth"] >= "2026-07"])

    # Build per-day encounter static features (dow, prev_day_vol, g_mat)
    day_gmat = {}
    for od, gdf in inhouse.groupby("OrderDate", sort=True):
        ec, uq = pd.factorize(gdf["EncounterKey"], sort=False)
        gm = np.zeros((len(uq), 5), dtype=float)
        for ij, gv in enumerate(gdf["GroupID"].values):
            gm[ec[ij], int(gv)] = 1.0
        day_gmat[od] = (np.full(len(uq), pd.Timestamp(od).dayofweek, dtype=int),
                        np.full(len(uq), float(prev_vol[od]), dtype=float), gm)

    # Strictly causal dynamic calibration (uses ONLY prior-day/7-day trailing load + DoW + active hardware!)
    obs_day_t2_t4 = {od: float((g.groupby("EncounterKey")["T4_Min"].max() - g.groupby("EncounterKey")["T2_Min"].min()).mean())
                     for od, g in inhouse.groupby("OrderDate", sort=True)}

    def sim_an_day(d, k):
        dz = DayWorkload(d.order_date, d.year_month, d.n_jobs, d.n_encounters, d.job_enc, d.job_group, d.job_t2, d.job_pred_dur,
                         d.job_real_dur, d.enc_first_t2, d.enc_job_counts, np.zeros_like(d.enc_res_lag), d.obs_tat_cap180, d.obs_tat_uncap)
        return simulate_day(dz, SimConfig(calib["prep_lags"], calib["cadence_epochs"], 0.0, cadence_mult=float(k)), "FCFS").mean_tat

    k_rows_sc = []
    for od in day_order:
        d = ws[od]
        rk = minimize_scalar(lambda k: (sim_an_day(d, k) - obs_day_t2_t4[od]) ** 2, bounds=(0.40, 1.40), method="bounded", options={"xatol": 1e-3}).x if d.year_month <= "2026-06" else 1.0
        act = [i for i in get_active_analyzers_for_date(od) if not (od < "2026-06-13" and ANALYZER_SPECS[i]["id"] == 23)]
        n_im = max(1, sum(1 for i in act if ANALYZER_SPECS[i]["group"] == 3))
        dow_d = pd.Timestamp(od).dayofweek
        k_rows_sc.append({
            "OrderDate": od, "YearMonth": d.year_month, "dow": dow_d,
            "prev_jobs": prev_jobs[od], "trail7_jobs": trail7_jobs[od],
            "trail7_imm_per_m": trail7_imm[od] / n_im,
            "is_mon": float(dow_d == 0), "is_wknd": float(dow_d >= 5),
            "has_e601_new": float(od >= "2026-03-24"), "has_coalab2": float(od >= "2026-06-13"),
            "ks": rk,
        })
    dfk_sc = pd.DataFrame(k_rows_sc)

    def X_k_sc(sub):
        pj = sub["prev_jobs"].values / 800.0
        tj = sub["trail7_jobs"].values / 800.0
        ti = sub["trail7_imm_per_m"].values / 100.0
        return np.column_stack([
            np.ones(len(sub)), pj, tj, ti,
            sub["is_mon"].values, sub["is_wknd"].values,
            sub["has_e601_new"].values, sub["has_coalab2"].values,
        ])

    def fit_k_sc(sub):
        X = X_k_sc(sub)
        y = np.log(sub["ks"].values)
        reg = np.eye(X.shape[1]) * 3.0
        reg[0, 0] = 0.0
        return np.linalg.solve(X.T @ X + reg, X.T @ y)

    bw1_sc = fit_k_sc(dfk_sc[dfk_sc["YearMonth"] <= "2026-04"])
    bw2_sc = fit_k_sc(dfk_sc[dfk_sc["YearMonth"] <= "2026-06"])
    dfk_sc["kp_sc"] = np.where(dfk_sc["YearMonth"] <= "2026-05",
                               np.clip(np.exp(X_k_sc(dfk_sc) @ bw1_sc), 0.5, 1.3),
                               np.clip(np.exp(X_k_sc(dfk_sc) @ bw2_sc), 0.5, 1.3))
    kp_sc_map = dict(zip(dfk_sc["OrderDate"], dfk_sc["kp_sc"]))

    # Helper to evaluate ANY policy under strictly causal r_hat_i (no test T5), calibration pool (no test T5),
    # strictly causal full ex-ante (no test T3, T4, T5), and conditional replay
    jf_pools = {int(k): np.array(v, dtype=float) for k, v in calib["t3t4_pools"].items()}

    def eval_strictly_causal_rhat(d_list, cfg, pred_m, policy, w_vec=None, unorm=True, usyn=True, uage=True, err_scale=1.0, bias_shift=0.0):
        all_tats, day_m, day_p90, day_sla = [], [], [], []
        for d in d_list:
            dz = DayWorkload(d.order_date, d.year_month, d.n_jobs, d.n_encounters, d.job_enc, d.job_group, d.job_t2,
                             d.job_pred_dur, d.job_real_dur, d.enc_first_t2, d.enc_job_counts, np.zeros_like(d.enc_res_lag),
                             d.obs_tat_cap180, d.obs_tat_uncap)
            o_z = simulate_day(dz, cfg, policy, w=w_vec, use_normalized=unorm, use_synergy=usyn, use_quadratic_aging=uage)
            v_end = d.enc_first_t2 + o_z.tats  # simulated validation end time
            cmax_sim = o_z.enc_cmax  # true analytical Fork/Join completion time C_max,i (distinct from v_start when validator wait > 0)
            arr_s = day_sorted_arrivals[d.order_date]
            cum_v = np.searchsorted(arr_s, cmax_sim, side="right").astype(float)
            dow_a, pvol_a, gm_a = day_gmat[d.order_date]
            sb = zlib.crc32(d.order_date.encode("utf-8")) & 0xFFFFFFFF
            uu = np.random.default_rng((sb ^ 0xA3B2026) & 0xFFFFFFFF).random(d.n_encounters)
            r_hat = np.maximum(0.0, pred_m.sample_predictive(cmax_sim, dow_a, cum_v, pvol_a, d.enc_job_counts, gm_a, uu, err_scale=err_scale, bias_shift=bias_shift) - cfg.val_service_min)
            tats = np.maximum(5.0, v_end + r_hat - d.enc_first_t2)
            all_tats.append(tats)
            day_m.append(float(np.mean(tats)))
            day_p90.append(float(np.quantile(tats, 0.90)))
            day_sla.append(100.0 * float(np.mean(tats > 120.0)))
        cat = np.concatenate(all_tats)
        return {
            "tats": cat, "day_m": np.array(day_m), "day_p90": np.array(day_p90), "day_sla": np.array(day_sla),
            "mean": float(np.mean(cat)), "sd": float(np.std(cat, ddof=1)), "p90": float(np.quantile(cat, 0.90)),
            "sla_pct": 100.0 * float(np.mean(cat > 120.0)), "breaches": int(np.sum(cat > 120.0)),
        }

    def eval_cal_pool(d_list, cfg, cal_pool_arr, policy, w_vec=None, unorm=True, usyn=True, uage=True):
        all_tats, day_m, day_p90, day_sla = [], [], [], []
        for d in d_list:
            dc = make_cal_lag_day(d, cal_pool_arr, salt=0xCAFE02)
            o = simulate_day(dc, cfg, policy, w=w_vec, use_normalized=unorm, use_synergy=usyn, use_quadratic_aging=uage)
            all_tats.append(o.tats)
            day_m.append(o.mean_tat)
            day_p90.append(o.p90_tat)
            day_sla.append(100.0 * o.sla_rate)
        cat = np.concatenate(all_tats)
        return {
            "tats": cat, "day_m": np.array(day_m), "day_p90": np.array(day_p90), "day_sla": np.array(day_sla),
            "mean": float(np.mean(cat)), "sd": float(np.std(cat, ddof=1)), "p90": float(np.quantile(cat, 0.90)),
            "sla_pct": 100.0 * float(np.mean(cat > 120.0)), "breaches": int(np.sum(cat > 120.0)),
        }

    def eval_strictly_causal_full_exante(d_list, cfg, pred_m, policy, w_vec=None, unorm=True):
        all_tats, day_m, day_sla, day_an_diff = [], [], [], []
        for d in d_list:
            kd = kp_sc_map[d.order_date]
            day_an_diff.append(sim_an_day(d, kd) - obs_day_t2_t4[d.order_date])
            sb = zlib.crc32(d.order_date.encode("utf-8")) & 0xFFFFFFFF
            rng_p = np.random.default_rng(sb ^ 0x55AA1234)
            p_draw = np.array([float(jf_pools[int(g)][int(rng_p.integers(0, len(jf_pools[int(g)])))]) for g in d.job_group])
            dz_ex = DayWorkload(d.order_date, d.year_month, d.n_jobs, d.n_encounters, d.job_enc, d.job_group, d.job_t2,
                                d.job_pred_dur, p_draw, d.enc_first_t2, d.enc_job_counts, np.zeros_like(d.enc_res_lag),
                                d.obs_tat_cap180, d.obs_tat_uncap)
            cfg_d = SimConfig(cfg.prep_lags, cfg.cadence_epochs, 1.0, cadence_mult=kd, routing="lwr")
            o_ex = simulate_day(dz_ex, cfg_d, policy, w=w_vec, use_normalized=unorm)
            v_end = d.enc_first_t2 + o_ex.tats
            cmax_sim = o_ex.enc_cmax
            arr_s = day_sorted_arrivals[d.order_date]
            cum_v = np.searchsorted(arr_s, cmax_sim, side="right").astype(float)
            dow_a, pvol_a, gm_a = day_gmat[d.order_date]
            uu = np.random.default_rng((sb ^ 0xA3B2026) & 0xFFFFFFFF).random(d.n_encounters)
            r_hat = np.maximum(0.0, pred_m.sample_predictive(cmax_sim, dow_a, cum_v, pvol_a, d.enc_job_counts, gm_a, uu) - 1.0)
            tats = np.maximum(5.0, v_end + r_hat - d.enc_first_t2)
            all_tats.append(tats)
            day_m.append(float(np.mean(tats)))
            day_sla.append(100.0 * float(np.mean(tats > 120.0)))
        cat = np.concatenate(all_tats)
        return {
            "tats": cat, "day_m": np.array(day_m), "day_sla": np.array(day_sla),
            "dyn_an_bias": float(np.mean(day_an_diff)), "dyn_an_mae": float(np.mean(np.abs(day_an_diff))),
            "mean": float(np.mean(cat)), "p90": float(np.quantile(cat, 0.90)),
            "sla_pct": 100.0 * float(np.mean(cat > 120.0)), "breaches": int(np.sum(cat > 120.0)),
        }

    # Evaluate all 11 policies under strictly causal r_hat_i AND calibration-period pool!
    pol_specs_11 = [
        ("FCFS", "FCFS", None, None, True),
        ("SPT", "SPT", None, None, True),
        ("EDD", "EDD", None, None, True),
        ("LST", "LST", None, None, True),
        ("HRRN", "HRRN", None, None, True),
        ("Completion Heuristic", "COMPLETION", None, None, True),
        ("Standard Linear DT-GA", "STD_LINEAR", np.array(learned["Standard_Linear_DT_GA"]["w1_median_seed_vec"]), np.array(learned["Standard_Linear_DT_GA"]["w2_median_seed_vec"]), False),
        ("Differential Evolution", "MEMETIC", np.array(learned["Differential_Evolution"]["w1_median_seed_vec"]), np.array(learned["Differential_Evolution"]["w2_median_seed_vec"]), True),
        ("Random Search", "MEMETIC", np.array(learned["Random_Search"]["w1_median_seed_vec"]), np.array(learned["Random_Search"]["w2_median_seed_vec"]), True),
        ("Memetic DT-GA (No-Var)", "MEMETIC", np.array(learned["Memetic_DT_GA_NoVar"]["w1_median_seed_vec"]), np.array(learned["Memetic_DT_GA_NoVar"]["w2_median_seed_vec"]), True),
        ("Memetic DT-GA (Primary)", "MEMETIC", w1_mem, w2_mem, True),
    ]

    def eval_coprimary_pair(d_list, cfg, pred_m, cal_pool_arr, policy, w_vec=None, unorm=True, usyn=True, uage=True):
        """Runs simulate_day ONCE per day (zero residual) and scores BOTH strictly causal r_hat_i AND calibration-pool draws."""
        rh_tats, rh_dm, rh_dp90, rh_dsla = [], [], [], []
        cp_tats, cp_dm, cp_dp90, cp_dsla = [], [], [], []
        for d in d_list:
            dz = DayWorkload(d.order_date, d.year_month, d.n_jobs, d.n_encounters, d.job_enc, d.job_group, d.job_t2,
                             d.job_pred_dur, d.job_real_dur, d.enc_first_t2, d.enc_job_counts, np.zeros_like(d.enc_res_lag),
                             d.obs_tat_cap180, d.obs_tat_uncap)
            o_z = simulate_day(dz, cfg, policy, w=w_vec, use_normalized=unorm, use_synergy=usyn, use_quadratic_aging=uage)
            v_end = d.enc_first_t2 + o_z.tats
            cmax_sim = o_z.enc_cmax
            arr_s = day_sorted_arrivals[d.order_date]
            cum_v = np.searchsorted(arr_s, cmax_sim, side="right").astype(float)
            dow_a, pvol_a, gm_a = day_gmat[d.order_date]
            sb = zlib.crc32(d.order_date.encode("utf-8")) & 0xFFFFFFFF
            uu = np.random.default_rng((sb ^ 0xA3B2026) & 0xFFFFFFFF).random(d.n_encounters)
            r_hat = np.maximum(0.0, pred_m.sample_predictive(cmax_sim, dow_a, cum_v, pvol_a, d.enc_job_counts, gm_a, uu) - cfg.val_service_min)
            t_rh = np.maximum(5.0, v_end + r_hat - d.enc_first_t2)
            rh_tats.append(t_rh); rh_dm.append(float(np.mean(t_rh))); rh_dp90.append(float(np.quantile(t_rh, 0.90))); rh_dsla.append(100.0 * float(np.mean(t_rh > 120.0)))

            rng_cp = np.random.default_rng((sb ^ 0xCAFE02) & 0xFFFFFFFF)
            r_cp = np.maximum(0.0, cal_pool_arr[rng_cp.integers(0, len(cal_pool_arr), size=d.n_encounters)] - cfg.val_service_min)
            t_cp = np.maximum(5.0, v_end + r_cp - d.enc_first_t2)
            cp_tats.append(t_cp); cp_dm.append(float(np.mean(t_cp))); cp_dp90.append(float(np.quantile(t_cp, 0.90))); cp_dsla.append(100.0 * float(np.mean(t_cp > 120.0)))

        def _pack(tl, dm, dp, ds):
            cat = np.concatenate(tl)
            return {
                "tats": cat, "day_m": np.array(dm), "day_p90": np.array(dp), "day_sla": np.array(ds),
                "mean": float(np.mean(cat)), "sd": float(np.std(cat, ddof=1)), "p90": float(np.quantile(cat, 0.90)),
                "sla_pct": 100.0 * float(np.mean(cat > 120.0)), "breaches": int(np.sum(cat > 120.0)),
            }
        return _pack(rh_tats, rh_dm, rh_dp90, rh_dsla), _pack(cp_tats, cp_dm, cp_dp90, cp_dsla)

    p9_rhat_table, p9_cal_table = {}, {}
    rhat_raw_may, rhat_raw_jo = {}, {}
    cal_raw_may, cal_raw_jo = {}, {}
    for pn, pm, w1v, w2v, unorm in pol_specs_11:
        rm_r, rm_c = eval_coprimary_pair(days_may, cfg_w1, sc_pred_w1, pool_w1_cal, pm, w1v, unorm=unorm)
        rj_r, rj_c = eval_coprimary_pair(days_jo, cfg_w2, sc_pred_w2, pool_w2_cal, pm, w2v, unorm=unorm)
        rhat_raw_may[pn], rhat_raw_jo[pn] = rm_r, rj_r
        cal_raw_may[pn], cal_raw_jo[pn] = rm_c, rj_c
        p9_rhat_table[pn] = {
            "may_mean": round(rm_r["mean"], 2), "may_sd": round(rm_r["sd"], 2), "may_p90": round(rm_r["p90"], 2),
            "may_sla_pct": round(rm_r["sla_pct"], 2), "may_breaches": rm_r["breaches"],
            "jo_mean": round(rj_r["mean"], 2), "jo_sd": round(rj_r["sd"], 2), "jo_p90": round(rj_r["p90"], 2),
            "jo_sla_pct": round(rj_r["sla_pct"], 2), "jo_breaches": rj_r["breaches"],
        }
        p9_cal_table[pn] = {
            "may_mean": round(rm_c["mean"], 2), "may_sd": round(rm_c["sd"], 2), "may_p90": round(rm_c["p90"], 2),
            "may_sla_pct": round(rm_c["sla_pct"], 2), "may_breaches": rm_c["breaches"],
            "jo_mean": round(rj_c["mean"], 2), "jo_sd": round(rj_c["sd"], 2), "jo_p90": round(rj_c["p90"], 2),
            "jo_sla_pct": round(rj_c["sla_pct"], 2), "jo_breaches": rj_c["breaches"],
        }

    # Paired contrasts Memetic vs FCFS under strictly causal r_hat_i and calibration pool
    def paired_summary(res_m_may, res_f_may, res_m_jo, res_f_jo):
        dm_sla = res_m_may["day_sla"] - res_f_may["day_sla"]
        dj_sla = res_m_jo["day_sla"] - res_f_jo["day_sla"]
        da_sla = np.concatenate([dm_sla, dj_sla])
        dm_m = res_m_may["day_m"] - res_f_may["day_m"]
        dj_m = res_m_jo["day_m"] - res_f_jo["day_m"]
        da_m = np.concatenate([dm_m, dj_m])
        return {
            "may_sla_delta_pp": round(float(np.mean(dm_sla)), 2),
            "may_sla_mbb7_ci": [round(x, 2) for x in circular_mbb_ci(dm_sla, 7)],
            "may_sla_perm_p": round(float(perm_mod.sign_flip_permutation_wilcoxon(dm_sla)), 4),
            "may_wins_losses_ties": [int(np.sum(dm_sla < -1e-9)), int(np.sum(dm_sla > 1e-9)), int(np.sum(np.abs(dm_sla) <= 1e-9))],
            "jo_sla_delta_pp": round(float(np.mean(dj_sla)), 2),
            "jo_sla_perm_p": round(float(perm_mod.sign_flip_permutation_wilcoxon(dj_sla)), 4),
            "pooled_sla_delta_pp": round(float(np.mean(da_sla)), 2),
            "pooled_sla_mbb7_ci": [round(x, 2) for x in circular_mbb_ci(da_sla, 7)],
            "pooled_sla_perm_p": round(float(perm_mod.sign_flip_permutation_wilcoxon(da_sla)), 4),
            "may_mean_delta": round(float(np.mean(dm_m)), 2),
            "pooled_mean_delta": round(float(np.mean(da_m)), 2),
            "block_length_sensitivity_may_sla": {str(L): [round(x, 2) for x in circular_mbb_ci(dm_sla, L)] for L in (3, 5, 7, 10, 14)},
            "block_length_sensitivity_pooled_sla": {str(L): [round(x, 2) for x in circular_mbb_ci(da_sla, L)] for L in (3, 5, 7, 10, 14)},
        }

    # Strictly causal full ex-ante forecast (no test T3, T4, T5, no same-day volume)
    sc_exa_may_f = eval_strictly_causal_full_exante(days_may, cfg_w1, sc_pred_w1, "FCFS")
    sc_exa_may_m = eval_strictly_causal_full_exante(days_may, cfg_w1, sc_pred_w1, "MEMETIC", w1_mem)
    sc_exa_jo_f = eval_strictly_causal_full_exante(days_jo, cfg_w2, sc_pred_w2, "FCFS")
    sc_exa_jo_m = eval_strictly_causal_full_exante(days_jo, cfg_w2, sc_pred_w2, "MEMETIC", w2_mem)

    out["point9_strictly_causal"] = {
        "rhat_mae_may": sc_mae_may, "rhat_qcal_may": sc_qcal_may,
        "rhat_mae_jo": sc_mae_jo, "rhat_qcal_jo": sc_qcal_jo,
        "rhat_11_policies": p9_rhat_table,
        "cal_pool_11_policies": p9_cal_table,
        "memetic_vs_fcfs_strictly_causal_rhat": paired_summary(
            rhat_raw_may["Memetic DT-GA (Primary)"], rhat_raw_may["FCFS"],
            rhat_raw_jo["Memetic DT-GA (Primary)"], rhat_raw_jo["FCFS"]
        ),
        "memetic_vs_fcfs_cal_pool": paired_summary(
            cal_raw_may["Memetic DT-GA (Primary)"], cal_raw_may["FCFS"],
            cal_raw_jo["Memetic DT-GA (Primary)"], cal_raw_jo["FCFS"]
        ),
        "strictly_causal_full_exante": {
            "may_dyn_an_bias": round(sc_exa_may_f["dyn_an_bias"], 2), "may_dyn_an_mae": round(sc_exa_may_f["dyn_an_mae"], 2),
            "may_fcfs_mean": round(sc_exa_may_f["mean"], 2), "may_fcfs_sla": round(sc_exa_may_f["sla_pct"], 2), "may_fcfs_br": sc_exa_may_f["breaches"],
            "may_mem_mean": round(sc_exa_may_m["mean"], 2), "may_mem_sla": round(sc_exa_may_m["sla_pct"], 2), "may_mem_br": sc_exa_may_m["breaches"],
            "jo_dyn_an_bias": round(sc_exa_jo_f["dyn_an_bias"], 2), "jo_dyn_an_mae": round(sc_exa_jo_f["dyn_an_mae"], 2),
            "jo_fcfs_mean": round(sc_exa_jo_f["mean"], 2), "jo_fcfs_sla": round(sc_exa_jo_f["sla_pct"], 2), "jo_fcfs_br": sc_exa_jo_f["breaches"],
            "jo_mem_mean": round(sc_exa_jo_m["mean"], 2), "jo_mem_sla": round(sc_exa_jo_m["sla_pct"], 2), "jo_mem_br": sc_exa_jo_m["breaches"],
        },
    }

    # =========================================================================
    # POINT 10: Masking-T3 Audit, Unidirectional Device Check, 30-Rep Resampling CI,
    #           May Full Ex-Ante vs Observed (12.22%) on 11,839 Valid-T5 Encounters
    # =========================================================================
    print("[5/8] Auditing Point 10 (T3 masking on bidirectional, device durations, 30-rep CI, May gap)...")
    # 10a: Mask T3 on bidirectional sections (Biochemistry g=0, Immunoassay g=3), reconstruct via unidirectional formula
    cal_df = inhouse[inhouse["YearMonth"] <= "2026-02"].copy()
    cal_df["T2_T4"] = cal_df["T4_Min"] - cal_df["T2_Min"]
    cal_df["Hour"] = (cal_df["T2_Min"] // 60).astype(int)
    cal_quiet = cal_df[cal_df["Hour"].isin([12, 14, 15])]

    mask_t3_res = {}
    for g_id, g_name in [(0, "Biochemistry"), (3, "Immunoassay")]:
        alpha_g = calib["prep_lags"][g_id]
        q_v24 = cal_quiet[cal_quiet["GroupID"] == g_id]["T2_T4"]
        q_v24 = q_v24[(q_v24 >= 2.0) & (q_v24 <= 180.0)].values
        # Exact unidirectional reconstruction formula from 02_calibrate_twin_parameters.py line 77
        recon_pool = np.clip(q_v24 - alpha_g - 2.0, 4.0, 90.0)
        # Test on held-out May + Jul-Oct valid T3->T4 observations
        test_sub = inhouse[(inhouse["YearMonth"].isin(["2026-05", "2026-07", "2026-08", "2026-09", "2026-10"])) & (inhouse["GroupID"] == g_id)].copy()
        true_34 = (test_sub["T4_Min"] - test_sub["T3_Min"]).values
        v_mask = np.isfinite(true_34) & (true_34 >= 1.5) & (true_34 <= 120.0)
        true_v = true_34[v_mask]
        rng_m = np.random.default_rng(202610 + g_id)
        draws = recon_pool[rng_m.integers(0, len(recon_pool), size=len(true_v))]
        # Also test per-job quiet-lag subtraction vs point median
        med_recon = float(np.median(recon_pool))
        mask_t3_res[g_name] = {
            "n_test_valid_t3t4": int(len(true_v)),
            "true_mean": round(float(np.mean(true_v)), 2),
            "true_median": round(float(np.median(true_v)), 2),
            "true_iqr": [round(float(np.quantile(true_v, 0.25)), 2), round(float(np.quantile(true_v, 0.75)), 2)],
            "recon_pool_mean": round(float(np.mean(recon_pool)), 2),
            "recon_pool_median": round(med_recon, 2),
            "recon_pool_iqr": [round(float(np.quantile(recon_pool, 0.25)), 2), round(float(np.quantile(recon_pool, 0.75)), 2)],
            "distributional_bias_mean": round(float(np.mean(recon_pool) - np.mean(true_v)), 2),
            "distributional_bias_median": round(float(med_recon - np.median(true_v)), 2),
            "point_mae_vs_median": round(float(np.mean(np.abs(true_v - med_recon))), 2),
            "pool_median_prediction_mae": round(float(np.mean(np.abs(true_v - med_recon))), 2),
            "random_draw_mae": round(float(np.mean(np.abs(true_v - draws))), 2),
            "random_draw_pool_mae": round(float(np.mean(np.abs(true_v - draws))), 2),
        }

    # 10b: Unidirectional device-specific T2->T4 empirical check
    unidir_dev_check = {}
    for dev_id, dname, g_id in [(19, "XN1000", 1), (20, "XN550", 1), (7, "Coalab", 2), (11, "Coalab_1", 2), (23, "Coalab_2", 2), (3, "Urinalysis", 4), (22, "Uriscan_Super", 4)]:
        sub = inhouse[inhouse["Device_ID"] == dev_id]
        if len(sub) == 0:
            continue
        t24 = (sub["T4_Min"] - sub["T2_Min"]).values
        q_sub = sub[(sub["T2_Min"] // 60).isin([12, 14, 15])]
        q24 = (q_sub["T4_Min"] - q_sub["T2_Min"]).values
        alpha_g = calib["prep_lags"][g_id]
        inf_d = np.clip(q24 - alpha_g - 2.0, 4.0, 90.0) if len(q24) >= 10 else np.clip(t24 - alpha_g - 5.0, 4.0, 90.0)
        unidir_dev_check[dname] = {
            "section": GROUP_NAMES[g_id], "n_jobs": int(len(sub)),
            "t2t4_median": round(float(np.median(t24)), 2),
            "t2t4_iqr": [round(float(np.quantile(t24, 0.25)), 2), round(float(np.quantile(t24, 0.75)), 2)],
            "quiet_t2t4_median": round(float(np.median(q24)), 2) if len(q24) else None,
            "inferred_dur_median": round(float(np.median(inf_d)), 2),
            "inferred_dur_iqr": [round(float(np.quantile(inf_d, 0.25)), 2), round(float(np.quantile(inf_d, 0.75)), 2)],
        }

    # 10c: 30-replicate duration resampling GA-FCFS contrast + 95% CI (May replay + May strictly causal r_hat_i)
    rep_replay_sla, rep_replay_mean, rep_rhat_sla, rep_rhat_mean = [], [], [], []
    for rep in range(30):
        rng_r = np.random.default_rng(7000 + rep)
        d_resamp = []
        for d in days_may:
            p_new = np.array([float(jf_pools[int(g)][int(rng_r.integers(0, len(jf_pools[int(g)])))]) for g in d.job_group])
            d_resamp.append(DayWorkload(d.order_date, d.year_month, d.n_jobs, d.n_encounters, d.job_enc, d.job_group, d.job_t2,
                                        d.job_pred_dur, p_new, d.enc_first_t2, d.enc_job_counts, d.enc_res_lag,
                                        d.obs_tat_cap180, d.obs_tat_uncap))
        tf_r = np.concatenate([simulate_day(d, cfg_w1, "FCFS").tats for d in d_resamp])
        tm_r = np.concatenate([simulate_day(d, cfg_w1, "MEMETIC", w=w1_mem).tats for d in d_resamp])
        rep_replay_sla.append(100.0 * (np.mean(tm_r > 120.0) - np.mean(tf_r > 120.0)))
        rep_replay_mean.append(float(np.mean(tm_r) - np.mean(tf_r)))
        # Strictly causal r_hat_i on resampled durations
        rf_sc = eval_strictly_causal_rhat(d_resamp, cfg_w1, sc_pred_w1, "FCFS")
        rm_sc = eval_strictly_causal_rhat(d_resamp, cfg_w1, sc_pred_w1, "MEMETIC", w1_mem)
        rep_rhat_sla.append(rm_sc["sla_pct"] - rf_sc["sla_pct"])
        rep_rhat_mean.append(rm_sc["mean"] - rf_sc["mean"])

    # 10d: Decompose May full ex-ante breach rate vs observed 12.22% on 11,839 valid-T5 encounters
    may_obs_valid = enc_obs[(enc_obs["YearMonth"] == "2026-05") & enc_obs["valid_t5"]]
    may_obs_sla = 100.0 * float(np.mean(may_obs_valid["obs_tat_cap"] > 120.0))
    may_obs_t4t5_mean = float(np.clip(may_obs_valid["raw_res"], 0.0, 180.0).mean())
    may_obs_t4t5_p90 = float(np.quantile(np.clip(may_obs_valid["raw_res"], 0.0, 180.0), 0.90))
    jf_obs_t4t5_mean = float(np.mean(pool_w1_cal))
    jf_obs_t4t5_p90 = float(np.quantile(pool_w1_cal, 0.90))

    out["point10_t3_reliability"] = {
        "bidirectional_masking_experiment": mask_t3_res,
        "unidirectional_device_durations": unidir_dev_check,
        "resampling_30rep_may": {
            "replay_sla_diff_mean_pp": round(float(np.mean(rep_replay_sla)), 3),
            "replay_sla_diff_ci95": [round(float(np.quantile(rep_replay_sla, 0.025)), 3), round(float(np.quantile(rep_replay_sla, 0.975)), 3)],
            "replay_mean_diff": round(float(np.mean(rep_replay_mean)), 3),
            "replay_mean_diff_ci95": [round(float(np.quantile(rep_replay_mean, 0.025)), 3), round(float(np.quantile(rep_replay_mean, 0.975)), 3)],
            "strictly_causal_rhat_sla_diff_mean_pp": round(float(np.mean(rep_rhat_sla)), 3),
            "strictly_causal_rhat_sla_diff_ci95": [round(float(np.quantile(rep_rhat_sla, 0.025)), 3), round(float(np.quantile(rep_rhat_sla, 0.975)), 3)],
            "strictly_causal_rhat_mean_diff": round(float(np.mean(rep_rhat_mean)), 3),
            "strictly_causal_rhat_mean_diff_ci95": [round(float(np.quantile(rep_rhat_mean, 0.025)), 3), round(float(np.quantile(rep_rhat_mean, 0.975)), 3)],
        },
        "may_exante_vs_observed_decomposition": {
            "n_valid_t5": int(len(may_obs_valid)),
            "obs_sla_pct": round(may_obs_sla, 2),
            "obs_t4t5_mean": round(may_obs_t4t5_mean, 2), "obs_t4t5_p90": round(may_obs_t4t5_p90, 2),
            "janfeb_t4t5_mean": round(jf_obs_t4t5_mean, 2), "janfeb_t4t5_p90": round(jf_obs_t4t5_p90, 2),
            "sc_full_exante_fcfs_sla": round(sc_exa_may_f["sla_pct"], 2),
        },
    }

    # =========================================================================
    # COPRIMARY 2 (30-DRAW MONTE CARLO CALIBRATION-PERIOD LAG POOL — ALL 11 POLICIES)
    # =========================================================================
    print("[6/8] Running 30-draw Monte Carlo calibration-period lag pools (all 11 policies + subgroups)...")

    def cache_base_tats(d_list, cfg, pol, wv=None, unorm=True):
        out_l = []
        for d in d_list:
            dz = DayWorkload(
                d.order_date, d.year_month, d.n_jobs, d.n_encounters, d.job_enc, d.job_group, d.job_t2,
                d.job_pred_dur, d.job_real_dur, d.enc_first_t2, d.enc_job_counts, np.zeros_like(d.enc_res_lag),
                d.obs_tat_cap180, d.obs_tat_uncap,
            )
            out_l.append(simulate_day(dz, cfg, pol, w=wv, use_normalized=unorm).tats)
        return out_l

    base_may_11, base_jo_11 = {}, {}
    for pn, pm, w1v, w2v, unorm in pol_specs_11:
        base_may_11[pn] = cache_base_tats(days_may, cfg_w1, pm, w1v, unorm)
        base_jo_11[pn] = cache_base_tats(days_jo, cfg_w2, pm, w2v, unorm)

    N_DRAWS = 30
    draws_may, draws_jo = [], []
    for r_idx in range(N_DRAWS):
        dm_r = []
        for d in days_may:
            sb = (zlib.crc32(d.order_date.encode("utf-8")) ^ (0xC00001 + r_idx * 7919)) & 0xFFFFFFFF
            rng = np.random.default_rng(sb)
            dm_r.append(np.maximum(0.0, pool_w1_cal[rng.integers(0, len(pool_w1_cal), size=d.n_encounters)] - cfg_w1.val_service_min))
        draws_may.append(dm_r)
        dj_r = []
        for d in days_jo:
            sb = (zlib.crc32(d.order_date.encode("utf-8")) ^ (0xC00001 + r_idx * 7919)) & 0xFFFFFFFF
            rng = np.random.default_rng(sb)
            dj_r.append(np.maximum(0.0, pool_w2_cal[rng.integers(0, len(pool_w2_cal), size=d.n_encounters)] - cfg_w2.val_service_min))
        draws_jo.append(dj_r)

    def eval_30draw_from_base(base_list, draws_list):
        mm, msd, mp90, msla, mbr = [], [], [], [], []
        for r_idx in range(N_DRAWS):
            cat = np.concatenate([np.maximum(5.0, base_list[i] + draws_list[r_idx][i]) for i in range(len(base_list))])
            mm.append(float(np.mean(cat)))
            msd.append(float(np.std(cat, ddof=1)))
            mp90.append(float(np.quantile(cat, 0.90)))
            msla.append(100.0 * float(np.mean(cat > 120.0)))
            mbr.append(int(np.sum(cat > 120.0)))
        return {
            "mean": round(float(np.mean(mm)), 2),
            "sd": round(float(np.mean(msd)), 2),
            "p90": round(float(np.mean(mp90)), 2),
            "sla_pct": round(float(np.mean(msla)), 2),
            "sla_draw_sd": round(float(np.std(msla, ddof=1)), 2),
            "breaches_mean": round(float(np.mean(mbr)), 1),
        }

    pol_30draw = {}
    for pn, _, _, _, _ in pol_specs_11:
        sm = eval_30draw_from_base(base_may_11[pn], draws_may)
        sj = eval_30draw_from_base(base_jo_11[pn], draws_jo)
        pol_30draw[pn] = {
            "may_mean": sm["mean"], "may_sd": sm["sd"], "may_p90": sm["p90"],
            "may_sla_pct": sm["sla_pct"], "may_sla_draw_sd": sm["sla_draw_sd"], "may_breaches_mean": sm["breaches_mean"],
            "jo_mean": sj["mean"], "jo_sd": sj["sd"], "jo_p90": sj["p90"],
            "jo_sla_pct": sj["sla_pct"], "jo_sla_draw_sd": sj["sla_draw_sd"], "jo_breaches_mean": sj["breaches_mean"],
        }

    obs_may_day_m = np.array([float(np.mean(d.obs_tat_cap180)) for d in days_may])
    obs_jo_day_m = np.array([float(np.mean(d.obs_tat_cap180)) for d in days_jo])
    may_bias_30, may_mae_30, jo_bias_30, jo_mae_30 = [], [], [], []
    may_br_diffs_30, may_sla_day_mat, jo_sla_day_mat, may_m_day_mat, jo_m_day_mat = [], [], [], [], []
    per_draw_may_p = []
    for r_idx in range(N_DRAWS):
        f_dm, m_dm, f_ds, m_ds = [], [], [], []
        br_diff_r = 0
        for i in range(len(days_may)):
            tf = np.maximum(5.0, base_may_11["FCFS"][i] + draws_may[r_idx][i])
            tm = np.maximum(5.0, base_may_11["Memetic DT-GA (Primary)"][i] + draws_may[r_idx][i])
            f_dm.append(float(np.mean(tf))); m_dm.append(float(np.mean(tm)))
            f_ds.append(100.0 * float(np.mean(tf > 120.0))); m_ds.append(100.0 * float(np.mean(tm > 120.0)))
            br_diff_r += int(np.sum(tm > 120.0) - np.sum(tf > 120.0))
        may_bias_30.append(float(np.mean(np.array(f_dm) - obs_may_day_m)))
        may_mae_30.append(float(np.mean(np.abs(np.array(f_dm) - obs_may_day_m))))
        may_br_diffs_30.append(br_diff_r)
        ds_m_r = np.array(m_ds) - np.array(f_ds)
        may_sla_day_mat.append(ds_m_r)
        may_m_day_mat.append(np.array(m_dm) - np.array(f_dm))
        per_draw_may_p.append(float(perm_mod.sign_flip_permutation_wilcoxon(ds_m_r)))

        fj_dm, mj_dm, fj_ds, mj_ds = [], [], [], []
        for i in range(len(days_jo)):
            tf = np.maximum(5.0, base_jo_11["FCFS"][i] + draws_jo[r_idx][i])
            tm = np.maximum(5.0, base_jo_11["Memetic DT-GA (Primary)"][i] + draws_jo[r_idx][i])
            fj_dm.append(float(np.mean(tf))); mj_dm.append(float(np.mean(tm)))
            fj_ds.append(100.0 * float(np.mean(tf > 120.0))); mj_ds.append(100.0 * float(np.mean(tm > 120.0)))
        jo_bias_30.append(float(np.mean(np.array(fj_dm) - obs_jo_day_m)))
        jo_mae_30.append(float(np.mean(np.abs(np.array(fj_dm) - obs_jo_day_m))))
        jo_sla_day_mat.append(np.array(mj_ds) - np.array(fj_ds))
        jo_m_day_mat.append(np.array(mj_dm) - np.array(fj_dm))

    may_sla_day_avg = np.mean(may_sla_day_mat, axis=0)
    jo_sla_day_avg = np.mean(jo_sla_day_mat, axis=0)
    all_sla_day_avg = np.concatenate([may_sla_day_avg, jo_sla_day_avg])
    may_m_day_avg = np.mean(may_m_day_mat, axis=0)
    all_m_day_avg = np.concatenate([may_m_day_avg, np.mean(jo_m_day_mat, axis=0)])

    nj_may = np.concatenate([d.enc_job_counts for d in days_may])
    day_ids_may = np.concatenate([np.full(d.n_encounters, i, dtype=int) for i, d in enumerate(days_may)])
    sg_30 = {}
    for lbl, mask in [("All encounters", np.ones(len(nj_may), dtype=bool)), ("1 job", nj_may == 1), ("2 jobs", nj_may == 2), (">=3 jobs", nj_may >= 3)]:
        br_ds, day_ds_mat = [], []
        for r_idx in range(N_DRAWS):
            tf = np.concatenate([np.maximum(5.0, base_may_11["FCFS"][i] + draws_may[r_idx][i]) for i in range(len(days_may))])
            tm = np.concatenate([np.maximum(5.0, base_may_11["Memetic DT-GA (Primary)"][i] + draws_may[r_idx][i]) for i in range(len(days_may))])
            br_ds.append(int(np.sum(tm[mask] > 120.0) - np.sum(tf[mask] > 120.0)))
            dd = []
            for di in range(len(days_may)):
                md = mask & (day_ids_may == di)
                dd.append(100.0 * (np.mean(tm[md] > 120.0) - np.mean(tf[md] > 120.0)) if np.any(md) else 0.0)
            day_ds_mat.append(dd)
        avg_dd = np.mean(day_ds_mat, axis=0)
        sg_30[lbl] = {
            "n": int(np.sum(mask)),
            "delta_breaches_30draw_mean": round(float(np.mean(br_ds)), 1),
            "delta_breaches_30draw_sd": round(float(np.std(br_ds, ddof=1)), 1),
            "daily_sla_delta_pp": round(float(np.mean(avg_dd)), 2),
            "day_mbb7_ci_pp": [round(x, 2) for x in circular_mbb_ci(avg_dd, 7)],
        }

    out["point2_30draw_cal_pool"] = {
        "n_draws": N_DRAWS,
        "policies_11": pol_30draw,
        "may_fcfs_daily_bias_mean": round(float(np.mean(may_bias_30)), 2),
        "may_fcfs_daily_mae_mean": round(float(np.mean(may_mae_30)), 2),
        "jo_fcfs_daily_bias_mean": round(float(np.mean(jo_bias_30)), 2),
        "jo_fcfs_daily_mae_mean": round(float(np.mean(jo_mae_30)), 2),
        "may_mem_minus_fcfs_breaches_mean": round(float(np.mean(may_br_diffs_30)), 1),
        "may_mem_minus_fcfs_breaches_sd": round(float(np.std(may_br_diffs_30, ddof=1)), 1),
        "may_mem_minus_fcfs_breaches_range": [int(min(may_br_diffs_30)), int(max(may_br_diffs_30))],
        "may_sla_delta_pp": round(float(np.mean(may_sla_day_avg)), 2),
        "may_sla_mbb7_ci": [round(x, 2) for x in circular_mbb_ci(may_sla_day_avg, 7)],
        "may_sla_perm_p": round(float(perm_mod.sign_flip_permutation_wilcoxon(may_sla_day_avg)), 4),
        "may_per_draw_perm_p_median": round(float(np.median(per_draw_may_p)), 3),
        "may_per_draw_perm_p_lt05_count": int(sum(p < 0.05 for p in per_draw_may_p)),
        "jo_sla_delta_pp": round(float(np.mean(jo_sla_day_avg)), 2),
        "jo_sla_perm_p": round(float(perm_mod.sign_flip_permutation_wilcoxon(jo_sla_day_avg)), 4),
        "pooled_sla_delta_pp": round(float(np.mean(all_sla_day_avg)), 2),
        "pooled_sla_mbb7_ci": [round(x, 2) for x in circular_mbb_ci(all_sla_day_avg, 7)],
        "pooled_sla_perm_p": round(float(perm_mod.sign_flip_permutation_wilcoxon(all_sla_day_avg)), 4),
        "may_mean_delta": round(float(np.mean(may_m_day_avg)), 2),
        "pooled_mean_delta": round(float(np.mean(all_m_day_avg)), 2),
        "block_length_sensitivity_may_sla": {str(L): [round(x, 2) for x in circular_mbb_ci(may_sla_day_avg, L)] for L in (3, 5, 7, 10, 14)},
        "block_length_sensitivity_pooled_sla": {str(L): [round(x, 2) for x in circular_mbb_ci(all_sla_day_avg, L)] for L in (3, 5, 7, 10, 14)},
        "may_subgroups_30draw": sg_30,
    }

    # =========================================================================
    # EXACT MILP RELAXED VS POST-HOC 5-VALIDATOR FCFS + HIGHS LP LOWER BOUND
    # =========================================================================
    print("[7/8] Solving exact relaxed vs. post-hoc MILP and HiGHS LP lower bound (May & Jul-Oct)...")
    milp_check = {}
    for lbl, d_list, cfg in [("May", days_may, cfg_w1), ("Jul-Oct", days_jo, cfg_w2)]:
        res_list = [solve_day_milp_and_lp(d, cfg) for d in d_list]
        tot_n = sum(d.n_encounters for d in d_list)
        tot_fcfs = sum(r[0] for r in res_list)
        tot_zw = sum(r[1] for r in res_list)
        tot_rel = sum(r[2] for r in res_list)
        tot_ph = sum(r[3] for r in res_list)
        m_rel = sum(r[4] * d.n_encounters for r, d in zip(res_list, d_list)) / tot_n
        m_ph = sum(r[5] * d.n_encounters for r, d in zip(res_list, d_list)) / tot_n
        lp_lb = sum(r[6] * d.n_encounters for r, d in zip(res_list, d_list)) / tot_n
        days_changed = sum(1 for r in res_list if r[2] != r[3])
        milp_check[lbl] = {
            "n_enc": tot_n,
            "fcfs_breaches": tot_fcfs,
            "zw_breaches": tot_zw,
            "relaxed_milp_breaches": tot_rel,
            "relaxed_milp_pct": round(100.0 * tot_rel / tot_n, 2),
            "posthoc_val_breaches": tot_ph,
            "posthoc_val_pct": round(100.0 * tot_ph / tot_n, 2),
            "breach_diff_posthoc_minus_relaxed": tot_ph - tot_rel,
            "days_changed_by_posthoc_val": days_changed,
            "relaxed_mean_tat": round(m_rel, 3),
            "posthoc_mean_tat": round(m_ph, 3),
            "lp_mean_tat_lb": round(lp_lb, 2),
        }
    out["point8_milp_relaxed_vs_posthoc"] = milp_check

    # =========================================================================
    # POINT 11 & 12: 6-Seed Coprimary (r_hat_i & 30-Draw Cal Pool),
    #                Exact Memetic GA Breach-Only Reoptimization (6 Seeds),
    #                Action-Level Disagreement vs FCFS (>=2 Waiting Jobs),
    #                and Encounter-Level Subgroup Redistribution
    # =========================================================================
    print("[8/8] Auditing 6-seed coprimary (r_hat_i + 30-draw), true Memetic GA breach-only, disagreement, & subgroups...")
    seed_models = [
        ("Memetic_DT_GA", "MEMETIC", True),
        ("Differential_Evolution", "MEMETIC", True),
        ("Random_Search", "MEMETIC", True),
        ("Standard_Linear_DT_GA", "STD_LINEAR", False),
    ]
    six_seed_coprimary = {}
    for m_key, pol_name, unorm in seed_models:
        w1_seeds = learned[m_key]["w1_all_seed_vecs"]
        w2_seeds = learned[m_key]["w2_all_seed_vecs"]
        rows_s = []
        for s_idx in range(len(w1_seeds)):
            w1s = np.array(w1_seeds[s_idx], dtype=float)
            w2s = np.array(w2_seeds[s_idx], dtype=float)
            rm_rh, _ = eval_coprimary_pair(days_may, cfg_w1, sc_pred_w1, pool_w1_cal, pol_name, w1s, unorm=unorm)
            rj_rh, _ = eval_coprimary_pair(days_jo, cfg_w2, sc_pred_w2, pool_w2_cal, pol_name, w2s, unorm=unorm)
            bm_s = cache_base_tats(days_may, cfg_w1, pol_name, w1s, unorm=unorm)
            bj_s = cache_base_tats(days_jo, cfg_w2, pol_name, w2s, unorm=unorm)
            c30_m = eval_30draw_from_base(bm_s, draws_may)
            c30_j = eval_30draw_from_base(bj_s, draws_jo)
            rows_s.append({
                "seed_idx": int(s_idx + 1),
                "may_rhat_mean": round(rm_rh["mean"], 2), "may_rhat_sla": round(rm_rh["sla_pct"], 2), "may_rhat_br": rm_rh["breaches"],
                "jo_rhat_sla": round(rj_rh["sla_pct"], 2), "jo_rhat_br": rj_rh["breaches"],
                "may_cal_mean": c30_m["mean"], "may_cal_sla": c30_m["sla_pct"], "may_cal_br": c30_m["breaches_mean"],
                "jo_cal_sla": c30_j["sla_pct"], "jo_cal_br": c30_j["breaches_mean"],
            })
        six_seed_coprimary[m_key] = {
            "seeds": rows_s,
            "may_rhat_sla_mean_sd": [round(float(np.mean([r["may_rhat_sla"] for r in rows_s])), 2), round(float(np.std([r["may_rhat_sla"] for r in rows_s], ddof=1)), 2)],
            "may_rhat_br_range": [min(r["may_rhat_br"] for r in rows_s), max(r["may_rhat_br"] for r in rows_s)],
            "may_cal_sla_mean_sd": [round(float(np.mean([r["may_cal_sla"] for r in rows_s])), 2), round(float(np.std([r["may_cal_sla"] for r in rows_s], ddof=1)), 2)],
            "may_cal_br_range": [round(min(r["may_cal_br"] for r in rows_s), 1), round(max(r["may_cal_br"] for r in rows_s), 1)],
            "jo_rhat_sla_mean_sd": [round(float(np.mean([r["jo_rhat_sla"] for r in rows_s])), 2), round(float(np.std([r["jo_rhat_sla"] for r in rows_s], ddof=1)), 2)],
            "jo_cal_sla_mean_sd": [round(float(np.mean([r["jo_cal_sla"] for r in rows_s])), 2), round(float(np.std([r["jo_cal_sla"] for r in rows_s], ddof=1)), 2)],
        }

    # Exact Breach-Only Objective Reoptimization via IDENTICAL Memetic DT-GA (opt_mod.optimize_ga:
    # pop=8, tournament k=3, BLX-alpha=0.35, Gaussian mutation, elitism, bounded Nelder-Mead,
    # 56 evals March [nm=4] + 56 evals April warm-start [nm=10] = 112 evals/seed, seeds [101..606])
    train_mar = opt_mod.stratified_days(ws, ["2026-03"], 4)
    train_apr = opt_mod.stratified_days(ws, ["2026-04"], 4)

    def breach_only_loss(w_vec, d_list, cfg):
        return float(np.mean([100.0 * simulate_day(d, cfg, "MEMETIC", w=w_vec).sla_rate for d in d_list]))

    breach_only_seeds = []
    for s_val in opt_mod.SEEDS:
        rng_bo = np.random.default_rng(s_val)
        w_mar, _, _ = opt_mod.optimize_ga(lambda x: breach_only_loss(x, train_mar, cfg_w1), rng_bo, total_budget=56, nm_budget=4)
        wb, _, _ = opt_mod.optimize_ga(lambda x: breach_only_loss(x, train_apr, cfg_w1), rng_bo, total_budget=56, nm_budget=10, warm_seed_w=w_mar)
        rm_rh, _ = eval_coprimary_pair(days_may, cfg_w1, sc_pred_w1, pool_w1_cal, "MEMETIC", wb)
        bm_bo = cache_base_tats(days_may, cfg_w1, "MEMETIC", wb, unorm=True)
        c30_bo = eval_30draw_from_base(bm_bo, draws_may)
        rm_rp = np.concatenate([simulate_day(d, cfg_w1, "MEMETIC", w=wb).tats for d in days_may])
        breach_only_seeds.append({
            "seed": int(s_val),
            "weights": [round(float(x), 4) for x in wb],
            "may_rhat_mean": round(rm_rh["mean"], 2), "may_rhat_sla": round(rm_rh["sla_pct"], 2), "may_rhat_br": rm_rh["breaches"],
            "may_cal_mean": c30_bo["mean"], "may_cal_sla": c30_bo["sla_pct"], "may_cal_br": c30_bo["breaches_mean"],
            "may_replay_mean": round(float(np.mean(rm_rp)), 2), "may_replay_p90": round(float(np.quantile(rm_rp, 0.90)), 2),
            "may_replay_sla": round(100.0 * float(np.mean(rm_rp > 120.0)), 2), "may_replay_br": int(np.sum(rm_rp > 120.0)),
        })

    def calc_disagreement(d_list, tr_list):
        vols = np.array([d.n_encounters for d in d_list])
        q1, q2 = np.quantile(vols, [1 / 3, 2 / 3])
        tot_ge2, diff_ge2 = 0, 0
        by_load = {"Low": [0, 0], "Medium": [0, 0], "High": [0, 0]}
        by_panel = {"1 job": [0, 0], "2 jobs": [0, 0], "3+ jobs": [0, 0]}
        for d, tr in zip(d_list, tr_list):
            lk = "Low" if d.n_encounters <= q1 else ("Medium" if d.n_encounters <= q2 else "High")
            for (g, nq, pj, fj, pnjobs) in tr["decisions"]:
                if nq >= 2:
                    tot_ge2 += 1
                    is_d = int(pj != fj)
                    diff_ge2 += is_d
                    by_load[lk][0] += 1; by_load[lk][1] += is_d
                    pk = "1 job" if pnjobs == 1 else ("2 jobs" if pnjobs == 2 else "3+ jobs")
                    by_panel[pk][0] += 1; by_panel[pk][1] += is_d
        return {
            "total_ge2_decisions": tot_ge2, "diff_from_fcfs": diff_ge2,
            "disagreement_pct": round(100.0 * diff_ge2 / max(1, tot_ge2), 2),
            "by_load": {k: {"n": v[0], "diff": v[1], "pct": round(100.0 * v[1] / max(1, v[0]), 2)} for k, v in by_load.items()},
            "by_panel": {k: {"n": v[0], "diff": v[1], "pct": round(100.0 * v[1] / max(1, v[0]), 2)} for k, v in by_panel.items()},
        }

    out["point11_seeds_obj_disagreement"] = {
        "six_seed_coprimary": six_seed_coprimary,
        "breach_only_objective_may_6seeds": {
            "optimizer": "opt_mod.optimize_ga (Memetic DT-GA: pop=8, BLX-alpha=0.35, Gaussian mut, Nelder-Mead, 112 evals/seed)",
            "seeds": breach_only_seeds,
            "may_rhat_sla_mean_sd": [round(float(np.mean([r["may_rhat_sla"] for r in breach_only_seeds])), 2), round(float(np.std([r["may_rhat_sla"] for r in breach_only_seeds], ddof=1)), 2)],
            "may_cal_sla_mean_sd": [round(float(np.mean([r["may_cal_sla"] for r in breach_only_seeds])), 2), round(float(np.std([r["may_cal_sla"] for r in breach_only_seeds], ddof=1)), 2)],
            "may_replay_sla_mean_sd": [round(float(np.mean([r["may_replay_sla"] for r in breach_only_seeds])), 2), round(float(np.std([r["may_replay_sla"] for r in breach_only_seeds], ddof=1)), 2)],
            "may_replay_mean_avg": round(float(np.mean([r["may_replay_mean"] for r in breach_only_seeds])), 2),
            "may_replay_worst_p90": round(float(max(r["may_replay_p90"] for r in breach_only_seeds)), 2),
        },
        "disagreement_rate_may": calc_disagreement(days_may, p6_may_mem),
        "disagreement_rate_juloct": calc_disagreement(days_jo, p6_jo_mem),
    }

    def subgroup_audit(tats_m, tats_f, d_list):
        nj_all = np.concatenate([d.enc_job_counts for d in d_list])
        day_ids = np.concatenate([np.full(d.n_encounters, i, dtype=int) for i, d in enumerate(d_list)])
        n_days = len(d_list)
        res = {}
        for lbl, mask in [("All encounters", np.ones(len(nj_all), dtype=bool)), ("1 job", nj_all == 1), ("2 jobs", nj_all == 2), (">=3 jobs", nj_all >= 3)]:
            tm_s, tf_s = tats_m[mask], tats_f[mask]
            dm = tm_s - tf_s
            day_sla_d = []
            for di in range(n_days):
                m_d = mask & (day_ids == di)
                day_sla_d.append(100.0 * (np.mean(tats_m[m_d] > 120.0) - np.mean(tats_f[m_d] > 120.0)) if np.any(m_d) else 0.0)
            day_sla_d = np.array(day_sla_d)
            res[lbl] = {
                "n": int(np.sum(mask)),
                "fcfs_mean": round(float(np.mean(tf_s)), 2), "mem_mean": round(float(np.mean(tm_s)), 2),
                "fcfs_breaches": int(np.sum(tf_s > 120.0)), "mem_breaches": int(np.sum(tm_s > 120.0)),
                "delta_breaches": int(np.sum(tm_s > 120.0) - np.sum(tf_s > 120.0)),
                "daily_sla_delta_pp": round(float(np.mean(day_sla_d)), 2),
                "day_mbb7_ci_pp": [round(x, 2) for x in circular_mbb_ci(day_sla_d, 7)],
                "earlier_5m_n": int(np.sum(dm <= -5.0)), "earlier_5m_pct": round(100.0 * float(np.mean(dm <= -5.0)), 2),
                "later_5m_n": int(np.sum(dm >= 5.0)), "later_5m_pct": round(100.0 * float(np.mean(dm >= 5.0)), 2),
                "earlier_10m_n": int(np.sum(dm <= -10.0)), "later_10m_n": int(np.sum(dm >= 10.0)),
                "earlier_15m_n": int(np.sum(dm <= -15.0)), "later_15m_n": int(np.sum(dm >= 15.0)),
            }
        return res

    may_replay_f = np.concatenate([r["enc_tats"] for r in p6_may_fcfs])
    may_replay_m = np.concatenate([r["enc_tats"] for r in p6_may_mem])
    out["point12_subgroups_may"] = {
        "coprimary_strictly_causal_rhat": subgroup_audit(rhat_raw_may["Memetic DT-GA (Primary)"]["tats"], rhat_raw_may["FCFS"]["tats"], days_may),
        "coprimary_cal_pool_30draw": sg_30,
        "secondary_replay": subgroup_audit(may_replay_m, may_replay_f, days_may),
    }

    # =========================================================================
    # V7.2 MATCHED VALID-T5 TABLE 3 FIDELITY, MISSING-T3 BREAKDOWN, STAGGERED
    # ADD-ONS, AND 9-COMPARATOR HOLM ADJUSTMENT FOR COPRIMARY ANALYSES
    # =========================================================================
    day_valid_t5_mask = {}
    day_obs_cap180_arr = {}
    for odate, day_df in inhouse.groupby("OrderDate", sort=True):
        enc_codes, uniques = pd.factorize(day_df["EncounterKey"], sort=False)
        n_enc_d = len(uniques)
        j_t2 = day_df["T2_Min"].values.astype(float)
        j_t4 = day_df["T4_Min"].values.astype(float)
        j_t5 = day_df["T5_Raw_Min"].values.astype(float)
        e_t2 = np.full(n_enc_d, 1e9); e_t4 = np.full(n_enc_d, -1e9); e_t5 = np.full(n_enc_d, np.nan)
        for idx_j in range(len(day_df)):
            ee = enc_codes[idx_j]
            if j_t2[idx_j] < e_t2[ee]: e_t2[ee] = j_t2[idx_j]
            if j_t4[idx_j] > e_t4[ee]: e_t4[ee] = j_t4[idx_j]
            if np.isfinite(j_t5[idx_j]) and (not np.isfinite(e_t5[ee]) or j_t5[idx_j] > e_t5[ee]):
                e_t5[ee] = j_t5[idx_j]
        vt5 = np.isfinite(e_t5) & ((e_t5 - e_t2) >= 5.0) & ((e_t5 - e_t2) <= 600.0)
        obs_c = (e_t4 - e_t2) + np.minimum(np.maximum(0.0, e_t5 - e_t4), 180.0)
        day_valid_t5_mask[str(odate)] = vt5
        day_obs_cap180_arr[str(odate)] = obs_c[vt5]

    def _tost15(diffs):
        arr = np.asarray(diffs, dtype=float)
        n_d = len(arr); mu = float(np.mean(arr)); se = float(np.std(arr, ddof=1) / np.sqrt(n_d))
        return float(max(1.0 - stats.t.cdf((mu + 15.0) / se, df=n_d - 1), 1.0 - stats.t.cdf((15.0 - mu) / se, df=n_d - 1)))

    t3_matched = {}
    for ep_lbl, dlist_ep, cfg_ep in [
        ("Jan-Feb", days_jf, cfg_w1), ("Mar-Apr", days_ma, cfg_w1),
        ("May", days_may, cfg_w1), ("June", days_jun, cfg_w2), ("Jul-Oct", days_jo, cfg_w2),
    ]:
        sm_l, om_l, dd_l = [], [], []
        for d in dlist_ep:
            o = simulate_day(d, cfg_ep, "FCFS")
            vt = day_valid_t5_mask[d.order_date]
            ov = day_obs_cap180_arr[d.order_date]
            sm_l.append(o.tats[vt]); om_l.append(ov)
            dd_l.append(float(np.mean(o.tats[vt])) - float(np.mean(ov)))
        sm, om = np.concatenate(sm_l), np.concatenate(om_l)
        t3_matched[ep_lbl + "_replay"] = {
            "n_valid_t5": int(len(sm)),
            "obs_mean": round(float(np.mean(om)), 2), "obs_p90": round(float(np.quantile(om, 0.90)), 2), "obs_sla": round(100.0 * float(np.mean(om > 120.0)), 2),
            "sim_mean": round(float(np.mean(sm)), 2), "sim_p90": round(float(np.quantile(sm, 0.90)), 2), "sim_sla": round(100.0 * float(np.mean(sm > 120.0)), 2),
            "bias": round(float(np.mean(dd_l)), 2), "mae": round(float(np.mean(np.abs(dd_l))), 2),
            "tost_p": round(_tost15(dd_l), 4), "ks_d": round(float(stats.ks_2samp(sm, om).statistic), 3),
        }

    for ep_lbl, dlist_ep, base_fcfs_ep, draws_ep, pred_ep, cfg_ep in [
        ("May", days_may, base_may_11["FCFS"], draws_may, sc_pred_w1, cfg_w1),
        ("Jul-Oct", days_jo, base_jo_11["FCFS"], draws_jo, sc_pred_w2, cfg_w2),
    ]:
        om_cat = np.concatenate([day_obs_cap180_arr[d.order_date] for d in dlist_ep])
        mm, mp90, msla, mb, mmae, mtost, mks = [], [], [], [], [], [], []
        for r_idx in range(N_DRAWS):
            sm_l, dd_l = [], []
            for i_d, d in enumerate(dlist_ep):
                t_m = np.maximum(5.0, base_fcfs_ep[i_d] + draws_ep[r_idx][i_d])[day_valid_t5_mask[d.order_date]]
                sm_l.append(t_m)
                dd_l.append(float(np.mean(t_m)) - float(np.mean(day_obs_cap180_arr[d.order_date])))
            sm_cat = np.concatenate(sm_l)
            mm.append(float(np.mean(sm_cat))); mp90.append(float(np.quantile(sm_cat, 0.90))); msla.append(100.0 * float(np.mean(sm_cat > 120.0)))
            mb.append(float(np.mean(dd_l))); mmae.append(float(np.mean(np.abs(dd_l))))
            mtost.append(_tost15(dd_l)); mks.append(float(stats.ks_2samp(sm_cat, om_cat).statistic))
        t3_matched[ep_lbl + "_30draw_cal"] = {
            "n_valid_t5": int(len(om_cat)),
            "sim_mean": round(float(np.mean(mm)), 2), "sim_p90": round(float(np.mean(mp90)), 2), "sim_sla": round(float(np.mean(msla)), 2),
            "bias": round(float(np.mean(mb)), 2), "mae": round(float(np.mean(mmae)), 2),
            "tost_p": round(float(np.mean(mtost)), 4), "ks_d": round(float(np.mean(mks)), 3),
        }
        # Full ex-ante matched on valid_t5
        sm_ex_l, dd_ex_l = [], []
        for d in dlist_ep:
            kd = kp_sc_map[d.order_date]
            sb = zlib.crc32(d.order_date.encode("utf-8")) & 0xFFFFFFFF
            rng_p = np.random.default_rng(sb ^ 0x55AA1234)
            p_draw = np.array([float(jf_pools[int(g)][int(rng_p.integers(0, len(jf_pools[int(g)])))]) for g in d.job_group])
            dz_ex = DayWorkload(d.order_date, d.year_month, d.n_jobs, d.n_encounters, d.job_enc, d.job_group, d.job_t2,
                                d.job_pred_dur, p_draw, d.enc_first_t2, d.enc_job_counts, np.zeros_like(d.enc_res_lag),
                                d.obs_tat_cap180, d.obs_tat_uncap)
            cfg_d = SimConfig(cfg_ep.prep_lags, cfg_ep.cadence_epochs, 1.0, cadence_mult=kd, routing="lwr")
            o_ex = simulate_day(dz_ex, cfg_d, "FCFS")
            v_end = d.enc_first_t2 + o_ex.tats
            cmax_sim = o_ex.enc_cmax
            cum_v = np.searchsorted(day_sorted_arrivals[d.order_date], cmax_sim, side="right").astype(float)
            dow_a, pvol_a, gm_a = day_gmat[d.order_date]
            uu = np.random.default_rng((sb ^ 0xA3B2026) & 0xFFFFFFFF).random(d.n_encounters)
            r_hat = np.maximum(0.0, pred_ep.sample_predictive(cmax_sim, dow_a, cum_v, pvol_a, d.enc_job_counts, gm_a, uu) - 1.0)
            t_m = np.maximum(5.0, v_end + r_hat - d.enc_first_t2)[day_valid_t5_mask[d.order_date]]
            sm_ex_l.append(t_m)
            dd_ex_l.append(float(np.mean(t_m)) - float(np.mean(day_obs_cap180_arr[d.order_date])))
        sm_ex = np.concatenate(sm_ex_l)
        t3_matched[ep_lbl + "_full_exante"] = {
            "n_valid_t5": int(len(sm_ex)),
            "sim_mean": round(float(np.mean(sm_ex)), 2), "sim_p90": round(float(np.quantile(sm_ex, 0.90)), 2), "sim_sla": round(100.0 * float(np.mean(sm_ex > 120.0)), 2),
            "bias": round(float(np.mean(dd_ex_l)), 2), "mae": round(float(np.mean(np.abs(dd_ex_l))), 2),
            "tost_p": round(_tost15(dd_ex_l), 4), "ks_d": round(float(stats.ks_2samp(sm_ex, om_cat).statistic), 3),
        }

    # Missing-T3 unidirectional vs bidirectional breakdown + 51 Device_ID=-1 + staggered add-ons
    n_tot_j = len(inhouse)
    miss_t3_mask = inhouse["T3_Min"].isna()
    unidir_mask = inhouse["ResourceGroup"].isin(["Hematology", "Coagulation", "Urinalysis"])
    bidir_sec_mask = inhouse["ResourceGroup"].isin(["Biochemistry", "Immunoassay"])
    extra51_mask = inhouse["T3_Min"].notna() & (inhouse["T3_Min"] > inhouse["T2_Min"]) & (inhouse["T4_Min"] > inhouse["T3_Min"]) & (~inhouse["Device_ID"].isin({6, 18, 21, 15, 17, 14}))
    stagger_audit = {}
    for s_lbl, dlist_s in [("all_304d", list(ws.values())), ("may_31d", days_may), ("juloct_123d", days_jo)]:
        n_e_tot = sum(d.n_encounters for d in dlist_s)
        n_e_st = sum(
            1 for d in dlist_s for ee in range(d.n_encounters)
            if (np.max(d.job_t2[d.job_enc == ee]) - np.min(d.job_t2[d.job_enc == ee])) > 1e-6
        )
        stagger_audit[s_lbl] = {"n_enc": n_e_tot, "n_staggered": n_e_st, "pct": round(100.0 * n_e_st / max(1, n_e_tot), 3)}

    # 9-comparator Holm-adjusted P values for Coprimary 1 (r_hat_i) and Coprimary 2 (30-draw cal pool)
    # Excluding Memetic DT-GA (No-Var) internal ablation variant -> exact 9 comparator family
    comps_9 = [
        "FCFS", "SPT", "EDD", "LST", "HRRN", "Completion Heuristic",
        "Standard Linear DT-GA", "Differential Evolution", "Random Search",
    ]
    def _holm_adj(pvals):
        m = len(pvals); order = np.argsort(pvals); adj = np.zeros(m); rmax = 0.0
        for r_i, idx_i in enumerate(order):
            rmax = max(rmax, min(1.0, float(pvals[idx_i]) * (m - r_i)))
            adj[idx_i] = rmax
        return adj

    rhat_raw_p_may, rhat_raw_p_all = [], []
    cal30_raw_p_may, cal30_raw_p_all = [], []
    for cname in comps_9:
        dm_r = rhat_raw_may["Memetic DT-GA (Primary)"]["day_sla"] - rhat_raw_may[cname]["day_sla"]
        da_r = np.concatenate([dm_r, rhat_raw_jo["Memetic DT-GA (Primary)"]["day_sla"] - rhat_raw_jo[cname]["day_sla"]])
        rhat_raw_p_may.append(float(perm_mod.sign_flip_permutation_wilcoxon(dm_r)))
        rhat_raw_p_all.append(float(perm_mod.sign_flip_permutation_wilcoxon(da_r)))

        # 30-draw averaged daily SLA difference vs cname
        dm_c_mat, dj_c_mat = [], []
        for r_idx in range(N_DRAWS):
            dm_c_mat.append([
                100.0 * (float(np.mean(np.maximum(5.0, base_may_11["Memetic DT-GA (Primary)"][i] + draws_may[r_idx][i]) > 120.0))
                         - float(np.mean(np.maximum(5.0, base_may_11[cname][i] + draws_may[r_idx][i]) > 120.0)))
                for i in range(len(days_may))
            ])
            dj_c_mat.append([
                100.0 * (float(np.mean(np.maximum(5.0, base_jo_11["Memetic DT-GA (Primary)"][i] + draws_jo[r_idx][i]) > 120.0))
                         - float(np.mean(np.maximum(5.0, base_jo_11[cname][i] + draws_jo[r_idx][i]) > 120.0)))
                for i in range(len(days_jo))
            ])
        dm_c = np.mean(dm_c_mat, axis=0)
        da_c = np.concatenate([dm_c, np.mean(dj_c_mat, axis=0)])
        cal30_raw_p_may.append(float(perm_mod.sign_flip_permutation_wilcoxon(dm_c)))
        cal30_raw_p_all.append(float(perm_mod.sign_flip_permutation_wilcoxon(da_c)))

    rhat_holm_may = _holm_adj(rhat_raw_p_may)
    rhat_holm_all = _holm_adj(rhat_raw_p_all)
    cal30_holm_may = _holm_adj(cal30_raw_p_may)
    cal30_holm_all = _holm_adj(cal30_raw_p_all)

    out["v72_matched_fidelity_and_audits"] = {
        "table3_matched_valid_t5": t3_matched,
        "missing_t3_breakdown": {
            "total_jobs": int(n_tot_j), "total_missing": int(miss_t3_mask.sum()), "total_missing_pct": round(100.0 * float(miss_t3_mask.mean()), 2),
            "unidir_missing": int((unidir_mask & miss_t3_mask).sum()), "unidir_pct_of_all": round(100.0 * float((unidir_mask & miss_t3_mask).sum()) / n_tot_j, 2),
            "bidir_missing": int((bidir_sec_mask & miss_t3_mask).sum()), "bidir_pct_of_all": round(100.0 * float((bidir_sec_mask & miss_t3_mask).sum()) / n_tot_j, 2),
            "extra51_count": int(extra51_mask.sum()),
            "extra51_by_group": inhouse[extra51_mask]["ResourceGroup"].value_counts().to_dict(),
        },
        "staggered_addons": stagger_audit,
        "coprimary_9comp_holm": {
            cname: {
                "rhat_may_raw_p": round(rhat_raw_p_may[i], 4), "rhat_may_holm_p": round(float(rhat_holm_may[i]), 4),
                "rhat_pooled_raw_p": round(rhat_raw_p_all[i], 4), "rhat_pooled_holm_p": round(float(rhat_holm_all[i]), 4),
                "cal30_may_raw_p": round(cal30_raw_p_may[i], 4), "cal30_may_holm_p": round(float(cal30_holm_may[i]), 4),
                "cal30_pooled_raw_p": round(cal30_raw_p_all[i], 4), "cal30_pooled_holm_p": round(float(cal30_holm_all[i]), 4),
            }
            for i, cname in enumerate(comps_9)
        },
    }

    os.makedirs(os.path.dirname(os.path.abspath(out_json_path)), exist_ok=True)
    with open(out_json_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    # Print comprehensive verification summary of EVERY paper number
    rh = out["point9_strictly_causal"]["rhat_11_policies"]
    rh_c = out["point9_strictly_causal"]["memetic_vs_fcfs_strictly_causal_rhat"]
    exa = out["point9_strictly_causal"]["strictly_causal_full_exante"]
    c30 = out["point2_30draw_cal_pool"]
    bo = out["point11_seeds_obj_disagreement"]["breach_only_objective_may_6seeds"]
    dm_d = out["point11_seeds_obj_disagreement"]["disagreement_rate_may"]
    dj_d = out["point11_seeds_obj_disagreement"]["disagreement_rate_juloct"]
    print("\n================ JMIR V7.1 UNIFIED AUDIT SUMMARY ================")
    print(f"Coprimary 1 (r_hat_i) May : Mem={rh['Memetic DT-GA (Primary)']['may_mean']:.2f}m / {rh['Memetic DT-GA (Primary)']['may_sla_pct']:.2f}% ({rh['Memetic DT-GA (Primary)']['may_breaches']}) vs FCFS={rh['FCFS']['may_mean']:.2f}m / {rh['FCFS']['may_sla_pct']:.2f}% ({rh['FCFS']['may_breaches']}) | dSLA={rh_c['may_sla_delta_pp']:+.2f}pp CI={rh_c['may_sla_mbb7_ci']} P={rh_c['may_sla_perm_p']}")
    print(f"Coprimary 2 (30-draw) May : Mem={c30['policies_11']['Memetic DT-GA (Primary)']['may_mean']:.2f}m / {c30['policies_11']['Memetic DT-GA (Primary)']['may_sla_pct']:.2f}% ({c30['policies_11']['Memetic DT-GA (Primary)']['may_breaches_mean']}) vs FCFS={c30['policies_11']['FCFS']['may_mean']:.2f}m / {c30['policies_11']['FCFS']['may_sla_pct']:.2f}% ({c30['policies_11']['FCFS']['may_breaches_mean']}) | dSLA={c30['may_sla_delta_pp']:+.2f}pp CI={c30['may_sla_mbb7_ci']} P={c30['may_sla_perm_p']} (0.05 count={c30['may_per_draw_perm_p_lt05_count']}/30)")
    print(f"Full Ex-Ante              : May FCFS={exa['may_fcfs_mean']:.2f}m/{exa['may_fcfs_sla']:.2f}% Mem={exa['may_mem_sla']:.2f}% | Jul-Oct FCFS={exa['jo_fcfs_mean']:.2f}m/{exa['jo_fcfs_sla']:.2f}%")
    print(f"MILP & LP Bounds          : May MILP={milp_check['May']['relaxed_milp_breaches']} (posthoc={milp_check['May']['posthoc_val_breaches']}, M={milp_check['May']['relaxed_mean_tat']:.2f}m) LP={milp_check['May']['lp_mean_tat_lb']:.2f}m | Jul-Oct MILP={milp_check['Jul-Oct']['relaxed_milp_breaches']} (posthoc={milp_check['Jul-Oct']['posthoc_val_breaches']}, M={milp_check['Jul-Oct']['relaxed_mean_tat']:.2f}m) LP={milp_check['Jul-Oct']['lp_mean_tat_lb']:.2f}m")
    print(f"6-Seed Coprimary (30-draw): Mem={six_seed_coprimary['Memetic_DT_GA']['may_cal_sla_mean_sd']} | DE={six_seed_coprimary['Differential_Evolution']['may_cal_sla_mean_sd']} | RS={six_seed_coprimary['Random_Search']['may_cal_sla_mean_sd']}")
    print(f"6-Seed Breach-Only (GA+NM): r_hat={bo['may_rhat_sla_mean_sd']} | 30-draw cal={bo['may_cal_sla_mean_sd']} | replay={bo['may_replay_sla_mean_sd']} (M={bo['may_replay_mean_avg']:.2f}m, worst p90={bo['may_replay_worst_p90']:.2f}m)")
    print(f"Decision Disagreement     : May={dm_d['disagreement_pct']:.2f}% ({dm_d['diff_from_fcfs']}/{dm_d['total_ge2_decisions']}) | Jul-Oct={dj_d['disagreement_pct']:.2f}% ({dj_d['diff_from_fcfs']}/{dj_d['total_ge2_decisions']})")
    print(f"T3 Masking & 30-Rep Resamp: Bio medMAE={out['point10_t3_reliability']['bidirectional_masking_experiment']['Biochemistry']['pool_median_prediction_mae']:.2f} randMAE={out['point10_t3_reliability']['bidirectional_masking_experiment']['Biochemistry']['random_draw_pool_mae']:.2f} | 30-rep r_hat={out['point10_t3_reliability']['resampling_30rep_may']['strictly_causal_rhat_sla_diff_mean_pp']:+.3f}pp")
    print(f"[+] ALL UNIFIED JMIR V7.1 AUDITS COMPLETE in {time.time() - t0:.1f}s -> {out_json_path}")


if __name__ == "__main__":
    main()
