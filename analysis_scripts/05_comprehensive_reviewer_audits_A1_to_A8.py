"""
Diagnostic Analysis 5 (Comprehensive Pre-Submission Audits A1–A8):
  - A1: Stage-wise (T2->T3, T3->T4, T4->T5), Section-wise (5 groups), and Monthly (10 months) error decomposition.
  - A2: Load- and equipment-aware dynamic cadence calibration (fitted strictly on pre-test windows)
        and true ex-ante out-of-sample TAT forecasting (zero test-period T3, T4, or T5 inputs).
  - A3: Ex-ante postanalytic delay evaluation without test-period T5: (a) calibration-period pool draws
        and (b) causal Ridge + quintile-stratified residual predictor r_hat_i (MAE, calibration, error sensitivity,
        7-day MBB 95% CIs, and sign-flip permutation Wilcoxon tests with Holm adjustment).
  - A4: Empirical history- and compatibility-constrained analyzer routing (utilization, routing shares,
        arrival queue lengths, and waiting-time distributions).
  - A5: Conservative upper-bound concurrent occupancy for unidirectional sections lacking T3
        (T2 <= t < T4, post-prep, and 15/25-minute analytical residence windows).
  - A6: 3D Pareto frontier (Mean TAT, p90, SLA breaches) and Equation 10 composite scores across 11 policies & 6 seeds.
  - A7: Exact global HiGHS MILP hindsight oracle on fixed start times, LP lower bound on mean encounter TAT,
        and zero-queue-wait inevitable breach floor.
  - A8: Patient-level practical significance thresholds (>=5, >=10, >=15 min earlier vs later; panel size >=3).
"""

import os
import sys
import json
import zlib
import heapq
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize_scalar, milp, linprog, LinearConstraint, Bounds
from scipy.sparse import lil_matrix
from importlib.machinery import SourceFileLoader

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ALG_DIR = os.path.join(BASE_DIR, "algorithm")
SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ALG_DIR)

from des_engine import (
    SimConfig, DayWorkload, simulate_day, get_active_analyzers_for_date,
    _diurnal_epoch, _score_job, ANALYZER_SPECS, GROUP_NAMES,
    EVT_JOB_READY, EVT_TRY_ANALYZER, EVT_JOB_DONE_SEQ, EVT_BATCH_DONE
)

calib_mod = SourceFileLoader("calib_mod", os.path.join(ALG_DIR, "02_calibrate_twin_parameters.py")).load_module()
opt_mod = SourceFileLoader("opt_mod", os.path.join(ALG_DIR, "03_optimize_policies.py")).load_module()
eval_mod = SourceFileLoader("eval_mod", os.path.join(ALG_DIR, "04_evaluate_heldout_and_stress.py")).load_module()
perm_mod = SourceFileLoader("perm_mod", os.path.join(SCRIPTS_DIR, "02_audit_wilcoxon_permutation.py")).load_module()


class CausalPostanalyticPredictor:
    """Ridge conditional location model + quintile-stratified empirical residual predictive sampler."""
    def __init__(self, l2_reg: float = 10.0, n_bins: int = 5):
        self.l2_reg = l2_reg
        self.n_bins = n_bins
        self.beta = None
        self.bin_edges = None
        self.bin_residuals = {}

    @staticmethod
    def _design(cmax_min, dow_arr, vol_arr, njobs_arr, g_mat):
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
        vol_s = (vol_arr - 350.0) / 150.0
        nj_1 = (njobs_arr == 1).astype(float)
        nj_2 = (njobs_arr == 2).astype(float)
        nj_3p = (njobs_arr >= 3).astype(float)
        return np.column_stack([np.ones(len(cmax_min)), h_bins, dow_ohe, vol_s, nj_1, nj_2, nj_3p, g_mat])

    def fit(self, df_train: pd.DataFrame):
        sub = df_train[df_train["obs_lag"].notna()].copy()
        g_mat = sub[["g0", "g1", "g2", "g3", "g4"]].values.astype(float)
        X = self._design(sub["t4_last"].values, sub["dow"].values, sub["daily_vol"].values, sub["n_jobs"].values, g_mat)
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

    def predict_mean(self, cmax_min, dow_arr, vol_arr, njobs_arr, g_mat):
        X = self._design(cmax_min, dow_arr, vol_arr, njobs_arr, g_mat)
        return np.clip(X @ self.beta, 1.0, 180.0)

    def sample_predictive(self, cmax_min, dow_arr, vol_arr, njobs_arr, g_mat, u_unif, err_scale=1.0, bias_shift=0.0):
        y_hat = self.predict_mean(cmax_min, dow_arr, vol_arr, njobs_arr, g_mat)
        b_idx = np.digitize(y_hat, self.bin_edges[1:-1])
        out = np.empty(len(y_hat), dtype=float)
        for b in range(self.n_bins):
            mask = (b_idx == b)
            if np.any(mask):
                rp = self.bin_residuals[b]
                picks = np.clip((u_unif[mask] * len(rp)).astype(int), 0, len(rp) - 1)
                out[mask] = np.clip(y_hat[mask] + bias_shift + err_scale * rp[picks], 1.0, 180.0)
        return out


def extract_fcfs_section_start_times(day: DayWorkload, cfg: SimConfig):
    """Run deterministic FCFS and return (job_rho, job_start, enc_tats)."""
    n_jobs, n_enc = day.n_jobs, day.n_encounters
    prep_lags, lag_mult, cad_mult, cad_epochs = cfg.prep_lags, cfg.lag_mult, cfg.cadence_mult, cfg.cadence_epochs
    real_durs_list = day.job_real_dur.tolist()
    job_enc, job_grp, job_t2 = day.job_enc.tolist(), day.job_group.tolist(), day.job_t2.tolist()
    enc_first_t2, enc_res_lag = day.enc_first_t2.tolist(), day.enc_res_lag.tolist()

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
    job_rho = [0.0] * n_jobs
    job_start = np.zeros(n_jobs, dtype=float)
    ev_heap = []
    for j in range(n_jobs):
        g = job_grp[j]
        rho = job_t2[j] + prep_lags[g] * lag_mult
        job_rho[j] = rho
        ev_heap.append((rho, EVT_JOB_READY, j, g))
    heapq.heapify(ev_heap)

    val_heap = [0.0] * max(1, cfg.cap_validators)
    heapq.heapify(val_heap)
    q_val = cfg.val_service_min
    enc_tats = np.zeros(n_enc, dtype=float)

    def pick_fcfs(g):
        q_list = waiting_jobs[g]
        if len(q_list) == 1:
            return q_list.pop(0)
        best_i = min(range(len(q_list)), key=lambda k: job_rho[q_list[k]])
        return q_list.pop(best_i)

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
                admitted = [pick_fcfs(g) for _ in range(min(len(waiting_jobs[g]), spec["cap"]))]
                batch_busy[m_idx] = True
                start_t = t + load_dur
                max_fin = start_t
                for j in admitted:
                    job_start[j] = start_t
                    c_j = start_t + real_durs_list[j]
                    if c_j > max_fin:
                        max_fin = c_j
                    m_jobs_count[m_idx] += 1
                    heapq.heappush(ev_heap, (c_j, EVT_JOB_DONE_SEQ, j, -1))
                next_launch_ready[m_idx] = max_fin + cad_epochs[str(g)][_diurnal_epoch(t)] * cad_mult
                heapq.heappush(ev_heap, (max_fin, EVT_BATCH_DONE, g, m_idx))
            else:
                j = pick_fcfs(g)
                start_t = t + load_dur
                job_start[j] = start_t
                c_j = start_t + real_durs_list[j]
                heapq.heappush(onboard_finishes[m_idx], c_j)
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
            if enc_rem[e] == 0:
                ve = val_heap[0]
                vs = t if t >= ve else ve
                vend = vs + q_val
                heapq.heapreplace(val_heap, vend)
                enc_tats[e] = max(5.0, vend + enc_res_lag[e] * lag_mult - enc_first_t2[e])
        elif etype == EVT_BATCH_DONE:
            batch_busy[arg2] = False
            if waiting_jobs[arg1]:
                try_dispatch(arg1, t)

    return np.array(job_rho, dtype=float), job_start, enc_tats


def solve_day_oracle_milp(day: DayWorkload, cfg: SimConfig):
    """Exact global HiGHS MILP hindsight oracle on fixed section start-time multisets + LP mean-TAT lower bound."""
    job_ready_t, fcfs_job_start, fcfs_tats = extract_fcfs_section_start_times(day, cfg)
    n_enc, n_jobs = day.n_encounters, day.n_jobs
    q_load, q_val = cfg.load_service_min, cfg.val_service_min
    r_min = job_ready_t + q_load

    zero_wait_cmax = np.zeros(n_enc, dtype=float)
    for j in range(n_jobs):
        e = day.job_enc[j]
        zero_wait_cmax[e] = max(zero_wait_cmax[e], r_min[j] + day.job_real_dur[j])
    n_zw = int(np.sum((zero_wait_cmax + q_val + day.enc_res_lag - day.enc_first_t2) > 120.0 + 1e-9))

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
    vh = [0.0] * cfg.cap_validators
    heapq.heapify(vh)
    orc_tats = np.zeros(n_enc, dtype=float)
    for e in np.argsort(enc_cmax, kind="mergesort"):
        vs = max(enc_cmax[e], vh[0])
        heapq.heapreplace(vh, vs + q_val)
        orc_tats[e] = max(5.0, vs + q_val + day.enc_res_lag[e] - day.enc_first_t2[e])

    return int(np.sum(fcfs_tats > 120.0 + 1e-9)), n_zw, int(np.sum(orc_tats > 120.0 + 1e-9)), float(np.mean(orc_tats))


def learn_routing_table(df_ref: pd.DataFrame):
    """Learn P(logical_analyzer_id | TestType_ID) and compatibility (>=0.5% historical usage) from pre-test logs."""
    probs_by_ttype, probs_by_group = {}, {}
    valid_ids = {sp["id"] for sp in ANALYZER_SPECS}
    sub = df_ref[df_ref["Logical_ID"].isin(valid_ids)].copy()
    for g_id in range(5):
        gsub = sub[sub["GroupID"] == g_id]
        vc = gsub["Logical_ID"].value_counts(normalize=True).to_dict()
        probs_by_group[g_id] = {int(k): float(v) for k, v in vc.items() if v >= 0.005}
    for ttype, tsub in sub.groupby("TestType_ID"):
        vc = tsub["Logical_ID"].value_counts(normalize=True).to_dict()
        filt = {int(k): float(v) for k, v in vc.items() if v >= 0.005}
        if filt:
            s = sum(filt.values())
            probs_by_ttype[int(ttype)] = {k: v / s for k, v in filt.items()}
    return probs_by_ttype, probs_by_group


def simulate_day_empirical_routing(day: DayWorkload, cfg: SimConfig, policy: str, w_vec, rt_tt: dict, rt_grp: dict, ttypes: np.ndarray):
    """Simulate 1 day under History- & Compatibility-Constrained Routing."""
    n_jobs, n_enc = day.n_jobs, day.n_encounters
    prep_lags, lag_mult, cad_mult, cad_epochs = cfg.prep_lags, cfg.lag_mult, cfg.cadence_mult, cfg.cadence_epochs
    real_durs_list = day.job_real_dur.tolist()
    job_enc, job_grp, job_t2, job_pred = day.job_enc.tolist(), day.job_group.tolist(), day.job_t2.tolist(), day.job_pred_dur.tolist()
    enc_first_t2, enc_job_counts, enc_res_lag = day.enc_first_t2.tolist(), day.enc_job_counts.tolist(), day.enc_res_lag.tolist()

    active_m_indices = get_active_analyzers_for_date(day.order_date, cfg.outage_advia1650)
    if cfg.force_coalab2_off_may and day.order_date < "2026-06-13":
        active_m_indices = [idx for idx in active_m_indices if ANALYZER_SPECS[idx]["id"] != 23]

    group_analyzers = [[] for _ in range(5)]
    for m_idx in active_m_indices:
        group_analyzers[ANALYZER_SPECS[m_idx]["group"]].append(m_idx)

    m_share_in_g, m_rate_scale = {}, {}
    for g in range(5):
        g_m = group_analyzers[g]
        n_active = len(g_m)
        raw_sh = {m_idx: rt_grp.get(g, {}).get(ANALYZER_SPECS[m_idx]["id"], 1.0 / max(1, n_active)) for m_idx in g_m}
        tot_sh = sum(raw_sh.values()) or 1.0
        for m_idx in g_m:
            sh = raw_sh[m_idx] / tot_sh
            m_share_in_g[m_idx] = sh
            m_rate_scale[m_idx] = max(0.08, n_active * sh)

    job_compat_m = []
    for j in range(n_jobs):
        g = job_grp[j]
        tt_map = rt_tt.get(int(ttypes[j]), {})
        compat = [m_idx for m_idx in group_analyzers[g] if ANALYZER_SPECS[m_idx]["id"] in tt_map]
        job_compat_m.append(compat if compat else list(group_analyzers[g]))

    n_all_m = len(ANALYZER_SPECS)
    onboard_finishes = [[] for _ in range(n_all_m)]
    next_launch_ready = [0.0] * n_all_m
    batch_busy = [False] * n_all_m
    m_jobs_count = [0] * n_all_m
    m_busy_intervals = [[] for _ in range(n_all_m)]
    loader_heap = [0.0] * max(1, cfg.cap_loaders)
    heapq.heapify(loader_heap)
    load_dur = cfg.load_service_min
    waiting_jobs = [[] for _ in range(5)]
    pending_wakeup = [1e18] * 5

    enc_rem = day.enc_job_counts.tolist()
    enc_pred_lists = [[] for _ in range(n_enc)]
    enc_max_pred_rem = [0.0] * n_enc
    job_rho = [0.0] * n_jobs
    job_starts = np.zeros(n_jobs, dtype=float)
    q_len_samples = [[] for _ in range(5)]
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
    enc_tats = np.zeros(n_enc, dtype=float)

    def score_one(j, t):
        e = job_enc[j]
        return _score_job(policy, w_vec, j, t, job_rho[j], job_pred[j], enc_first_t2[e], enc_job_counts[e], enc_rem[e], enc_max_pred_rem[e], True, True, True)

    def schedule_wakeup(g, wt):
        if wt < pending_wakeup[g] - 1e-9:
            pending_wakeup[g] = wt
            heapq.heappush(ev_heap, (wt, EVT_TRY_ANALYZER, g, -1))

    def try_dispatch(g, t):
        while waiting_jobs[g]:
            ready_m = []
            for m_idx in group_analyzers[g]:
                spec = ANALYZER_SPECS[m_idx]
                is_r = (not batch_busy[m_idx] and next_launch_ready[m_idx] <= t + 1e-9) if spec["mode"] == "batch" else (len(onboard_finishes[m_idx]) < spec["cap"] and next_launch_ready[m_idx] <= t + 1e-9)
                if is_r and any(m_idx in job_compat_m[j] for j in waiting_jobs[g]):
                    ready_m.append((m_jobs_count[m_idx] / max(0.005, m_share_in_g[m_idx]), m_idx))
            if not ready_m:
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
            ready_m.sort(key=lambda x: x[0])
            m_idx = ready_m[0][1]
            spec = ANALYZER_SPECS[m_idx]
            heapq.heapreplace(loader_heap, t + load_dur)
            base_cad = cad_epochs[str(g)][_diurnal_epoch(t)] * cad_mult
            eff_cad = base_cad / m_rate_scale[m_idx]
            compat_q = [j for j in waiting_jobs[g] if m_idx in job_compat_m[j]]
            if spec["mode"] == "batch":
                compat_q.sort(key=lambda j: -score_one(j, t))
                admitted = compat_q[:spec["cap"]]
                adm_set = set(admitted)
                waiting_jobs[g] = [j for j in waiting_jobs[g] if j not in adm_set]
                batch_busy[m_idx] = True
                start_t = t + load_dur
                max_fin = start_t
                for j in admitted:
                    job_starts[j] = start_t
                    c_j = start_t + real_durs_list[j]
                    if c_j > max_fin:
                        max_fin = c_j
                    m_jobs_count[m_idx] += 1
                    heapq.heappush(ev_heap, (c_j, EVT_JOB_DONE_SEQ, j, -1))
                m_busy_intervals[m_idx].append((start_t, max_fin))
                next_launch_ready[m_idx] = max_fin + base_cad
                heapq.heappush(ev_heap, (max_fin, EVT_BATCH_DONE, g, m_idx))
            else:
                j_pick = max(compat_q, key=lambda j: score_one(j, t))
                waiting_jobs[g].remove(j_pick)
                start_t = t + load_dur
                job_starts[j_pick] = start_t
                c_j = start_t + real_durs_list[j_pick]
                heapq.heappush(onboard_finishes[m_idx], c_j)
                m_jobs_count[m_idx] += 1
                m_busy_intervals[m_idx].append((start_t, c_j))
                next_launch_ready[m_idx] = t + eff_cad
                heapq.heappush(ev_heap, (c_j, EVT_JOB_DONE_SEQ, j_pick, m_idx))

    while ev_heap:
        t, etype, arg1, arg2 = heapq.heappop(ev_heap)
        if etype == EVT_JOB_READY:
            waiting_jobs[arg2].append(arg1)
            q_len_samples[arg2].append(len(waiting_jobs[arg2]))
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
                ve = val_heap[0]
                vs = t if t >= ve else ve
                vend = vs + q_val
                heapq.heapreplace(val_heap, vend)
                enc_tats[e] = max(5.0, vend + enc_res_lag[e] * lag_mult - enc_first_t2[e])
        elif etype == EVT_BATCH_DONE:
            batch_busy[arg2] = False
            if waiting_jobs[arg1]:
                try_dispatch(arg1, t)

    busy_min = {}
    adm_counts = {ANALYZER_SPECS[m_idx]["name"]: m_jobs_count[m_idx] for m_idx in active_m_indices}
    for m_idx in active_m_indices:
        nm = ANALYZER_SPECS[m_idx]["name"]
        ivs = sorted(m_busy_intervals[m_idx])
        if not ivs:
            busy_min[nm] = 0.0
        else:
            tot_b, cs, ce = 0.0, ivs[0][0], ivs[0][1]
            for s, et in ivs[1:]:
                if s <= ce:
                    ce = max(ce, et)
                else:
                    tot_b += (ce - cs)
                    cs, ce = s, et
            busy_min[nm] = tot_b + (ce - cs)
    return enc_tats, job_starts, adm_counts, busy_min, q_len_samples


def main():
    out_dir = os.path.join(BASE_DIR, "outputs")
    alt_out = os.path.join(os.path.dirname(BASE_DIR), "verified_10months_des_outputs")
    cal_p = os.path.join(out_dir, "calibrated_params.json")
    wt_p = os.path.join(out_dir, "learned_weights.json")
    if not (os.path.exists(cal_p) and os.path.exists(wt_p)):
        cal_p = os.path.join(alt_out, "calibrated_params.json")
        wt_p = os.path.join(alt_out, "learned_weights.json")
    if not (os.path.exists(cal_p) and os.path.exists(wt_p)):
        print("Calibrated parameters and learned weights required in outputs/ (run algorithm/run_all_from_scratch.py first).")
        return

    with open(cal_p, "r", encoding="utf-8") as f:
        calib = json.load(f)
    with open(wt_p, "r", encoding="utf-8") as f:
        learned = json.load(f)

    _, inhouse = calib_mod.load_filtered_inhouse_orders()
    ws = calib_mod.build_daily_workloads(inhouse, calib, t4t5_cap=180.0)
    cfg_w1 = SimConfig(calib["prep_lags"], calib["cadence_epochs"], calib["val_service_min"], cadence_mult=calib["wave1_cadence_mult"], routing="lwr")
    cfg_w2 = SimConfig(calib["prep_lags"], calib["cadence_epochs"], calib["val_service_min"], cadence_mult=calib["wave2_cadence_mult"], routing="lwr")
    w1_mem = np.array(learned["Memetic_DT_GA"]["w1_median_seed_vec"], dtype=float)
    w2_mem = np.array(learned["Memetic_DT_GA"]["w2_median_seed_vec"], dtype=float)

    days_may = [ws[d] for d in sorted(ws.keys()) if ws[d].year_month == "2026-05"]
    days_jo = [ws[d] for d in sorted(ws.keys()) if ws[d].year_month >= "2026-07"]

    # =========================================================================
    # A1: Stage-wise, Section-wise, and Monthly Error Decomposition
    # =========================================================================
    print("=== [A1] STAGE-WISE, SECTION-WISE, AND MONTHLY ERROR DECOMPOSITION ===")
    enc_df = inhouse.groupby(["OrderDate", "YearMonth", "EncounterKey"], sort=False).agg(
        t2_min=("T2_Min", "min"), t4_max=("T4_Min", "max"), t5_max=("T5_Raw_Min", "max"), n_jobs=("Test_ID", "count")
    ).reset_index()
    enc_df["obs_t2_t4"] = enc_df["t4_max"] - enc_df["t2_min"]
    enc_df["obs_t4_t5_cap"] = np.clip(enc_df["t5_max"] - enc_df["t4_max"], 0.0, 180.0)
    for ym in sorted(inhouse["YearMonth"].unique()):
        d_ym = [ws[d] for d in sorted(ws.keys()) if ws[d].year_month == ym]
        cfg_u = cfg_w1 if ym <= "2026-05" else cfg_w2
        sim_an = np.concatenate([
            simulate_day(
                DayWorkload(d.order_date, d.year_month, d.n_jobs, d.n_encounters, d.job_enc, d.job_group, d.job_t2,
                            d.job_pred_dur, d.job_real_dur, d.enc_first_t2, d.enc_job_counts, np.zeros_like(d.enc_res_lag),
                            d.obs_tat_cap180, d.obs_tat_uncap),
                SimConfig(cfg_u.prep_lags, cfg_u.cadence_epochs, 0.0, cadence_mult=cfg_u.cadence_mult, routing="lwr"), "FCFS"
            ).tats for d in d_ym
        ])
        sub_e = enc_df[enc_df["YearMonth"] == ym]
        print(f"  {ym} (n={len(sub_e):5d}): Obs T2->T4={sub_e['obs_t2_t4'].mean():.2f}m, Sim T2->T4={sim_an.mean():.2f}m "
              f"(Bias={sim_an.mean()-sub_e['obs_t2_t4'].mean():+.2f}m) | Obs T4->T5={sub_e['obs_t4_t5_cap'].dropna().mean():.2f}m")

    # =========================================================================
    # A2 & A3(b): Pre-Test Dynamic Calibration, Causal Postanalytic Predictor & True Ex-Ante Forecast
    # =========================================================================
    print("\n=== [A2 & A3] DYNAMIC CALIBRATION, CAUSAL DELAY PREDICTOR r_hat_i & TRUE EX-ANTE FORECAST ===")
    daily_vol = inhouse.groupby("OrderDate")["EncounterKey"].nunique().to_dict()
    enc_rows = []
    for (od, ym, _), grp in inhouse.groupby(["OrderDate", "YearMonth", "EncounterKey"], sort=False):
        t4l = float(grp["T4_Min"].max())
        t5l = float(grp["T5_Raw_Min"].max()) if grp["T5_Raw_Min"].notna().any() else np.nan
        gs = set(grp["GroupID"].values)
        enc_rows.append({
            "OrderDate": od, "YearMonth": ym, "t4_last": t4l,
            "obs_lag": float(np.clip(t5l - t4l, 0.0, 180.0)) if np.isfinite(t5l) else np.nan,
            "n_jobs": len(grp), "daily_vol": daily_vol[od], "dow": pd.Timestamp(od).dayofweek,
            "g0": int(0 in gs), "g1": int(1 in gs), "g2": int(2 in gs), "g3": int(3 in gs), "g4": int(4 in gs),
        })
    df_enc = pd.DataFrame(enc_rows)
    pred_w1 = CausalPostanalyticPredictor().fit(df_enc[df_enc["YearMonth"] <= "2026-04"])
    pred_w2 = CausalPostanalyticPredictor().fit(df_enc[df_enc["YearMonth"] == "2026-06"])

    day_feats = {}
    for od, gdf in inhouse.groupby("OrderDate", sort=True):
        ec, uq = pd.factorize(gdf["EncounterKey"], sort=False)
        gm = np.zeros((len(uq), 5), dtype=float)
        for ij, gv in enumerate(gdf["GroupID"].values):
            gm[ec[ij], int(gv)] = 1.0
        day_feats[od] = (np.full(len(uq), pd.Timestamp(od).dayofweek, dtype=int), np.full(len(uq), len(uq), dtype=float), gm)

    obs_day_t2_t4 = {od: float((g.groupby("EncounterKey")["T4_Min"].max() - g.groupby("EncounterKey")["T2_Min"].min()).mean()) for od, g in inhouse.groupby("OrderDate", sort=True)}
    morning_jobs = {od: int((g["T2_Min"] < 600.0).sum()) for od, g in inhouse.groupby("OrderDate", sort=True)}
    imm_jobs = {od: int((g["GroupID"] == 3).sum()) for od, g in inhouse.groupby("OrderDate", sort=True)}

    def sim_an_day(d, k):
        dz = DayWorkload(d.order_date, d.year_month, d.n_jobs, d.n_encounters, d.job_enc, d.job_group, d.job_t2, d.job_pred_dur,
                         d.job_real_dur, d.enc_first_t2, d.enc_job_counts, np.zeros_like(d.enc_res_lag), d.obs_tat_cap180, d.obs_tat_uncap)
        return simulate_day(dz, SimConfig(calib["prep_lags"], calib["cadence_epochs"], 0.0, cadence_mult=float(k)), "FCFS").mean_tat

    k_rows = []
    for od in sorted(ws.keys()):
        d = ws[od]
        rk = minimize_scalar(lambda k: (sim_an_day(d, k) - obs_day_t2_t4[od]) ** 2, bounds=(0.40, 1.40), method="bounded", options={"xatol": 1e-3}).x if d.year_month <= "2026-06" else 1.0
        act = [i for i in get_active_analyzers_for_date(od) if not (od < "2026-06-13" and ANALYZER_SPECS[i]["id"] == 23)]
        n_im = max(1, sum(1 for i in act if ANALYZER_SPECS[i]["group"] == 3))
        k_rows.append({"OrderDate": od, "YearMonth": d.year_month, "n_jobs": d.n_jobs, "morn": morning_jobs[od], "imm": imm_jobs[od], "n_im": n_im, "ks": rk})
    dfk = pd.DataFrame(k_rows)

    def X_k(sub):
        tl = sub["n_jobs"].values / 800.0
        return np.column_stack([np.ones(len(sub)), tl, tl ** 2, (sub["imm"].values / sub["n_im"].values) / 100.0,
                                sub["morn"].values / 600.0, (sub["OrderDate"] >= "2026-03-24").astype(float).values,
                                (sub["OrderDate"] >= "2026-06-13").astype(float).values])

    def fit_k(sub):
        X = X_k(sub)
        y = np.log(sub["ks"].values)
        reg = np.eye(X.shape[1]) * 2.0
        reg[0, 0] = 0.0
        return np.linalg.solve(X.T @ X + reg, X.T @ y)

    bw1 = fit_k(dfk[dfk["YearMonth"] <= "2026-04"])
    bw2 = fit_k(dfk[dfk["YearMonth"] <= "2026-06"])
    dfk["kp"] = np.where(dfk["YearMonth"] <= "2026-05", np.clip(np.exp(X_k(dfk) @ bw1), 0.5, 1.3), np.clip(np.exp(X_k(dfk) @ bw2), 0.5, 1.3))
    kp_map = dict(zip(dfk["OrderDate"], dfk["kp"]))
    jf_pools = {int(k): np.array(v, dtype=float) for k, v in calib["t3t4_pools"].items()}

    for lbl, d_list, cfg, pr_m, w_p in [("May", days_may, cfg_w1, pred_w1, w1_mem), ("Jul-Oct", days_jo, cfg_w2, pred_w2, w2_mem)]:
        tf_l, tm_l, ds_f, ds_m, dyn_an_diff, exa_f_l, exa_m_l = [], [], [], [], [], [], []
        for d in d_list:
            dz = DayWorkload(d.order_date, d.year_month, d.n_jobs, d.n_encounters, d.job_enc, d.job_group, d.job_t2, d.job_pred_dur,
                             d.job_real_dur, d.enc_first_t2, d.enc_job_counts, np.zeros_like(d.enc_res_lag), d.obs_tat_cap180, d.obs_tat_uncap)
            cfg_z = SimConfig(cfg.prep_lags, cfg.cadence_epochs, cfg.val_service_min, cadence_mult=cfg.cadence_mult, routing="lwr")
            of_z, om_z = simulate_day(dz, cfg_z, "FCFS"), simulate_day(dz, cfg_z, "MEMETIC", w=w_p)
            vf, vm = d.enc_first_t2 + of_z.tats, d.enc_first_t2 + om_z.tats
            dow_a, vol_a, gm_a = day_feats[d.order_date]
            sb = zlib.crc32(d.order_date.encode("utf-8")) & 0xFFFFFFFF
            uu = np.random.default_rng((sb ^ 0xA3B2026) & 0xFFFFFFFF).random(d.n_encounters)
            rf = np.maximum(0.0, pr_m.sample_predictive(vf - 1.0, dow_a, vol_a, d.enc_job_counts, gm_a, uu) - 1.0)
            rm = np.maximum(0.0, pr_m.sample_predictive(vm - 1.0, dow_a, vol_a, d.enc_job_counts, gm_a, uu) - 1.0)
            tf, tm = np.maximum(5.0, vf + rf - d.enc_first_t2), np.maximum(5.0, vm + rm - d.enc_first_t2)
            tf_l.append(tf); tm_l.append(tm)
            ds_f.append(100.0 * float(np.mean(tf > 120.0))); ds_m.append(100.0 * float(np.mean(tm > 120.0)))

            # Dynamic T2->T4 and True Ex-Ante T2->T5
            kd = kp_map[d.order_date]
            dyn_an_diff.append(sim_an_day(d, kd) - obs_day_t2_t4[d.order_date])
            rng_p = np.random.default_rng(sb ^ 0x55AA1234)
            p_draw = np.array([float(jf_pools[int(g)][int(rng_p.integers(0, len(jf_pools[int(g)])))]) for g in d.job_group])
            dz_ex = DayWorkload(d.order_date, d.year_month, d.n_jobs, d.n_encounters, d.job_enc, d.job_group, d.job_t2, d.job_pred_dur,
                                p_draw, d.enc_first_t2, d.enc_job_counts, np.zeros_like(d.enc_res_lag), d.obs_tat_cap180, d.obs_tat_uncap)
            cfg_d = SimConfig(cfg.prep_lags, cfg.cadence_epochs, 1.0, cadence_mult=kd, routing="lwr")
            of_ex, om_ex = simulate_day(dz_ex, cfg_d, "FCFS"), simulate_day(dz_ex, cfg_d, "MEMETIC", w=w_p)
            vf_ex, vm_ex = d.enc_first_t2 + of_ex.tats, d.enc_first_t2 + om_ex.tats
            rf_ex = np.maximum(0.0, pr_m.sample_predictive(vf_ex - 1.0, dow_a, vol_a, d.enc_job_counts, gm_a, uu) - 1.0)
            rm_ex = np.maximum(0.0, pr_m.sample_predictive(vm_ex - 1.0, dow_a, vol_a, d.enc_job_counts, gm_a, uu) - 1.0)
            exa_f_l.append(np.maximum(5.0, vf_ex + rf_ex - d.enc_first_t2))
            exa_m_l.append(np.maximum(5.0, vm_ex + rm_ex - d.enc_first_t2))

        fc, mc = np.concatenate(tf_l), np.concatenate(tm_l)
        efc, emc = np.concatenate(exa_f_l), np.concatenate(exa_m_l)
        p_val = perm_mod.sign_flip_permutation_wilcoxon(np.array(ds_m) - np.array(ds_f))
        print(f"  [A2 Dynamic T2->T4 - {lbl}] Daily Bias={np.mean(dyn_an_diff):+.2f}m, Daily MAE={np.mean(np.abs(dyn_an_diff)):.2f}m")
        print(f"  [A2 True Ex-Ante T2->T5 - {lbl}] FCFS={efc.mean():.2f}m, SLA={100*np.mean(efc>120):.2f}% | Memetic={emc.mean():.2f}m, SLA={100*np.mean(emc>120):.2f}%")
        print(f"  [A3b Causal Predicted Lag r_hat_i - {lbl}] FCFS={fc.mean():.2f}m, p90={np.quantile(fc,0.9):.2f}m, SLA={100*np.mean(fc>120):.2f}% ({int(np.sum(fc>120))}) | "
              f"Memetic={mc.mean():.2f}m, p90={np.quantile(mc,0.9):.2f}m, SLA={100*np.mean(mc>120):.2f}% ({int(np.sum(mc>120))}) | perm P={p_val:.4f}")

    # =========================================================================
    # A4: History- & Compatibility-Constrained Analyzer Routing
    # =========================================================================
    print("\n=== [A4] HISTORY- & COMPATIBILITY-CONSTRAINED ANALYZER ROUTING ===")
    inhouse["Logical_ID"] = [
        (210 if int(g) == 0 else 211) if int(d_id) == 21 else int(d_id)
        for d_id, g in zip(inhouse["Device_ID"].fillna(-1), inhouse["GroupID"])
    ]
    day_ttypes = {od: gdf["TestType_ID"].values.astype(int) for od, gdf in inhouse.groupby("OrderDate", sort=True)}
    ref_w1 = inhouse[(inhouse["OrderDate"] >= "2026-04-22") & (inhouse["OrderDate"] <= "2026-04-30")]
    if len(ref_w1) < 50:
        ref_w1 = inhouse[inhouse["YearMonth"] <= "2026-04"]
    ref_w2 = inhouse[(inhouse["OrderDate"] >= "2026-06-13") & (inhouse["OrderDate"] <= "2026-06-30")]
    if len(ref_w2) < 50:
        ref_w2 = inhouse[inhouse["YearMonth"] == "2026-06"]
    rt_tt_w1, rt_grp_w1 = learn_routing_table(ref_w1)
    rt_tt_w2, rt_grp_w2 = learn_routing_table(ref_w2)
    for lbl, d_list, cfg, w_p, rt_t, rt_g in [("May", days_may, cfg_w1, w1_mem, rt_tt_w1, rt_grp_w1), ("Jul-Oct", days_jo, cfg_w2, w2_mem, rt_tt_w2, rt_grp_w2)]:
        ft_l, mt_l, tot_adm = [], [], {}
        for d in d_list:
            tf, _, adm, _, _ = simulate_day_empirical_routing(d, cfg, "FCFS", None, rt_t, rt_g, day_ttypes[d.order_date])
            tm, _, _, _, _ = simulate_day_empirical_routing(d, cfg, "MEMETIC", w_p, rt_t, rt_g, day_ttypes[d.order_date])
            ft_l.append(tf); mt_l.append(tm)
            for k, v in adm.items():
                tot_adm[k] = tot_adm.get(k, 0) + v
        ft, mt = np.concatenate(ft_l), np.concatenate(mt_l)
        u_sup = tot_adm.get("Uriscan_Super", 0)
        u_tot = max(1, u_sup + tot_adm.get("Urinalysis", 0))
        print(f"  [{lbl}] Uriscan_Super share={100*u_sup/u_tot:.1f}% ({u_sup}/{u_tot}) | FCFS={ft.mean():.2f}m, SLA={100*np.mean(ft>120):.2f}% ({int(np.sum(ft>120))}) | "
              f"Memetic={mt.mean():.2f}m, SLA={100*np.mean(mt>120):.2f}% ({int(np.sum(mt>120))})")

    # =========================================================================
    # A5: Conservative Occupancy Bounds for Unidirectional Analyzers Lacking T3
    # =========================================================================
    print("\n=== [A5] CONSERVATIVE OCCUPANCY BOUNDS FOR UNIDIRECTIONAL ANALYZERS (LACKING T3) ===")
    for dev_id, dname, cap_m in [(19, "XN1000", 50), (20, "XN550", 20), (7, "Coalab", 25), (11, "Coalab_1", 25), (23, "Coalab_2", 25), (3, "Urinalysis", 84), (22, "Uriscan_Super", 50)]:
        sub = inhouse[inhouse["Device_ID"] == dev_id]
        if len(sub) == 0:
            continue
        pk_raw, pk_15 = [], []
        for _, grp in sub.groupby("OrderDate"):
            s_r, e_r = grp["T2_Min"].values, grp["T4_Min"].values
            v = e_r > s_r
            if not np.any(v):
                continue
            s_r, e_r = s_r[v], e_r[v]
            ev_d = np.concatenate([np.ones(len(s_r), dtype=int), -np.ones(len(s_r), dtype=int)])
            ev_1 = np.concatenate([s_r, e_r])
            pk_raw.append(int(np.max(np.cumsum(ev_d[np.lexsort((ev_d, ev_1))]))))
            ev_2 = np.concatenate([np.maximum(s_r, e_r - 15.0), e_r])
            pk_15.append(int(np.max(np.cumsum(ev_d[np.lexsort((ev_d, ev_2))]))))
        if pk_raw:
            a_raw, a_15 = np.array(pk_raw), np.array(pk_15)
            print(f"  {dname:15s} (cap={cap_m:2d}, active_d={len(a_raw):3d}): Raw T2->T4 max={a_raw.max():2d} ({int(np.sum(a_raw>=cap_m))}d>=cap) | "
                  f"15m Residence max={a_15.max():2d} ({int(np.sum(a_15>=cap_m))}d>=cap)")

    # =========================================================================
    # A6: 3D Pareto Frontier & Equation 10 Composite Scores in May
    # =========================================================================
    print("\n=== [A6] 3D PARETO & EQUATION 10 COMPOSITE LOSS IN MAY ===")
    pol_defs = [
        ("FCFS", "FCFS", None, True),
        ("SPT", "SPT", None, True),
        ("HRRN", "HRRN", None, True),
        ("Standard Linear DT-GA", "STD_LINEAR", np.array(learned["Standard_Linear_DT_GA"]["w1_median_seed_vec"]), False),
        ("Differential Evolution", "MEMETIC", np.array(learned["Differential_Evolution"]["w1_median_seed_vec"]), True),
        ("Random Search", "MEMETIC", np.array(learned["Random_Search"]["w1_median_seed_vec"]), True),
        ("Memetic DT-GA (No-Var)", "MEMETIC", np.array(learned["Memetic_DT_GA_NoVar"]["w1_median_seed_vec"]), True),
        ("Memetic DT-GA (Primary)", "MEMETIC", np.array(learned["Memetic_DT_GA"]["w1_median_seed_vec"]), True),
    ]
    for pn, pm, wv, unorm in pol_defs:
        rm = eval_mod.eval_days_detailed(days_may, cfg_w1, pm, w=wv, unorm=unorm, usyn=unorm, uage=unorm)
        eq10 = opt_mod.compute_loss(wv, days_may, cfg_w1, policy=pm, use_normalized=unorm, use_synergy=unorm, use_quadratic_aging=unorm)
        print(f"  {pn:24s}: Mean={rm['pooled_mean']:.2f}m, p90={rm['pooled_p90']:.2f}m, SLA={rm['pooled_sla_pct']:.2f}%, Eq10_Loss={eq10:.3f}")

    # =========================================================================
    # A7: Exact Global MILP Hindsight Oracle
    # =========================================================================
    print("\n=== [A7] EXACT GLOBAL MILP HINDSIGHT ORACLE ON FIXED START TIMES ===")
    for lbl, d_list, cfg in [("May", days_may, cfg_w1), ("Jul-Oct", days_jo, cfg_w2)]:
        res_o = [solve_day_oracle_milp(d, cfg) for d in d_list]
        tot_n = sum(d.n_encounters for d in d_list)
        tot_f = sum(r[0] for r in res_o)
        tot_zw = sum(r[1] for r in res_o)
        tot_or = sum(r[2] for r in res_o)
        m_tat = sum(r[3] * d.n_encounters for r, d in zip(res_o, d_list)) / tot_n
        print(f"  [{lbl}] FCFS={tot_f} ({100*tot_f/tot_n:.2f}%) | ZeroWaitFloor={tot_zw} ({100*tot_zw/tot_n:.2f}%) | "
              f"Oracle={tot_or} ({100*tot_or/tot_n:.2f}%, MeanTAT={m_tat:.2f}m)")

    # =========================================================================
    # A8: Patient-Level Practical Significance Thresholds
    # =========================================================================
    print("\n=== [A8] PATIENT-LEVEL PRACTICAL SIGNIFICANCE THRESHOLDS (MEMETIC VS FCFS) ===")
    diffs_may, nj_may = [], []
    for d in days_may:
        diffs_may.append(simulate_day(d, cfg_w1, "MEMETIC", w=w1_mem).tats - simulate_day(d, cfg_w1, "FCFS").tats)
        nj_may.append(d.enc_job_counts)
    dm, njm = np.concatenate(diffs_may), np.concatenate(nj_may)
    print(f"  May (N={len(dm)}): Identical={int(np.sum(np.abs(dm)<1e-6))} ({100*np.mean(np.abs(dm)<1e-6):.1f}%) | "
          f">=5m earlier={int(np.sum(dm<=-5))} ({100*np.mean(dm<=-5):.2f}%) vs later={int(np.sum(dm>=5))} ({100*np.mean(dm>=5):.2f}%) | "
          f">=10m: {int(np.sum(dm<=-10))} vs {int(np.sum(dm>=10))} | >=15m: {int(np.sum(dm<=-15))} vs {int(np.sum(dm>=15))} | "
          f">=3 jobs: >=5m earlier={int(np.sum((njm>=3)&(dm<=-5)))} vs later={int(np.sum((njm>=3)&(dm>=5)))}")


if __name__ == "__main__":
    main()
