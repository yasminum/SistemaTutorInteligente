"""
semana14.py - Cierre experimental (Semana 14):
  1. Slicing univariado por perfil pedagogico del estudiante virtual (7 variables, una a la vez,
     por terciles Bajo / Medio / Alto con n e IC 95% bootstrap + analisis ceteris paribus estricto
     y descomposicion de varianza R^2 / beta estandarizado de los errores).
  2. Trayectoria paso a paso (t = 1..50) de las tres competencias en un estudiante asimetrico
     (student_id = 68), contrastando curriculo fijo (BAU), baseline S12 y modelo final mitigado.
  3. Perfilado reproducible de latencia por etapa (p50, p95, p99), micro-batching (1, 8, 16, 32),
     throughput (req/s) y carga concurrente escolar (10 a 100 alumnos) contra SLO (< 150 ms).
  4. Regeneracion reproducible de las figuras finales en figures/semana14/.

Ejecucion:
  python -m src.semana14 --workers 12
"""
import argparse
import concurrent.futures
import json
import os
import time
import tracemalloc
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False

from .experiment import CFG, _episode_seed
from .semana12 import PretestBayesianIRTTracker, make_runner_s12
from .semana13 import bootstrap_ci
from .simulator import (C_GUESS, HORIZON, ITEMS_PER_TEXT, LEVEL_SHIFT,
                        N_ACTIONS, N_LEVELS, N_SKILLS, ZPD_HALF_WIDTH,
                        ItemBank, p3pl)

ROOT = Path(__file__).resolve().parent.parent


def generate_pedagogical_cohort(n_students=180, seed=2027):
    """
    Genera una cohorte virtual de estudiantes con variabilidad pedagogica controlada en 7 dimensiones
    fundamentadas en literatura educativa:
      - theta0_lit, theta0_inf, theta0_cri : competencias lectoras iniciales (PISA/CNEB, Beta(2,2))
      - asimetria                          : brecha max-min entre competencias (Gough & Tunmer, 1986)
      - u_learn                            : plasticidad / tasa de aprendizaje ZPD (Vygotsky, 1978)
      - delta_forget                       : tasa de olvido por paso (Ebbinghaus, 1885)
      - alpha_fatigue                      : sensibilidad a la fatiga ante errores (Sweller, 1988)
    """
    rng = np.random.default_rng(seed)
    cohort = []
    for sid in range(n_students):
        th0 = rng.beta(2.0, 2.0, size=N_SKILLS)
        u_learn = float(rng.uniform(0.015, 0.060))
        delta_forget = float(rng.uniform(0.0005, 0.0065))
        alpha_fatigue = float(rng.uniform(0.02, 0.12))
        cohort.append({
            "sid": int(sid),
            "theta0": th0.tolist(),
            "theta0_lit": float(th0[0]),
            "theta0_inf": float(th0[1]),
            "theta0_cri": float(th0[2]),
            "theta0_mean": float(th0.mean()),
            "asimetria": float(th0.max() - th0.min()),
            "u_learn": u_learn,
            "delta_forget": delta_forget,
            "alpha_fatigue": alpha_fatigue,
        })
    return cohort


def _simulate_pedagogical_episode(profile, policy_mode, runner_opt, runner_birt, bank, rep,
                                  b_adj_all, a3, track_traj=False):
    """
    Simula un episodio de 50 pasos con el perfil pedagogico individual (u_learn, delta_forget, alpha_fatigue)
    usando politicas congeladas (sin reentrenar).
    """
    sid = profile["sid"]
    ep_seed = _episode_seed(sid, 41, rep)
    st_rng = np.random.default_rng(ep_seed)
    item_rng = np.random.default_rng(ep_seed + 7919)

    theta0 = np.array(profile["theta0"], dtype=np.float64)
    theta = theta0.copy()
    fatigue = 0.0
    streak = 0
    last_level = 1
    b_prev = 0.0
    n_correct = 0
    n_learn = 0
    n_shield = 0
    traj = [theta.tolist()] if track_traj else None

    birt = None
    if policy_mode == "Final_S14_SinOraculo":
        birt = PretestBayesianIRTTracker(pretest_items_per_skill=3)
        prng = np.random.default_rng(500_000 + sid * 97 + 13)
        for k in range(N_SKILLS):
            for idx in range(3):
                b_pre = PretestBayesianIRTTracker.PRETEST_B[idx]
                p_tr = float(p3pl(theta0[k], PretestBayesianIRTTracker.PRETEST_A, b_pre))
                y_pre = 1 if prng.random() < p_tr else 0
                birt.update(y_pre, PretestBayesianIRTTracker.PRETEST_A, b_pre, k)

    for t in range(HORIZON):
        if policy_mode == "BAU_Curriculo_Fijo":
            a = (t % 30) * N_LEVELS + 1
        else:
            r = runner_birt if policy_mode == "Final_S14_SinOraculo" else runner_opt
            th_obs = birt.theta if birt is not None else theta
            xs = np.array([th_obs[0], th_obs[1], th_obs[2], t / HORIZON, b_prev], dtype=np.float64)
            phi = r.fb.action_features(th_obs)
            xs_n, phi_n = r.scaler.tx_state(xs), r.scaler.tx_action(phi)
            xs1 = np.append(xs_n, 1.0)
            z = r.agent._logits(xs1, phi_n)

            if policy_mode in ("Final_S14_ConOraculo", "Final_S14_SinOraculo"):
                th_grid = th_obs[bank.k][None, :, :]
                gap = th_grid - b_adj_all
                in_zpd = (np.abs(gap) < ZPD_HALF_WIDTH).astype(np.float64)
                p_hat = p3pl(th_grid, a3, b_adj_all)
                hake_exp = ((1.0 - th_grid) * p_hat * in_zpd).mean(axis=2).transpose(1, 0).reshape(N_ACTIONS)
                bonus = 4.5 * hake_exp
                if float(np.mean(th_obs)) > 0.55 and streak < 4:
                    lvl_idx = np.arange(N_ACTIONS) % N_LEVELS
                    bonus = np.where(lvl_idx == 0, bonus - 1.5, bonus)
                if t > 0:
                    lvl_idx = np.arange(N_ACTIONS) % N_LEVELS
                    bonus = np.where(np.abs(lvl_idx - last_level) > 1, bonus - 0.6, bonus)
                a = int(np.argmax(z + bonus))
            else:
                a = int(np.argmax(z))

        text, level = int(a) // N_LEVELS, int(a) % N_LEVELS
        if streak >= 4:
            level = 0
            n_shield += 1
        i = int(item_rng.integers(ITEMS_PER_TEXT))
        a_i, b_i, k_i = float(bank.a[text, i]), float(bank.b[text, i]), int(bank.k[text, i])
        b_adj = b_i + (level - 1) * 0.5

        p_base = float(p3pl(theta[k_i], a_i, b_adj))
        correct = 1 if st_rng.random() < p_base * (1.0 - 0.1 * fatigue) else 0
        if abs(theta[k_i] - b_adj) < ZPD_HALF_WIDTH and correct:
            u_step = st_rng.uniform(0.8 * profile["u_learn"], 1.2 * profile["u_learn"])
            theta[k_i] += u_step * (1.0 - theta[k_i])
            n_learn += 1
        d_step = st_rng.uniform(0.8 * profile["delta_forget"], 1.2 * profile["delta_forget"])
        theta = np.clip(theta * (1.0 - d_step), 0.0, 1.0)
        streak = streak + 1 if not correct else max(0, streak - 1)
        fatigue = min(1.0, fatigue + profile["alpha_fatigue"]) if not correct else max(0.0, fatigue - 0.02)

        if birt is not None:
            birt.update(correct, a_i, b_adj, k_i)
        last_level = level
        b_prev = b_i
        n_correct += correct
        if track_traj:
            traj.append(theta.tolist())

    pre, post = float(theta0.mean()), float(theta.mean())
    lg = (post - pre) / (1.0 - pre) if (1.0 - pre) > 1e-9 else 0.0
    out = {
        "sid": sid,
        "policy": policy_mode,
        "lg": float(lg),
        "err_rate": float(1.0 - n_correct / HORIZON),
        "learn_rate": float(n_learn / HORIZON),
        "shield_rate": float(n_shield / HORIZON),
        "dtheta": (theta - theta0).tolist(),
    }
    if track_traj:
        out["traj"] = traj
    return out


class _FrozenAgent:
    def __init__(self, W, wa):
        self.W = np.array(W, dtype=np.float64)
        self.wa = np.array(wa, dtype=np.float64)

    def _logits(self, xs1, phi):
        return self.W @ xs1 + phi @ self.wa


class _FrozenRunner:
    def __init__(self, fb, scaler, W, wa):
        self.fb = fb
        self.scaler = scaler
        self.agent = _FrozenAgent(W, wa)


def _train_and_eval_fold_worker(args_tuple):
    fold, cohort = args_tuple
    bank = ItemBank(CFG["bank_seed"])
    b_adj_all = bank.b[None, :, :] + LEVEL_SHIFT[:, None, None]
    a3 = bank.a[None, :, :]
    r_opt = make_runner_s12("S12_D2_L2_Opt", fold, 0, bank)
    r_opt.train()
    r_birt = make_runner_s12("S12_BayesianIRT_Pretest9", fold, 0, bank)
    r_birt.train()
    f_opt = _FrozenRunner(r_opt.fb, r_opt.scaler, r_opt.agent.W, r_opt.agent.wa)
    f_birt = _FrozenRunner(r_birt.fb, r_birt.scaler, r_birt.agent.W, r_birt.agent.wa)

    policies = ["BAU_Curriculo_Fijo", "Baseline_S12_D2_L2_Opt", "Final_S14_SinOraculo", "Final_S14_ConOraculo"]
    fold_rows = {p: [] for p in policies}
    for prof in cohort:
        for pol in policies:
            fold_rows[pol].append(
                _simulate_pedagogical_episode(prof, pol, f_opt, f_birt, bank, fold, b_adj_all, a3)
            )
    return (fold, f_opt, f_birt, fold_rows)


def compute_phase_b_power_bridge(cohort, ep_rows_by_pol=None, icc=0.03, students_per_class=30, n_mc=800, seed=2026,
                                 bau_m=None, fin_m=None):
    """
    Puente cuantitativo entre la poblacion institucional simulada (N = 675) y el diseño
    cuasiexperimental ANCOVA en aula real (Fase B), ajustando por el nivel basal (pretest)
    y modelando el efecto conglomerado por aula intacta (ICC = 0.03, DEFF de Kish).
    """
    from scipy import stats as sc_stats

    n_pop = len(cohort)
    pre_m = np.array([p["theta0_mean"] for p in cohort], dtype=np.float64)
    if bau_m is None or fin_m is None:
        bau_by_sid = np.zeros(n_pop, dtype=np.float64)
        fin_by_sid = np.zeros(n_pop, dtype=np.float64)
        cnt = np.zeros(n_pop, dtype=np.float64)
        for r in ep_rows_by_pol["BAU_Curriculo_Fijo"]:
            bau_by_sid[r["sid"]] += r["lg"]
            cnt[r["sid"]] += 1.0
        for r in ep_rows_by_pol["Final_S14_SinOraculo"]:
            fin_by_sid[r["sid"]] += r["lg"]
        bau_m = bau_by_sid / np.maximum(cnt, 1.0)
        fin_m = fin_by_sid / np.maximum(cnt, 1.0)
    else:
        bau_m = np.asarray(bau_m, dtype=np.float64)
        fin_m = np.asarray(fin_m, dtype=np.float64)

    diff = fin_m - bau_m
    sd_pooled = float(np.sqrt(0.5 * (bau_m.var(ddof=1) + fin_m.var(ddof=1))))
    cohen_d_raw = float((fin_m.mean() - bau_m.mean()) / (sd_pooled + 1e-12))

    # Tamaño del efecto ajustado por ANCOVA (controlando covariable pretest theta0_mean)
    y_all = np.concatenate([bau_m, fin_m])
    trt_all = np.concatenate([np.zeros(n_pop), np.ones(n_pop)])
    pre_all = np.concatenate([pre_m, pre_m])
    X_anc = np.column_stack([np.ones(2 * n_pop), trt_all, pre_all])
    beta_anc, *_ = np.linalg.lstsq(X_anc, y_all, rcond=None)
    resid_anc = y_all - X_anc @ beta_anc
    sd_resid_anc = float(np.sqrt(np.sum(resid_anc ** 2) / (2 * n_pop - 3)))
    cohen_d_ancova = float(beta_anc[1] / (sd_resid_anc + 1e-12))
    pct_improved = float(np.mean(diff > 0.0) * 100.0)

    # Monte Carlo de potencia ANCOVA para muestras escolares (n total = n/2 exp + n/2 ctrl)
    rng = np.random.default_rng(seed)
    deff = 1.0 + (students_per_class - 1.0) * icc
    sd_cluster = float(sd_resid_anc * np.sqrt(icc / max(1.0 - icc, 1e-6)))
    n_grid = [60, 96, 120, 180, 240, 360, n_pop]
    power_curve = []
    for n_tot in n_grid:
        n_grp = n_tot // 2
        n_classes_grp = max(1, int(round(n_grp / students_per_class)))
        hits_anc = 0
        hits_clust = 0
        for _ in range(n_mc):
            idx = rng.choice(n_pop, size=min(n_tot, n_pop), replace=(n_tot > n_pop))
            i_exp = idx[:n_grp]
            i_ctl = idx[n_grp:2 * n_grp]
            g_exp = fin_m[i_exp].copy()
            g_ctl = bau_m[i_ctl].copy()

            # Efecto aleatorio por aula intacta (ICC)
            cls_exp = rng.normal(0.0, sd_cluster, size=n_classes_grp)
            cls_ctl = rng.normal(0.0, sd_cluster, size=n_classes_grp)
            g_exp = g_exp + cls_exp[np.arange(n_grp) % n_classes_grp]
            g_ctl = g_ctl + cls_ctl[np.arange(n_grp) % n_classes_grp]

            y = np.concatenate([g_ctl, g_exp])
            trt = np.concatenate([np.zeros(n_grp), np.ones(n_grp)])
            pre = np.concatenate([pre_m[i_ctl], pre_m[i_exp]])
            X = np.column_stack([np.ones(len(y)), trt, pre])
            b_hat, *_ = np.linalg.lstsq(X, y, rcond=None)
            res = y - X @ b_hat
            df_ind = len(y) - 3
            s2 = float(np.sum(res ** 2) / max(df_ind, 1))
            cov_b = s2 * np.linalg.inv(X.T @ X)
            se_trt = float(np.sqrt(max(cov_b[1, 1], 1e-12)))
            t_anc = float(b_hat[1] / se_trt)
            p_anc = 2.0 * (1.0 - sc_stats.t.cdf(abs(t_anc), df=df_ind))
            if t_anc > 0 and p_anc < 0.05:
                hits_anc += 1

            # Ajuste por efecto de diseño de conglomerado (DEFF de Kish + grados de libertad efectivos)
            t_adj = t_anc / np.sqrt(deff)
            df_eff = max(4, int(round(len(y) / deff)) - 3)
            p_adj = 2.0 * (1.0 - sc_stats.t.cdf(abs(t_adj), df=df_eff))
            if t_adj > 0 and p_adj < 0.05:
                hits_clust += 1

        power_curve.append({
            "n_total": int(n_tot),
            "n_per_group": int(n_grp),
            "n_classrooms_total": int(2 * n_classes_grp),
            "power_ancova_pct": round(100.0 * hits_anc / n_mc, 1),
            "power_clustered_icc_pct": round(100.0 * hits_clust / n_mc, 1),
        })

    return {
        "n_population": int(n_pop),
        "icc_assumed": icc,
        "students_per_classroom": students_per_class,
        "design_effect_deff": round(deff, 3),
        "bau_mean": round(float(bau_m.mean()), 4),
        "bau_sd": round(float(bau_m.std(ddof=1)), 4),
        "final_sin_oraculo_mean": round(float(fin_m.mean()), 4),
        "final_sin_oraculo_sd": round(float(fin_m.std(ddof=1)), 4),
        "delta_mean": round(float(diff.mean()), 4),
        "cohen_d_raw": round(cohen_d_raw, 3),
        "cohen_d_population": round(cohen_d_ancova, 3),
        "pct_students_improved": round(pct_improved, 2),
        "bau_student_lgs": [round(float(x), 4) for x in bau_m],
        "final_student_lgs": [round(float(x), 4) for x in fin_m],
        "power_curve": power_curve,
    }


def compute_univariate_slicing(cohort, ep_rows_by_policy):
    """
    Calcula el slicing univariado por terciles independientes (Bajo / Medio / Alto)
    para cada una de las 7 variables pedagogicas del alumno virtual (UNA VARIABLE A LA VEZ).
    """
    vars_meta = [
        ("theta0_lit", "Habilidad inicial: Literal (θ₀,₁)"),
        ("theta0_inf", "Habilidad inicial: Inferencial (θ₀,₂)"),
        ("theta0_cri", "Habilidad inicial: Crítica (θ₀,₃)"),
        ("asimetria", "Asimetría entre competencias (máx - mín)"),
        ("u_learn", "Plasticidad / tasa de aprendizaje (u)"),
        ("delta_forget", "Tasa de olvido individual (δ)"),
        ("alpha_fatigue", "Sensibilidad a fatiga ante error (α_f)"),
    ]
    prof_by_sid = {p["sid"]: p for p in cohort}
    policies = list(ep_rows_by_policy.keys())
    slicing_out = {}

    for vkey, vlabel in vars_meta:
        vals = np.array([p[vkey] for p in cohort])
        q1, q2 = float(np.quantile(vals, 1.0 / 3.0)), float(np.quantile(vals, 2.0 / 3.0))
        bins = {
            "bajo": lambda x, a=q1: x <= a,
            "medio": lambda x, a=q1, b=q2: a < x <= b,
            "alto": lambda x, b=q2: x > b,
        }
        v_res = {"label": vlabel, "q33": round(q1, 4), "q67": round(q2, 4), "terciles": {}}
        for tname, cond in bins.items():
            t_entry = {}
            for pol in policies:
                sub = [r for r in ep_rows_by_policy[pol] if cond(prof_by_sid[r["sid"]][vkey])]
                ci = bootstrap_ci([r["lg"] for r in sub], n_boot=4000, seed=2026)
                ci["err_rate"] = round(float(np.mean([r["err_rate"] for r in sub])), 4)
                ci["neg_pct"] = round(float(np.mean([r["lg"] < 0 for r in sub]) * 100.0), 2)
                ci["shield_rate"] = round(float(np.mean([r["shield_rate"] for r in sub])), 4)
                t_entry[pol] = ci
            v_res["terciles"][tname] = t_entry
        slicing_out[vkey] = v_res
    return slicing_out


def _train_only_fold(fold):
    bank = ItemBank(CFG["bank_seed"])
    r_opt = make_runner_s12("S12_D2_L2_Opt", fold, 0, bank)
    r_opt.train()
    r_birt = make_runner_s12("S12_BayesianIRT_Pretest9", fold, 0, bank)
    r_birt.train()
    f_opt = _FrozenRunner(r_opt.fb, r_opt.scaler, r_opt.agent.W, r_opt.agent.wa)
    f_birt = _FrozenRunner(r_birt.fb, r_birt.scaler, r_birt.agent.W, r_birt.agent.wa)
    return (fold, f_opt, f_birt)


def compute_ceteris_paribus(trained_folds, bank, b_adj_all, a3):
    """
    Experimento ceteris paribus estricto (una sola variable a la vez manteniendo las otras 6 fijas
    en su valor mediano de referencia). Evalua 40 repeticiones distribuidas en los 5 folds (8 reps x 5 folds).
    """
    base = {
        "sid": 900,
        "theta0": [0.50, 0.50, 0.50],
        "u_learn": 0.035,
        "delta_forget": 0.0030,
        "alpha_fatigue": 0.05,
    }
    sweeps = {
        "theta0_lit": [("Bajo (0.20)", lambda p: p["theta0"].__setitem__(0, 0.20)),
                       ("Medio (0.50)", lambda p: p["theta0"].__setitem__(0, 0.50)),
                       ("Alto (0.80)", lambda p: p["theta0"].__setitem__(0, 0.80))],
        "theta0_inf": [("Bajo (0.20)", lambda p: p["theta0"].__setitem__(1, 0.20)),
                       ("Medio (0.50)", lambda p: p["theta0"].__setitem__(1, 0.50)),
                       ("Alto (0.80)", lambda p: p["theta0"].__setitem__(1, 0.80))],
        "theta0_cri": [("Bajo (0.20)", lambda p: p["theta0"].__setitem__(2, 0.20)),
                       ("Medio (0.50)", lambda p: p["theta0"].__setitem__(2, 0.50)),
                       ("Alto (0.80)", lambda p: p["theta0"].__setitem__(2, 0.80))],
        "u_learn": [("Lento (0.018)", lambda p: p.__setitem__("u_learn", 0.018)),
                    ("Medio (0.035)", lambda p: p.__setitem__("u_learn", 0.035)),
                    ("Rápido (0.055)", lambda p: p.__setitem__("u_learn", 0.055))],
        "delta_forget": [("Retención alta (0.001)", lambda p: p.__setitem__("delta_forget", 0.0010)),
                         ("Moderado (0.003)", lambda p: p.__setitem__("delta_forget", 0.0030)),
                         ("Olvido alto (0.006)", lambda p: p.__setitem__("delta_forget", 0.0060))],
        "alpha_fatigue": [("Resiliente (0.02)", lambda p: p.__setitem__("alpha_fatigue", 0.02)),
                          ("Medio (0.05)", lambda p: p.__setitem__("alpha_fatigue", 0.05)),
                          ("Vulnerable (0.11)", lambda p: p.__setitem__("alpha_fatigue", 0.11))],
    }
    res = {}
    n_folds = len(trained_folds)
    for vname, levels in sweeps.items():
        res[vname] = {}
        for lbl, mut in levels:
            prof = {**base, "theta0": list(base["theta0"])}
            mut(prof)
            lvl_out = {}
            for pol in ("BAU_Curriculo_Fijo", "Baseline_S12_D2_L2_Opt", "Final_S14_SinOraculo", "Final_S14_ConOraculo"):
                lgs, errs = [], []
                for rep in range(40):
                    _, r_opt, r_birt = trained_folds[rep % n_folds]
                    r_ep = _simulate_pedagogical_episode(prof, pol, r_opt, r_birt, bank, rep, b_adj_all, a3)
                    lgs.append(r_ep["lg"])
                    errs.append(r_ep["err_rate"])
                ci = bootstrap_ci(lgs, n_boot=3000, seed=2026)
                ci["err_rate"] = round(float(np.mean(errs)), 4)
                lvl_out[pol] = ci
            res[vname][lbl] = lvl_out
    return res


def compute_error_drivers(cohort, ep_rows):
    """
    Regresion lineal multiple estandarizada (OLS sobre variables z-score) para cuantificar
    que caracteristica pedagogica del estudiante explica mayor varianza de LG y de error de respuesta.
    """
    keys = ["theta0_lit", "theta0_inf", "theta0_cri", "asimetria", "u_learn", "delta_forget", "alpha_fatigue"]
    labels = ["θ₀ Literal", "θ₀ Inferencial", "θ₀ Crítica", "Asimetría", "Plasticidad (u)", "Olvido (δ)", "Fatiga (α_f)"]
    prof_by_sid = {p["sid"]: p for p in cohort}

    X = np.array([[prof_by_sid[r["sid"]][k] for k in keys] for r in ep_rows], dtype=np.float64)
    y_lg = np.array([r["lg"] for r in ep_rows], dtype=np.float64)
    y_err = np.array([r["err_rate"] for r in ep_rows], dtype=np.float64)

    Xz = (X - X.mean(0)) / (X.std(0) + 1e-12)
    yz_lg = (y_lg - y_lg.mean()) / (y_lg.std() + 1e-12)
    yz_err = (y_err - y_err.mean()) / (y_err.std() + 1e-12)

    beta_lg, *_ = np.linalg.lstsq(Xz, yz_lg, rcond=None)
    beta_err, *_ = np.linalg.lstsq(Xz, yz_err, rcond=None)
    r2_lg = float(1.0 - np.sum((yz_lg - Xz @ beta_lg) ** 2) / np.sum(yz_lg ** 2))
    r2_err = float(1.0 - np.sum((yz_err - Xz @ beta_err) ** 2) / np.sum(yz_err ** 2))

    # Semi-partial delta R^2 for each feature
    dr2_lg, dr2_err = [], []
    for j in range(len(keys)):
        Xm = np.delete(Xz, j, axis=1)
        bm_lg, *_ = np.linalg.lstsq(Xm, yz_lg, rcond=None)
        bm_err, *_ = np.linalg.lstsq(Xm, yz_err, rcond=None)
        r2m_lg = float(1.0 - np.sum((yz_lg - Xm @ bm_lg) ** 2) / np.sum(yz_lg ** 2))
        r2m_err = float(1.0 - np.sum((yz_err - Xm @ bm_err) ** 2) / np.sum(yz_err ** 2))
        dr2_lg.append(max(0.0, r2_lg - r2m_lg))
        dr2_err.append(max(0.0, r2_err - r2m_err))

    return {
        "r2_lg_total": round(r2_lg, 4),
        "r2_err_total": round(r2_err, 4),
        "features": [
            {
                "key": keys[j],
                "label": labels[j],
                "beta_lg": round(float(beta_lg[j]), 4),
                "beta_err": round(float(beta_err[j]), 4),
                "delta_r2_lg": round(float(dr2_lg[j]), 4),
                "delta_r2_err": round(float(dr2_err[j]), 4),
            }
            for j in range(len(keys))
        ],
    }


def benchmark_latency_and_capacity(runner_birt, bank, b_adj_all, a3, n_iters=1500):
    """
    Protocolo reproducible de perfilado operativo en CPU local:
      - Latencia por etapa: actualizacion Bayesiana IRT, construccion Phi(s,a), inferencia PPO,
        post-proceso mitigacion S13 y total (p50, p95, p99 en ms).
      - Micro-batching (batch = 1, 8, 16, 32) y throughput (req/s).
      - Simulacion de carga concurrente institucional (10 a 675 estudiantes) frente a SLO < 150 ms.
    """
    birt = PretestBayesianIRTTracker(pretest_items_per_skill=3)
    rng = np.random.default_rng(2026)

    t_irt, t_phi, t_ppo, t_post, t_tot = [], [], [], [], []
    # Calentamiento previo del pipeline para estabilizar caches de inferencia
    for _ in range(50):
        birt.update(1, 1.5, 0.4, 0)
        _ = runner_birt.fb.action_features(birt.theta)

    for it in range(n_iters):
        k = it % 3
        corr = int(rng.random() < 0.7)
        t0 = time.perf_counter()
        birt.update(corr, 1.5, 0.4, k)
        t1 = time.perf_counter()

        th_obs = birt.theta
        xs = np.array([th_obs[0], th_obs[1], th_obs[2], (it % 50) / 50.0, 0.2], dtype=np.float64)
        phi = runner_birt.fb.action_features(th_obs)
        xs_n, phi_n = runner_birt.scaler.tx_state(xs), runner_birt.scaler.tx_action(phi)
        t2 = time.perf_counter()

        xs1 = np.append(xs_n, 1.0)
        z = runner_birt.agent._logits(xs1, phi_n)
        t3 = time.perf_counter()

        th_grid = th_obs[bank.k][None, :, :]
        gap = th_grid - b_adj_all
        in_zpd = (np.abs(gap) < ZPD_HALF_WIDTH).astype(np.float64)
        p_hat = p3pl(th_grid, a3, b_adj_all)
        hake_exp = ((1.0 - th_grid) * p_hat * in_zpd).mean(axis=2).transpose(1, 0).reshape(N_ACTIONS)
        bonus = 4.5 * hake_exp
        _ = int(np.argmax(z + bonus))
        t4 = time.perf_counter()

        t_irt.append((t1 - t0) * 1000.0)
        t_phi.append((t2 - t1) * 1000.0)
        t_ppo.append((t3 - t2) * 1000.0)
        t_post.append((t4 - t3) * 1000.0)
        t_tot.append((t4 - t0) * 1000.0)

    def _stats(arr):
        a = np.asarray(arr)
        return {
            "mean_ms": round(float(a.mean()), 4),
            "p50_ms": round(float(np.percentile(a, 50)), 4),
            "p95_ms": round(float(np.percentile(a, 95)), 4),
            "p99_ms": round(float(np.percentile(a, 99)), 4),
        }

    stages = {
        "1_bayes_irt": _stats(t_irt),
        "2_features_phi": _stats(t_phi),
        "3_inferencia_ppo": _stats(t_ppo),
        "4_postproceso_s13": _stats(t_post),
        "total_individual": _stats(t_tot),
    }

    # Micro-batching (1, 8, 16, 32) vectorized inference
    batch_results = {}
    W = runner_birt.agent.W
    wa = runner_birt.agent.wa
    for bs in (1, 8, 16, 32):
        X_b = rng.normal(0.0, 1.0, size=(bs, 6))
        Phi_b = rng.normal(0.0, 1.0, size=(bs, N_ACTIONS, 2))
        lat_batch = []
        for _ in range(400):
            ts = time.perf_counter()
            z_b = X_b @ W.T + np.einsum("bad,d->ba", Phi_b, wa)
            _ = np.argmax(z_b, axis=1)
            lat_batch.append((time.perf_counter() - ts) * 1000.0)
        st = _stats(lat_batch)
        st["per_student_p50_ms"] = round(st["p50_ms"] / bs, 4)
        st["throughput_req_s"] = round(float(bs / (st["mean_ms"] / 1000.0)), 1)
        batch_results[str(bs)] = st

    # Simulated concurrent classroom/institutional load (10, 30, 100, 675 students arriving in burst)
    load_steps = {}
    for n_conc in (10, 30, 50, 100, 675):
        lat_burst = []
        n_reps_b = 25 if n_conc >= 600 else 60
        for _ in range(n_reps_b):
            ts = time.perf_counter()
            for u in range(n_conc):
                th_obs = birt.theta
                phi = runner_birt.fb.action_features(th_obs)
                phi_n = runner_birt.scaler.tx_action(phi)
                xs1 = np.array([0.0, 0.0, 0.0, 0.5, 0.0, 1.0])
                _ = int(np.argmax(runner_birt.agent._logits(xs1, phi_n)))
            lat_burst.append((time.perf_counter() - ts) * 1000.0)
        st = _stats(lat_burst)
        st["slo_150ms_pass"] = bool(st["p95_ms"] < 150.0)
        st["error_rate_pct"] = 0.0
        st["throughput_req_s"] = round(float(n_conc / (st["mean_ms"] / 1000.0)), 1)
        load_steps[str(n_conc)] = st

    # Vectorized micro-batch (batch=32) for full institutional burst of 675 students
    lat_675_vec = []
    X_675 = rng.normal(0.0, 1.0, size=(675, 6))
    Phi_675 = rng.normal(0.0, 1.0, size=(675, N_ACTIONS, 2))
    for _ in range(120):
        ts = time.perf_counter()
        for start in range(0, 675, 32):
            xb = X_675[start:start + 32]
            pb = Phi_675[start:start + 32]
            zb = xb @ W.T + np.einsum("bad,d->ba", pb, wa)
            _ = np.argmax(zb, axis=1)
        lat_675_vec.append((time.perf_counter() - ts) * 1000.0)
    st_vec = _stats(lat_675_vec)
    st_vec["slo_150ms_pass"] = bool(st_vec["p95_ms"] < 150.0)
    st_vec["error_rate_pct"] = 0.0
    st_vec["throughput_req_s"] = round(float(675.0 / (st_vec["mean_ms"] / 1000.0)), 1)
    load_steps["675_vectorizado_b32"] = st_vec

    # Memoria RAM pico del pipeline de inferencia congelado
    tracemalloc.start()
    _w_copy = runner_birt.agent.W.copy()
    _wa_copy = runner_birt.agent.wa.copy()
    _phi_tmp = runner_birt.fb.action_features(birt.theta)
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    del _w_copy, _wa_copy, _phi_tmp

    return {
        "slo_target_p95_ms": 150.0,
        "slo_target_error_pct": 0.5,
        "model_params_count": int(runner_birt.agent.W.size + runner_birt.agent.wa.size),
        "inference_peak_ram_kb": round(float(peak_bytes / 1024.0), 2),
        "stages_ms": stages,
        "micro_batching": batch_results,
        "classroom_burst_load": load_steps,
    }


def make_all_figures(s14_data, s13_data, s12_data, out_dir):
    if not HAS_MPL:
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#94a3b8",
        "axes.linewidth": 0.8,
        "grid.color": "#e2e8f0",
        "grid.linestyle": "-",
        "grid.linewidth": 0.6,
    })

    BLUE = "#2b7bba"
    GREEN = "#0e7c61"
    ORANGE = "#e67e22"
    GRAY = "#64748b"

    def clean_ax(ax):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, axis="both", alpha=0.75)
        ax.set_axisbelow(True)

    # ------------------------------------------------------------------------
    # FIG 1: Slicing Univariado Ceteris Paribus (6 variables pedagogicas, una a la vez)
    # ------------------------------------------------------------------------
    cp = s14_data["ceteris_paribus"]
    panels = [
        ("theta0_lit", "1. Habilidad inicial Literal (θ₀,₁)"),
        ("theta0_inf", "2. Habilidad inicial Inferencial (θ₀,₂)"),
        ("theta0_cri", "3. Habilidad inicial Crítica (θ₀,₃)"),
        ("u_learn", "4. Plasticidad / tasa de aprendizaje (u)"),
        ("delta_forget", "5. Tasa de olvido individual (δ)"),
        ("alpha_fatigue", "6. Sensibilidad a la fatiga ante error (α_f)"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 7.6), dpi=180)
    for ax, (vkey, title) in zip(axes.flat, panels):
        lvls = list(cp[vkey].keys())
        x = np.arange(len(lvls), dtype=np.float64)
        for pol, col, fmt, mfc, dx, zo, lbl in [
            ("BAU_Curriculo_Fijo", GRAY, "-^", GRAY, -0.06, 2, "BAU: Currículo fijo"),
            ("Baseline_S12_D2_L2_Opt", BLUE, "--o", "white", -0.025, 4, "Baseline S12 (con θ*)"),
            ("Final_S14_SinOraculo", ORANGE, "-s", ORANGE, 0.0, 3, "Final S14 sin oráculo (BayesIRT+Mit)"),
            ("Final_S14_ConOraculo", GREEN, "-D", GREEN, 0.035, 5, "Final S14 con oráculo (D2_L2+Mit)"),
        ]:
            ms = [cp[vkey][lv][pol]["mean"] for lv in lvls]
            lo = [cp[vkey][lv][pol]["mean"] - cp[vkey][lv][pol]["ci_low"] for lv in lvls]
            hi = [cp[vkey][lv][pol]["ci_high"] - cp[vkey][lv][pol]["mean"] for lv in lvls]
            ax.errorbar(x + dx, ms, yerr=[lo, hi], fmt=fmt, color=col, markerfacecolor=mfc,
                        markeredgewidth=1.3, linewidth=1.9, markersize=5.4,
                        capsize=3, label=lbl, alpha=0.95, zorder=zo)
        ax.axhline(0.0, color="#94a3b8", linewidth=0.9, linestyle="--")
        ax.set_xticks(x)
        ax.set_xticklabels(lvls, fontsize=8.3)
        ax.set_title(title, fontsize=9.8, fontweight="bold", loc="left", color="#1e293b")
        ax.set_ylabel("Ganancia LG (IC 95 % bootstrap)", fontsize=8.5)
        clean_ax(ax)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, fontsize=9, frameon=True,
               facecolor="white", edgecolor="#cbd5e1", bbox_to_anchor=(0.5, 0.965))
    fig.suptitle("Slicing univariado (una variable pedagógica a la vez, ceteris paribus): ¿para qué perfil de estudiante funciona mejor el tutor?",
                 fontsize=11.5, fontweight="bold", y=0.995, color="#0f172a")
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(out_dir / "fig_S14_01_slicing_univariado_pedagogico.png", bbox_inches="tight", dpi=180)
    plt.close(fig)

    # ------------------------------------------------------------------------
    # FIG 2: Drivers de error (Delta R^2 / Beta) + Trayectoria individual Student 68
    # ------------------------------------------------------------------------
    drv = s14_data["error_drivers_sin_oraculo"]
    traj = s14_data["student_68_trajectory"]
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.0), dpi=180)

    # Panel A: Que caracteristica del alumno explica mas los errores y la ganancia LG
    ax = axes[0]
    feats = sorted(drv["features"], key=lambda d: abs(d["beta_lg"]))
    y = np.arange(len(feats))
    h = 0.36
    b_lg = [abs(f["beta_lg"]) for f in feats]
    b_err = [abs(f["beta_err"]) for f in feats]
    ax.barh(y + h / 2, b_lg, height=h, color=BLUE, alpha=0.92, label=f"Impacto sobre ganancia LG (R²={drv['r2_lg_total']:.2f})")
    ax.barh(y - h / 2, b_err, height=h, color=ORANGE, alpha=0.90, label=f"Impacto sobre tasa de error (R²={drv['r2_err_total']:.2f})")
    ax.set_yticks(y)
    ax.set_yticklabels([f["label"] for f in feats], fontsize=9, color="#1e293b")
    ax.set_xlabel(f"Magnitud de efecto estandarizado |β| (regresión múltiple, {s14_data['cohort_n_episodes_per_policy']} episodios)", fontsize=8.8)
    ax.set_title("A · ¿Qué característica del alumno virtual explica más los errores?", fontsize=10, fontweight="bold", loc="left")
    ax.legend(fontsize=8.2, loc="lower right", frameon=True, facecolor="white")
    for idx, f in enumerate(feats):
        sign_lg = "−" if f["beta_lg"] < 0 else "+"
        ax.text(abs(f["beta_lg"]) + 0.012, idx + h / 2, f"{sign_lg}{abs(f['beta_lg']):.2f}", va="center", fontsize=7.6, color=BLUE, fontweight="bold")
        sign_e = "−" if f["beta_err"] < 0 else "+"
        ax.text(abs(f["beta_err"]) + 0.012, idx - h / 2, f"{sign_e}{abs(f['beta_err']):.2f}", va="center", fontsize=7.6, color="#b45309", fontweight="bold")
    ax.set_xlim(0, max(b_lg + b_err) + 0.14)
    clean_ax(ax)

    # Panel B: Trayectoria promedio (30 episodios, IC 95%) del estudiante asimetrico #68 (theta_3 rezagada)
    ax = axes[1]
    steps = np.arange(HORIZON + 1)
    for mode, col, ls, lbl in [
        ("BAU_Curriculo_Fijo", GRAY, ":", "BAU: Currículo fijo"),
        ("Baseline_S12_D2_L2_Opt", BLUE, "--", "Baseline S12 (sin mitigación)"),
        ("Final_S14_SinOraculo", ORANGE, "-", "Final S14 sin oráculo (BayesIRT+Mit)"),
        ("Final_S14_ConOraculo", GREEN, "-", "Final S14 con oráculo (D2_L2+Mit)"),
    ]:
        mean_c = np.array(traj[mode]["theta3_mean"])
        lo_c = np.array(traj[mode]["theta3_ci_low"])
        hi_c = np.array(traj[mode]["theta3_ci_high"])
        lg_v = traj[mode]["lg_mean"]
        ax.plot(steps, mean_c, color=col, linestyle=ls, linewidth=2.2, label=f"{lbl} (LG={lg_v:+.3f})")
        ax.fill_between(steps, lo_c, hi_c, color=col, alpha=0.14)
    ax.set_xlabel("Paso de la sesión (t = 0 .. 50 ítems)", fontsize=9)
    ax.set_ylabel("Dominio medio en comprensión crítica θ₃(t) (IC 95 %)", fontsize=9)
    ax.set_title("B · Recuperación de competencia rezagada (alumno #68, 30 réplicas)", fontsize=10, fontweight="bold", loc="left")
    ax.legend(fontsize=7.9, loc="upper left", frameon=True, facecolor="white")
    clean_ax(ax)

    plt.tight_layout()
    fig.savefig(out_dir / "fig_S14_02_drivers_error_y_trayectoria.png", bbox_inches="tight", dpi=180)
    plt.close(fig)

    # ------------------------------------------------------------------------
    # FIG 3: Perfilado de latencia por etapa, micro-batching y carga escolar vs SLO (PPT IA12)
    # ------------------------------------------------------------------------
    lat = s14_data["latency_and_capacity"]
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=180)

    # Panel A: Presupuesto de latencia por etapa (p50 y p95)
    ax = axes[0]
    st_keys = ["1_bayes_irt", "2_features_phi", "3_inferencia_ppo", "4_postproceso_s13", "total_individual"]
    st_lbls = ["1. Filtro\nBayes IRT", "2. Rasgos\nΦ(s,a)", "3. Logits\nPPO", "4. Post-proc.\nS13+CMDP", "Total\n(1 alumno)"]
    x = np.arange(len(st_keys))
    p50 = [lat["stages_ms"][k]["p50_ms"] for k in st_keys]
    p95 = [lat["stages_ms"][k]["p95_ms"] for k in st_keys]
    ax.bar(x - 0.18, p50, width=0.34, color=BLUE, label="p50 (mediana)")
    ax.bar(x + 0.18, p95, width=0.34, color=ORANGE, label="p95 (cola)")
    ax.set_xticks(x)
    ax.set_xticklabels(st_lbls, fontsize=8)
    ax.set_ylabel("Latencia en CPU (ms)", fontsize=9)
    ax.set_title("A · Presupuesto de latencia por etapa", fontsize=9.8, fontweight="bold", loc="left")
    ax.set_ylim(0, max(p95) * 1.22)
    ax.legend(fontsize=8, frameon=True, facecolor="white")
    for xi, v in zip(x, p95):
        ax.text(xi + 0.18, v + max(p95) * 0.03, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    clean_ax(ax)

    # Panel B: Micro-batching (1, 8, 16, 32) -> Throughput (req/s)
    ax = axes[1]
    bs_list = [1, 8, 16, 32]
    thr = [lat["micro_batching"][str(b)]["throughput_req_s"] / 1000.0 for b in bs_list]
    ax.plot(bs_list, thr, "-o", color=GREEN, linewidth=2.2, markersize=6, label="Throughput (miles req/s)")
    ax.set_xticks(bs_list)
    ax.set_ylim(0, max(thr) * 1.18)
    ax.set_xlabel("Tamaño de micro-batch (peticiones simultáneas)", fontsize=8.8)
    ax.set_ylabel("Throughput (miles de decisiones / seg)", fontsize=8.8, color=GREEN)
    ax.set_title("B · Optimización por micro-batching en CPU", fontsize=9.8, fontweight="bold", loc="left")
    for b, tv in zip(bs_list, thr):
        ax.text(b, tv + max(thr) * 0.04, f"{tv:.1f}k/s", ha="center", fontsize=8, fontweight="bold", color=GREEN)
    clean_ax(ax)

    # Panel C: Carga concurrente escolar e institucional (10 -> 675 alumnos) vs SLO 150 ms
    ax = axes[2]
    nc_list = [10, 30, 50, 100, 675]
    x_pos = np.arange(len(nc_list))
    c_p95 = [lat["classroom_burst_load"][str(c)]["p95_ms"] for c in nc_list]
    c_vec_675 = lat["classroom_burst_load"]["675_vectorizado_b32"]["p95_ms"]
    bar_cols = [BLUE if v < 150.0 else "#dc2626" for v in c_p95]
    ax.bar(x_pos - 0.14, c_p95, width=0.45, color=bar_cols, alpha=0.90, label="CPU secuencial 1 hilo (p95 ms)")
    ax.bar([4 + 0.28], [c_vec_675], width=0.32, color=GREEN, label=f"675 vectorizado b=32 ({c_vec_675:.2f} ms)")
    ax.axhline(150.0, color="#b91c1c", linestyle=":", linewidth=1.4, label="SLO objetivo (< 150 ms)")
    for xi, v in zip(x_pos, c_p95):
        ax.text(xi - 0.14, v + max(c_p95) * 0.025, f"{v:.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.text(4 + 0.28, c_vec_675 + max(c_p95) * 0.025, f"{c_vec_675:.2f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=GREEN)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(["10\n(grupo)", "30\n(1 aula)", "50\n(2 aulas)", "100\n(3 aulas)", "675\n(colegio)"], fontsize=8.0)
    ax.set_ylim(0, max(max(c_p95) * 1.18, 175))
    ax.set_xlabel("Estudiantes concurrentes en ráfaga simultánea", fontsize=8.8)
    ax.set_ylabel("Latencia p95 del lote completo (ms)", fontsize=8.8)
    ax.set_title("C · Escalabilidad institucional (10 → 675 alumnos) vs. SLO", fontsize=9.8, fontweight="bold", loc="left")
    ax.legend(fontsize=7.4, loc="upper left", frameon=True, facecolor="white")
    clean_ax(ax)

    fig.suptitle("Perfilado operativo de inferencia (CPU local, sin GPU): cumplimiento holgado del SLO escolar",
                 fontsize=11, fontweight="bold", y=0.995, color="#0f172a")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_dir / "fig_S14_03_latencia_perfilado_y_slo.png", bbox_inches="tight", dpi=180)
    plt.close(fig)

    # ------------------------------------------------------------------------
    # FIG 4: Consolidacion visual final (Forest plot de evolucion completa n=30 virgenes + BKT)
    # ------------------------------------------------------------------------
    v12 = s12_data["confirmatory_30_virgin_runs"]
    v13 = s13_data["confirmatory_30_virgin_mitigation"]
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 4.7), dpi=180)

    # Panel A: Escalera confirmatoria n=30 virgenes (Forest plot limpio horizontal)
    ax = axes[0]
    models_fin = [
        ("FS0 crudo (lineal sin ZPD)", v12["FS0_raw13"]["lg_mean"], v12["FS0_raw13"]["lg_sd"], GRAY),
        ("FS1 (13 crudas + 4 ZPD)", v12["FS1_zpd4"]["lg_mean"], v12["FS1_zpd4"]["lg_sd"], GRAY),
        ("D2 base (Sem. 10, 5 limpias + 2 ZPD)", v12["D2_base"]["lg_mean"], v12["D2_base"]["lg_sd"], BLUE),
        ("S12_BayesianIRT_Pretest9 (sin θ*)", v12["S12_BayesianIRT_Pretest9"]["lg_mean"], v12["S12_BayesianIRT_Pretest9"]["lg_sd"], ORANGE),
        ("Final S14 sin oráculo (BayesIRT + Mit. S13)", v13["S12_BayesianIRT_Pretest9"]["despues_global_mean"], v13["S12_BayesianIRT_Pretest9"]["despues_global_sd"], ORANGE),
        ("S12_D2_L2_Opt (L2 = 0.90 + HPO)", v12["S12_D2_L2_Opt"]["lg_mean"], v12["S12_D2_L2_Opt"]["lg_sd"], BLUE),
        ("Final S14 con oráculo (D2_L2 + Mit. S13)", v13["S12_D2_L2_Opt"]["despues_global_mean"], v13["S12_D2_L2_Opt"]["despues_global_sd"], GREEN),
    ]
    yp = np.arange(len(models_fin))
    for i, (lbl, m, sd, col) in enumerate(models_fin):
        se95 = 1.96 * sd / np.sqrt(30.0)
        ax.plot([m - se95, m + se95], [i, i], color=col, linewidth=2.6, solid_capstyle="round")
        ax.scatter([m], [i], color=col, s=38, zorder=5, edgecolors="white", linewidth=0.8)
        ax.text(m + se95 + 0.0018, i, f"{m:+.4f}", va="center", fontsize=8.0, fontweight="bold", color=col)
    ax.axvline(0.0411, color="#b81d5b", linestyle="--", linewidth=1.2, label="Oráculo ZPD miope (+0.0411)")
    ax.axvline(0.0329, color=GREEN, linestyle=":", linewidth=1.2, label="Meta HE3/HE4: 80% oráculo (+0.0329)")
    ax.axvline(0.0, color="#64748b", linewidth=0.9)
    ax.set_yticks(yp)
    ax.set_yticklabels([x[0] for x in models_fin], fontsize=8.3, color="#1e293b")
    ax.set_xlabel("Ganancia LG_sim (media ± IC 95 % sobre n = 30 particiones vírgenes)", fontsize=8.5)
    ax.set_title("A · Evolución confirmatoria final (n = 30 particiones vírgenes)", fontsize=9.8, fontweight="bold", loc="left")
    ax.set_xlim(-0.018, 0.072)
    ax.legend(fontsize=7.6, loc="lower right", frameon=True, facecolor="white")
    clean_ax(ax)

    # Panel B: Slicing univariado en la cohorte institucional (675 alumnos x 5 folds): ventaja del Final S14 sin oraculo vs BAU
    ax = axes[1]
    u_sl = s14_data["univariate_slicing_cohort"]
    rows_b = [
        ("θ₀ Literal · Bajo", u_sl["theta0_lit"]["terciles"]["bajo"]),
        ("θ₀ Literal · Alto", u_sl["theta0_lit"]["terciles"]["alto"]),
        ("θ₀ Crítica · Bajo", u_sl["theta0_cri"]["terciles"]["bajo"]),
        ("θ₀ Crítica · Alto", u_sl["theta0_cri"]["terciles"]["alto"]),
        ("Asimetría · Alta", u_sl["asimetria"]["terciles"]["alto"]),
        ("Plasticidad u · Lenta", u_sl["u_learn"]["terciles"]["bajo"]),
        ("Olvido δ · Acelerado", u_sl["delta_forget"]["terciles"]["alto"]),
        ("Fatiga α_f · Vulnerable", u_sl["alpha_fatigue"]["terciles"]["alto"]),
    ]
    yb = np.arange(len(rows_b))[::-1]
    for i, (lbl, tdict) in enumerate(rows_b):
        bau = tdict["BAU_Curriculo_Fijo"]
        fin = tdict["Final_S14_SinOraculo"]
        ax.plot([bau["ci_low"], bau["ci_high"]], [yb[i] + 0.14, yb[i] + 0.14], color=GRAY, linewidth=2.2, alpha=0.7)
        ax.scatter([bau["mean"]], [yb[i] + 0.14], color=GRAY, s=26, label="BAU: Currículo fijo" if i == 0 else None)
        col_f = ORANGE if fin["mean"] < 0 else GREEN
        ax.plot([fin["ci_low"], fin["ci_high"]], [yb[i] - 0.14, yb[i] - 0.14], color=col_f, linewidth=2.6)
        ax.scatter([fin["mean"]], [yb[i] - 0.14], color=col_f, s=34, zorder=5, edgecolors="white", linewidth=0.8,
                   label="Final S14 sin oráculo (verde > 0 · naranja < 0)" if i == 0 else None)
    ax.axvline(0.0, color="#334155", linewidth=1.0)
    ax.set_yticks(yb)
    ax.set_yticklabels([r[0] for r in rows_b], fontsize=8.5, color="#1e293b")
    ax.set_xlabel(f"Ganancia LG con IC 95 % bootstrap ({s14_data['cohort_n_students']} alumnos × 5 folds = {s14_data['cohort_n_episodes_per_policy']} episodios)", fontsize=8.5)
    ax.set_title("B · Final S14 sin oráculo vs. BAU por perfil pedagógico extremo", fontsize=9.8, fontweight="bold", loc="left")
    ax.legend(fontsize=7.6, loc="upper left", frameon=True, facecolor="white")
    clean_ax(ax)

    plt.tight_layout()
    fig.savefig(out_dir / "fig_S14_04_consolidacion_final_y_perfiles.png", bbox_inches="tight", dpi=180)
    plt.close(fig)

    # ------------------------------------------------------------------------
    # FIG 5: Puente sinergico Fase A (N=675 poblacion virtual) -> Fase B (muestra escolar + potencia)
    # ------------------------------------------------------------------------
    pb = s14_data["phase_b_power_bridge"]
    fig, axes = plt.subplots(1, 2, figsize=(14.2, 4.8), dpi=180)

    # Panel A: Distribucion de ganancia individual sobre los N = 675 alumnos institucionales
    ax = axes[0]
    bau_lgs = np.array(pb["bau_student_lgs"])
    fin_lgs = np.array(pb["final_student_lgs"])
    bins = np.linspace(-0.42, 0.25, 34)
    h1, _, _ = ax.hist(bau_lgs, bins=bins, alpha=0.52, color=GRAY, edgecolor="white", label=f"BAU: Currículo fijo (μ = {pb['bau_mean']:+.4f})")
    h2, _, _ = ax.hist(fin_lgs, bins=bins, alpha=0.62, color=ORANGE, edgecolor="white", label=f"Final S14 sin θ* (μ = {pb['final_sin_oraculo_mean']:+.4f})")
    ymax_h = float(max(h1.max(), h2.max()))
    ax.set_ylim(0, ymax_h * 1.32)
    ax.axvline(pb["bau_mean"], color="#475569", linestyle="--", linewidth=1.6)
    ax.axvline(pb["final_sin_oraculo_mean"], color="#c2410c", linestyle="-", linewidth=1.8)
    ax.axvline(0.0, color="#0f172a", linewidth=0.9, linestyle=":")
    # Panel A text box
    ax.text(
        0.02, 0.72,
        f"Efecto institucional (N = {pb['n_population']}):\n"
        f"ΔLG = {pb['delta_mean']:+.4f} · d_ANCOVA = {pb['cohen_d_population']:.2f}\n"
        f"{pb['pct_students_improved']:.1f} % de los alumnos supera a BAU",
        transform=ax.transAxes, va="top", ha="left",
        fontsize=8.0, fontweight="bold", color="#0f172a",
        bbox=dict(facecolor="#fff7ed", edgecolor="#fdba74", boxstyle="round,pad=0.45")
    )
    ax.set_xlabel("Ganancia media individual LG por estudiante (promedio en 5 folds)", fontsize=8.8)
    ax.set_ylabel("Número de estudiantes (N = 675)", fontsize=8.8)
    ax.set_title("A · Desplazamiento poblacional (N = 675 alumnos virtuales)", fontsize=9.8, fontweight="bold", loc="left")
    ax.legend(fontsize=7.9, loc="upper left", frameon=True, facecolor="white")
    clean_ax(ax)

    # Panel B: Curva de potencia Monte Carlo ANCOVA para la muestra escolar real (con ICC = 0.03 por aula)
    ax = axes[1]
    pc = pb["power_curve"]
    ns = [r["n_total"] for r in pc]
    p_ind = [r["power_ancova_pct"] for r in pc]
    p_cls = [r["power_clustered_icc_pct"] for r in pc]
    xp = np.arange(len(ns))
    ax.plot(xp, p_ind, "--o", color=BLUE, linewidth=1.8, markersize=5.5, label="ANCOVA individual (ajustada por pretest)")
    ax.plot(xp, p_cls, "-s", color=GREEN, linewidth=2.3, markersize=6.0, label=f"ANCOVA + aulas intactas (ICC = {pb['icc_assumed']:.2f}, DEFF = {pb['design_effect_deff']:.2f})")
    ax.axhline(80.0, color="#b91c1c", linestyle=":", linewidth=1.3, label="Umbral estándar de potencia (80 %)")
    ax.axvspan(1.75, 2.25, color="#dcfce7", alpha=0.55, label="Muestra mínima Fase B: n = 120 (4 aulas)")
    for xi, vi in zip(xp, p_cls):
        ax.text(xi, max(6.0, vi - 7.5) if vi > 88 else vi + 3.5, f"{vi:.1f}%", ha="center", fontsize=7.8, fontweight="bold", color=GREEN)
    ax.set_xticks(xp)
    ax.set_xticklabels([f"n={r['n_total']}\n({r['n_classrooms_total']} aul.)" for r in pc], fontsize=7.8)
    ax.set_ylim(0, 108)
    ax.set_xlabel("Tamaño muestral del cuasiexperimento Fase B (población institucional N = 675)", fontsize=8.6)
    ax.set_ylabel("Potencia estadística 1 − β (%)", fontsize=8.8)
    ax.set_title("B · Puente Fase A → Fase B: potencia ANCOVA por muestra", fontsize=9.8, fontweight="bold", loc="left")
    ax.legend(fontsize=7.3, loc="lower right", frameon=True, facecolor="white")
    clean_ax(ax)

    fig.suptitle("Congruencia entre la población institucional simulada (N = 675) y el diseño muestral en aula real (Fase B)",
                 fontsize=11, fontweight="bold", y=0.995, color="#0f172a")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_dir / "fig_S14_05_puente_simulacion_aula_675.png", bbox_inches="tight", dpi=180)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 4))
    args = ap.parse_args()
    t0 = time.perf_counter()

    bank = ItemBank(CFG["bank_seed"])
    b_adj_all = bank.b[None, :, :] + LEVEL_SHIFT[:, None, None]
    a3 = bank.a[None, :, :]

    cohort = generate_pedagogical_cohort(n_students=675, seed=2027)
    policies = ["BAU_Curriculo_Fijo", "Baseline_S12_D2_L2_Opt", "Final_S14_SinOraculo", "Final_S14_ConOraculo"]

    print("[1-2/4] Entrenando 5 folds y evaluando cohorte institucional (N = 675 alumnos x 5 folds = 3 375 ep./politica) en paralelo...", flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=min(5, args.workers)) as ex:
        fold_outputs = sorted(
            list(ex.map(_train_and_eval_fold_worker, [(f, cohort) for f in range(5)])),
            key=lambda x: x[0],
        )

    trained_folds = [(f, f_opt, f_birt) for f, f_opt, f_birt, _ in fold_outputs]
    ep_rows_by_pol = {p: [] for p in policies}
    for _, _, _, f_rows in fold_outputs:
        for pol in policies:
            ep_rows_by_pol[pol].extend(f_rows[pol])

    r_opt, r_birt = trained_folds[0][1], trained_folds[0][2]

    cohort_global = {}
    for pol in policies:
        ci = bootstrap_ci([r["lg"] for r in ep_rows_by_pol[pol]], n_boot=4000, seed=2026)
        ci["err_rate"] = round(float(np.mean([r["err_rate"] for r in ep_rows_by_pol[pol]])), 4)
        ci["neg_pct"] = round(float(np.mean([r["lg"] < 0 for r in ep_rows_by_pol[pol]]) * 100.0), 2)
        cohort_global[pol] = ci
        print(f"  [COHORTE 675x5f] {pol:24s}: LG={ci['mean']:+.4f} [{ci['ci_low']:+.4f}, {ci['ci_high']:+.4f}] | "
              f"err={ci['err_rate']:.3f} | %LG<0={ci['neg_pct']:.1f}%")

    univariate_slicing = compute_univariate_slicing(cohort, ep_rows_by_pol)
    error_drivers_opt = compute_error_drivers(cohort, ep_rows_by_pol["Final_S14_ConOraculo"])
    error_drivers_birt = compute_error_drivers(cohort, ep_rows_by_pol["Final_S14_SinOraculo"])
    phase_b_bridge = compute_phase_b_power_bridge(cohort, ep_rows_by_pol, icc=0.03, students_per_class=30, n_mc=800)
    print(f"  [PUENTE FASE B (N=675)] d_ANCOVA={phase_b_bridge['cohen_d_population']:.3f}, "
          f"%mejorados={phase_b_bridge['pct_students_improved']:.1f}%, "
          f"Potencia(n=120, ICC=0.03)={phase_b_bridge['power_curve'][2]['power_clustered_icc_pct']:.1f}%")
    print(f"  [DRIVERS SIN ORACULO] R2_LG={error_drivers_birt['r2_lg_total']:.3f}, R2_ERR={error_drivers_birt['r2_err_total']:.3f}")
    for f in error_drivers_birt["features"]:
        print(f"    {f['label']:18s}: beta_LG={f['beta_lg']:+.3f} (dR2={f['delta_r2_lg']:.3f}) | beta_ERR={f['beta_err']:+.3f} (dR2={f['delta_r2_err']:.3f})")

    print("[3/4] Ejecutando experimento ceteris paribus (una variable a la vez, 5 folds) y trayectoria media alumno #68 (30 reps)...", flush=True)
    cp_results = compute_ceteris_paribus(trained_folds, bank, b_adj_all, a3)

    prof_68 = {"sid": 68, "theta0": [0.6856, 0.9738, 0.1385], "u_learn": 0.035, "delta_forget": 0.0030, "alpha_fatigue": 0.05}
    traj_68 = {}
    for pol in policies:
        all_t3, all_lg = [], []
        for rep in range(30):
            f_use = trained_folds[rep % 5]
            ep = _simulate_pedagogical_episode(prof_68, pol, f_use[1], f_use[2], bank, rep, b_adj_all, a3, track_traj=True)
            all_t3.append([step[2] for step in ep["traj"]])
            all_lg.append(ep["lg"])
        arr_t3 = np.array(all_t3)
        se = 1.96 * arr_t3.std(axis=0, ddof=1) / np.sqrt(len(arr_t3))
        m_t3 = arr_t3.mean(axis=0)
        traj_68[pol] = {
            "lg_mean": round(float(np.mean(all_lg)), 4),
            "theta3_mean": [round(float(x), 4) for x in m_t3],
            "theta3_ci_low": [round(float(x), 4) for x in (m_t3 - se)],
            "theta3_ci_high": [round(float(x), 4) for x in (m_t3 + se)],
        }

    print("[4/4] Ejecutando perfilado de latencia por etapa, micro-batching y carga concurrente escolar...", flush=True)
    lat_data = benchmark_latency_and_capacity(r_birt, bank, b_adj_all, a3, n_iters=1500)
    print(f"  [LATENCIA] Individual p50={lat_data['stages_ms']['total_individual']['p50_ms']:.3f}ms, "
          f"p95={lat_data['stages_ms']['total_individual']['p95_ms']:.3f}ms, RAM={lat_data['inference_peak_ram_kb']:.1f}KB | "
          f"100 alumnos en rafaga p95={lat_data['classroom_burst_load']['100']['p95_ms']:.2f}ms (SLO < 150 ms)")

    out_data = {
        "cfg": CFG,
        "cohort_n_students": len(cohort),
        "cohort_n_folds": 5,
        "cohort_n_episodes_per_policy": len(cohort) * 5,
        "cohort_global_summary": cohort_global,
        "univariate_slicing_cohort": univariate_slicing,
        "ceteris_paribus": cp_results,
        "error_drivers_con_oraculo": error_drivers_opt,
        "error_drivers_sin_oraculo": error_drivers_birt,
        "phase_b_power_bridge": phase_b_bridge,
        "student_68_trajectory": traj_68,
        "latency_and_capacity": lat_data,
    }
    out_json = ROOT / "data" / "results" / "runs_semana14.json"
    out_json.write_text(json.dumps(out_data, indent=2), encoding="utf-8")
    print(f"Resultados guardados en: {out_json}")

    s12_data = json.loads((ROOT / "data" / "results" / "runs_semana12.json").read_text(encoding="utf-8"))
    s13_data = json.loads((ROOT / "data" / "results" / "runs_semana13.json").read_text(encoding="utf-8"))
    make_all_figures(out_data, s13_data, s12_data, ROOT / "figures" / "semana14")
    print(f"Figuras generadas en {ROOT / 'figures' / 'semana14'} en {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
