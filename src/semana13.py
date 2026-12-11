"""
semana13.py - Consolidacion experimental del Sprint 4 (Semana 13):
  1. Ablacion de terminos de la funcion de recompensa (Cat. Sprint 4, Sec. 9 RL)
     evaluada con las mismas metricas externas sobre la referencia estable S12_D2_L2_Opt.
  2. Pruebas de robustez y seguridad con politicas congeladas (sin reentrenar):
     perturbacion de olvido, ventana ZPD, horizonte de episodio y escudo CMDP.
  3. Analisis de errores por 5 subpoblaciones (Error Slicing) con tamano n e IC 95% bootstrap,
     identificacion de variables gatillo, 3 casos representativos y experimento de mitigacion
     post-proceso (antes vs. despues, latencia y confirmacion en 30 particiones virgenes).

Ejecucion:
  python -m src.semana13 --workers 12
"""
import argparse
import concurrent.futures
import json
import os
import time
from pathlib import Path
import numpy as np

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False

from .experiment import CFG, _episode_seed, paired_stats
from .semana12 import VIRGIN_FOLD_SEEDS, make_runner_s12, paired_mc_stats
from .simulator import (HORIZON, ITEMS_PER_TEXT, LEVEL_SHIFT, N_ACTIONS,
                        N_LEVELS, N_SKILLS, SIGMA_F, ZPD_HALF_WIDTH, ItemBank,
                        p3pl)

ROOT = Path(__file__).resolve().parent.parent


def bootstrap_ci(values, n_boot=5000, seed=2026):
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return {"n": 0, "mean": 0.0, "sd": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "n": int(n),
        "mean": round(float(arr.mean()), 4),
        "sd": round(float(arr.std(ddof=1)) if n > 1 else 0.0, 4),
        "ci_low": round(float(lo), 4),
        "ci_high": round(float(hi), 4),
    }


def _patch_reward_mode(runner, reward_mode):
    """
    Reemplaza la senal de recompensa interna durante el entrenamiento para ablacion.
    La dinamica de aprendizaje y las metricas externas (LG, acierto, learn, shield, cost)
    permanecen exactamente iguales en todas las configuraciones.
    """
    if reward_mode == "completa":
        return
    env = runner.env
    orig_step = env.step

    def _step_ablated(action):
        r_orig, done, info = orig_step(action)
        correct = info["correct"]
        b_adj = info["b_adj"]
        k = info["k"]
        delta_ks = 0.01 * correct
        e_hat = 0.7 + 0.3 * correct
        f_hat = float(np.exp(-((b_adj - env.student.theta[k]) ** 2) / (2 * SIGMA_F ** 2)))
        # Reconstruye el costo efectivo del paso usando r_orig (exacto, sin aproximacion)
        r_no_cost = 0.5 * delta_ks + 0.25 * e_hat + 0.25 * f_hat
        cost = max(0.0, (r_no_cost - r_orig) / 0.5)

        if reward_mode == "sin_flujo":
            r_new = 0.5 * delta_ks + 0.25 * e_hat - 0.5 * cost
        elif reward_mode == "sin_costo":
            r_new = 0.5 * delta_ks + 0.25 * e_hat + 0.25 * f_hat
        elif reward_mode == "solo_flujo_costo":
            r_new = 0.25 * f_hat - 0.5 * cost
        else:
            r_new = r_orig
        return float(np.clip(r_new, -1.0, 1.0)), done, info

    env.step = _step_ablated


def _ablation_worker(task):
    reward_mode, fold, seed = task
    bank = ItemBank(CFG["bank_seed"])
    r = make_runner_s12("S12_D2_L2_Opt", fold, seed, bank)
    _patch_reward_mode(r, reward_mode)
    res = r.train()
    f = res["final"]
    return (reward_mode, fold, seed, f["lg"], f["acc"], f["learn"], f["cost"], f["shield"])


def _run_mitigated_episode(r, sid, ep_seed, bank, apply_mitigation=False):
    """
    Ejecuta un episodio de evaluacion greedy recolectando diagnosticos por paso y latencia.
    Cuando apply_mitigation=True, aplica una regla post-proceso coste-sensible orientada al
    slice de habilidad alta (theta_mean > 0.55) y perfiles asimetricos, ponderando el margen
    disponible (1 - theta_k) * P_3PL * 1_ZPD para reducir el olvido y evitar textos triviales.
    """
    r._reset(sid, ep_seed)
    done = False
    max_streak = 0
    lvls = []
    gaps = []
    hits = []
    t_dec = []

    b_adj_all = bank.b[None, :, :] + LEVEL_SHIFT[:, None, None]  # (3, 30, 10)
    a3 = bank.a[None, :, :]

    while not done:
        t0 = time.perf_counter()
        xs, phi = r._observe()
        xs_n, phi_n = r.scaler.tx_state(xs), r.scaler.tx_action(phi)
        xs1 = np.append(xs_n, 1.0)
        z = r.agent._logits(xs1, phi_n)

        if apply_mitigation:
            th_obs = r._theta_obs()
            th_grid = th_obs[bank.k][None, :, :]
            gap = th_grid - b_adj_all
            in_zpd = (np.abs(gap) < ZPD_HALF_WIDTH).astype(np.float64)
            p_hat = p3pl(th_grid, a3, b_adj_all)
            # Regla post-proceso: prioriza ganancia esperada Hake en competencias rezagadas
            # y evita acciones con nivel 0 para estudiantes en zona alta sin escudo activo.
            hake_exp = ((1.0 - th_grid) * p_hat * in_zpd).mean(axis=2).transpose(1, 0).reshape(N_ACTIONS)
            bonus = 4.5 * hake_exp
            if float(np.mean(th_obs)) > 0.55 and r.env.student.streak_errors < 4:
                lvl_idx = np.arange(N_ACTIONS) % N_LEVELS
                bonus = np.where(lvl_idx == 0, bonus - 1.5, bonus)
            # Evita salto brusco de nivel (|lvl - last_lvl| > 1) que penaliza costo
            if r.hist.t > 0:
                lvl_idx = np.arange(N_ACTIONS) % N_LEVELS
                bonus = np.where(np.abs(lvl_idx - r.hist.last_level) > 1, bonus - 0.6, bonus)
            a = int(np.argmax(z + bonus))
        else:
            a = int(np.argmax(z))

        t_dec.append((time.perf_counter() - t0) * 1000.0)
        gaps.append(float(phi[a, 0]))
        hits.append(float(phi[a, 1]))
        _, done, info = r.env.step(a)
        r._post_step(info)
        lvls.append(int(info["level_applied"]))
        if r.env.student.streak_errors > max_streak:
            max_streak = int(r.env.student.streak_errors)

    th0 = r.env.student.theta0
    return {
        "student_id": int(sid),
        "lg": float(r.env.learning_gain()),
        "acc": float(r.env.n_correct / HORIZON),
        "learn": float(r.env.n_learn / HORIZON),
        "cost": float(r.env.n_cost / HORIZON),
        "shield": float(r.env.n_shield / HORIZON),
        "theta0": [round(float(x), 4) for x in th0],
        "theta0_mean": float(th0.mean()),
        "theta0_spread": float(th0.max() - th0.min()),
        "theta_post": [round(float(x), 4) for x in r.env.student.theta],
        "max_streak": max_streak,
        "fatigue_end": float(r.env.student.fatigue),
        "mean_abs_gap": float(np.mean(gaps)),
        "mean_zpd_hit": float(np.mean(hits)),
        "frac_lvl0": float(np.mean([l == 0 for l in lvls])),
        "frac_lvl2": float(np.mean([l == 2 for l in lvls])),
        "latency_ms": float(np.median(t_dec)),
    }


def _eval_perturbed_frozen(r, bank, forget_mult=1.0, zpd_width=0.50, horizon=50, use_shield=True):
    """Evalua la politica ya entrenada y congelada bajo condiciones perturbadas del entorno."""
    lgs, shields, max_streaks, fatigues = [], [], [], []
    for sid in r.test_ids:
        for rep in range(CFG["eval_reps_final"]):
            ep_seed = _episode_seed(int(sid), 2, rep)
            r._reset(int(sid), ep_seed)
            st = r.env.student
            item_rng = np.random.default_rng(ep_seed + 7919)
            n_sh = 0
            m_st = 0
            for t in range(horizon):
                xs, phi = r._observe()
                xs_n, phi_n = r.scaler.tx_state(xs), r.scaler.tx_action(phi)
                a, _, _ = r.agent.act(xs_n, phi_n, greedy=True)
                text, level = int(a) // N_LEVELS, int(a) % N_LEVELS
                sh = use_shield and (st.streak_errors >= 4)
                if sh:
                    level = 0
                    n_sh += 1
                i = int(item_rng.integers(ITEMS_PER_TEXT))
                a_i, b_i, k_i = bank.a[text, i], bank.b[text, i], int(bank.k[text, i])
                b_adj = b_i + (level - 1) * 0.5
                correct = st.respond(a_i, b_adj, k_i)
                if abs(st.theta[k_i] - b_adj) < zpd_width and correct:
                    st.theta[k_i] += st.rng.uniform(0.02, 0.05) * (1.0 - st.theta[k_i])
                decay = np.clip(st.rng.uniform(0.001, 0.005) * forget_mult, 0.0, 0.05)
                st.theta = np.clip(st.theta * (1.0 - decay), 0.0, 1.0)
                st.streak_errors = st.streak_errors + 1 if not correct else max(0, st.streak_errors - 1)
                st.fatigue = min(1.0, st.fatigue + 0.05) if not correct else max(0.0, st.fatigue - 0.02)
                if st.streak_errors > m_st:
                    m_st = st.streak_errors
                r._post_step({"correct": correct, "k": k_i, "a": a_i, "b_raw": b_i,
                              "b_adj": b_adj, "level_applied": level, "shield": sh, "learned": 0})
            pre, post = float(np.mean(r.env.pre_theta)), float(np.mean(st.theta))
            lgs.append((post - pre) / (1.0 - pre) if (1.0 - pre) != 0 else 0.0)
            shields.append(n_sh / horizon)
            max_streaks.append(m_st)
            fatigues.append(st.fatigue)
    return {
        "lg": float(np.mean(lgs)),
        "shield_rate": float(np.mean(shields)),
        "max_streak_mean": float(np.mean(max_streaks)),
        "fatigue_end_mean": float(np.mean(fatigues)),
    }


def _slicing_and_robustness_worker(task):
    variant, fold, seed = task
    bank = ItemBank(CFG["bank_seed"])
    r = make_runner_s12(variant, fold, seed, bank)
    r.train()

    rows_base = []
    rows_mit = []
    for sid in r.test_ids:
        for rep in range(CFG["eval_reps_final"]):
            es = _episode_seed(int(sid), 2, rep)
            rows_base.append(_run_mitigated_episode(r, int(sid), es, bank, apply_mitigation=False))
            rows_mit.append(_run_mitigated_episode(r, int(sid), es, bank, apply_mitigation=True))

    rob = {}
    scenarios = [
        ("nominal", dict(forget_mult=1.0, zpd_width=0.50, horizon=50, use_shield=True)),
        ("olvido_bajo_0.5x", dict(forget_mult=0.5, zpd_width=0.50, horizon=50, use_shield=True)),
        ("olvido_severo_2.0x", dict(forget_mult=2.0, zpd_width=0.50, horizon=50, use_shield=True)),
        ("zpd_estricto_0.35", dict(forget_mult=1.0, zpd_width=0.35, horizon=50, use_shield=True)),
        ("zpd_amplio_0.65", dict(forget_mult=1.0, zpd_width=0.65, horizon=50, use_shield=True)),
        ("horizonte_30", dict(forget_mult=1.0, zpd_width=0.50, horizon=30, use_shield=True)),
        ("horizonte_80", dict(forget_mult=1.0, zpd_width=0.50, horizon=80, use_shield=True)),
        ("sin_escudo_CMDP", dict(forget_mult=1.0, zpd_width=0.50, horizon=50, use_shield=False)),
    ]
    for sc_name, kw in scenarios:
        rob[sc_name] = _eval_perturbed_frozen(r, bank, **kw)

    return (variant, fold, seed, rows_base, rows_mit, rob)


def _virgin_mitigation_worker(task):
    variant, fold_seed, fold, seed = task
    bank = ItemBank(CFG["bank_seed"])
    r = make_runner_s12(variant, fold, seed, bank, fold_seed=fold_seed)
    r.train()
    base_lgs, mit_lgs = [], []
    base_hi, mit_hi = [], []
    for sid in r.test_ids:
        for rep in range(CFG["eval_reps_final"]):
            es = _episode_seed(int(sid), 2, rep)
            rb = _run_mitigated_episode(r, int(sid), es, bank, apply_mitigation=False)
            rm = _run_mitigated_episode(r, int(sid), es, bank, apply_mitigation=True)
            base_lgs.append(rb["lg"])
            mit_lgs.append(rm["lg"])
            if rb["theta0_mean"] > 0.58:
                base_hi.append(rb["lg"])
                mit_hi.append(rm["lg"])
    return (variant, fold_seed, fold, seed,
            float(np.mean(base_lgs)), float(np.mean(mit_lgs)),
            float(np.mean(base_hi)) if base_hi else None,
            float(np.mean(mit_hi)) if mit_hi else None)


def summarize_slices(rows):
    defs = {
        "global": lambda r: True,
        "slice_1_tercil_alto": lambda r: r["theta0_mean"] > 0.58,
        "slice_2_perfil_asimetrico": lambda r: r["theta0_spread"] > 0.25,
        "slice_3_tercil_medio": lambda r: 0.40 <= r["theta0_mean"] <= 0.58,
        "slice_4_tercil_bajo": lambda r: r["theta0_mean"] < 0.40,
        "slice_5_racha_errores_ge3": lambda r: r["max_streak"] >= 3,
    }
    out = {}
    for name, fn in defs.items():
        sub = [r for r in rows if fn(r)]
        ci = bootstrap_ci([r["lg"] for r in sub], n_boot=5000, seed=2026)
        ci["neg_pct"] = round(float(np.mean([r["lg"] < 0 for r in sub]) * 100.0), 2) if sub else 0.0
        ci["learn_rate"] = round(float(np.mean([r["learn"] for r in sub])), 4) if sub else 0.0
        ci["mean_abs_gap"] = round(float(np.mean([r["mean_abs_gap"] for r in sub])), 4) if sub else 0.0
        ci["mean_zpd_hit"] = round(float(np.mean([r["mean_zpd_hit"] for r in sub])), 4) if sub else 0.0
        ci["frac_lvl0"] = round(float(np.mean([r["frac_lvl0"] for r in sub])), 4) if sub else 0.0
        ci["frac_lvl2"] = round(float(np.mean([r["frac_lvl2"] for r in sub])), 4) if sub else 0.0
        ci["latency_ms"] = round(float(np.median([r["latency_ms"] for r in sub])), 4) if sub else 0.0
        out[name] = ci
    return out


def plot_semana13(ablation_summary, slicing_cmp, rob_summary, out_paths):
    if not HAS_MPL:
        return
    fig, axes = plt.subplots(1, 3, figsize=(16.2, 4.9), dpi=180)

    # Panel A: Ablacion de recompensa (Cat. Sprint 4 Sec. 9)
    ax = axes[0]
    a_keys = ["completa", "sin_flujo", "sin_costo", "solo_flujo_costo"]
    a_labels = ["Completa\n(Ref. S12)", "Sin flujo\n(sin F_hat)", "Sin costo\ntransicion", "Solo flujo\ny costo"]
    a_means = [ablation_summary[k]["lg_mean"] for k in a_keys]
    a_sds = [ablation_summary[k]["lg_sd"] for k in a_keys]
    a_cols = ["#1f3a5f", "#b91c1c", "#d97706", "#0e7c61"]
    bars = ax.bar(range(len(a_keys)), a_means, yerr=a_sds, capsize=4, color=a_cols, alpha=0.92, edgecolor="black", linewidth=0.7)
    ax.axhline(0.0411, color="#b81d5b", linestyle="--", linewidth=1.1, label="Oraculo ZPD (+0.0411)")
    ax.axhline(0.0, color="black", linewidth=0.7)
    ax.set_xticks(range(len(a_keys)))
    ax.set_xticklabels(a_labels, fontsize=8)
    ax.set_ylabel("Ganancia normalizada de Hake (LG)", fontsize=9, fontweight="bold")
    ax.set_title("A. Ablacion de recompensa (Cat. Sprint 4)", fontsize=9.5, fontweight="bold")
    for b, v in zip(bars, a_means):
        ax.text(b.get_x() + b.get_width() / 2, v + (0.003 if v >= 0 else -0.009), f"{v:+.4f}", ha="center", va="bottom",
                fontsize=7.6, fontweight="bold", bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=0.6))
    ax.legend(fontsize=7.5, loc="lower left")
    ax.grid(axis="y", linestyle=":", alpha=0.5)

    # Panel B: Error Slicing Antes vs Despues (mitigacion post-proceso) con IC 95%
    ax = axes[1]
    sl_keys = ["slice_4_tercil_bajo", "slice_3_tercil_medio", "slice_2_perfil_asimetrico", "slice_1_tercil_alto", "global"]
    sl_lbls = ["Tercil\nbajo", "Tercil\nmedio", "Perfil\nasimetrico", "Tercil\nalto", "Global"]
    x = np.arange(len(sl_keys))
    w = 0.34
    base_m = [slicing_cmp["S12_D2_L2_Opt"]["antes"][k]["mean"] for k in sl_keys]
    mit_m = [slicing_cmp["S12_D2_L2_Opt"]["despues"][k]["mean"] for k in sl_keys]
    base_err = [[slicing_cmp["S12_D2_L2_Opt"]["antes"][k]["mean"] - slicing_cmp["S12_D2_L2_Opt"]["antes"][k]["ci_low"] for k in sl_keys],
                [slicing_cmp["S12_D2_L2_Opt"]["antes"][k]["ci_high"] - slicing_cmp["S12_D2_L2_Opt"]["antes"][k]["mean"] for k in sl_keys]]
    mit_err = [[slicing_cmp["S12_D2_L2_Opt"]["despues"][k]["mean"] - slicing_cmp["S12_D2_L2_Opt"]["despues"][k]["ci_low"] for k in sl_keys],
               [slicing_cmp["S12_D2_L2_Opt"]["despues"][k]["ci_high"] - slicing_cmp["S12_D2_L2_Opt"]["despues"][k]["mean"] for k in sl_keys]]
    ax.bar(x - w / 2, base_m, width=w, yerr=base_err, capsize=3, label="Antes (S12_D2_L2_Opt)", color="#1f3a5f", alpha=0.9)
    ax.bar(x + w / 2, mit_m, width=w, yerr=mit_err, capsize=3, label="Despues (Mitigacion S13)", color="#0e7c61", alpha=0.92)
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(sl_lbls, fontsize=8)
    ax.set_ylabel("Ganancia LG con IC 95% bootstrap", fontsize=9, fontweight="bold")
    ax.set_title("B. Error Slicing: antes vs. mitigacion S13", fontsize=9.5, fontweight="bold")
    ax.legend(fontsize=7.5, loc="upper right")
    ax.grid(axis="y", linestyle=":", alpha=0.5)

    # Panel C: Robustez de politicas congeladas ante perturbaciones de dinamica
    ax = axes[2]
    r_keys = ["olvido_bajo_0.5x", "nominal", "olvido_severo_2.0x", "zpd_estricto_0.35", "zpd_amplio_0.65", "horizonte_80"]
    r_lbls = ["Olvido\n0.5x", "Nominal", "Olvido\n2.0x", "ZPD\n0.35", "ZPD\n0.65", "Horiz.\nT=80"]
    xr = np.arange(len(r_keys))
    y_opt = [rob_summary["S12_D2_L2_Opt"][k]["lg_mean"] for k in r_keys]
    y_birt = [rob_summary["S12_BayesianIRT_Pretest9"][k]["lg_mean"] for k in r_keys]
    ax.bar(xr - w / 2, y_opt, width=w, label="S12_D2_L2_Opt", color="#b81d5b", alpha=0.9)
    ax.bar(xr + w / 2, y_birt, width=w, label="BayesIRT+Pre9 (sin theta*)", color="#d97706", alpha=0.9)
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_xticks(xr)
    ax.set_xticklabels(r_lbls, fontsize=7.8)
    ax.set_ylabel("Ganancia LG (politica congelada)", fontsize=9, fontweight="bold")
    ax.set_title("C. Robustez ante escenarios perturbados", fontsize=9.5, fontweight="bold")
    ax.legend(fontsize=7.5, loc="upper left")
    ax.grid(axis="y", linestyle=":", alpha=0.5)

    plt.tight_layout()
    for p in out_paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(p, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 4))
    args = ap.parse_args()
    t0 = time.perf_counter()

    # 1. Ablacion de recompensa (4 modos x 10 corridas = 40 corridas)
    modes = ["completa", "sin_flujo", "sin_costo", "solo_flujo_costo"]
    ab_tasks = [(m, f, s) for m in modes for f in range(5) for s in (0, 1)]
    print(f"[1/3] Ablacion de recompensa ({len(ab_tasks)} corridas en {args.workers} workers)...", flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        ab_out = list(ex.map(_ablation_worker, ab_tasks))

    ab_by = {m: [] for m in modes}
    for row in sorted(ab_out, key=lambda x: (x[0], x[1], x[2])):
        ab_by[row[0]].append(row)

    ref_lgs = np.array([x[3] for x in ab_by["completa"]])
    ablation_summary = {}
    for m in modes:
        arr = np.array([x[3] for x in ab_by[m]])
        st = paired_stats(ref_lgs, arr, seed=2026)
        ablation_summary[m] = {
            "lg_mean": round(float(arr.mean()), 4),
            "lg_sd": round(float(arr.std(ddof=1)), 4),
            "acc_mean": round(float(np.mean([x[4] for x in ab_by[m]])), 4),
            "learn_mean": round(float(np.mean([x[5] for x in ab_by[m]])), 4),
            "cost_mean": round(float(np.mean([x[6] for x in ab_by[m]])), 4),
            "shield_mean": round(float(np.mean([x[7] for x in ab_by[m]])), 4),
            "vs_completa": st,
            "runs": [round(float(x), 5) for x in arr],
        }
        print(f"  [ABL] {m:18s}: LG={arr.mean():+.4f}+-{arr.std(ddof=1):.4f} | acc={ablation_summary[m]['acc_mean']:.3f} | "
              f"cost={ablation_summary[m]['cost_mean']:.3f} | vs completa: d={st['mean_diff']:+.4f}, p={st['p_perm']:.4f}")

    # 2. Error Slicing + Mitigacion + Robustez congelada (2 modelos x 10 corridas = 20 corridas)
    t1 = time.perf_counter()
    sr_variants = ["S12_D2_L2_Opt", "S12_BayesianIRT_Pretest9"]
    sr_tasks = [(v, f, s) for v in sr_variants for f in range(5) for s in (0, 1)]
    print(f"[2/3] Error Slicing, mitigacion y robustez congelada ({len(sr_tasks)} corridas)...", flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        sr_out = list(ex.map(_slicing_and_robustness_worker, sr_tasks))

    slicing_cmp = {}
    rob_summary = {}
    rep_examples = {}
    for v in sr_variants:
        rows_b, rows_m = [], []
        rob_acc = {}
        for xv, f, s, rb, rm, rdict in sorted(sr_out, key=lambda x: (x[0], x[1], x[2])):
            if xv != v:
                continue
            rows_b.extend(rb)
            rows_m.extend(rm)
            for sc, vals in rdict.items():
                rob_acc.setdefault(sc, []).append(vals)

        s_antes = summarize_slices(rows_b)
        s_despues = summarize_slices(rows_m)
        slicing_cmp[v] = {"antes": s_antes, "despues": s_despues}
        rob_summary[v] = {
            sc: {
                "lg_mean": round(float(np.mean([x["lg"] for x in lst])), 4),
                "lg_sd": round(float(np.std([x["lg"] for x in lst], ddof=1)), 4),
                "shield_rate": round(float(np.mean([x["shield_rate"] for x in lst])), 4),
                "max_streak_mean": round(float(np.mean([x["max_streak_mean"] for x in lst])), 2),
                "fatigue_end_mean": round(float(np.mean([x["fatigue_end_mean"] for x in lst])), 4),
            }
            for sc, lst in rob_acc.items()
        }

        # Selecciona 3 casos representativos (1 del slice alto, 1 asimetrico, 1 de alta mejora con mitigacion)
        paired_ep = list(zip(rows_b, rows_m))
        hi_cases = sorted([p for p in paired_ep if p[0]["theta0_mean"] > 0.58], key=lambda p: p[0]["lg"])
        asym_cases = sorted([p for p in paired_ep if p[0]["theta0_spread"] > 0.25], key=lambda p: p[0]["lg"])
        best_gain = sorted(paired_ep, key=lambda p: p[1]["lg"] - p[0]["lg"], reverse=True)
        examples = []
        for tag, cand in [("tercil_alto_fallo", hi_cases[0]), ("perfil_asimetrico", asym_cases[0]), ("mayor_recuperacion_mitigacion", best_gain[0])]:
            examples.append({
                "caso": tag,
                "student_id": cand[0]["student_id"],
                "theta0": cand[0]["theta0"],
                "theta0_mean": round(cand[0]["theta0_mean"], 4),
                "lg_antes": round(cand[0]["lg"], 4),
                "lg_despues": round(cand[1]["lg"], 4),
                "delta_lg": round(cand[1]["lg"] - cand[0]["lg"], 4),
                "frac_lvl0_antes": round(cand[0]["frac_lvl0"], 3),
                "frac_lvl0_despues": round(cand[1]["frac_lvl0"], 3),
                "mean_abs_gap_antes": round(cand[0]["mean_abs_gap"], 3),
                "mean_abs_gap_despues": round(cand[1]["mean_abs_gap"], 3),
            })
        rep_examples[v] = examples
        print(f"  [SLICE] {v}: Global {s_antes['global']['mean']:+.4f} -> {s_despues['global']['mean']:+.4f} | "
              f"Alto {s_antes['slice_1_tercil_alto']['mean']:+.4f} -> {s_despues['slice_1_tercil_alto']['mean']:+.4f} | "
              f"%LG<0 {s_antes['global']['neg_pct']:.1f}% -> {s_despues['global']['neg_pct']:.1f}% | "
              f"lat {s_antes['global']['latency_ms']:.3f}ms -> {s_despues['global']['latency_ms']:.3f}ms")

    # 3. Confirmacion de un solo uso de la mitigacion en 30 particiones virgenes (fold_seed 2027..2029)
    t2 = time.perf_counter()
    vm_tasks = [(v, fs, f, s) for v in sr_variants for fs in VIRGIN_FOLD_SEEDS for f in range(5) for s in (0, 1)]
    print(f"[3/3] Confirmacion de mitigacion en 30 particiones virgenes ({len(vm_tasks)} corridas)...", flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        vm_out = list(ex.map(_virgin_mitigation_worker, vm_tasks))

    virgin_mit = {}
    for v in sr_variants:
        sub = sorted([x for x in vm_out if x[0] == v], key=lambda x: (x[1], x[2], x[3]))
        arr_b = np.array([x[4] for x in sub])
        arr_m = np.array([x[5] for x in sub])
        hi_b = np.array([x[6] for x in sub if x[6] is not None])
        hi_m = np.array([x[7] for x in sub if x[7] is not None])
        st_glob = paired_mc_stats(arr_b, arr_m, seed=2026)
        st_hi = paired_mc_stats(hi_b, hi_m, seed=2026)
        virgin_mit[v] = {
            "n": len(arr_b),
            "antes_global_mean": round(float(arr_b.mean()), 4),
            "antes_global_sd": round(float(arr_b.std(ddof=1)), 4),
            "despues_global_mean": round(float(arr_m.mean()), 4),
            "despues_global_sd": round(float(arr_m.std(ddof=1)), 4),
            "pct_oracle_despues": round(float(arr_m.mean() / 0.0411 * 100.0), 1),
            "vs_antes_global": st_glob,
            "antes_tercil_alto_mean": round(float(hi_b.mean()), 4),
            "despues_tercil_alto_mean": round(float(hi_m.mean()), 4),
            "vs_antes_tercil_alto": st_hi,
        }
        print(f"  [VIRG n=30] {v}: Global {arr_b.mean():+.4f} -> {arr_m.mean():+.4f} ({arr_m.mean()/0.0411*100:.1f}% oraculo, "
              f"d={st_glob['mean_diff']:+.4f}, wins={st_glob['wins']}/30, p={st_glob['p_perm']:.5f}, dz={st_glob['d_z']:.2f}) | "
              f"Alto {hi_b.mean():+.4f} -> {hi_m.mean():+.4f} (wins={st_hi['wins']}/{len(hi_b)}, p={st_hi['p_perm']:.5f})")

    out_data = {
        "cfg": CFG,
        "virgin_fold_seeds": VIRGIN_FOLD_SEEDS,
        "reward_ablation": ablation_summary,
        "error_slicing_and_mitigation": slicing_cmp,
        "representative_examples": rep_examples,
        "robustness_frozen": rob_summary,
        "confirmatory_30_virgin_mitigation": virgin_mit,
    }
    out_json = ROOT / "data" / "results" / "runs_semana13.json"
    out_json.write_text(json.dumps(out_data, indent=2), encoding="utf-8")
    print(f"Resultados guardados en: {out_json}")

    fig_paths = [
        ROOT / "figures" / "semana13" / "fig_semana13_sprint4.png",
        ROOT / "docs" / "semana13_avance" / "fig_semana13_sprint4.png",
    ]
    plot_semana13(ablation_summary, slicing_cmp, rob_summary, fig_paths)
    print(f"Tiempo total: {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
