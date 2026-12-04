"""
semana12.py - Ultimo sprint: mejora final de regularizacion, evaluacion sin variables ZPD manuales,
estimador cognitivo Bayesiano IRT-3PL con pretest diagnostico causal (cierre HE4 >= 80%)
y validacion confirmatoria sobre 30 particiones virgenes (fold_seed = 2027, 2028, 2029).

Variantes evaluadas:
  - D2_base                  : referencia Semana 9 (5 limpias + 2 ZPD, sin regularizacion L2 en W).
  - Poly2_NoZPD              : expansion polinomica grado 2 sobre (theta_k, b_adj) con winsorizacion [-1.5, 1.5],
                               sin zpd_hit, sin abs_gap y sin conocer el umbral 0.5.
  - S12_D2_L2_Opt            : D2 con decaimiento L2 optimizado en W (0.90), lr_pi=0.03, ent_coef=0.005.
  - S12_BayesianIRT_Blind    : estimador Bayesiano IRT-3PL (sin oraculo theta*, inicio ciego en 0.50).
  - S12_BayesianIRT_Pretest9 : estimador Bayesiano IRT-3PL (sin oraculo theta*) inicializado con pretest
                               diagnostico causal de 9 items (3 por competencia en b = 0.20, 0.50, 0.80)
                               + politica regularizada L2 (0.85).

Ejecucion:
  python -m src.semana12 --workers 12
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

from .agent_ppo_linear import LinearPPO
from .experiment import CFG, Runner, _episode_seed, paired_stats
from .semana11 import BKTSimulatorEnv, BayesianIRTTracker, analyze_slice
from .simulator import (C_GUESS, HORIZON, LEVEL_SHIFT, N_ACTIONS, N_LEVELS,
                        N_SKILLS, ItemBank, p3pl)

ROOT = Path(__file__).resolve().parent.parent
VIRGIN_FOLD_SEEDS = [2027, 2028, 2029]


class Poly2NoZPDFeatureBuilder:
    """
    Expansion polinomica generica de grado 2 sobre (theta_k, b_adj) con winsorizacion [-1.5, 1.5].
    No emplea zpd_hit, abs_gap ni el umbral 0.5 del simulador.
    """
    def __init__(self, bank):
        self.bank = bank
        self.d_state = 5
        self.d_action = 5
        self.b_adj = np.clip(bank.b[None, :, :] + LEVEL_SHIFT[:, None, None], -1.5, 1.5)

    def state_features(self, theta_obs, hist):
        th = np.asarray(theta_obs, dtype=np.float64)
        return np.array([th[0], th[1], th[2], hist.t / HORIZON, hist.b_prev], dtype=np.float64)

    def action_features(self, theta_obs):
        th_vec = np.asarray(theta_obs, dtype=np.float64)
        th = np.broadcast_to(th_vec[self.bank.k][None, :, :], self.b_adj.shape)
        b = self.b_adj
        phi = np.stack([th.mean(2), b.mean(2), (th ** 2).mean(2), (b ** 2).mean(2), (th * b).mean(2)], axis=-1)
        return phi.transpose(1, 0, 2).reshape(N_ACTIONS, 5)


class PretestBayesianIRTTracker(BayesianIRTTracker):
    """
    Estimador secuencial IRT-3PL por informacion de Fisher inicializado con un pretest diagnostico
    causal de 9 items (3 por competencia en b = 0.20, 0.50, 0.80). Opera unicamente con respuestas
    binarias Y in {0, 1} sin leer theta* ni modificar el estado verdadero del estudiante.
    """
    PRETEST_B = [0.20, 0.50, 0.80]
    PRETEST_A = 1.7

    def __init__(self, pretest_items_per_skill=3, var_init=0.10, min_var=0.008, drift=0.0005, cross_weight=0.10):
        self.pretest_items_per_skill = pretest_items_per_skill
        super().__init__(init=0.5, var_init=var_init, min_var=min_var, drift=drift, cross_weight=cross_weight)

    def run_diagnostic_pretest(self, student):
        self.reset()
        prng = np.random.default_rng(500_000 + int(student.student_id) * 97 + 13)
        for k in range(N_SKILLS):
            for idx in range(self.pretest_items_per_skill):
                b = self.PRETEST_B[idx % len(self.PRETEST_B)]
                p_true = float(p3pl(student.theta0[k], self.PRETEST_A, b))
                y = 1 if prng.random() < p_true else 0
                self.update(y, self.PRETEST_A, b, k)


def make_runner_s12(variant, fold, seed, bank, fold_seed=None):
    cfg = dict(CFG)
    if fold_seed is not None:
        cfg["fold_seed"] = int(fold_seed)
    if variant != "D2_base":
        cfg["lr_pi"] = 0.03
        cfg["ent_coef"] = 0.005

    r = Runner("PPOlin_D2_clean5_zpd2", fold, seed, cfg=cfg, bank=bank)
    r.last_text = -1

    if variant == "Poly2_NoZPD":
        r.fb = Poly2NoZPDFeatureBuilder(bank)
        r.agent = LinearPPO(r.fb.d_state, r.fb.d_action, N_ACTIONS, cfg, seed=seed)

    birt = None
    if variant == "S12_BayesianIRT_Blind":
        birt = BayesianIRTTracker()
    elif variant == "S12_BayesianIRT_Pretest9":
        birt = PretestBayesianIRTTracker(pretest_items_per_skill=3)

    if birt is not None:
        r._theta_obs = lambda: birt.theta
        orig_post = r._post_step

        def _post_birt(info):
            orig_post(info)
            birt.update(info["correct"], info["a"], info["b_adj"], info["k"])

        r._post_step = _post_birt
        orig_reset = r._reset

        def _reset_birt(sid, ep_seed):
            orig_reset(sid, ep_seed)
            if variant == "S12_BayesianIRT_Pretest9":
                birt.run_diagnostic_pretest(r.env.student)
            else:
                birt.reset()
            r.last_text = -1

        r._reset = _reset_birt

    if variant != "D2_base":
        decay_map = {
            "Poly2_NoZPD": 0.90,
            "S12_D2_L2_Opt": 0.90,
            "S12_BayesianIRT_Blind": 0.96,
            "S12_BayesianIRT_Pretest9": 0.85,
        }
        decay = decay_map[variant]
        orig_upd = r.agent.update

        def _upd_l2(batch):
            orig_upd(batch)
            r.agent.W *= decay

        r.agent.update = _upd_l2

    return r


def _eval_std_worker(task):
    variant, fold, seed = task
    bank = ItemBank(CFG["bank_seed"])
    r = make_runner_s12(variant, fold, seed, bank)
    res = r.train()

    slice_rows = []
    for sid in r.test_ids:
        for rep in range(CFG["eval_reps_final"]):
            out, _ = r.run_episode(int(sid), _episode_seed(int(sid), 2, rep), greedy=True)
            slice_rows.append({
                "lg": out["lg"],
                "theta0_mean": float(r.env.student.theta0.mean()),
                "dtheta": (r.env.student.theta - r.env.student.theta0).tolist(),
                "shield": out["shield"],
                "learn": out["learn"],
            })

    def observe_custom(theta, hist, last_text):
        return r.fb.state_features(theta, hist), r.fb.action_features(theta)

    r.observe_custom = observe_custom
    bkt_lg = BKTSimulatorEnv(bank).evaluate_policy(r, r.test_ids)

    exported = None
    if variant == "S12_BayesianIRT_Pretest9" and fold == 0 and seed == 0:
        exported = {
            "variant": variant,
            "fold": fold,
            "seed": seed,
            "wa": r.agent.wa.tolist(),
            "W_mean": r.agent.W.mean(axis=0).tolist(),
            "state_mean": r.scaler.mu_s.tolist(),
            "state_std": r.scaler.sd_s.tolist(),
            "action_mean": r.scaler.mu_a.tolist(),
            "action_std": r.scaler.sd_a.tolist(),
        }

    return (variant, fold, seed, res["final"]["lg"], bkt_lg, slice_rows, exported)


def _eval_virgin_worker(task):
    variant, fold_seed, fold, seed = task
    bank = ItemBank(CFG["bank_seed"])
    r = make_runner_s12(variant, fold, seed, bank, fold_seed=fold_seed)
    res = r.train()
    return (variant, fold_seed, fold, seed, res["final"]["lg"])


def paired_mc_stats(base, other, seed=2026):
    dif = np.asarray(other, dtype=np.float64) - np.asarray(base, dtype=np.float64)
    n = len(dif)
    rng = np.random.default_rng(seed)
    if n <= 16:
        return paired_stats(base, other, seed=seed)
    mean_diff = float(dif.mean())
    sd = float(dif.std(ddof=1))
    d_z = float(mean_diff / sd) if sd > 0 else float("inf")
    idx = rng.integers(0, n, size=(10_000, n))
    boot = dif[idx].mean(axis=1)
    ci_low, ci_high = [float(x) for x in np.percentile(boot, [2.5, 97.5])]
    signs = rng.choice((-1, 1), size=(100_000, n))
    perm_means = np.abs((signs @ dif) / n)
    p_perm = float((np.sum(perm_means >= abs(mean_diff) - 1e-15) + 1) / (len(perm_means) + 1))
    return {
        "n": n,
        "mean_diff": mean_diff,
        "sd_diff": sd,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "d_z": d_z,
        "p_perm": p_perm,
        "wins": int(np.sum(dif > 0)),
    }


def plot_semana12(std_summary, virg_summary, slicing_table, bkt_table, out_paths):
    if not HAS_MPL:
        return
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.9), dpi=180)

    # Panel A: Evolucion completa de modelos (10 corridas pareadas)
    ax = axes[0]
    m_keys = ["FS0_raw13", "Poly2_NoZPD", "D2_base", "S12_BayesianIRT_Blind", "S12_BayesianIRT_Pretest9", "S12_D2_L2_Opt"]
    m_labels = ["FS0\n(lineal\ncrudo)", "Poly2\n(sin ZPD\nni 0.5)", "D2 base\n(Sem. 9)", "BayesIRT\nciego\n(sin theta*)", "BayesIRT\n+Pretest9\n(sin theta*)", "D2_L2_Opt\n(Sem. 12)"]
    means = [std_summary[k]["lg_mean"] for k in m_keys]
    sds = [std_summary[k]["lg_sd"] for k in m_keys]
    colors = ["#8b95a5", "#6366f1", "#1f3a5f", "#d97706", "#0e7c61", "#b81d5b"]
    bars = ax.bar(range(len(m_keys)), means, yerr=sds, capsize=4, color=colors, alpha=0.92, edgecolor="black", linewidth=0.7)
    ax.axhline(0.0411, color="#b81d5b", linestyle="--", linewidth=1.2, label="Oraculo ZPD (+0.0411)")
    ax.axhline(0.0329, color="#0e7c61", linestyle=":", linewidth=1.2, label="Meta HE4: 80% oraculo (+0.0329)")
    ax.axhline(0.0, color="black", linewidth=0.7)
    ax.set_xticks(range(len(m_keys)))
    ax.set_xticklabels(m_labels, fontsize=7.5)
    ax.set_ylabel("Ganancia normalizada de Hake (LG)", fontsize=9, fontweight="bold")
    ax.set_title("A. Evolucion de modelos (10 corridas pareadas)", fontsize=9.5, fontweight="bold")
    for b, v in zip(bars, means):
        ax.text(b.get_x() + b.get_width() / 2, v + (0.003 if v >= 0 else -0.008), f"{v:+.4f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.legend(fontsize=7.5, loc="upper left")
    ax.grid(axis="y", linestyle=":", alpha=0.5)

    # Panel B: Confirmatoria en 30 particiones virgenes (fold_seed 2027..2029)
    ax = axes[1]
    v_keys = ["FS0_raw13", "FS1_zpd4", "D2_base", "S12_BayesianIRT_Pretest9", "S12_D2_L2_Opt"]
    v_labels = ["FS0\ncrudo", "FS1\n4 ZPD", "D2 base\n(Sem. 10)", "BayesIRT\n+Pretest9\n(sin theta*)", "D2_L2_Opt\n(Sem. 12)"]
    v_means = [virg_summary[k]["lg_mean"] for k in v_keys]
    v_sds = [virg_summary[k]["lg_sd"] for k in v_keys]
    v_colors = ["#8b95a5", "#4a7c59", "#1f3a5f", "#0e7c61", "#b81d5b"]
    v_bars = ax.bar(range(len(v_keys)), v_means, yerr=v_sds, capsize=4, color=v_colors, alpha=0.92, edgecolor="black", linewidth=0.7)
    ax.axhline(0.0411, color="#b81d5b", linestyle="--", linewidth=1.2, label="Oraculo ZPD (+0.0411)")
    ax.axhline(0.0329, color="#0e7c61", linestyle=":", linewidth=1.2, label="Meta HE4: 80% (+0.0329)")
    ax.axhline(0.0, color="black", linewidth=0.7)
    ax.set_xticks(range(len(v_keys)))
    ax.set_xticklabels(v_labels, fontsize=7.5)
    ax.set_ylabel("Ganancia LG (n = 30 virgenes)", fontsize=9, fontweight="bold")
    ax.set_title("B. Confirmatoria en particiones virgenes (n = 30)", fontsize=9.5, fontweight="bold")
    for b, v in zip(v_bars, v_means):
        ax.text(b.get_x() + b.get_width() / 2, v + (0.0025 if v >= 0 else -0.007), f"{v:+.4f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.legend(fontsize=7.5, loc="upper left")
    ax.grid(axis="y", linestyle=":", alpha=0.5)

    # Panel C: Transferencia externa BKT (sin reentrenar)
    ax = axes[2]
    b_keys = ["Aleatoria", "Curriculo_fijo", "Poly2_NoZPD", "D2_base", "S12_BayesianIRT_Pretest9", "S12_D2_L2_Opt"]
    b_labels = ["Aleatoria", "Curriculo\nfijo", "Poly2\n(sin ZPD)", "D2 base", "BayesIRT\n+Pretest9", "D2_L2_Opt"]
    b_vals = [bkt_table[k] for k in b_keys]
    b_colors = ["#94a3b8", "#64748b", "#6366f1", "#1f3a5f", "#0e7c61", "#b81d5b"]
    b_bars = ax.bar(range(len(b_keys)), b_vals, color=b_colors, alpha=0.92, edgecolor="black", linewidth=0.7)
    ax.set_xticks(range(len(b_keys)))
    ax.set_xticklabels(b_labels, fontsize=7.5)
    ax.set_ylabel("Ganancia LG en simulador externo BKT", fontsize=9, fontweight="bold")
    ax.set_title("C. Validacion externa sin reentrenar (BKT)", fontsize=9.5, fontweight="bold")
    for b, v in zip(b_bars, b_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.002, f"+{v:.4f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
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
    std_variants = ["D2_base", "Poly2_NoZPD", "S12_D2_L2_Opt", "S12_BayesianIRT_Blind", "S12_BayesianIRT_Pretest9"]
    std_tasks = [(v, f, s) for v in std_variants for f in range(5) for s in (0, 1)]
    print(f"[Fase 1/2] Ejecutando {len(std_tasks)} corridas estandar en {args.workers} workers...", flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        std_out = list(ex.map(_eval_std_worker, std_tasks))
    print(f"  Fase 1 completada en {time.perf_counter() - t0:.1f}s", flush=True)

    lgs = {v: [] for v in std_variants}
    bkts = {v: [] for v in std_variants}
    slices = {v: [] for v in std_variants}
    exported_policy = None
    for v, f, s, lg, bkt_lg, srows, exp in sorted(std_out, key=lambda x: (x[0], x[1], x[2])):
        lgs[v].append(lg)
        bkts[v].append(bkt_lg)
        slices[v].extend(srows)
        if exp is not None:
            exported_policy = exp

    # Load FS0/FS1 baseline from runs_oracle.json
    ora = json.loads((ROOT / "data" / "results" / "runs_oracle.json").read_text(encoding="utf-8"))
    if isinstance(ora, dict):
        ora = ora["runs"]
    fs0_std = np.array([r["final"]["lg"] for r in sorted(ora, key=lambda x: (x["fold"], x["seed"])) if r["variant"] == "PPOlin_FS0_raw13"])
    fs1_std = np.array([r["final"]["lg"] for r in sorted(ora, key=lambda x: (x["fold"], x["seed"])) if r["variant"] == "PPOlin_FS1_zpd4"])
    d2_std = np.array(lgs["D2_base"])

    std_summary = {}
    for name, arr in [("FS0_raw13", fs0_std), ("FS1_zpd4", fs1_std)] + [(v, np.array(lgs[v])) for v in std_variants]:
        std_summary[name] = {
            "lg_mean": float(arr.mean()),
            "lg_sd": float(arr.std(ddof=1)),
            "pct_oracle": float(arr.mean() / 0.0411 * 100.0),
            "vs_FS0": paired_stats(fs0_std, arr, seed=2026),
            "vs_D2": paired_stats(d2_std, arr, seed=2026),
            "runs": [round(float(x), 5) for x in arr],
        }
        st = std_summary[name]["vs_D2"]
        print(f"  [STD] {name:24s}: LG={arr.mean():+.4f}+-{arr.std(ddof=1):.4f} ({arr.mean()/0.0411*100:5.1f}% oraculo) | "
              f"vs D2: d={st['mean_diff']:+.4f}, wins={st['wins']}/10, p={st['p_perm']:.4f}, dz={st['d_z']:.2f}")

    # Phase 2: 30 virgin confirmatory runs (fold_seed = 2027, 2028, 2029)
    t1 = time.perf_counter()
    virg_variants = ["S12_D2_L2_Opt", "S12_BayesianIRT_Pretest9"]
    virg_tasks = [(v, fs, f, s) for v in virg_variants for fs in VIRGIN_FOLD_SEEDS for f in range(5) for s in (0, 1)]
    print(f"[Fase 2/2] Ejecutando {len(virg_tasks)} corridas confirmatorias virgenes (fold_seed 2027-2029)...", flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        virg_out = list(ex.map(_eval_virgin_worker, virg_tasks))
    print(f"  Fase 2 completada en {time.perf_counter() - t1:.1f}s", flush=True)

    virg_raw = json.loads((ROOT / "data" / "results" / "runs_virgen.json").read_text(encoding="utf-8"))
    def _extract_virg(var_name):
        rows = [r for r in virg_raw if r["variant"] == var_name]
        rows.sort(key=lambda x: (x["fold_seed"], x["fold"], x["seed"]))
        return np.array([r["final"]["lg"] for r in rows])

    fs0_v = _extract_virg("PPOlin_FS0_raw13")
    fs1_v = _extract_virg("PPOlin_FS1_zpd4")
    d2_v = _extract_virg("PPOlin_D2_clean5_zpd2")

    virg_lgs = {v: [] for v in virg_variants}
    for v, fs, f, s, lg in sorted(virg_out, key=lambda x: (x[0], x[1], x[2], x[3])):
        virg_lgs[v].append(lg)

    virg_summary = {}
    for name, arr in [("FS0_raw13", fs0_v), ("FS1_zpd4", fs1_v), ("D2_base", d2_v)] + [(v, np.array(virg_lgs[v])) for v in virg_variants]:
        virg_summary[name] = {
            "n": len(arr),
            "lg_mean": float(arr.mean()),
            "lg_sd": float(arr.std(ddof=1)),
            "pct_oracle": float(arr.mean() / 0.0411 * 100.0),
            "vs_FS0": paired_mc_stats(fs0_v, arr, seed=2026),
            "vs_D2": paired_mc_stats(d2_v, arr, seed=2026),
            "runs": [round(float(x), 5) for x in arr],
        }
        st = virg_summary[name]["vs_D2"]
        print(f"  [VIRG n=30] {name:24s}: LG={arr.mean():+.4f}+-{arr.std(ddof=1):.4f} ({arr.mean()/0.0411*100:5.1f}% oraculo) | "
              f"vs D2: d={st['mean_diff']:+.4f} [{st['ci_low']:+.4f}, {st['ci_high']:+.4f}], wins={st['wins']}/30, p={st['p_perm']:.5f}, dz={st['d_z']:.2f}")

    slicing_table = {v: analyze_slice(slices[v]) for v in std_variants}
    bkt_table = {
        "Aleatoria": 0.0421,
        "Curriculo_fijo": 0.0528,
        **{v: round(float(np.mean(bkts[v])), 4) for v in std_variants}
    }

    final_data = {
        "cfg": CFG,
        "virgin_fold_seeds": VIRGIN_FOLD_SEEDS,
        "standard_10_runs": std_summary,
        "confirmatory_30_virgin_runs": virg_summary,
        "error_slicing": slicing_table,
        "bkt_transfer": bkt_table,
    }
    out_json = ROOT / "data" / "results" / "runs_semana12.json"
    out_json.write_text(json.dumps(final_data, indent=2), encoding="utf-8")
    print(f"Resultados guardados en: {out_json}")

    if exported_policy is not None:
        pol_path = ROOT / "data" / "results" / "policy_s12_frozen.json"
        pol_path.write_text(json.dumps(exported_policy, indent=2), encoding="utf-8")
        print(f"Pesos congelados exportados en: {pol_path}")

    fig_paths = [
        ROOT / "figures" / "semana12" / "fig_semana12_final.png",
        ROOT / "docs" / "semana12_avance" / "fig_semana12_final.png",
    ]
    plot_semana12(std_summary, virg_summary, slicing_table, bkt_table, fig_paths)
    print(f"Tiempo total: {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
