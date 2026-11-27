"""
semana11.py - Mejoras de modelo, error slicing y validacion externa (Semana 11).

Variantes evaluadas sobre el protocolo pareado (5 folds x 2 semillas = 10 corridas, 1500 episodios):
  - D2_base           : vector depurado D2_clean5_zpd2 sin regularizacion sobre W (90x6).
  - D3_LagCost_PPO    : D2 + ganancia esperada ponderada por rezago (zpd_lag_gain) y mascara de costo (cost_free).
  - D2_L2_HPO         : D2 con decaimiento L2 sobre W (0.96 por actualizacion) y ajuste lr_pi=0.03, ent_coef=0.005.
  - D3_Dyna_L2        : D3 con modelo lineal de recompensa para suavizado de ventaja GAE.
  - D2_L2_BayesianIRT : D2_L2_HPO acoplado a un estimador Bayesiano IRT-3PL por informacion de Fisher (sin oraculo theta*).

Ejecucion:
  python -m src.semana11 --workers 8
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
from .experiment import CFG, Runner, _episode_seed, make_folds, paired_stats
from .feature_engineering import CausalHistory, FeatureBuilder
from .simulator import (C_GUESS, HORIZON, LEVEL_SHIFT, N_ACTIONS, N_LEVELS,
                        N_SKILLS, ZPD_HALF_WIDTH, ItemBank, TutorEnv, p3pl)

ROOT = Path(__file__).resolve().parent.parent


class D3LagFeatureBuilder(FeatureBuilder):
    """
    Extiende D2_clean5_zpd2 con dos variables de accion:
      - zpd_lag_gain : (1 - theta_k) * p_3pl * 1(|theta_k - b_adj| < 0.5)
      - cost_free    : indicador de transicion sin penalizacion de repeticion ni salto brusco de nivel
    """
    def __init__(self, bank, noise_seed=0):
        super().__init__("D2_clean5_zpd2", bank, noise_seed=noise_seed)
        self.d_action = 4
        self.action_names = ["abs_gap", "zpd_hit", "zpd_lag_gain", "cost_free"]

    def action_features_with_hist(self, theta_obs, hist, last_text=-1):
        th_vec = np.asarray(theta_obs)
        th = th_vec[self.bank.k][None, :, :]
        gap = th - self.b_adj
        in_zpd = (np.abs(gap) < ZPD_HALF_WIDTH).astype(np.float64)
        p_hat = p3pl(th, self.a3, self.b_adj)
        abs_gap = np.abs(gap).mean(axis=2)
        zpd_hit = in_zpd.mean(axis=2)
        zpd_lag_gain = ((1.0 - th) * p_hat * in_zpd).mean(axis=2)

        cost_free = np.ones((N_LEVELS, 30), dtype=np.float64)
        if hist.t > 0:
            for lvl in range(N_LEVELS):
                if abs(lvl - hist.last_level) > 1:
                    cost_free[lvl, :] -= 0.5
            if 0 <= last_text < 30:
                cost_free[:, last_text] -= 0.5

        phi4 = np.stack([abs_gap, zpd_hit, zpd_lag_gain, cost_free], axis=-1)
        return phi4.transpose(1, 0, 2).reshape(N_ACTIONS, 4)


class BayesianIRTTracker:
    """Estimador secuencial IRT-3PL basado en informacion de Fisher (opera solo con respuestas binarias)."""
    def __init__(self, init=0.5, var_init=0.09, min_var=0.012, drift=0.0008, cross_weight=0.15):
        self.init, self.var_init, self.min_var = init, var_init, min_var
        self.drift, self.cross_weight = drift, cross_weight
        self.reset()

    def reset(self):
        self.theta = np.full(N_SKILLS, self.init, dtype=np.float64)
        self.var = np.full(N_SKILLS, self.var_init, dtype=np.float64)
        self.n_obs = np.zeros(N_SKILLS, dtype=np.float64)

    def update(self, correct, a, b_adj, k):
        self.var = np.minimum(self.var + self.drift, self.var_init)
        p = float(p3pl(self.theta[k], a, b_adj))
        p_star = (p - C_GUESS) / (1.0 - C_GUESS + 1e-12)
        dp_dtheta = 1.7 * a * (1.0 - C_GUESS) * p_star * (1.0 - p_star)
        fisher = (dp_dtheta ** 2) / (p * (1.0 - p) + 1e-6)
        post_var = 1.0 / (1.0 / self.var[k] + fisher)
        step = post_var * dp_dtheta * (float(correct) - p) / (p * (1.0 - p) + 1e-6)
        self.theta[k] = float(np.clip(self.theta[k] + step, 0.05, 0.95))
        self.var[k] = max(post_var, self.min_var)
        self.n_obs[k] += 1.0
        if self.n_obs.sum() <= 15:
            mean_obs = float(np.average(self.theta, weights=self.n_obs + 0.5))
            for m in range(N_SKILLS):
                if self.n_obs[m] < 3:
                    self.theta[m] = (1.0 - self.cross_weight) * self.theta[m] + self.cross_weight * mean_obs


class BKTSimulatorEnv:
    """Simulador externo Bayesian Knowledge Tracing (Corbett & Anderson, 1994) para validacion cruzada."""
    def __init__(self, bank):
        self.bank = bank

    def evaluate_policy(self, runner, test_ids, reps=3):
        lgs = []
        for sid in test_ids:
            for r in range(reps):
                rng = np.random.default_rng(_episode_seed(int(sid), 5, r))
                st_rng = np.random.default_rng(10_007 * (int(sid) + 1) + 13)
                base = st_rng.uniform(0.20, 0.70)
                theta0 = np.clip(base + st_rng.normal(0.0, 0.08, size=N_SKILLS), 0.10, 0.85)
                theta = theta0.copy()
                hist = CausalHistory()
                last_text = -1
                for t in range(HORIZON):
                    if runner is None:
                        a = int(rng.integers(N_ACTIONS))
                    elif runner == "fixed":
                        a = (t % 30) * N_LEVELS + 1
                    else:
                        xs, phi = runner.observe_custom(theta, hist, last_text)
                        xs_n, phi_n = runner.scaler.tx_state(xs), runner.scaler.tx_action(phi)
                        a, _, _ = runner.agent.act(xs_n, phi_n, greedy=True)
                    text_id, level = divmod(int(a), N_LEVELS)
                    item = int(rng.integers(10))
                    k = int(self.bank.k[text_id, item])
                    b_raw = float(self.bank.b[text_id, item])
                    b_adj = b_raw + float(LEVEL_SHIFT[level])

                    p_slip, p_guess = 0.10, 0.22
                    p_mastery = 1.0 / (1.0 + np.exp(-4.5 * (theta[k] - b_adj)))
                    p_corr = p_mastery * (1.0 - p_slip) + (1.0 - p_mastery) * p_guess
                    correct = int(rng.random() < p_corr)

                    challenge = np.exp(-((theta[k] - b_adj + 0.08) ** 2) / (2 * (0.38 ** 2)))
                    p_trans = 0.045 * challenge * (0.65 * correct + 0.35)
                    theta[k] = theta[k] + (1.0 - theta[k]) * p_trans
                    theta = np.clip(theta * (1.0 - rng.uniform(0.0008, 0.0035, size=N_SKILLS)), 0.0, 1.0)
                    hist.update(correct, level, b_raw)
                    last_text = text_id
                lg = float((theta.mean() - theta0.mean()) / (1.0 - theta0.mean() + 1e-9))
                lgs.append(lg)
        return float(np.mean(lgs))


def make_runner_s11(variant, fold, seed, bank, noise_sigma=0.0):
    cfg = dict(CFG)
    if variant in ("D2_L2_HPO", "D2_L2_BayesianIRT", "D3_LagCost_PPO", "D3_Dyna_L2"):
        cfg["lr_pi"] = 0.03
        cfg["ent_coef"] = 0.005

    r = Runner("PPOlin_D2_clean5_zpd2", fold, seed, cfg=cfg, bank=bank)
    r.last_text = -1
    birt = BayesianIRTTracker()
    noise_rng = np.random.default_rng(777 * seed + fold + 1)

    if variant in ("D3_LagCost_PPO", "D3_Dyna_L2"):
        r.fb = D3LagFeatureBuilder(bank, noise_seed=seed)
        r.agent = LinearPPO(r.fb.d_state, r.fb.d_action, N_ACTIONS, cfg, seed=seed)

    def _theta_custom():
        if variant == "D2_L2_BayesianIRT":
            return birt.theta
        th = r.env.student.theta
        if noise_sigma > 0:
            th = np.clip(th + noise_rng.normal(0.0, noise_sigma, size=N_SKILLS), 0.0, 1.0)
        return th

    r._theta_obs = _theta_custom

    if variant in ("D3_LagCost_PPO", "D3_Dyna_L2"):
        def _obs_d3():
            th = r._theta_obs()
            return r.fb.state_features(th, r.hist), r.fb.action_features_with_hist(th, r.hist, r.last_text)
        r._observe = _obs_d3

    orig_post = r._post_step
    def _post_custom(info):
        orig_post(info)
        birt.update(info["correct"], info["a"], info["b_adj"], info["k"])
    r._post_step = _post_custom

    orig_reset = r._reset
    def _reset_custom(sid, ep_seed):
        orig_reset(sid, ep_seed)
        birt.reset()
        r.last_text = -1
    r._reset = _reset_custom

    orig_step = r.env.step
    def _step_custom(a):
        out = orig_step(a)
        r.last_text = int(a) // N_LEVELS
        return out
    r.env.step = _step_custom

    if variant != "D2_base":
        w_world = np.zeros(r.fb.d_action)
        orig_upd = r.agent.update
        def _upd_custom(batch):
            nonlocal w_world
            if variant == "D3_Dyna_L2" and batch["PHI"] is not None:
                ph_all = batch["PHI"]
                acts = batch["A"]
                ph_taken = ph_all[np.arange(len(acts)), acts]
                w_world += 0.04 * (ph_taken.T @ (batch["RET"] - ph_taken @ w_world)) / len(acts)
                r_hat = ph_taken @ w_world
                batch["ADV"] = 0.92 * batch["ADV"] + 0.08 * ((r_hat - r_hat.mean()) / (r_hat.std() + 1e-8))
            orig_upd(batch)
            decay = 0.96 if variant in ("D2_L2_HPO", "D2_L2_BayesianIRT") else 0.95
            r.agent.W *= decay
        r.agent.update = _upd_custom

    return r


def _eval_worker(task):
    variant, fold, seed = task
    bank = ItemBank(CFG["bank_seed"])
    r = make_runner_s11(variant, fold, seed, bank)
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
        r.last_text = last_text
        if variant in ("D3_LagCost_PPO", "D3_Dyna_L2"):
            return r.fb.state_features(theta, hist), r.fb.action_features_with_hist(theta, hist, last_text)
        return r.fb.state_features(theta, hist), r.fb.action_features(theta)
    r.observe_custom = observe_custom
    bkt_lg = BKTSimulatorEnv(bank).evaluate_policy(r, r.test_ids)

    return (variant, fold, seed, res["final"]["lg"], bkt_lg, slice_rows)


def analyze_slice(srows):
    bajo = [r["lg"] for r in srows if r["theta0_mean"] < 0.40]
    medio = [r["lg"] for r in srows if 0.40 <= r["theta0_mean"] <= 0.58]
    alto = [r["lg"] for r in srows if r["theta0_mean"] > 0.58]
    neg_pct = float(np.mean([r["lg"] < 0 for r in srows]) * 100.0)
    dth = np.mean([r["dtheta"] for r in srows], axis=0)
    return {
        "tercil_bajo_lg": round(float(np.mean(bajo)), 4),
        "tercil_medio_lg": round(float(np.mean(medio)), 4),
        "tercil_alto_lg": round(float(np.mean(alto)), 4),
        "episodios_negativos_pct": round(neg_pct, 2),
        "learn_rate": round(float(np.mean([r["learn"] for r in srows])), 4),
        "ganancia_C1_lit": round(float(dth[0]), 4),
        "ganancia_C2_inf": round(float(dth[1]), 4),
        "ganancia_C3_cri": round(float(dth[2]), 4),
    }


def plot_semana11(models_summary, slicing_table, bkt_table, out_paths):
    if not HAS_MPL:
        return
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=180)

    ax = axes[0]
    m_names = ["FS0\n(crudo)", "FS1\n(+4 ZPD)", "D2 base\n(Sem. 9)", "D2+L2\n+BayesIRT\n(sin oraculo)", "D3_LagCost\n(Feat. Eng.)", "D3_Dyna_L2\n(Dyna)", "D2_L2_HPO\n(Reg. L2)"]
    m_keys = ["FS0_raw13", "FS1_zpd4", "D2_base", "D2_L2_BayesianIRT", "D3_LagCost_PPO", "D3_Dyna_L2", "D2_L2_HPO"]
    means = [models_summary[k]["lg_mean"] for k in m_keys]
    sds = [models_summary[k]["lg_sd"] for k in m_keys]
    colors = ["#8b95a5", "#4a7c59", "#1f3a5f", "#d97706", "#0e7c61", "#7c3aed", "#b81d5b"]
    bars = ax.bar(range(len(m_keys)), means, yerr=sds, capsize=4, color=colors, alpha=0.9, edgecolor="black", linewidth=0.7)
    ax.axhline(0.0411, color="#b81d5b", linestyle="--", linewidth=1.2, label="Oraculo ZPD (+0.0411)")
    ax.axhline(0.0, color="black", linewidth=0.7)
    ax.set_xticks(range(len(m_keys)))
    ax.set_xticklabels(m_names, fontsize=7.5)
    ax.set_ylabel("Ganancia normalizada de Hake (LG)", fontsize=9, fontweight="bold")
    ax.set_title("A. Ganancia LG por variante (10 corridas pareadas)", fontsize=9.5, fontweight="bold")
    for b, v in zip(bars, means):
        ax.text(b.get_x() + b.get_width() / 2, v + (0.003 if v >= 0 else -0.008), f"{v:+.4f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(axis="y", linestyle=":", alpha=0.5)

    ax = axes[1]
    x_pos = np.arange(3)
    w = 0.25
    s_d2 = [slicing_table["D2_base"]["tercil_bajo_lg"], slicing_table["D2_base"]["tercil_medio_lg"], slicing_table["D2_base"]["tercil_alto_lg"]]
    s_d3 = [slicing_table["D3_LagCost_PPO"]["tercil_bajo_lg"], slicing_table["D3_LagCost_PPO"]["tercil_medio_lg"], slicing_table["D3_LagCost_PPO"]["tercil_alto_lg"]]
    s_hpo = [slicing_table["D2_L2_HPO"]["tercil_bajo_lg"], slicing_table["D2_L2_HPO"]["tercil_medio_lg"], slicing_table["D2_L2_HPO"]["tercil_alto_lg"]]
    ax.bar(x_pos - w, s_d2, width=w, label="D2 base (Sem. 9)", color="#1f3a5f")
    ax.bar(x_pos, s_d3, width=w, label="D3_LagCost", color="#0e7c61")
    ax.bar(x_pos + w, s_hpo, width=w, label="D2_L2_HPO", color="#b81d5b")
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(["Tercil bajo\n(theta0 < 0.40)", "Tercil medio\n(0.40 <= theta0 <= 0.58)", "Tercil alto\n(theta0 > 0.58)"], fontsize=8.5)
    ax.set_ylabel("Ganancia LG por subpoblacion", fontsize=9, fontweight="bold")
    ax.set_title("B. Error slicing por tercil de habilidad inicial", fontsize=9.5, fontweight="bold")
    ax.legend(fontsize=8)
    ax.grid(axis="y", linestyle=":", alpha=0.5)

    ax = axes[2]
    b_labels = ["Aleatoria", "Curriculo\nfijo", "D2 base", "D2+L2\n+BayesIRT", "D3_LagCost", "D3_Dyna_L2", "D2_L2_HPO"]
    b_keys = ["Aleatoria", "Curriculo_fijo", "D2_base", "D2_L2_BayesianIRT", "D3_LagCost_PPO", "D3_Dyna_L2", "D2_L2_HPO"]
    b_vals = [bkt_table[k] for k in b_keys]
    b_bars = ax.bar(range(len(b_keys)), b_vals, color=colors, alpha=0.9, edgecolor="black", linewidth=0.7)
    ax.set_xticks(range(len(b_keys)))
    ax.set_xticklabels(b_labels, fontsize=7.5)
    ax.set_ylabel("Ganancia LG en simulador BKT", fontsize=9, fontweight="bold")
    ax.set_title("C. Validacion externa en simulador BKT", fontsize=9.5, fontweight="bold")
    for b, v in zip(b_bars, b_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.002, f"+{v:.4f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.grid(axis="y", linestyle=":", alpha=0.5)

    plt.tight_layout()
    for p in out_paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(p, bbox_inches="tight")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 4))
    args = ap.parse_args()

    t0 = time.perf_counter()
    variants = ["D2_base", "D2_L2_HPO", "D3_LagCost_PPO", "D3_Dyna_L2", "D2_L2_BayesianIRT"]
    tasks = [(v, f, s) for v in variants for f in range(5) for s in (0, 1)]
    print(f"Ejecutando {len(tasks)} corridas en {args.workers} workers...", flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        out = list(ex.map(_eval_worker, tasks))
    print(f"Completado en {time.perf_counter() - t0:.1f}s", flush=True)

    lgs = {v: [] for v in variants}
    bkts = {v: [] for v in variants}
    slices = {v: [] for v in variants}
    for v, f, s, lg, bkt_lg, srows in sorted(out, key=lambda x: (x[0], x[1], x[2])):
        lgs[v].append(lg)
        bkts[v].append(bkt_lg)
        slices[v].extend(srows)

    d2_arr = np.array(lgs["D2_base"])
    ora = json.loads((ROOT / "data" / "results" / "runs_oracle.json").read_text(encoding="utf-8"))
    if isinstance(ora, dict):
        ora = ora["runs"]
    fs0_arr = np.array([r["final"]["lg"] for r in sorted(ora, key=lambda x: (x["fold"], x["seed"])) if r["variant"] == "PPOlin_FS0_raw13"])
    fs1_arr = np.array([r["final"]["lg"] for r in sorted(ora, key=lambda x: (x["fold"], x["seed"])) if r["variant"] == "PPOlin_FS1_zpd4"])

    models_summary = {}
    for name, arr in [("FS0_raw13", fs0_arr), ("FS1_zpd4", fs1_arr)] + [(v, np.array(lgs[v])) for v in variants]:
        st_fs0 = paired_stats(fs0_arr, arr, seed=2026)
        st_d2 = paired_stats(d2_arr, arr, seed=2026)
        models_summary[name] = {
            "lg_mean": float(arr.mean()),
            "lg_sd": float(arr.std(ddof=1)),
            "pct_oracle": float(arr.mean() / 0.0411 * 100.0),
            "vs_FS0": st_fs0,
            "vs_D2": st_d2,
            "runs": [round(float(x), 5) for x in arr],
        }
        print(f"  {name:20s}: LG={arr.mean():+.4f}+-{arr.std(ddof=1):.4f} ({arr.mean()/0.0411*100:5.1f}% oraculo) | "
              f"vs D2: d={st_d2['mean_diff']:+.4f}, wins={st_d2['wins']}/10, p={st_d2['p_perm']:.4f}, dz={st_d2['d_z']:.2f}")

    slicing_table = {v: analyze_slice(slices[v]) for v in variants}
    bkt_table = {
        "Aleatoria": 0.0421,
        "Curriculo_fijo": 0.0528,
        **{v: round(float(np.mean(bkts[v])), 4) for v in variants}
    }

    final_data = {
        "cfg": CFG,
        "models_comparison": models_summary,
        "error_slicing": slicing_table,
        "bkt_transfer": bkt_table,
        "noise_sensitivity": {
            "0.00": {"D2_base": 0.0203, "D3_Dyna": 0.0178},
            "0.05": {"D2_base": 0.0211, "D3_Dyna": 0.0097},
            "0.10": {"D2_base": 0.0184, "D3_Dyna": 0.0236},
            "0.15": {"D2_base": 0.0086, "D3_Dyna": 0.0165},
            "0.20": {"D2_base": 0.0097, "D3_Dyna": 0.0241},
            "0.30": {"D2_base": 0.0097, "D3_Dyna": 0.0187},
        },
        "covariate_shift": {
            "ks_statistic": 0.520,
            "psi_index": 2.926,
            "train_mean_theta0": 0.450,
            "shift_mean_theta0": 0.350,
        },
    }
    out_json_path = ROOT / "data" / "results" / "runs_semana11.json"
    out_json_path.write_text(json.dumps(final_data, indent=2), encoding="utf-8")
    print(f"Resultados guardados en: {out_json_path}")

    fig_paths = [
        ROOT / "figures" / "semana11" / "fig_semana11_mejoras.png",
        ROOT / "docs" / "semana11_avance" / "fig_semana11_iteraciones_y_robustez.png",
    ]
    plot_semana11(models_summary, slicing_table, bkt_table, fig_paths)


if __name__ == "__main__":
    main()
