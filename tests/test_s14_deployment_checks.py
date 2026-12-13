# tests/test_s14_deployment_checks.py - Controles automatizados de contrato, integridad y SLO (Semana 14)
import hashlib
import json
import math
import unittest
from pathlib import Path
import numpy as np

from src.semana12 import PretestBayesianIRTTracker
from src.simulator import ItemBank


ROOT = Path(__file__).resolve().parent.parent


class TestSemana14DeploymentChecks(unittest.TestCase):
    def test_item_bank_snapshot_integrity(self):
        snap_path = ROOT / "data" / "SNAPSHOT.json"
        csv_path = ROOT / "data" / "item_bank.csv"
        self.assertTrue(snap_path.exists(), "Falta data/SNAPSHOT.json")
        self.assertTrue(csv_path.exists(), "Falta data/item_bank.csv")

        snap = json.loads(snap_path.read_text(encoding="utf-8"))
        # Verificacion sobre el banco deterministico regenerado y su huella SHA-256
        bank_sha = ItemBank(2026).sha256()
        self.assertEqual(bank_sha, snap["sha256"])
        lines = [ln for ln in csv_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        self.assertEqual(len(lines) - 1, snap["rows"])

    def test_frozen_policy_schema_and_semantics(self):
        pol_path = ROOT / "data" / "results" / "policy_s12_frozen.json"
        self.assertTrue(pol_path.exists(), "Falta data/results/policy_s12_frozen.json")
        pol = json.loads(pol_path.read_text(encoding="utf-8"))

        for key, expected_len in [("wa", 2), ("state_mean", 5), ("state_std", 5), ("action_mean", 2), ("action_std", 2)]:
            self.assertIn(key, pol)
            self.assertEqual(len(pol[key]), expected_len)
            self.assertTrue(all(math.isfinite(float(v)) for v in pol[key]))

        self.assertTrue(all(float(v) > 0.0 for v in pol["state_std"]))
        self.assertTrue(all(float(v) > 0.0 for v in pol["action_std"]))
        # Coherencia pedagogica: penaliza brecha abs_gap (wa[0] < 0) y recompensa zpd_hit (wa[1] > 0)
        self.assertLess(pol["wa"][0], 0.0)
        self.assertGreater(pol["wa"][1], 0.0)

    def test_bayesian_tracker_bounds_and_extreme_inputs(self):
        tracker = PretestBayesianIRTTracker(pretest_items_per_skill=3)
        for y, a, b, k in [
            (0, 1.7, -5.0, 0),
            (1, 2.5, 5.0, 1),
            (0, 0.5, 0.5, 2),
            (1, 1.8, 0.8, 2),
            (0, 1.8, 0.2, 0),
        ]:
            tracker.update(y, a, b, k)
            self.assertTrue(np.all(np.isfinite(tracker.theta)))
            self.assertTrue(np.all((tracker.theta >= 0.0) & (tracker.theta <= 1.0)))

    def test_semana14_slo_and_cohort_completeness(self):
        s14_path = ROOT / "data" / "results" / "runs_semana14.json"
        self.assertTrue(s14_path.exists(), "Falta data/results/runs_semana14.json")
        s14 = json.loads(s14_path.read_text(encoding="utf-8"))

        self.assertEqual(s14["cohort_n_students"], 675)
        self.assertEqual(s14["cohort_n_folds"], 5)
        self.assertEqual(s14["cohort_n_episodes_per_policy"], 3375)
        self.assertIn("phase_b_power_bridge", s14)
        self.assertEqual(s14["phase_b_power_bridge"]["n_population"], 675)

        lat = s14["latency_and_capacity"]
        self.assertLess(lat["stages_ms"]["total_individual"]["p95_ms"], 150.0)
        self.assertLess(lat["classroom_burst_load"]["100"]["p95_ms"], 150.0)
        self.assertLess(lat["classroom_burst_load"]["675_vectorizado_b32"]["p95_ms"], 150.0)
        self.assertEqual(lat["classroom_burst_load"]["100"]["error_rate_pct"], 0.0)
        self.assertEqual(lat["classroom_burst_load"]["675_vectorizado_b32"]["error_rate_pct"], 0.0)
        self.assertLess(lat["inference_peak_ram_kb"], 5000.0)

    def test_student_ui_prototype_present(self):
        ui_path = ROOT / "app" / "tutor_lector_pe.html"
        self.assertTrue(ui_path.exists(), "Falta app/tutor_lector_pe.html")
        txt = ui_path.read_text(encoding="utf-8")
        self.assertIn("-1.5728", txt)
        self.assertIn("1.0297", txt)


if __name__ == "__main__":
    unittest.main()
