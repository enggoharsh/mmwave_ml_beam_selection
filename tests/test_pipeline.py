"""Unit tests verifying ULA geometry, DFT codebooks, channels, and ML beam predictors."""

from __future__ import annotations

import sys
from pathlib import Path
import unittest

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from beam_search import evaluate_beam_selection, exhaustive_beam_search, hierarchical_beam_search
from channel_model import (
    build_dft_codebook,
    build_hierarchical_codebook,
    build_wide_probe_codebook,
    compute_oracle_beams,
    extract_probe_features,
    generate_mmwave_channels,
    ula_steering_vector,
)
from ml_models import PyTorchMLPBeamPredictor, RandomForestBeamPredictor


class TestMmWaveBeamSelection(unittest.TestCase):
    def test_steering_and_dft_codebook_unit_norm(self) -> None:
        vec = ula_steering_vector(64, 0.25)
        self.assertEqual(vec.shape, (64,))
        self.assertAlmostEqual(float(np.linalg.norm(vec)), 1.0, places=6)

        dft, angles = build_dft_codebook(64, 64, sector_deg=60.0)
        self.assertEqual(dft.shape, (64, 64))
        self.assertEqual(angles.shape, (64,))
        col_norms = np.linalg.norm(dft, axis=0)
        self.assertTrue(np.allclose(col_norms, 1.0, atol=1e-6))

    def test_probe_and_hierarchical_codebooks(self) -> None:
        probes, _ = build_wide_probe_codebook(64, num_probes=8, sector_deg=60.0)
        self.assertEqual(probes.shape, (64, 8))
        self.assertTrue(np.allclose(np.linalg.norm(probes, axis=0), 1.0, atol=1e-6))

        stages = build_hierarchical_codebook(64, sector_deg=60.0)
        self.assertEqual([s.shape for s in stages], [(64, 4), (64, 16), (64, 64)])
        for stage in stages:
            self.assertTrue(np.allclose(np.linalg.norm(stage, axis=0), 1.0, atol=1e-6))

    def test_channel_generation_and_search_baselines(self) -> None:
        for mode in ["los", "nlos", "mixed"]:
            data = generate_mmwave_channels(40, num_antennas=64, channel_mode=mode, seed=7)
            self.assertEqual(data["channels"].shape, (40, 64))
            norms = np.linalg.norm(data["channels"], axis=1)
            self.assertTrue(np.allclose(norms, np.sqrt(64.0), atol=1e-5))

        dft, _ = build_dft_codebook(64, 64)
        stages = build_hierarchical_codebook(64)
        rng = np.random.default_rng(1)
        data = generate_mmwave_channels(50, num_antennas=64, channel_mode="los", seed=11)
        oracle, gains = compute_oracle_beams(data["channels"], dft)

        exh_beams, exh_ovh = exhaustive_beam_search(data["channels"], dft, snr_db=10.0, rng=rng)
        hier_beams, hier_ovh = hierarchical_beam_search(data["channels"], stages, snr_db=10.0, rng=rng)

        self.assertEqual(exh_ovh, 64)
        self.assertEqual(hier_ovh, 12)
        exh_metrics = evaluate_beam_selection(exh_beams, oracle, gains, snr_db=10.0, pilot_overhead=exh_ovh)
        hier_metrics = evaluate_beam_selection(hier_beams, oracle, gains, snr_db=10.0, pilot_overhead=hier_ovh)
        self.assertGreater(exh_metrics["accuracy_pct"], 90.0)
        self.assertGreater(hier_metrics["overhead_reduction_pct"], 80.0)

    def test_ml_predictors_smoke(self) -> None:
        dft, _ = build_dft_codebook(64, 64)
        probes, _ = build_wide_probe_codebook(64, 8)
        rng = np.random.default_rng(5)
        data = generate_mmwave_channels(200, num_antennas=64, channel_mode="mixed", seed=5)
        X, _ = extract_probe_features(data["channels"], probes, 5.0, data["ue_pos"], rng=rng)
        y, _ = compute_oracle_beams(data["channels"], dft)

        rf = RandomForestBeamPredictor(n_estimators=20, max_depth=10, random_state=42)
        rf.fit(X[:150], y[:150])
        rf_top1, rf_top3 = rf.predict_topk(X[150:], k=3)
        self.assertEqual(rf_top1.shape, (50,))
        self.assertEqual(rf_top3.shape, (50, 3))

        mlp = PyTorchMLPBeamPredictor(input_dim=X.shape[1], num_beams=64, epochs=3, batch_size=32)
        mlp.fit(X[:150], y[:150], X_val=X[150:], y_val=y[150:])
        mlp_top1, mlp_top3 = mlp.predict_topk(X[150:], k=3)
        self.assertEqual(mlp_top1.shape, (50,))
        self.assertEqual(mlp_top3.shape, (50, 3))


if __name__ == "__main__":
    unittest.main()
