"""End-to-end training, evaluation, and plotting pipeline for mmWave ML beam selection.

Run directly with:
    python mmwave_ml_beam_selection/run_experiments.py
"""

from __future__ import annotations

import csv
from pathlib import Path
import time

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from beam_search import (
    evaluate_beam_selection,
    exhaustive_beam_search,
    hierarchical_beam_search,
    ml_topk_refinement,
)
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


def plot_codebook_patterns(
    dft_codebook: np.ndarray,
    probe_codebook: np.ndarray,
    hier_stages: list[np.ndarray],
    out_path: Path,
) -> None:
    """Plot array radiation patterns to visualize narrow DFT vs. wide probe beams."""
    angles_deg = np.linspace(-75.0, 75.0, 751)
    angles_rad = np.deg2rad(angles_deg)
    num_antennas = dft_codebook.shape[0]
    steering = ula_steering_vector(num_antennas, angles_rad)  # (N_t, 751)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), dpi=180)

    # Left: sample narrow DFT beams
    for idx in [8, 20, 32, 44, 56]:
        gain_db = 10.0 * np.log10(np.abs(np.conj(dft_codebook[:, idx]) @ steering) ** 2 + 1e-6)
        axes[0].plot(angles_deg, gain_db, linewidth=1.3, label=f"DFT Beam #{idx}")
    axes[0].set_title("Narrow DFT Codebook Beams (M = 64, N_t = 64)")
    axes[0].set_xlabel("Azimuth Angle (degrees)")
    axes[0].set_ylabel("Normalized Beam Gain (dB)")
    axes[0].set_ylim(-15, 2)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8, loc="lower right")

    # Right: 8 overlapping wide probe beams vs Stage-0 hierarchical beam
    for idx in range(probe_codebook.shape[1]):
        gain_db = 10.0 * np.log10(np.abs(np.conj(probe_codebook[:, idx]) @ steering) ** 2 + 1e-6)
        axes[1].plot(angles_deg, gain_db, linewidth=1.2, alpha=0.85, label=f"Probe {idx}" if idx < 4 else None)
    stage0_db = 10.0 * np.log10(np.abs(np.conj(hier_stages[0][:, 1]) @ steering) ** 2 + 1e-6)
    axes[1].plot(angles_deg, stage0_db, "k--", linewidth=1.6, label="Hier. Stage-0 Beam #1")
    axes[1].set_title("Overlapping Wide-Beam Probes (P = 8) vs. Hierarchical Stage-0")
    axes[1].set_xlabel("Azimuth Angle (degrees)")
    axes[1].set_ylabel("Normalized Beam Gain (dB)")
    axes[1].set_ylim(-18, 0)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8, loc="lower right")

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_snr_benchmarks(rows: list[dict], mlp_losses: list[float], out_dir: Path) -> None:
    """Generate Accuracy vs. SNR, Effective SE vs. SNR, and Overhead Comparison figures."""
    modes = ["los", "nlos", "mixed"]
    mode_titles = {"los": "LOS Channels", "nlos": "NLOS Channels", "mixed": "Mixed 3GPP LOS/NLOS"}
    methods = [
        ("Exhaustive (64 pilots)", "#222222", "o", "-"),
        ("Hierarchical (12 pilots)", "#6C757D", "s", "--"),
        ("Random Forest Top-1 (8 pilots)", "#1F77B4", "^", "-."),
        ("Random Forest Top-3 (11 pilots)", "#1F77B4", "v", "-"),
        ("PyTorch MLP Top-1 (8 pilots)", "#D62728", "D", "-."),
        ("PyTorch MLP Top-3 (11 pilots)", "#D62728", "*", "-"),
    ]

    # Figure 2: Top-1 Beam Selection Accuracy vs. SNR
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3), dpi=180, sharey=True)
    for ax, mode in zip(axes, modes):
        for method_name, color, marker, ls in methods:
            subset = sorted([r for r in rows if r["mode"] == mode and r["method"] == method_name], key=lambda x: x["snr_db"])
            snrs = [r["snr_db"] for r in subset]
            accs = [r["accuracy_pct"] for r in subset]
            ax.plot(snrs, accs, color=color, marker=marker, linestyle=ls, linewidth=1.6, markersize=5, label=method_name)
        ax.set_title(mode_titles[mode])
        ax.set_xlabel("Pre-Beamforming SNR (dB)")
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 102)
    axes[0].set_ylabel("Beam Selection Accuracy (%)")
    axes[1].legend(fontsize=7.5, loc="lower right")
    fig.suptitle("Beam Selection Accuracy vs. SNR Across mmWave Channel Regimes", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_dir / "fig2_accuracy_vs_snr.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 3: Effective Spectral Efficiency (after training overhead) vs. SNR
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3), dpi=180, sharey=True)
    for ax, mode in zip(axes, modes):
        for method_name, color, marker, ls in methods:
            subset = sorted([r for r in rows if r["mode"] == mode and r["method"] == method_name], key=lambda x: x["snr_db"])
            snrs = [r["snr_db"] for r in subset]
            eff_se = [r["effective_se_bps_hz"] for r in subset]
            ax.plot(snrs, eff_se, color=color, marker=marker, linestyle=ls, linewidth=1.6, markersize=5, label=method_name)
        ax.set_title(mode_titles[mode])
        ax.set_xlabel("Pre-Beamforming SNR (dB)")
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel("Effective Spectral Efficiency (bps/Hz)")
    axes[0].legend(fontsize=7.5, loc="upper left")
    fig.suptitle("Effective Spectral Efficiency (Coherence T_c = 200 Slots) vs. SNR", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_dir / "fig3_spectral_efficiency_vs_snr.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 4: Training Overhead Bar Comparison & MLP Loss Curve
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.3), dpi=180)
    snr0_mixed = [r for r in rows if r["mode"] == "mixed" and r["snr_db"] == 0.0]
    ordered = []
    for m_name, _, _, _ in methods:
        for r in snr0_mixed:
            if r["method"] == m_name:
                ordered.append(r)

    short_labels = [
        "Exh.\n(64)",
        "Hier.\n(12)",
        "RF Top-1\n(8)",
        "RF Top-3\n(11)",
        "MLP Top-1\n(8)",
        "MLP Top-3\n(11)",
    ]
    eff_vals = [r["effective_se_bps_hz"] for r in ordered]
    raw_vals = [r["raw_se_bps_hz"] for r in ordered]
    x = np.arange(len(ordered))
    width = 0.36

    axes[0].bar(x - width / 2, raw_vals, width, label="Raw SE (bps/Hz)", color="#8FAADC")
    axes[0].bar(x + width / 2, eff_vals, width, label="Effective SE (T_c=200)", color="#1F4E79")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(short_labels, fontsize=8.2)
    axes[0].set_ylabel("Spectral Efficiency (bps/Hz)")
    axes[0].set_title("Raw vs. Effective SE at SNR = 0 dB (Mixed Channels)")
    axes[0].grid(True, axis="y", alpha=0.3)
    axes[0].legend(fontsize=8)

    axes[1].plot(np.arange(1, len(mlp_losses) + 1), mlp_losses, color="#D62728", linewidth=1.8)
    axes[1].set_title("PyTorch MLP Training Loss Curve")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Cross-Entropy Loss")
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_dir / "fig4_overhead_and_training.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    project_dir = Path(__file__).resolve().parent
    results_dir = project_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    # Core system configuration
    num_antennas = 64
    num_beams = 64
    num_probes = 8
    sector_deg = 60.0
    coherence_slots = 200
    snr_grid = [-15.0, -10.0, -5.0, 0.0, 5.0, 10.0]

    print("1. Building ULA DFT, Wide-Probe, and Hierarchical Codebooks...")
    dft_codebook, _ = build_dft_codebook(num_antennas=num_antennas, num_beams=num_beams, sector_deg=sector_deg)
    probe_codebook, _ = build_wide_probe_codebook(num_antennas=num_antennas, num_probes=num_probes, sector_deg=sector_deg)
    hier_stages = build_hierarchical_codebook(num_antennas=num_antennas, sector_deg=sector_deg)
    plot_codebook_patterns(dft_codebook, probe_codebook, hier_stages, results_dir / "fig1_beam_patterns.png")

    print("2. Generating Training (15,000), Validation (2,000), and Test Datasets (2,000 per regime)...")
    train_data = generate_mmwave_channels(15000, num_antennas=num_antennas, channel_mode="mixed", sector_deg=sector_deg, seed=101)
    val_data = generate_mmwave_channels(2000, num_antennas=num_antennas, channel_mode="mixed", sector_deg=sector_deg, seed=202)

    test_sets = {
        "los": generate_mmwave_channels(2000, num_antennas=num_antennas, channel_mode="los", sector_deg=sector_deg, seed=303),
        "nlos": generate_mmwave_channels(2000, num_antennas=num_antennas, channel_mode="nlos", sector_deg=sector_deg, seed=404),
        "mixed": generate_mmwave_channels(2000, num_antennas=num_antennas, channel_mode="mixed", sector_deg=sector_deg, seed=505),
    }

    rng_feat = np.random.default_rng(777)
    train_snrs = rng_feat.uniform(-15.0, 15.0, size=15000)
    val_snrs = rng_feat.uniform(-15.0, 15.0, size=2000)

    X_train, _ = extract_probe_features(train_data["channels"], probe_codebook, train_snrs, train_data["ue_pos"], rng=rng_feat)
    y_train, _ = compute_oracle_beams(train_data["channels"], dft_codebook)

    X_val, _ = extract_probe_features(val_data["channels"], probe_codebook, val_snrs, val_data["ue_pos"], rng=rng_feat)
    y_val, _ = compute_oracle_beams(val_data["channels"], dft_codebook)

    print(f"   Feature dimension: {X_train.shape[1]} | Training samples: {X_train.shape[0]}")

    print("3. Training Random Forest (Scikit-learn) and MLP (PyTorch)...")
    t_rf = time.perf_counter()
    rf_model = RandomForestBeamPredictor(n_estimators=200, max_depth=24, random_state=42)
    rf_model.fit(X_train, y_train)
    rf_train_time = time.perf_counter() - t_rf

    t_mlp = time.perf_counter()
    mlp_model = PyTorchMLPBeamPredictor(input_dim=X_train.shape[1], num_beams=num_beams, lr=2e-3, batch_size=256, epochs=55, seed=42)
    mlp_model.fit(X_train, y_train, X_val=X_val, y_val=y_val)
    mlp_train_time = time.perf_counter() - t_mlp
    print(f"   Random Forest train time: {rf_train_time:.2f}s | PyTorch MLP train time: {mlp_train_time:.2f}s (best val acc: {max(mlp_model.val_accuracies):.2f}%)")

    print("4. Evaluating Exhaustive, Hierarchical, Random Forest, and PyTorch MLP across SNR & Channel Regimes...")
    rows: list[dict] = []
    rng_eval = np.random.default_rng(999)

    for mode, tdata in test_sets.items():
        ch = tdata["channels"]
        ue_pos = tdata["ue_pos"]
        oracle_beams, oracle_gains = compute_oracle_beams(ch, dft_codebook)

        for snr_db in snr_grid:
            # Classical baselines
            exh_beams, exh_ovh = exhaustive_beam_search(ch, dft_codebook, snr_db, rng_eval)
            hier_beams, hier_ovh = hierarchical_beam_search(ch, hier_stages, snr_db, rng_eval)

            # ML predictors (8 coarse probe pilots)
            X_test, _ = extract_probe_features(ch, probe_codebook, snr_db, ue_pos, rng=rng_eval)

            t_inf_rf = time.perf_counter()
            rf_top1, rf_top3 = rf_model.predict_topk(X_test, k=3)
            rf_inf_ms = 1000.0 * (time.perf_counter() - t_inf_rf) / len(X_test)
            rf_refined = ml_topk_refinement(ch, dft_codebook, rf_top3, snr_db, rng_eval)

            t_inf_mlp = time.perf_counter()
            mlp_top1, mlp_top3 = mlp_model.predict_topk(X_test, k=3)
            mlp_inf_ms = 1000.0 * (time.perf_counter() - t_inf_mlp) / len(X_test)
            mlp_refined = ml_topk_refinement(ch, dft_codebook, mlp_top3, snr_db, rng_eval)

            # Top-3 candidate hit rate (whether true oracle beam is inside Top-3 ML predictions)
            rf_top3_hit = 100.0 * float(np.mean(np.any(rf_top3 == oracle_beams[:, None], axis=1)))
            mlp_top3_hit = 100.0 * float(np.mean(np.any(mlp_top3 == oracle_beams[:, None], axis=1)))

            candidates = [
                ("Exhaustive (64 pilots)", exh_beams, exh_ovh, np.nan, 0.0),
                ("Hierarchical (12 pilots)", hier_beams, hier_ovh, np.nan, 0.0),
                ("Random Forest Top-1 (8 pilots)", rf_top1, num_probes, rf_top3_hit, rf_inf_ms),
                ("Random Forest Top-3 (11 pilots)", rf_refined, num_probes + 3, rf_top3_hit, rf_inf_ms),
                ("PyTorch MLP Top-1 (8 pilots)", mlp_top1, num_probes, mlp_top3_hit, mlp_inf_ms),
                ("PyTorch MLP Top-3 (11 pilots)", mlp_refined, num_probes + 3, mlp_top3_hit, mlp_inf_ms),
            ]

            for method_name, pred_beams, ovh, top3_hit, inf_ms in candidates:
                metrics = evaluate_beam_selection(
                    predicted_beams=pred_beams,
                    oracle_beams=oracle_beams,
                    oracle_gain_matrix=oracle_gains,
                    snr_db=snr_db,
                    pilot_overhead=ovh,
                    coherence_slots=coherence_slots,
                )
                # Compute 95% confidence interval half-width for raw SE using scipy.stats.sem
                sample_se = np.log2(1.0 + (10.0 ** (snr_db / 10.0)) * oracle_gains[np.arange(len(pred_beams)), pred_beams])
                se_ci95 = float(1.96 * stats.sem(sample_se))

                rows.append({
                    "mode": mode,
                    "snr_db": snr_db,
                    "method": method_name,
                    "accuracy_pct": round(metrics["accuracy_pct"], 2),
                    "top3_hit_pct": round(top3_hit, 2) if not np.isnan(top3_hit) else "",
                    "gain_ratio_pct": round(metrics["gain_ratio_pct"], 2),
                    "raw_se_bps_hz": round(metrics["raw_se_bps_hz"], 4),
                    "raw_se_ci95": round(se_ci95, 4),
                    "oracle_se_bps_hz": round(metrics["oracle_se_bps_hz"], 4),
                    "effective_se_bps_hz": round(metrics["effective_se_bps_hz"], 4),
                    "overhead_slots": int(metrics["overhead_slots"]),
                    "overhead_reduction_pct": round(metrics["overhead_reduction_pct"], 2),
                    "inference_ms_per_sample": round(inf_ms, 5),
                })

    csv_path = results_dir / "benchmark_metrics.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    plot_snr_benchmarks(rows, mlp_model.train_losses, results_dir)

    print("\n=== SUMMARY AT SNR = 0 dB (Mixed 3GPP LOS/NLOS Channels, 2,000 Test Samples) ===")
    header = f"{'Method':34s} | {'Pilots':>6s} | {'Ovh Red.':>8s} | {'Top-1 Acc':>9s} | {'Top-3 Hit':>9s} | {'Raw SE':>7s} | {'Eff. SE':>7s}"
    print(header)
    print("-" * len(header))
    for r in rows:
        if r["mode"] == "mixed" and r["snr_db"] == 0.0:
            t3 = f"{r['top3_hit_pct']}%" if r["top3_hit_pct"] != "" else "   --   "
            print(
                f"{r['method']:34s} | {r['overhead_slots']:6d} | {r['overhead_reduction_pct']:7.2f}% | "
                f"{r['accuracy_pct']:8.2f}% | {t3:>9s} | {r['raw_se_bps_hz']:7.3f} | {r['effective_se_bps_hz']:7.3f}"
            )

    print("\n=== SUMMARY AT SNR = 0 dB: LOS vs NLOS ===")
    for mode in ["los", "nlos"]:
        print(f"-- {mode.upper()} --")
        for r in rows:
            if r["mode"] == mode and r["snr_db"] == 0.0:
                t3 = f"{r['top3_hit_pct']}%" if r["top3_hit_pct"] != "" else "   --   "
                print(
                    f"  {r['method']:32s} | Pilots: {r['overhead_slots']:2d} | Acc: {r['accuracy_pct']:6.2f}% | "
                    f"Top-3: {t3:>7s} | Eff SE: {r['effective_se_bps_hz']:6.3f} bps/Hz"
                )

    print(f"\nSaved CSV & 4 figures to: {results_dir}")
    print(f"Total runtime: {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
