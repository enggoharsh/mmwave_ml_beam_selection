"""Classical beam-search algorithms (Exhaustive & Hierarchical) and wireless evaluation metrics."""

from __future__ import annotations

import numpy as np


def exhaustive_beam_search(
    channels: np.ndarray,
    dft_codebook: np.ndarray,
    snr_db: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, int]:
    """Sweep all M narrow DFT beams and pick the beam with the highest noisy power.

    Returns:
        selected_beams: Predicted beam indices of shape (num_samples,).
        pilot_overhead: Number of beam-training slots used (= M).
    """
    num_samples = channels.shape[0]
    num_beams = dft_codebook.shape[1]

    snr_lin = 10.0 ** (snr_db / 10.0)
    noise_std = 1.0 / np.sqrt(2.0 * snr_lin)

    clean_signal = np.conj(channels) @ dft_codebook
    noise = noise_std * (rng.normal(size=(num_samples, num_beams)) + 1j * rng.normal(size=(num_samples, num_beams)))
    rx_powers = np.abs(clean_signal + noise) ** 2

    selected_beams = np.argmax(rx_powers, axis=1)
    return selected_beams, num_beams


def hierarchical_beam_search(
    channels: np.ndarray,
    stages: list[np.ndarray],
    snr_db: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, int]:
    """Perform 3-stage 4-ary hierarchical tree beam search (4 + 4 + 4 = 12 pilots).

    At each stage, the BS tests only the 4 child beams belonging to the winning
    parent sector from the previous stage.
    """
    num_samples = channels.shape[0]
    snr_lin = 10.0 ** (snr_db / 10.0)
    noise_std = 1.0 / np.sqrt(2.0 * snr_lin)

    selected_beams = np.zeros(num_samples, dtype=np.int64)

    # Precompute complex channel-beam inner products for clarity; noise is added only to tested beams
    for i in range(num_samples):
        h_conj = np.conj(channels[i])
        parent_idx = 0

        for stage_idx, stage_codebook in enumerate(stages):
            start = parent_idx * 4
            child_indices = np.arange(start, start + 4)
            child_beams = stage_codebook[:, child_indices]

            clean_rx = h_conj @ child_beams
            noise = noise_std * (rng.normal(size=4) + 1j * rng.normal(size=4))
            rx_powers = np.abs(clean_rx + noise) ** 2

            best_child_offset = int(np.argmax(rx_powers))
            parent_idx = int(child_indices[best_child_offset])

        selected_beams[i] = parent_idx

    pilot_overhead = 4 * len(stages)  # 4 beams tested per stage * 3 stages = 12 pilots
    return selected_beams, pilot_overhead


def ml_topk_refinement(
    channels: np.ndarray,
    dft_codebook: np.ndarray,
    topk_beam_candidates: np.ndarray,
    snr_db: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Evaluate the Top-K ML-predicted narrow beams with noisy pilots and pick the winner.

    For example, with 8 coarse probes + K=3 narrow beam checks, total overhead is
    8 + 3 = 11 pilots (still lower than 12 hierarchical and 64 exhaustive pilots).
    """
    num_samples, k = topk_beam_candidates.shape
    snr_lin = 10.0 ** (snr_db / 10.0)
    noise_std = 1.0 / np.sqrt(2.0 * snr_lin)

    refined_beams = np.zeros(num_samples, dtype=np.int64)
    for i in range(num_samples):
        cands = topk_beam_candidates[i]
        candidate_vectors = dft_codebook[:, cands]
        clean_rx = np.conj(channels[i]) @ candidate_vectors
        noise = noise_std * (rng.normal(size=k) + 1j * rng.normal(size=k))
        rx_powers = np.abs(clean_rx + noise) ** 2
        refined_beams[i] = cands[int(np.argmax(rx_powers))]

    return refined_beams


def evaluate_beam_selection(
    predicted_beams: np.ndarray,
    oracle_beams: np.ndarray,
    oracle_gain_matrix: np.ndarray,
    snr_db: float,
    pilot_overhead: int,
    coherence_slots: int = 200,
) -> dict[str, float]:
    """Compute Top-1 beam accuracy, raw spectral efficiency, effective SE, and overhead.

    Metrics:
      - accuracy_pct: Fraction of samples matching the exact noiseless optimal DFT beam.
      - top3_hit_pct: For single-beam predictions, equals accuracy_pct (Top-K computed separately).
      - raw_spectral_efficiency: E[log2(1 + SNR * |h^H f_m|^2)] in bps/Hz.
      - effective_spectral_efficiency: (1 - N_train / T_c) * raw_SE, accounting for pilot overhead.
      - overhead_slots: Number of beam-training slots used.
      - overhead_reduction_pct: Percentage saved relative to exhaustive M-beam sweep.
    """
    num_samples, total_beams = oracle_gain_matrix.shape
    sample_indices = np.arange(num_samples)

    chosen_gains = oracle_gain_matrix[sample_indices, predicted_beams]
    oracle_gains = oracle_gain_matrix[sample_indices, oracle_beams]

    snr_lin = 10.0 ** (snr_db / 10.0)
    raw_se = float(np.mean(np.log2(1.0 + snr_lin * chosen_gains)))
    oracle_se = float(np.mean(np.log2(1.0 + snr_lin * oracle_gains)))

    overhead_factor = max(0.0, 1.0 - (pilot_overhead / float(coherence_slots)))
    effective_se = overhead_factor * raw_se

    accuracy_pct = 100.0 * float(np.mean(predicted_beams == oracle_beams))
    gain_ratio_pct = 100.0 * float(np.mean(chosen_gains / np.maximum(oracle_gains, 1e-12)))
    overhead_reduction_pct = 100.0 * (1.0 - pilot_overhead / float(total_beams))

    return {
        "accuracy_pct": accuracy_pct,
        "gain_ratio_pct": gain_ratio_pct,
        "raw_se_bps_hz": raw_se,
        "oracle_se_bps_hz": oracle_se,
        "effective_se_bps_hz": effective_se,
        "overhead_slots": float(pilot_overhead),
        "overhead_reduction_pct": overhead_reduction_pct,
    }
