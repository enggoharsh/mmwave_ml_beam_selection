"""mmWave ULA, DFT/hierarchical codebooks, and 3GPP-inspired LOS/NLOS channel generator.

Written with clear, step-by-step comments so beginners in wireless communications
and scientific Python (NumPy/SciPy) can easily follow every equation and array shape.
"""

from __future__ import annotations

import numpy as np


def ula_steering_vector(num_antennas: int, angles_rad: np.ndarray | float) -> np.ndarray:
    """Compute normalized Uniform Linear Array (ULA) steering vector(s).

    Assumes standard half-wavelength antenna spacing (d = lambda / 2), so the
    phase shift between adjacent antennas is: pi * sin(theta).

    Args:
        num_antennas: Number of base station antennas (e.g., 64).
        angles_rad: Single angle or 1D array of angles in radians.

    Returns:
        Complex vector of shape (num_antennas,) if scalar input, or
        complex matrix of shape (num_antennas, num_angles) if 1D array input.
    """
    antenna_indices = np.arange(num_antennas, dtype=np.float64)

    if np.ndim(angles_rad) == 0:
        spatial_freq = np.sin(float(angles_rad))
        phases = -1j * np.pi * antenna_indices * spatial_freq
        return np.exp(phases) / np.sqrt(num_antennas)

    angles_1d = np.asarray(angles_rad, dtype=np.float64)
    spatial_freqs = np.sin(angles_1d)
    phases = -1j * np.pi * np.outer(antenna_indices, spatial_freqs)
    return np.exp(phases) / np.sqrt(num_antennas)


def build_dft_codebook(
    num_antennas: int = 64,
    num_beams: int | None = None,
    sector_deg: float = 60.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Create a narrow-beam DFT codebook covering [-sector_deg, +sector_deg].

    Each column f_m of the returned codebook matrix is a unit-norm beamforming
    vector pointing in a distinct direction inside the cellular sector.
    """
    if num_beams is None:
        num_beams = num_antennas

    u_max = np.sin(np.deg2rad(sector_deg))
    bin_width = (2.0 * u_max) / num_beams
    spatial_freqs = np.linspace(-u_max, u_max, num_beams, endpoint=False) + (0.5 * bin_width)
    beam_angles_rad = np.arcsin(np.clip(spatial_freqs, -0.9999, 0.9999))

    antenna_indices = np.arange(num_antennas, dtype=np.float64)
    phases = -1j * np.pi * np.outer(antenna_indices, spatial_freqs)
    codebook = np.exp(phases) / np.sqrt(num_antennas)
    return codebook, beam_angles_rad


def build_wide_probe_codebook(
    num_antennas: int = 64,
    num_probes: int = 8,
    sector_deg: float = 60.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Create P overlapping wide-beam probes using all N_t antennas.

    Each probe vector sums a contiguous group of narrow DFT beams with quadratic
    (Zadoff-Chu style) phase offsets so all antennas stay active while producing
    smoothly overlapping wide sector patterns for ML angular interpolation.
    """
    dft_codebook, beam_angles_rad = build_dft_codebook(
        num_antennas=num_antennas,
        num_beams=num_antennas,
        sector_deg=sector_deg,
    )
    codebook = np.zeros((num_antennas, num_probes), dtype=np.complex128)
    centers = np.linspace(4, num_antennas - 5, num_probes).round().astype(int)
    probe_angles_rad = beam_angles_rad[centers]

    half_span = max(4, num_antennas // (num_probes + 2))
    for p, center_idx in enumerate(centers):
        low = max(0, center_idx - half_span)
        high = min(num_antennas, center_idx + half_span + 1)
        beam_group = np.arange(low, high)
        # Quadratic phase offsets widen the beam without turning off antennas
        quad_weights = np.exp(1j * np.pi * ((beam_group - center_idx) ** 2) / max(len(beam_group), 1))
        combined = dft_codebook[:, beam_group] @ quad_weights
        codebook[:, p] = combined / np.linalg.norm(combined)

    return codebook, probe_angles_rad


def build_hierarchical_codebook(
    num_antennas: int = 64,
    sector_deg: float = 60.0,
) -> list[np.ndarray]:
    """Create a 3-stage 4-ary hierarchical beam codebook for 64 beams (4 + 4 + 4 = 12 pilots).

    - Stage 0: 4 wide beams (4-element sub-array), each covering 16 narrow beams.
    - Stage 1: 16 medium beams (16-element sub-array), 4 children per Stage-0 beam.
    - Stage 2: 64 narrow DFT beams (full 64-element array), 4 children per Stage-1 beam.
    """
    if num_antennas != 64:
        raise ValueError("This 3-stage 4-ary hierarchical codebook is defined for num_antennas=64.")

    u_max = np.sin(np.deg2rad(sector_deg))
    stages: list[np.ndarray] = []

    for num_beams, sub_size in [(4, 4), (16, 16), (64, 64)]:
        bin_width = (2.0 * u_max) / num_beams
        freqs = np.linspace(-u_max, u_max, num_beams, endpoint=False) + (0.5 * bin_width)

        stage_matrix = np.zeros((num_antennas, num_beams), dtype=np.complex128)
        sub_indices = np.arange(sub_size, dtype=np.float64)
        sub_phases = -1j * np.pi * np.outer(sub_indices, freqs)
        stage_matrix[:sub_size, :] = np.exp(sub_phases) / np.sqrt(sub_size)
        stages.append(stage_matrix)

    return stages


def generate_mmwave_channels(
    num_samples: int,
    num_antennas: int = 64,
    channel_mode: str = "mixed",
    sector_deg: float = 60.0,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Generate realistic mmWave LOS/NLOS multipath wireless channels.

    Models:
      - Random UE drop inside a 120-degree sector at distance 15 m to 150 m.
      - LOS vs. NLOS condition ('los', 'nlos', or 3GPP UMi distance-based 'mixed').
      - LOS channels: strong direct ray (Rician K-factor 7-13 dB) + scattered multipath.
      - NLOS channels: multiple scattered multipath clusters with Rayleigh fading.
    """
    if channel_mode not in {"los", "nlos", "mixed"}:
        raise ValueError(f"channel_mode must be 'los', 'nlos', or 'mixed', got {channel_mode}")

    rng = np.random.default_rng(seed)

    distances_m = rng.uniform(15.0, 150.0, size=num_samples)
    ue_angles_rad = np.deg2rad(rng.uniform(-sector_deg, sector_deg, size=num_samples))
    ue_x = distances_m * np.cos(ue_angles_rad)
    ue_y = distances_m * np.sin(ue_angles_rad)
    ue_pos = np.column_stack([ue_x, ue_y])

    if channel_mode == "los":
        is_los = np.ones(num_samples, dtype=bool)
    elif channel_mode == "nlos":
        is_los = np.zeros(num_samples, dtype=bool)
    else:
        # 3GPP TR 38.901 UMi Street Canyon LOS probability formula
        p_los = np.minimum(18.0 / distances_m, 1.0) * (1.0 - np.exp(-distances_m / 36.0)) + np.exp(-distances_m / 36.0)
        is_los = rng.random(num_samples) < p_los

    channels = np.zeros((num_samples, num_antennas), dtype=np.complex128)
    max_scatter_rad = np.deg2rad(sector_deg + 5.0)

    for i in range(num_samples):
        if is_los[i]:
            k_db = rng.uniform(7.0, 13.0)
            k_linear = 10.0 ** (k_db / 10.0)

            los_phase = np.exp(1j * rng.uniform(0.0, 2.0 * np.pi))
            h_los = los_phase * ula_steering_vector(num_antennas, ue_angles_rad[i])

            num_clusters = int(rng.integers(2, 5))
            rays_per_cluster = 5
            cluster_angles = rng.uniform(-max_scatter_rad, max_scatter_rad, size=num_clusters)
            cluster_powers = rng.dirichlet(np.ones(num_clusters))

            h_scatter = np.zeros(num_antennas, dtype=np.complex128)
            for c in range(num_clusters):
                ray_angles = np.clip(
                    cluster_angles[c] + rng.normal(0.0, np.deg2rad(3.5), size=rays_per_cluster),
                    -max_scatter_rad,
                    max_scatter_rad,
                )
                ray_gains = (rng.normal(size=rays_per_cluster) + 1j * rng.normal(size=rays_per_cluster)) / np.sqrt(2.0 * rays_per_cluster)
                steering_mat = ula_steering_vector(num_antennas, ray_angles)
                h_scatter += np.sqrt(cluster_powers[c]) * (steering_mat @ ray_gains)

            h = np.sqrt(k_linear / (k_linear + 1.0)) * h_los + np.sqrt(1.0 / (k_linear + 1.0)) * h_scatter
        else:
            num_clusters = int(rng.integers(3, 6))
            rays_per_cluster = 6

            dominant_angle = np.clip(ue_angles_rad[i] + rng.normal(0.0, np.deg2rad(14.0)), -max_scatter_rad, max_scatter_rad)
            extra_angles = rng.uniform(-max_scatter_rad, max_scatter_rad, size=num_clusters - 1)
            cluster_angles = np.concatenate([[dominant_angle], extra_angles])

            weights = np.exp(-0.5 * np.arange(num_clusters)) * rng.uniform(0.6, 1.4, size=num_clusters)
            cluster_powers = weights / np.sum(weights)

            h = np.zeros(num_antennas, dtype=np.complex128)
            for c in range(num_clusters):
                ray_angles = np.clip(
                    cluster_angles[c] + rng.normal(0.0, np.deg2rad(4.5), size=rays_per_cluster),
                    -max_scatter_rad,
                    max_scatter_rad,
                )
                ray_gains = (rng.normal(size=rays_per_cluster) + 1j * rng.normal(size=rays_per_cluster)) / np.sqrt(2.0 * rays_per_cluster)
                steering_mat = ula_steering_vector(num_antennas, ray_angles)
                h += np.sqrt(cluster_powers[c]) * (steering_mat @ ray_gains)

        norm = np.linalg.norm(h)
        channels[i] = h * (np.sqrt(num_antennas) / max(norm, 1e-12))

    return {
        "channels": channels,
        "is_los": is_los,
        "ue_pos": ue_pos,
        "ue_angles_rad": ue_angles_rad,
        "distances_m": distances_m,
    }


def extract_probe_features(
    channels: np.ndarray,
    probe_codebook: np.ndarray,
    snr_db: float | np.ndarray,
    ue_pos: np.ndarray,
    pos_noise_std_m: float = 2.0,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Measure P noisy overlapping wide-beam probes and build ML input features.

    Features per sample:
      1. Phase-aligned normalized complex baseband pilot responses: Re(y_norm), Im(y_norm).
         Dividing out the strongest probe's phase removes random global channel phase
         while preserving inter-beam phase differences.
      2. Log-scaled probe powers (dB) and normalized power share across P probes.
      3. Noisy UE positioning context (x_hat, y_hat, range, sin(azimuth)) + SNR.
    """
    if rng is None:
        rng = np.random.default_rng(0)

    num_samples = channels.shape[0]
    num_probes = probe_codebook.shape[1]

    snr_arr = np.broadcast_to(np.asarray(snr_db, dtype=np.float64), (num_samples,))
    snr_lin = 10.0 ** (snr_arr / 10.0)
    noise_std = 1.0 / np.sqrt(2.0 * snr_lin)[:, None]

    # Complex received pilot measurements: y = h^H * W_probe + noise
    clean_signal = np.conj(channels) @ probe_codebook
    noise = noise_std * (rng.normal(size=(num_samples, num_probes)) + 1j * rng.normal(size=(num_samples, num_probes)))
    rx_complex = clean_signal + noise

    # Align global phase relative to the strongest probe so features are global-phase invariant
    eps = 1e-8
    strongest_idx = np.argmax(np.abs(rx_complex), axis=1)
    ref_complex = rx_complex[np.arange(num_samples), strongest_idx]
    ref_conj_unit = np.conj(ref_complex) / (np.abs(ref_complex) + eps)
    rx_aligned = rx_complex * ref_conj_unit[:, None]
    rx_norm = rx_aligned / (np.linalg.norm(rx_aligned, axis=1, keepdims=True) + eps)

    rx_powers = np.abs(rx_complex) ** 2
    log_powers = 10.0 * np.log10(rx_powers + eps)
    norm_powers = rx_powers / (np.sum(rx_powers, axis=1, keepdims=True) + eps)

    # Noisy UE localization context (sigma = 2.0 m)
    noisy_pos = ue_pos + rng.normal(0.0, pos_noise_std_m, size=ue_pos.shape)
    est_distance = np.linalg.norm(noisy_pos, axis=1, keepdims=True)
    est_range_norm = est_distance / 150.0
    est_sin_az = noisy_pos[:, 1:2] / (est_distance + eps)
    norm_pos = noisy_pos / 150.0
    snr_feat = snr_arr[:, None] / 20.0

    features = np.hstack([
        np.real(rx_norm),
        np.imag(rx_norm),
        log_powers,
        norm_powers,
        norm_pos,
        est_range_norm,
        est_sin_az,
        snr_feat,
    ]).astype(np.float32)
    return features, rx_powers


def compute_oracle_beams(channels: np.ndarray, dft_codebook: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Find the noiseless ground-truth optimal DFT beam index for each channel."""
    beam_gains = np.abs(np.conj(channels) @ dft_codebook) ** 2
    best_beam_indices = np.argmax(beam_gains, axis=1)
    return best_beam_indices, beam_gains
