# Machine Learning-Assisted Initial Access and Low-Overhead Beam Selection for mmWave Wireless Networks

A beginner-friendly, end-to-end Python simulation and machine learning benchmark comparing **Exhaustive Beam Search**, **Hierarchical 4-ary Beam Search**, **Random Forest (Scikit-learn)**, and **Multi-Layer Perceptron (PyTorch)** for 28 GHz mmWave / 6G initial access using Uniform Linear Arrays (ULA) and DFT codebooks.

---

## 1. Plain-English Overview (Beginner Guide)

At mmWave frequencies (e.g., 28 GHz and 6G sub-THz bands), signals attenuate rapidly with distance. To compensate, base stations use large **antenna arrays** (here $N_t = 64$ antennas in a **Uniform Linear Array (ULA)**) to focus energy into very narrow directional **beams** (about $1.9^\circ$ wide).

- **The Problem (Initial Access Overhead):** If a base station uses $M = 64$ narrow DFT beams, **Exhaustive Beam Search** must test all $64$ beams one by one to find the best link. That wastes valuable airtime (`64` training slots out of a `200`-slot coherence block = **32% overhead**).
- **Hierarchical Search:** Uses a 3-level tree of wide $\rightarrow$ medium $\rightarrow$ narrow beams (`4 + 4 + 4 = 12` slots), reducing overhead by **81.25%**, but wide beams have lower directional gain, so noise causes tree-search errors at low SNR.
- **ML-Assisted Beam Selection (This Project):** Sweeps only **$P = 8$ overlapping wide-beam probes** (**87.50% overhead reduction**), combines those noisy complex probe measurements with coarse UE location context ($2\text{ m}$ error), and predicts the optimal narrow DFT beam index ($0\dots 63$) using **Random Forest** or a **PyTorch MLP**!
  - **ML Top-1 (`8` pilots):** Uses the top predicted beam directly (**87.50% overhead reduction**).
  - **ML Top-3 (`8 + 3 = 11` pilots):** Sweeps `8` wide probes, then quickly tests only the Top-3 ML candidate narrow beams (**82.81% overhead reduction**) to recover near-optimal spectral efficiency.

---

## 2. Project Files

| File | Purpose |
| :--- | :--- |
| `channel_model.py` | ULA steering vectors, $64$-beam DFT codebook, $8$-beam overlapping wide-probe codebook, $3$-stage hierarchical codebook, 3GPP-inspired LOS/NLOS multipath channel generator, and feature extraction. |
| `beam_search.py` | Exhaustive search (`64` pilots), 3-stage 4-ary hierarchical search (`12` pilots), Top-$K$ ML refinement, and accuracy / spectral-efficiency / overhead evaluators. |
| `ml_models.py` | `RandomForestBeamPredictor` (Scikit-learn) and `PyTorchMLPBeamPredictor` (`BeamMLPNet`: `Linear -> BatchNorm -> ReLU` layers with cosine learning-rate scheduling). |
| `run_experiments.py` | End-to-end training (`15,000` train / `2,000` val / `2,000` test per regime), SNR sweep (`-15` to `+10 dB`), CSV export, and 4 publication-style plots. |
| `tests/test_pipeline.py` | Unit tests checking unit-norm codebooks, channel normalization, search baselines, and ML prediction shapes. |

---

## 3. How to Run

```powershell
# Run unit tests
python -m unittest discover -s mmwave_ml_beam_selection\tests -v

# Run full simulation, model training, evaluation, and plot generation
python mmwave_ml_beam_selection\run_experiments.py
```

Generated outputs appear in `mmwave_ml_beam_selection/results/`:
- `benchmark_metrics.csv` — Full metrics across `los`, `nlos`, and `mixed` channels from `-15 dB` to `+10 dB`
- `fig1_beam_patterns.png` — Narrow DFT beams vs. 8 overlapping wide-beam probes
- `fig2_accuracy_vs_snr.png` — Beam selection accuracy vs. SNR across LOS, NLOS, and Mixed channels
- `fig3_spectral_efficiency_vs_snr.png` — Effective spectral efficiency (coherence block $T_c = 200$ slots) vs. SNR
- `fig4_overhead_and_training.png` — Raw vs. Effective SE at `0 dB` and PyTorch MLP loss curve

---

## 4. Measured Benchmark Highlights (`results/benchmark_metrics.csv`)

### Mixed 3GPP LOS/NLOS Channels (`2,000` unseen test users, `SNR = 0 dB`, $T_c = 200$ slots)

| Method | Pilots | Overhead Reduction | Top-1 Accuracy | Top-3 Hit Rate | Raw SE (bps/Hz) | Effective SE (bps/Hz) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Exhaustive Search | 64 | 0.00% | 74.05% | -- | 4.481 | 3.047 |
| Hierarchical (4-ary Tree) | 12 | 81.25% | 34.20% | -- | 2.755 | 2.589 |
| Random Forest Top-1 | 8 | 87.50% | 22.15% | 42.50% | 2.217 | 2.128 |
| **Random Forest Top-3** | **11** | **82.81%** | **40.25%** | **42.50%** | **3.242** | **3.064** |
| PyTorch MLP Top-1 | 8 | 87.50% | 16.60% | 35.50% | 1.852 | 1.778 |
| PyTorch MLP Top-3 | 11 | 82.81% | 34.10% | 35.50% | 2.926 | 2.765 |

### LOS vs. NLOS Key Findings
- **LOS (`0 dB` & `10 dB`):** Random Forest Top-3 (`11` pilots) achieves **`72.55%` accuracy / `4.503 bps/Hz` Effective SE** at `0 dB` (**+19.2%** over Exhaustive `3.777 bps/Hz`) and **`91.45%` accuracy / `8.163 bps/Hz` Effective SE** at `10 dB` (**+35.5%** over Exhaustive `6.027 bps/Hz`). PyTorch MLP Top-3 achieves **`82.20%` accuracy / `7.785 bps/Hz` Effective SE** at `10 dB` with `~0.005 ms/sample` inference (~12x faster than Random Forest).
- **NLOS (`10 dB`):** PyTorch MLP Top-3 (`11` pilots) achieves **`31.10%` accuracy / `5.356 bps/Hz` Effective SE**, outperforming Exhaustive Search (`4.945 bps/Hz`) and Random Forest Top-3 (`5.287 bps/Hz`), while cleanly illustrating why pure NLOS multipath scattering remains harder under ultra-low (`8`-probe) budgets.
