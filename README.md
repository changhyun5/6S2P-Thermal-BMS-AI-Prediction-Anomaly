# 6S2P-Thermal-BMS-AI-Prediction-Anomaly
End-to-end multimodal (IR thermography + BMS) data preprocessing, EDA, GRU sensor-fusion/residual temperature forecasting, and synthetic thermal anomaly detection for a 6S2P battery pack.
# 6S2P Battery Thermal Prediction & Anomaly Detection (Multimodal BMS + IR)

End-to-end data preprocessing, exploratory analysis, **GRU-based sensor-fusion/residual temperature forecasting**, and **synthetic thermal anomaly detection** pipeline for a **6S2P battery pack** monitored via 12-zone infrared thermography (`IR_ID01`–`IR_ID12`) and 6-group BMS telemetry (`Group_01`–`Group_06`).

## Key Engineering Highlights
- **Leakage-Free Preprocessing & Segmentation (`01_preprocessing.py`):** Validates pack-to-group voltage consistency (`Pack_Sum_Error_V`), flags startup anomalies, computes parallel-cell thermal deltas (`Pair_01`–`Pair_06`), and partitions continuous records into isolated segments (`Segment_ID`) so sliding windows never cross missing intervals or cycle boundaries.
- **Automated EDA & Spatial Thermal Mapping (`02_data_analysis.py`):** Generates publication-ready figures including inferred CC-CV transition markers, 2×6 spatial cell temperature heatmaps, post-charge/discharge cooling curves, and acquisition latency distributions.
- **GRU Sensor-Fusion & Residual Forecasting (`03_main.py`, `04_additional_experiment.py`):** Evaluates direct vs. residual forecasting (`SEQ=60`, `HORIZON=10`, `H=64`, `L=1`) across `Persistence`, `GRU_ROI`, `GRU_Fusion`, `GRU_ROI_Residual`, `GRU_Fusion_Residual`, and `GRU_Fusion_Extra_Residual` with per-cell and per-operating-mode (`Charge`/`Discharge`/`Rest`) error breakdowns.
- **Multi-Seed, Multi-Horizon & Anomaly Detection Benchmark (`05_review_experiments.py`):**
  - **Q1 (Seed Stability):** 5-seed (`42, 7, 100, 123, 2026`) paired statistical comparison against Persistence baseline.
  - **Q2 (Horizon Scaling):** Matched-target evaluation across `30 s`, `60 s`, `120 s`, and `300 s` prediction horizons.
  - **Q3 (Synthetic Fault Replay):** Digital `+2 °C` Step and Ramp thermal anomaly injection with `99th-percentile` validation thresholds (`Pooled` vs. `Mode_ROI`), measuring detection rate, detection delay, and false positive rate.

## Pipeline Architecture (Steps 01 – 05)

| Step | Script | Description |
| :--- | :--- | :--- |
| **01** | `01_preprocessing.py` | Deterministic quality filtering, segment indexing, and parallel-pair thermal delta feature generation |
| **02** | `02_data_analysis.py` | Multi-cycle electrical/thermal EDA, spatial heatmaps, and radiometric BIN/JPG snapshot extraction |
| **03** | `03_main.py` | Core PyTorch GRU training, time-series split assignment, and baseline evaluation module |
| **04** | `04_additional_experiment.py` | 2×2 sensor-fusion & residual ablation experiments and spatial RMSE reduction visualization |
| **05** | `05_review_experiments.py` | Multi-seed stability, multi-horizon (`30s–300s`) scaling, and synthetic anomaly detection validation |

## Environment & Dependencies
- Python 3.10+
- `numpy`, `pandas`, `matplotlib`, `scikit-learn`, `torch`

```bash
pip install numpy pandas matplotlib scikit-learn torch
