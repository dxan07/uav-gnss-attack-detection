# UAV GNSS Attack Detection with Deep Learning

> Detecting GPS spoofing and jamming attacks on UAVs from flight telemetry using recurrent neural networks and autoencoders.

**Course:** Deep Learning in Cybersecurity (DLC), Astana IT University, School of Cybersecurity, 2026–2027
**Team:** Dauletkhan Amangaliev ([@dxan07](https://github.com/dxan07)) · Zhumakhan Berdibekuly ([@megaknight777](https://github.com/megaknight777))
**Status:** 🚧 Work in progress: project proposal stage

---

## 1. Motivation

UAV autopilots (PX4, ArduPilot) rely on GNSS for navigation, position hold and Return-to-Home. Civilian GPS signals are **neither encrypted nor authenticated**, so a receiver cannot verify that a signal really comes from a satellite. This enables two attacks:

| Attack | Effect | Security property violated |
|---|---|---|
| **GPS jamming** | Noise overwhelms satellite signals → loss of position fix, failsafe or drift | Availability |
| **GPS spoofing** | Counterfeit signals are accepted as genuine → false position, the UAV can be steered off course | Integrity, Authentication |

Because the signal itself cannot be authenticated, the practical defence is **detection**. An attacker can forge the GPS signal but not the physics of flight. Onboard sensors that do not depend on GNSS (IMU, barometer, magnetometer) start to contradict the GPS data during an attack. This project studies whether deep learning models can learn these cross-sensor inconsistencies from telemetry.

## 2. Research Question and Hypothesis

**RQ:** Can a deep learning model detect GNSS spoofing and jamming attacks from UAV flight telemetry more reliably than classical methods, including attacks not seen during training?

**H1:** An LSTM autoencoder trained only on benign flights detects previously unseen attack types with a higher PR-AUC than a supervised classifier and classical baselines.

**H2:** Slow-drift spoofing, which shifts the position gradually to stay below detection thresholds, significantly reduces detection performance, and adversarial training partially restores it at an acceptable clean-data cost.

A negative result for either hypothesis is a valid outcome and will be reported as such.

## 3. Threat Model

- **Target:** the UAV navigation pipeline (GNSS receiver → sensor fusion / EKF → flight controller).
- **Attacker goal:** deny navigation (jamming) or make the UAV believe it is at a false position (spoofing).
- **Attacker capability:** controls the GNSS radio signal received by the UAV. Cannot modify IMU, barometer or magnetometer readings, or the onboard firmware.
- **Attacker knowledge (robustness study):** knows that a detector is deployed and shapes the spoofing trajectory (slow drift) to evade it.
- **Defender:** passive detector over telemetry streams. No changes to the GNSS receiver are required.

## 4. Data

All data are public and pre-recorded. **No real attacks are carried out by the team.** Robustness experiments only modify recorded telemetry in software.

| Dataset | Content | Use |
|---|---|---|
| [UAV Attack Dataset](https://ieee-dataport.org/open-access/uav-attack-dataset) (Whelan et al., Ontario Tech University, DOI: 10.21227/00dg-0d12) | PX4 logs from simulated (SITL/HITL) and live flights: benign, GPS spoofing, GPS jamming, MAVLink ping DoS | Main dataset |
| Drone Sensor Fusion Dataset (IEEE DataPort) | Benign PX4 telemetry and simulated coordinated GPS/IMU drift attacks | Additional benign flights, robustness study |

Raw data are **not** committed to this repository. See [`data/README.md`](data/README.md) for download instructions.

**Features (planned):** GPS position, velocity and altitude, satellite count, HDOP, C/N0 (if available), IMU accelerations and angular rates, barometric altitude, magnetometer heading, EKF innovations (if available).

## 5. Methodology

### 5.1 Preprocessing
1. Convert PX4 `.ulg` logs to CSV with `pyulog`.
2. Resample all sensor topics to a common frequency and align timestamps.
3. Slide windows of 2–5 s over each flight. Label each window `benign`, `spoofing` or `jamming` from the attack start/end time.
4. Fit normalisation statistics on the training split only.

### 5.2 Leakage control
- **Flight-level split:** each flight goes entirely to train, validation or test. Windows from one flight never appear in two splits.
- **Unseen-attack split:** for H1, one attack type is held out of training entirely.
- The decision threshold is chosen on validation data only. The test set is used once.

### 5.3 Models

| Type | Model |
|---|---|
| Rule-based baseline | Threshold on GPS vs IMU-derived velocity / position residual |
| Classical baselines | Logistic Regression, Random Forest on window statistics. Isolation Forest (unsupervised) |
| Neural (supervised) | GRU / LSTM window classifier |
| Neural (unsupervised) | LSTM autoencoder trained on benign flights only, with a reconstruction-error score |
| Neural (optional) | Compact Transformer encoder over telemetry windows |

### 5.4 Evaluation
- **Metrics:** PR-AUC (primary), F1, precision, recall, false positive rate, **time-to-detection** (seconds from attack onset to first alarm), inference time and parameter count.
- **Seeds:** the main neural comparison is run with at least **3 random seeds** and reported as mean ± std.
- **Ablation:** remove one sensor group (e.g. barometer or GNSS signal-quality features) and measure the impact.
- **Error analysis:** inspect false positives (benign manoeuvres, GPS glitches) and missed attacks.
- **Explainability and calibration:** per-sensor reconstruction error and feature attributions. Probability calibration for the supervised model.

### 5.5 Robustness (H2)
- Generate slow-drift spoofing by adding a gradually increasing offset to recorded GPS positions in benign flights, under a bounded drift rate.
- Measure detection rate and time-to-detection against drift rate.
- **Mitigation:** adversarial training with drift-augmented windows. Report the cost on clean data.

### 5.6 Prototype
Replay a recorded flight log through the trained detector and plot the anomaly score and alarms over time. Includes simple input-drift monitoring and a model card.

## 6. Repository Structure (planned)

```
.
├── data/
│   ├── README.md          # how to download datasets (raw data not tracked)
│   ├── raw/               # .gitignored
│   └── processed/         # .gitignored
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_baselines.ipynb
│   ├── 03_lstm_autoencoder.ipynb
│   ├── 04_supervised_gru.ipynb
│   └── 05_robustness.ipynb
├── src/
│   ├── data/              # log parsing, alignment, windowing, splits
│   ├── models/            # PyTorch models
│   ├── train.py
│   ├── evaluate.py
│   └── attacks/           # slow-drift perturbation generator
├── demo/                  # flight replay and detection prototype
├── reports/
│   ├── figures/
│   ├── paper/             # paper-style report
│   └── model_card.md
├── configs/               # experiment configs (seeds, hyperparameters)
├── requirements.txt
└── README.md
```

## 7. Setup

```bash
git clone https://github.com/dxan07/uav-gnss-attack-detection.git
cd uav-gnss-attack-detection
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Main dependencies: Python 3.10+, PyTorch, scikit-learn, NumPy, pandas, matplotlib, pyulog, Jupyter.
A GPU is optional. All models are compact and train on a laptop.

## 8. Roadmap

| Week | Milestone | Status |
|---|---|---|
| 1 | Track / topic selection, dataset check, dataset card | ⬜ |
| 2 | Topic and hypothesis approved by instructor | ⬜ |
| 3–4 | Related-work matrix (6–10 papers), preprocessing pipeline, baselines | ⬜ |
| 5 | **Milestone 1:** research question, related work, data and splits, baseline results | ⬜ |
| 6–7 | LSTM autoencoder, GRU, (Transformer), explainability, calibration | ⬜ |
| 8 | Robustness study: slow-drift spoofing and adversarial training | ⬜ |
| 9 | Prototype, monitoring, model card, replication checklist | ⬜ |
| 10 | **Milestone 2:** main experiments (3 seeds), ablation, robustness, draft report | ⬜ |
| Final | Project defence: report, model card, demo, slides | ⬜ |

## 9. Results

_To be added. No results are reported before experiments are complete._

## 10. Team and Contributions

| Member | Main responsibilities |
|---|---|
| Dauletkhan Amangaliev ([@dxan07](https://github.com/dxan07)) | _TBD_ |
| Zhumakhan Berdibekuly ([@megaknight777](https://github.com/megaknight777)) | _TBD_ |

Individual contributions are tracked through commit history and a contribution statement in the final report.

## 11. Ethics and Academic Integrity

- Only open, pre-recorded datasets are used. No GNSS signals are transmitted and no third-party systems are tested.
- The attack generator in `src/attacks/` only modifies recorded telemetry offline, for robustness evaluation.
- All reused code, data and models are cited.
- Use of generative AI tools, if permitted by the instructor, is disclosed together with its purpose and verified contributions.

## 12. References

1. J. Whelan, T. Sangarapillai, O. Minawi, A. Almehmadi, K. El-Khatib. *UAV Attack Dataset.* IEEE DataPort, 2020. DOI: 10.21227/00dg-0d12
2. NIST. *Adversarial Machine Learning: A Taxonomy and Terminology of Attacks and Mitigations* (NIST AI 100-2 E2025), 2025.
3. I. Goodfellow, Y. Bengio, A. Courville. *Deep Learning.* MIT Press, 2016.

_The full related-work matrix will be maintained in `reports/`._

## 13. License

The source code in this repository is released under the [MIT License](LICENSE).
© 2026 Dauletkhan Amangaliev, Zhumakhan Berdibekuly.

The license applies only to the code and documentation written by the team. The datasets used in this project are **not** included in the repository and are distributed under the terms set by their original authors. See [`data/README.md`](data/README.md) for sources and citations.
