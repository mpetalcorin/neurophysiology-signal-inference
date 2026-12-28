# Model and data card

## Intended use
Educational benchmark for research engineering, analytical methods and reproducibility. Not intended for diagnosis, monitoring actual patients, screening or treatment decisions. No real patient, clinical site, proprietary device, health records or employer data are involved.

## Data lineage
Seed 20261228. 48 independently generated subject identities; 24 train, 12 calibration and 12 test, two sessions × 240 seconds each. A/B are labelled training devices; C appears only in holdout and independent phantom calibration. All sessions of a subject belong to the same cohort partition. The synthetic holdout table is an output of the fixed simulation seed and is not an external validation dataset. Re-run with an independent seed for additional simulation evidence. No personal attributes or protected characteristics are represented; consequently no fairness conclusion is possible.

| Column(s) | Meaning / unit | Use |
|---|---|---|
| subject, session, split, device, time_s | Artificial ID, session number, split, instrument category, seconds | Grouping/evaluation |
| flow_true, scalp_true | Latent flow and superficial indices (a.u.) | Reference only |
| map_mmHg, icp_sim_mmHg | Synthetic pressure (mmHg) | MAP only for exploratory offline spectral analysis; ICP reference only |
| temperature, motion, pulse_power | Synthetic auxiliary telemetry; temperature °C, others a.u. | Inference features |
| noise_scale, missing, burst | Simulator nuisance truth and flags | Audit only; observed missingness is QC |
| rate_long, rate_short | Fitted decay parameters (normalised units) | Inference features |
| sd_flow, beta, resid_long, resid_short | Approximate SD, contrast and fit residual RMSE | Features, uncertainty |
| chi_long, chi_short | Reduced chi-squared under nominal noise | QC |
| flow_physics | Two-channel physics estimate (a.u.) | Feature/base model |
| qc_pass, qc_reason | Availability and reason | QC, evaluation |
| flow_accepted, flow_direct, flow_hybrid | Accepted predictions (a.u.) | Estimators |
| lower, upper | Subject-calibrated hybrid bands (a.u.) | Uncertainty |
| flow_filtered | Causal filtered hybrid (a.u.) | Temporal inference; not a calibrated interval |

## Risk and limitations
- The generative model omits anatomical variation, realistic photon transport, ambient light, synchronisation errors, true physiology, nonstationary instrument drift and clinically meaningful reference error.
- The target is generated, not a medical measurement. No estimate is offered for absolute CBF, ICP or a diagnostic index.
- Simulated data can favour methods reflecting the simulator; test on independently designed generators and independent empirical measurements.
- Results use only accepted common frames. Availability and error must be considered together, especially during motion/noise shifts.
- Local Fisher uncertainty assumes a specified independent-noise likelihood; fit error, drift and misspecification break that assumption.
- Conformal guarantees require exchangeable subjects; calibration sample size is small, interval width is conservative, and device shifts can compromise exchangeability.
- Agreement limits are subject-mean, not time-point-level. The pressure-flow analysis is exploratory and not a clinical protocol.
- No latency, safety, security, regulatory, clinical or production qualification is claimed.

## Candidate deployment evidence (future)
1. Define measurand, critical use case, reference method and independent tolerance requirements with clinicians and engineers.
2. Establish hardware/phantom traceability, repeatability, reproducibility, calibration transfer and error budgets with physical experiments.
3. Pre-specify subject/device/site splits, missingness analyses and sample-size justification; conduct independent prospective evaluation.
4. Qualify failure detection and abstention, verify software and hardware integration, profile latency and test drift monitoring.
5. Perform documented risk analysis, change control, auditability and appropriate regulatory review before any clinical use.
