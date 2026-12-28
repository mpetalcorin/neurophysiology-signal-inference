# Research verification and traceability

All acceptance conditions below are engineering checks for the synthetic implementation, **not clinical performance thresholds**.

| ID | Requirement | Verification / output |
|---|---|---|
| R01 | Recover ideal known rate | test_exact_fit; tolerance 1e-7 |
| R02 | Abstain when signal is absent | test_missing_abstention, test_quality_rejection |
| R03 | Show conditional and joint precision bounds | test_fisher_monotonic_and_nuisance; fisher.csv; monte_carlo.csv |
| R04 | Test calibration transfer independently | test_calibration_improves_device_c; calibration_challenge.csv |
| R05 | No future leakage in causal filter | test_causal_filter_no_lookahead |
| R06 | Hold out all observations of subjects | test_subject_isolation_and_unseen_device |
| R07 | Repeat deterministic simulation | test_determinism |
| R08 | Exclude latent/reference data from feature set | test_features_no_truth |
| R09 | Reject invalid inputs and preserve gaps | test_prediction_and_conformal, QC count table |
| R10 | Finite-sample rank and interval construction | test_small_calibration_rejected; test_prediction_and_conformal |
| R11 | Review error versus yield and shifts | metrics.csv, device_metrics.csv, stress.csv, summary.json |
| R12 | Explain reference method and identifiability | METHODS.md: pressure/flow caveat and scientific references |
| R13 | Reproducible reports and exploration | CLI, executed notebook, figures, standalone dashboard |

Reference local validation: all 11 tests passed using Python 3.12.16 and the dependency versions in requirements-tested.txt. The workflow is provided for future CI runs; no remote GitHub CI run is claimed.

## Suggested study design (future)
Use independent traceable phantom measurements and empirical repeatability across devices and sessions; vary optical properties, motion, drift, and noise in a factorial plan. Validate algorithm and quality thresholds separately from the final held-out study. Freeze code, inputs, reference definitions, evaluation plan and uncertainty method. A prospective test should quantify reference uncertainty, pre-specify endpoints and clinical margins, use clustered statistics, assess failure modes and report abstention and availability alongside performance.
