# Physics-informed optical neurophysiology signal inference

**An end-to-end research engineering portfolio for biomedical optics, physiological time-series analysis, statistical estimation, calibration, machine learning and verification.**

> **Research demonstration only.** All signals, subjects, devices and reference values are simulated, with arbitrary units where specified. This is not a clinical device, a validated physiological model, a reproduction of an instrument, or a clinical performance claim.

![Synthetic time series, QC and uncertainty](results/01_time_series.png)

## Why this project

A technically credible non-invasive monitoring pipeline must do more than predict a target: it must define the measurement model, understand identifiability, quantify uncertainty, calibrate instruments, detect failures, and distinguish independent validation from repeated observations. This portfolio demonstrates those principles using a transparent simulation.

### Workflow

```mermaid
flowchart LR
  A[Independent raw-intensity demo] --> B[FFT autocorrelation]
  B --> C[Decay fit]
  D[Synthetic two-distance g2 frames] --> E[Phantom calibration]
  E --> F[Weighted nonlinear fitting]
  F --> G[QC and superficial correction]
  G --> H[Physics baseline]
  H --> I[Residual machine learning]
  I --> J[Subject-level uncertainty]
  J --> K[Causal state estimation]
  K --> L[Holdout and stress testing]
  L --> M[Offline dashboard]
```

The raw-count example is **separate** from the cohort benchmark; the latter begins at synthetic autocorrelation frames, not full interferograms. No actual device geometry, source-detector distances, tissue optical coefficients or device-specific algorithms are represented.

## Results from the reproducible example

48 synthetic subjects, two 240-second sessions each, 23,040 one-second frames. Independent subjects: 24 training, 12 calibration, 12 held-out testing. Six held-out subjects use device C; it is unseen in labelled model training, but independently phantom-calibrated.

| Estimator | Held-out RMSE (a.u.) | MAE (a.u.) | Bias (a.u.) |
| --- | ---: | ---: | ---: |
| Physics-only | 0.0990 | 0.0794 | +0.0083 |
| Direct ML | 0.0727 | 0.0586 | -0.0035 |
| Physics + residual ML | 0.0722 | 0.0578 | -0.0085 |
| Causal filter of hybrid | 0.0690 | 0.0554 | -0.0092 |

All four are evaluated on the same 5,488 accepted holdout frames (95.3% availability). The hybrid reduces RMSE by 27.1% versus physics only; conditional on the simulator and design. Hybrid RMSE subject-bootstrap 95% interval: 0.0659–0.0790 a.u. The causal filter is evaluated at accepted frames only, not as a validated imputation method.

![Model comparison and subject-level agreement](results/03_validation.png)

**Honest failure analysis:** the unseen-device C hybrid RMSE (0.0808) is slightly worse than direct ML (0.0801); a hybrid model is not universally better. A doubled-noise challenge reduces availability to 26.5%, even while accepted-frame RMSE is 0.0847. A superficial-mixing shift increases hybrid error to 0.0957. Report coverage and error together; abstention can mask deterioration.

![Stress tests](results/05_stress_tests.png)

The nominal 90% simultaneous subject-level conformal band covered 12/12 holdout subjects, but is very conservative (mean full width 0.631 a.u.). Small sample size and domain shift limit the evidence; 100% observed coverage is not proof of correct calibration.

## Run locally

Use Python 3.11 or 3.12. Clone your own repository, then run from the repository root:

```bash
python -m venv .venv
source .venv/bin/activate        # macOS/Linux
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python run_benchmark.py
python -m unittest discover -s tests -v
```

For exact versions used in the reference run on Python 3.12, use `requirements-tested.txt`.
For notebook use, install `requirements-notebook.txt` and run `jupyter lab`:

```bash
python -m pip install -r requirements-notebook.txt
jupyter lab notebooks/Optical_Neurophysiology_Signal_Inference.ipynb
```

The notebook contains the complete implementation and can also run outside the repository (install the dependencies first). It writes fresh outputs to `portfolio_results/`. The CLI writes to `results/` by default; use `--out <directory>` to keep the checked-in example unchanged. Open `results/dashboard.html` in a browser for an offline, interactive subject/session explorer. GitHub may display HTML as source; download and open it locally.

## What this showcases

| Competency | Implementation |
|---|---|
| Optical measurement and DSP | Complex Gaussian field, shot-noise surrogate, FFT autocorrelation, two-channel weighted nonlinear decay fit |
| Measurement science | Independent multi-rate phantom calibration, held-out phantom challenge, nuisance uncertainty propagation |
| Statistical estimation | Conditional and joint Fisher information, Monte Carlo comparison, subject bootstrap |
| Scientific ML | Direct learned baseline and physics-informed residual model; no target columns in features |
| Temporal inference | Causal random-walk Kalman filter, controlled gap handling |
| Small-cohort uncertainty | Subject-disjoint split conformal with finite-sample rank and simultaneous subject coverage |
| Clinical measurement evaluation | Bias, MAE, RMSE, subject-average Bland–Altman limits, device-stratified metrics, abstention |
| Physiology | Synthetic pressure-to-flow spectral gain, phase and coherence; no claimed clinical index |
| Engineering | Modular source, command-line runner, tests, deterministic seed, CI configuration, portable notebook |
| Responsible deployment | Data and model cards, explicit identifiability constraints, shift tests, quality flags and traceability |

## Repository map

```text
src/neuroflow.py           Forward model, inference, evaluation and export
run_benchmark.py           Reproducible CLI
notebooks/                Executed standalone research notebook
tests/                    Automated unit and integration tests
docs/                     Methods, references, model/data cards, verification
results/                  Reference result tables, figures, synthetic holdout and offline dashboard
.github/workflows/ci.yml  Automated test and CLI workflow
```

Read [the methodology and scientific references](docs/METHODS.md), [the data and model card](docs/MODEL_DATA_CARD.md), and [the verification plan](docs/VERIFICATION.md) before interpreting the results.

## Scope and next steps

Absolute cerebral blood flow and intracranial pressure are **not** inferred or validated. The synthetic optical decay identifies rate parameters only through assumed calibration and mixing. A clinical programme would require measured photon statistics, anatomical and optical nuisance parameters, traceable references, a prospective evaluation protocol, missingness analysis, independent clinical cohorts, uncertainty calibration under device drift, real-time profiling and software quality controls.

This portfolio was prepared with AI assistance as an educational and research-engineering demonstration. Review the assumptions, run the tests and be prepared to explain the implementation before publishing or presenting it as your own work. No third-party clinical datasets or proprietary assets are included.
