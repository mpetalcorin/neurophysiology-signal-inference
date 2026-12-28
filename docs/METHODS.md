# Methods and scientific rationale

## 1. Measurement chain and scope

Diffuse correlation spectroscopy (DCS) uses temporal fluctuations in near-infrared light to investigate microvascular flow [1]. Here, an intentionally simplified forward model is inspired by the intensity autocorrelation–field correlation relationship. It is not the full correlation diffusion equation.

The independent raw-count example uses a complex circular Gaussian AR(1) field with coefficient exp(-rate × dt). Intensity is proportional to squared field magnitude and Poisson counts add shot noise. The empirical intensity autocorrelation is computed via FFT convolution of the centred series, divided by the number of contributing pairs and the squared mean. Lag zero is excluded. The raw series is not fed into the cohort simulation. Lag estimates from a raw autocorrelation are correlated, so the independent-lag Fisher calculation is not valid for that example.

The cohort begins at dimensionless sampled autocorrelation values:
   
    g2(tau) = 1 + offset + beta exp(-2 rate tau) + epsilon(tau)

The lag grid is dimensionless. Gaussian residual standard deviation is modelled as s(0.007 + 0.009 tau/tau_max). Noise is independent across lags in the benchmark apart from structured motion and shared drift; variance model is intentionally approximate. Offset and beta represent idealised instrument baseline and contrast. They are estimated from independent known-rate phantom curves using weighted linear least squares. Device C is permitted phantom calibration, but no labelled device C subjects are used for training or uncertainty calibration.

Two channels use simplified decay rates:

    short ≈ superficial rate
    long ≈ w × flow + (1 - w) × superficial rate
    flow_physics = (long - (1-w) short)/w; w = 0.78

Synthetic sessions include unknown deviations in mixing, temperature drift, white noise, bursts, missing frames and noisy motion telemetry. This linear mixture of rates is a surrogate, not a physical law of mixed optical correlations. The temperature/pulse-power inputs are synthetic auxiliary telemetry, not independently validated sensors. The latent flow index is dimensionless and is not cerebral blood flow in mL/100 g/min. Simulated pressure traces are external reference signals, not outputs.

## 2. Nonlinear estimation and achievable bounds

The rate is estimated using bounded, vectorised Gauss–Newton iterations with known phantom baseline and contrast. At the fitted rate the Jacobian is J = -2 beta tau exp(-2 rate tau). For independent normal errors with known variance R and fixed nuisance parameters, Fisher information is J' R^-1 J. The ideal unbiased scalar estimator variance is bounded below by its inverse. For unknown rate, baseline, and contrast, the full Jacobian includes ones and exp(-2 rate tau); the (rate, rate) diagonal of the inverse Fisher matrix represents the joint nuisance-aware bound. Local approximations, boundary effects and model mismatch can invalidate the ideal bound.

Calibration coefficient covariance is estimated in the phantom WLS fit, then propagated into the corrected flow SD using local implicit derivatives of the two rate fits. Shared phantom uncertainty is propagated jointly rather than counted as independent across channels. Mixing uncertainty, correlated motion, physiological variation and model misspecification are not captured by this conditional SD. Empirical split conformal calibration is added to capture the residual discrepancy under exchangeability.

Independent phantom rates 0.65, 1.05 and 1.85 are withheld from phantom fitting. A common device A calibration versus device-specific calibration is compared on the same generated curves. This tests simulated instrument comparability, not transportability to genuine hardware.

## 3. Quality control and temporal inference

Reject non-finite curves, motion telemetry at or above 1.0 a.u., reduced chi-squared at or above 4, and boundary fits. These are frozen illustrative thresholds, not medical standards. Store explicit rejection reasons. The hybrid and direct predictions abstain at rejected frames. A scalar causal Kalman filter assumes random-walk dynamics and a process SD of 0.025 a.u. It permits prediction through a short gap, then resets after five consecutive missing measurements. The displayed filtered trace is not validated for missing-frame reconstruction; filter comparisons use accepted frames only. Analyse end-to-end timing and real-time fault tolerance separately before deployment.

## 4. ML and uncertainty

The labelled train split fits a direct histogram-gradient-boosted regressor and a residual regressor targeting truth minus physics estimate. Both receive the same candidate observables and the physics-derived feature. Direct model therefore includes physics features too; this is a fair functional comparator, not a pure data-only ablation. The hybrid imposes physics as an additive base but does not enforce conservation laws. Hyperparameters are fixed for this example, not selected on holdout. No simulated reference target, latent nuisance truth, pressure truth, subject ID, or split label enters the feature vector. Never split windows randomly across subjects.

Use one score per independent calibration subject: maximum absolute residual across accepted frames, scaled by max(local SD, 0.01). Take rank ceil((n+1)(1-alpha)), with alpha=0.1 and n=12. Reject configurations without a finite calibration rank. Bands for accepted measurements are estimate ± score_quantile × scale. Under exchangeability of subjects with comparable sessions and selection, this is a marginal simultaneous guarantee across accepted frames, not individual conditional coverage. An unseen-device subgroup and distribution shifts explicitly challenge that assumption. Report observed frame and subject coverage, width and availability. The filter does not inherit these bands.

## 5. Evaluation and clinical translation

Assess error versus the exact latent synthetic reference on accepted common frames; evaluate bias, RMSE, MAE, device slices and subject-bootstrap 95% interval for RMSE. Bland–Altman [2] is applied to one average per held-out subject to avoid treating repeated measurements as independent [3]. These limits describe subject-average agreement in this example, not instantaneous limits. Real studies require a clustered/repeated-measure analysis, pre-specified clinical tolerances, heteroscedasticity diagnostics and an independent reference with its own errors.

An exploratory pressure-to-flow frequency response uses externally available simulated arterial pressure, Welch PSD, cross-spectral density and coherence. It accepts only contiguous series after limited offline interpolation; uses a 0.04–0.15 Hz band, 64-sample segments and a heuristic coherence gate. Gain is in relative-flow a.u./mmHg and phase in degrees. It does not implement all recommendations for clinical dynamic autoregulation assessment [4,5]. No clinical cutoffs, automated treatment suggestions or alarm classifications are provided.

Intracranial pressure (ICP) is not identifiable from relative flow alone. For instance, in the simplified relation flow = (MAP - ICP)/resistance, different ICP and resistance pairs can produce the same flow even with MAP known. Additional independent measurements, constraints and clinical validation would be required. The benchmark stores simulated ICP only to make the distinction explicit and deliberately excludes it from the estimators.

## 6. PubMed-indexed references

1. Durduran T, Yodh AG. Diffuse correlation spectroscopy for non-invasive, micro-vascular cerebral blood flow measurement. NeuroImage. 2014;85(Pt 1):51–63. doi:10.1016/j.neuroimage.2013.06.017. [PMID: 23770408](https://pubmed.ncbi.nlm.nih.gov/23770408/).
2. Bland JM, Altman DG. Statistical methods for assessing agreement between two methods of clinical measurement. Lancet. 1986;1(8476):307–310. [PMID: 2868172](https://pubmed.ncbi.nlm.nih.gov/2868172/).
3. Bland JM, Altman DG. Agreement between methods of measurement with multiple observations per individual. J Biopharm Stat. 2007;17(4):571–582. doi:10.1080/10543400701329422. [PMID: 17613642](https://pubmed.ncbi.nlm.nih.gov/17613642/).
4. Claassen JAHR, Meel-van den Abeelen ASS, Simpson DM, Panerai RB; CARNet. Transfer function analysis of dynamic cerebral autoregulation: A white paper from the International Cerebral Autoregulation Research Network. J Cereb Blood Flow Metab. 2016;36(4):665–680. doi:10.1177/0271678X15626425. [PMID: 26782760](https://pubmed.ncbi.nlm.nih.gov/26782760/).
5. Panerai RB, Brassard P, Burma JS, et al. Transfer function analysis of dynamic cerebral autoregulation: A CARNet white paper 2022 update. J Cereb Blood Flow Metab. 2023;43(1):3–25. doi:10.1177/0271678X221119760. [PMID: 35962478](https://pubmed.ncbi.nlm.nih.gov/35962478/).

These papers motivate the scientific concepts; they do not validate or describe the synthetic implementation in this repository.
