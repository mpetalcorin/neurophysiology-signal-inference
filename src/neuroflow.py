"""Synthetic optical neurophysiology research benchmark; not a medical device."""
from dataclasses import dataclass, asdict
import math
from pathlib import Path
import json
import time
import numpy as np
import pandas as pd
from scipy import signal
from scipy.ndimage import median_filter
from sklearn.ensemble import HistGradientBoostingRegressor
import matplotlib
import matplotlib.pyplot as plt

@dataclass(frozen=True)
class Config:
    seed: int = 20261228
    n_train: int = 24
    n_cal: int = 12
    n_test: int = 12
    sessions: int = 2
    seconds: int = 240
    fs: float = 1.0
    alpha: float = 0.10
    cerebral_weight: float = 0.78

TAU = np.geomspace(0.035, 2.0, 26)  # dimensionless normalised lag
DEVICES = {"A": (0.045, 0.52), "B": (0.075, 0.43), "C": (-0.015, 0.38)}
FEATURES = ["rate_long", "rate_short", "sd_flow", "resid_long", "resid_short",
            "motion", "temperature", "beta", "flow_physics", "pulse_power"]
# Each feature is available from synthetic instrument telemetry or from the optical fit.
# No patient identifier, simulated truth, split labels, or direct pressure truth enter ML.

def forward(rate, offset, beta, tau=TAU):
    """Simplified Siegert-inspired autocorrelation surrogate, not photon transport."""
    return 1 + np.asarray(offset)[..., None] + np.asarray(beta)[..., None] * np.exp(-2*np.asarray(rate)[..., None]*tau)

def noise_sd(scale=1., tau=TAU):
    return scale * (0.007 + 0.009 * tau / tau.max())

def calibrate_phantoms(seed=0, noise_scale=1.):
    """Independent known-rate phantom observations; affine offset/beta fit."""
    rng = np.random.default_rng(seed)
    records = []
    for device, (offset, beta) in DEVICES.items():
        rates = np.repeat([0.4, 0.8, 1.2, 1.6, 2.1], 8)
        x = np.exp(-2*rates[:, None]*TAU)
        y = forward(rates, offset, beta) + rng.normal(size=x.shape)*noise_sd(noise_scale)
        design = np.column_stack([np.ones(x.size), x.ravel()])
        w = np.tile(1/noise_sd(noise_scale), len(rates))
        coef = np.linalg.lstsq(design*w[:, None], (y-1).ravel()*w, rcond=None)[0]
        res = y.ravel()-1-design@coef
        cov = np.linalg.inv((design*w[:, None]).T@(design*w[:, None]))
        cov *= np.sum((res*w)**2)/(len(res)-2)
        records.append(dict(device=device, offset=coef[0], beta=coef[1],
                            offset_se=np.sqrt(cov[0,0]), beta_se=np.sqrt(cov[1,1]),
                            cov_offset_beta=cov[0,1], phantom_rmse=np.sqrt(np.mean(res**2))))
    return pd.DataFrame(records).set_index("device")

def simulate(cfg=Config(), noise_scale=1., motion_scale=1., mixing_shift=0., seed=None):
    """Two-distance synthetic optical curves, independent subjects and sessions.
    Latent flow is dimensionless; MAP and ICP are simulated in mmHg, never optical labels.
    """
    if cfg.fs != 1.0:
        raise ValueError("This benchmark uses one autocorrelation frame per second.")
    rng = np.random.default_rng(cfg.seed if seed is None else seed)
    t = np.arange(cfg.seconds)/cfg.fs
    frames, yl, ys = [], [], []
    for i in range(cfg.n_train+cfg.n_cal+cfg.n_test):
        split = "train" if i < cfg.n_train else ("calibration" if i < cfg.n_train+cfg.n_cal else "test")
        subj = f"S{i+1:03d}"
        base = rng.uniform(.75, 1.35)
        coupling = rng.uniform(.12, .65)
        for session in range(1,cfg.sessions+1):
            # Device C is never represented in labelled training/calibration cohort.
            device = "C" if split == "test" and i % 2 == 0 else ("A" if (i+session)%2 == 0 else "B")
            offset, beta = DEVICES[device]
            phase = rng.uniform(0,2*np.pi)
            map_ = 85 + 8*np.sin(2*np.pi*.07*t+phase)+4*np.sin(2*np.pi*.025*t)+rng.normal(0,.8,len(t))
            icp = 14 + 2*np.sin(2*np.pi*.015*t+phase) + rng.normal(0,.5,len(t))
            # Target is an illustrative relative flow response, not a clinical haemodynamic model.
            flow = base + coupling*np.roll(map_-85, 2)/85 + .08*np.sin(2*np.pi*.018*t+phase)
            flow += .14*np.tanh((t-130)/18)*rng.choice([-1,1]) + rng.normal(0,.012,len(t))
            scalp = .95 + .23*np.sin(2*np.pi*.045*t+phase) + .05*rng.normal(size=len(t))
            temperature = 34 + rng.normal(0,.13,len(t)) + .8*np.sin(2*np.pi*.006*t+phase)
            # Unmodelled temperature-dependent drift and nonlinear mixing drive hybrid correction.
            mix = np.clip(cfg.cerebral_weight+mixing_shift+rng.normal(0,.025), .50,.93)
            rate_l = mix*flow+(1-mix)*scalp + .075*(temperature-34) + .035*(scalp-1)**2
            rate_s = scalp + .015*(temperature-34)
            motion = np.abs(rng.normal(0,.14,len(t))) * motion_scale
            burst = rng.random(len(t)) < min(.20,.045*motion_scale)
            motion[burst] += rng.uniform(.9,2.5,burst.sum())*motion_scale
            # Cursory motion telemetry is noisy, not the actual corruption mask.
            observed_motion = np.maximum(0,motion+rng.normal(0,.12,len(t)))
            drift = rng.normal(0,.004)+.006*np.sin(2*np.pi*.004*t+phase)
            scale = noise_scale*(1+0.35*motion)
            a = forward(rate_l, offset+drift, beta)
            b = forward(rate_s, offset-drift, beta)
            for curve in (a,b):
                curve += rng.normal(size=curve.shape)*noise_sd(scale[:,None])
                curve += motion[:,None]*rng.normal(0,.022,(len(t),1))*np.sin(8*TAU)
            missing = rng.random(len(t)) < .008
            a[missing,:] = np.nan; b[missing,:] = np.nan
            pulse_power = np.abs(np.sin(2*np.pi*.07*t+phase)) + rng.normal(0,.08,len(t))
            frames.append(pd.DataFrame(dict(subject=subj,session=session,device=device,split=split,time_s=t,
                flow_true=flow,scalp_true=scalp,map_mmHg=map_,icp_sim_mmHg=icp,
                temperature=temperature,motion=observed_motion,pulse_power=pulse_power,
                noise_scale=scale,missing=missing,burst=burst)))
            yl.append(a); ys.append(b)
    return pd.concat(frames,ignore_index=True), np.vstack(yl), np.vstack(ys)

def fit_rate(curves, offset, beta, scale=1., tau=TAU):
    """Vectorised bounded weighted Gauss–Newton; local Fisher information.
    Offset/beta are assumed fixed in the conditional Fisher variance.
    """
    curves=np.asarray(curves,float)
    n=len(curves)
    off=np.broadcast_to(offset,(n,)); b=np.broadcast_to(beta,(n,))
    scale=np.broadcast_to(scale,(n,))
    valid=np.isfinite(curves).all(axis=1)&(b>0)&(scale>0)
    safe=np.where(valid[:,None], curves, forward(np.ones(n),off,b,tau))
    rate=np.ones(n)
    sd=noise_sd(scale[:,None],tau); w=1/sd**2
    for _ in range(15):
        e=np.exp(-2*rate[:,None]*tau)
        mu=1+off[:,None]+b[:,None]*e
        grad=-2*tau*b[:,None]*e
        step=np.sum(w*grad*(safe-mu),axis=1)/np.maximum(np.sum(w*grad**2,axis=1),1e-12)
        rate=np.clip(rate+np.clip(step,-.4,.4),.15,3.)
    e=np.exp(-2*rate[:,None]*tau)
    resid=safe-forward(rate,off,b,tau)
    grad=-2*tau*b[:,None]*e
    fisher=np.sum(w*grad**2,axis=1)
    # Implicit derivative of conditional estimate wrt phantom offset, beta.
    d_off=-np.sum(w*grad,axis=1)/fisher
    d_beta=-np.sum(w*grad*e,axis=1)/fisher
    rmse=np.sqrt(np.mean(resid**2,axis=1))
    reduced_chi=np.sum(w*resid**2,axis=1)/(len(tau)-1)
    for arr in (rate, fisher, d_off,d_beta,rmse,reduced_chi): arr[~valid]=np.nan
    return rate, 1/np.sqrt(fisher), rmse,reduced_chi,d_off,d_beta

def extract(data, long, short, phantom, cfg=Config()):
    out=data.copy()
    p=phantom.loc[out.device].reset_index(drop=True)
    off=p.offset.to_numpy(); beta=p.beta.to_numpy()
    # Nominal noise is estimated from motion telemetry, not simulated noise truth.
    scale=1+.35*out.motion.to_numpy()
    l,ls,lr,lc,lo,lb=fit_rate(long,off,beta,scale)
    s,ss,sr,sc,so,sb=fit_rate(short,off,beta,scale)
    w=cfg.cerebral_weight
    flow=(l-(1-w)*s)/w
    do=(lo-(1-w)*so)/w; db=(lb-(1-w)*sb)/w
    calvar=do**2*p.offset_se**2+db**2*p.beta_se**2+2*do*db*p.cov_offset_beta
    sd=np.sqrt((ls**2+(1-w)**2*ss**2)/w**2+np.maximum(calvar,0))
    out=out.assign(rate_long=l,rate_short=s,sd_flow=sd,resid_long=lr,resid_short=sr,beta=beta,
                   flow_physics=flow,chi_long=lc,chi_short=sc,
                   qc_pass=np.isfinite(flow)&(out.motion<1.0)&(lc<4)&(sc<4)&(l>.1501)&(l<2.999)&(s>.1501)&(s<2.999))
    out["qc_reason"]=np.select([out.missing, out.motion>=1.0, ~np.isfinite(flow),
                                   (lc>=4)|(sc>=4),~out.qc_pass],
                                  ["missing","motion","invalid","poor_fit","boundary"],default="accepted")
    return out

def grouped_ids(frame):
    return {s:set(g.subject) for s,g in frame.groupby("split")}

def train_models(frame):
    ids=grouped_ids(frame)
    assert not(ids["train"]&ids["calibration"] or ids["train"]&ids["test"] or ids["calibration"]&ids["test"])
    train=frame[(frame.split=="train")&frame.qc_pass]
    usable=frame.qc_pass.to_numpy()
    def model():
        return HistGradientBoostingRegressor(max_iter=140,max_leaf_nodes=15,learning_rate=.07,
                                             l2_regularization=2.,random_state=17)
    direct=model().fit(train[FEATURES],train.flow_true)
    hybrid=model().fit(train[FEATURES],train.flow_true-train.flow_physics)
    return direct,hybrid

def predict(frame, models):
    out=frame.copy()
    good=out.qc_pass
    out["flow_direct"]=np.nan; out["flow_hybrid"]=np.nan; out["flow_accepted"]=out.flow_physics.where(good)
    out.loc[good,"flow_direct"]=models[0].predict(out.loc[good,FEATURES])
    out.loc[good,"flow_hybrid"]=out.loc[good,"flow_physics"]+models[1].predict(out.loc[good,FEATURES])
    return out

def conformal_subject(frame, alpha=.10):
    """Maximum standardised residual per calibration subject; finite sample quantile.
    Gives marginal simultaneous coverage over accepted frames of exchangeable new subjects.
    Device shift, selection changes and misspecification can invalidate coverage.
    """
    cal=frame[(frame.split=="calibration")&frame.qc_pass].copy()
    cal["score"]=np.abs(cal.flow_true-cal.flow_hybrid)/np.maximum(cal.sd_flow,.01)
    scores=np.sort(cal.groupby("subject").score.max().to_numpy())
    k=math.ceil((len(scores)+1)*(1-alpha))
    if k>len(scores): raise ValueError("Insufficient independent calibration subjects for finite interval.")
    return float(scores[k-1])

def add_intervals(frame,q):
    out=frame.copy()
    radius=q*np.maximum(out.sd_flow,.01)
    out["lower"]=out.flow_hybrid-radius; out["upper"]=out.flow_hybrid+radius
    return out

def causal_filter(values, sd, process_sd=.025, max_gap=5):
    """Scalar random-walk Kalman filter; abstain for long gaps, never future fill."""
    val=np.asarray(values,float); sd=np.asarray(sd,float)
    est=np.full(len(val),np.nan); unc=est.copy()
    m=np.nan; p=1.; gap=0
    for k,(z,r) in enumerate(zip(val,sd)):
        if np.isfinite(m): p+=process_sd**2
        if np.isfinite(z) and np.isfinite(r) and r>0:
            if not np.isfinite(m): m=z; p=r*r
            else:
                gain=p/(p+r*r); m+=gain*(z-m); p*=1-gain
            gap=0
        else: gap+=1
        if gap>max_gap: m=np.nan; p=1.
        if np.isfinite(m): est[k]=m; unc[k]=np.sqrt(p)
    return est,unc

def smooth_sessions(frame):
    out=frame.copy(); out["flow_filtered"]=np.nan
    for _,g in out.groupby(["subject","session"],sort=False):
        f,_=causal_filter(g.flow_hybrid,g.sd_flow)
        out.loc[g.index,"flow_filtered"]=f
    return out

def metrics(frame, columns=("flow_accepted","flow_direct","flow_hybrid","flow_filtered")):
    rows=[]
    # All three estimators and filter evaluated on same accepted finite frames.
    test=frame[frame.qc_pass].dropna(subset=list(columns)+["flow_true"])
    for name in columns:
        err=test[name]-test.flow_true
        rows.append(dict(model=name,n=len(test),subjects=test.subject.nunique(),
            rmse=float(np.sqrt(np.mean(err**2))),mae=float(np.mean(np.abs(err))),bias=float(err.mean())))
    return pd.DataFrame(rows)

def subject_bootstrap(frame, column="flow_hybrid", nboot=500, seed=55):
    rng=np.random.default_rng(seed)
    f=frame[frame.qc_pass].dropna(subset=[column]).copy()
    f["sq"]=(f[column]-f.flow_true)**2
    g=f.groupby("subject").sq.agg(["sum","count"]).to_numpy()
    draws=rng.integers(0,len(g),(nboot,len(g)))
    sums=g[draws].sum(axis=1)
    return np.quantile(np.sqrt(sums[:,0]/sums[:,1]),[.025,.975])

def coverage(frame):
    g=frame[frame.qc_pass].dropna(subset=["lower","upper"]).copy()
    if not len(g): return dict(frame_coverage=None,subject_simultaneous_coverage=None,mean_width=None,subjects=0)
    g["covered"]=(g.flow_true>=g.lower)&(g.flow_true<=g.upper)
    return dict(frame_coverage=float(g.covered.mean()),subject_simultaneous_coverage=float(g.groupby("subject").covered.all().mean()),
                mean_width=float((g.upper-g.lower).mean()),subjects=int(g.subject.nunique()))

def agreement_subject(frame):
    """Bland–Altman at subject mean level only; avoids pseudoreplication."""
    g=frame[frame.qc_pass].groupby("subject")[["flow_true","flow_hybrid"]].mean()
    d=g.flow_hybrid-g.flow_true
    return g.assign(mean=g.mean(axis=1),difference=d),dict(bias=float(d.mean()),loa_low=float(d.mean()-1.96*d.std(ddof=1)),loa_high=float(d.mean()+1.96*d.std(ddof=1)))

def transfer_summary(group, fs=1.):
    """Exploratory LF gain/phase/coherence (not a clinical autoregulation score).
    Interpolate only interior gaps <=3 frames; refuse remaining gaps.
    """
    y=group.flow_hybrid.copy()
    y=y.interpolate(limit=3,limit_area="inside")
    if y.isna().any() or len(y)<96:
        return dict(gain=np.nan, phase_deg=np.nan, coherence=np.nan, status="insufficient_contiguous_data")
    x=group.map_mmHg.to_numpy(); yy=y.to_numpy()
    nperseg=64
    f,px=signal.welch(x,fs=fs,nperseg=nperseg)
    _,pxy=signal.csd(x,yy,fs=fs,nperseg=nperseg)
    _,coh=signal.coherence(x,yy,fs=fs,nperseg=nperseg)
    h=pxy/np.maximum(px,1e-12)
    mask=(f>=.04)&(f<=.15)&(coh>=.5)
    if not mask.any(): return dict(gain=np.nan,phase_deg=np.nan,coherence=np.nan,status="low_coherence")
    return dict(gain=float(np.abs(h[mask]).mean()),phase_deg=float(np.angle(np.mean(h[mask]),deg=True)),
                coherence=float(coh[mask].mean()),status="exploratory")

def fisher_grid():
    rows=[]
    for beta in [.25,.4,.55]:
        for scale in [.5,1.,2.,4.]:
            for rate in [.5,1.,1.5,2.]:
                j=-2*TAU*beta*np.exp(-2*rate*TAU)
                # Joint information for rate, baseline and contrast. Nuisance parameters
                # are unknown in this second bound; invert the full information matrix.
                jac=np.column_stack([j,np.ones_like(j),np.exp(-2*rate*TAU)])
                fim=(jac/noise_sd(scale)[:,None]).T@(jac/noise_sd(scale)[:,None])
                rows.append(dict(beta=beta,noise_scale=scale,rate=rate,
                    conditional_sd=1/np.sqrt(fim[0,0]),joint_sd=np.sqrt(np.linalg.inv(fim)[0,0]),
                    condition_number=np.linalg.cond(fim)))
    return pd.DataFrame(rows)

def monte_carlo_bound(seed=44,n=1500):
    rng=np.random.default_rng(seed); rows=[]
    for scale in [.5,1.,2.,4.]:
        y=forward(np.ones(n),0.,.45)+rng.normal(size=(n,len(TAU)))*noise_sd(scale)
        r,sd,*_=fit_rate(y,0.,.45,scale)
        rows.append(dict(noise_scale=scale,empirical_sd=np.std(r,ddof=1),conditional_bound=np.mean(sd),bias=np.mean(r)-1.))
    return pd.DataFrame(rows)

def execute(cfg=Config(), outdir="results", stress=True):
    start=time.perf_counter(); path=Path(outdir); path.mkdir(parents=True,exist_ok=True)
    phantom=calibrate_phantoms(cfg.seed+1)
    truth,long,short=simulate(cfg)
    frame=extract(truth,long,short,phantom,cfg)
    models=train_models(frame)
    frame=predict(frame,models)
    q=conformal_subject(frame,cfg.alpha)
    frame=smooth_sessions(add_intervals(frame,q))
    test=frame[frame.split=="test"].copy()
    perf=metrics(test); interval=coverage(test); agreement,loa=agreement_subject(test)
    accepted=test.qc_pass.mean()
    qc=frame.groupby(["split","device","qc_reason"]).size().rename("count").reset_index()
    bydev=[]
    for dev,g in test.groupby("device"):
        m=metrics(g); m.insert(0,"device",dev); bydev.append(m)
    bydev=pd.concat(bydev,ignore_index=True)
    # Independent synthetic populations for each shift; same seed gives matched perturbations.
    stress_rows=[]
    if stress:
        scfg=Config(seed=cfg.seed,n_train=0,n_cal=0,n_test=8,seconds=cfg.seconds)
        for name,ns,ms,mix in [("nominal",1,1,0),("noise_x2",2,1,0),("motion_x2",1,2,0),("mixing_shift",1,1,-.12)]:
            d,a,b=simulate(scfg,ns,ms,mix,seed=cfg.seed+555)
            f=smooth_sessions(add_intervals(predict(extract(d,a,b,phantom,cfg),models),q))
            m=metrics(f).set_index("model").loc["flow_hybrid"]
            stress_rows.append(dict(scenario=name,rmse=float(m.rmse),acceptance=float(f.qc_pass.mean()),**coverage(f)))
    stress_df=pd.DataFrame(stress_rows)
    fisher=fisher_grid(); mc=monte_carlo_bound()
    ar=pd.DataFrame([dict(subject=s,session=k,**transfer_summary(g)) for (s,k),g in test.groupby(["subject","session"])])
    summary=dict(configuration=asdict(cfg),n_frames=len(frame),n_test_subjects=int(test.subject.nunique()),
                 n_test_frames=len(test),acceptance=float(accepted),conformal_q=q,**interval,
                 hybrid_rmse_bootstrap_ci=subject_bootstrap(test).tolist(),subject_mean_agreement=loa,
                 created_with="Python; fully synthetic research benchmark")
    for name,tab in [("metrics",perf),("device_metrics",bydev),("qc_counts",qc),("stress",stress_df),("fisher",fisher),
                     ("monte_carlo",mc),("autoregulatory_proxy",ar),("phantom_calibration",phantom.reset_index()),("subject_agreement",agreement.reset_index())]:
        tab.to_csv(path/f"{name}.csv",index=False)
    (path/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False))
    test.to_csv(path/"synthetic_holdout.csv",index=False)
    plot_results(path,test,perf,stress_df,fisher,mc,agreement,loa,truth,long,short,phantom)
    write_dashboard(path,test,perf,stress_df,summary)
    print(f"Completed in {time.perf_counter()-start:.1f}s; {len(test):,} held-out frames; accepted {accepted:.1%}.")
    return dict(frame=frame,test=test,metrics=perf,summary=summary,stress=stress_df,fisher=fisher,
                monte_carlo=mc,calibration=phantom,device_metrics=bydev,autoregulation=ar)

def plot_results(path,test,perf,stress,fisher,mc,agree,loa,truth,long,short,phantom):
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                         "axes.titleweight":"bold","figure.facecolor":"white","axes.facecolor":"white"})
    teal="#007e80"; blue="#335d9b"; gray="#586578"; amber="#b5632c"
    def save(fig,name):
        fig.tight_layout(); fig.savefig(path/f"{name}.png",dpi=150,bbox_inches="tight");plt.close(fig)
    g=test[(test.subject==test.subject.iloc[0])&(test.session==1)]
    fig,ax=plt.subplots(2,1,figsize=(11,6),sharex=True)
    ax[0].plot(g.time_s,g.flow_true,c=gray,lw=2,label="Simulated reference")
    ax[0].plot(g.time_s,g.flow_physics,c=blue,alpha=.45,label="Physics estimate (before QC)")
    ax[0].plot(g.time_s,g.flow_hybrid,c=teal,lw=1.3,label="Hybrid estimate (accepted)")
    ax[0].fill_between(g.time_s,g.lower,g.upper,color=teal,alpha=.16,label="Subject-calibrated interval")
    ax[0].plot(g.time_s,g.flow_filtered,c=amber,lw=1.3,label="Causal filter")
    bad=g[~g.qc_pass]; ax[0].scatter(bad.time_s,bad.flow_true,marker="x",s=16,c="#b34242",label="Rejected (reference position)")
    ax[0].set(ylabel="Relative flow (a.u.)",title=f"Holdout {g.subject.iloc[0]} • session 1 • device {g.device.iloc[0]}")
    ax[0].legend(ncol=3,fontsize=8)
    ax[1].plot(g.time_s,g.motion,c=amber,label="Motion telemetry")
    ax[1].axhline(1,c=gray,ls="--",label="Motion QC threshold")
    ax[1].set(xlabel="Time (s)",ylabel="Motion (a.u.)");ax[1].legend()
    save(fig,"01_time_series")
    idx=truth.index[(truth.split=="test")&~truth.missing][0]; p=phantom.loc[truth.loc[idx,"device"]]
    fig,ax=plt.subplots(1,2,figsize=(10,3.4))
    for j,(curves,title) in enumerate([(long,"Long separation"),(short,"Short separation")]):
        r,*_=fit_rate(curves[idx:idx+1],p.offset,p.beta)
        ax[j].scatter(TAU,curves[idx],s=22,c=blue,label="Synthetic samples")
        ax[j].plot(TAU,forward(r,p.offset,p.beta)[0],c=teal,lw=2,label="Fitted decay")
        ax[j].set(xscale="log",xlabel="Normalised lag",ylabel="g₂ (dimensionless)",title=title);ax[j].legend(fontsize=8)
    save(fig,"02_optical_fit")
    fig,ax=plt.subplots(1,2,figsize=(11,4))
    ax[0].bar(["Physics","Direct ML","Hybrid","Causal filter"],perf.rmse,color=[gray,blue,teal,amber])
    ax[0].set(ylabel="RMSE (relative flow a.u.)",title="Held-out subjects • accepted frames")
    ax[0].tick_params(axis="x",rotation=18)
    ax[1].scatter(agree["mean"],agree.difference,c=teal,s=50)
    for v,l in [(loa["bias"],"Bias"),(loa["loa_low"],"Lower LoA"),(loa["loa_high"],"Upper LoA")]:
        ax[1].axhline(v,c=gray,ls="--",label=f"{l}: {v:.3f}")
    ax[1].set(xlabel="Subject-mean paired average",ylabel="Estimate − reference",title="Agreement • one mean per subject")
    ax[1].legend(fontsize=8);save(fig,"03_validation")
    fig,ax=plt.subplots(1,2,figsize=(11,4))
    for b,g in fisher[fisher.rate==1].groupby("beta"):
        ax[0].plot(g.noise_scale,g.conditional_sd,marker="o",label=f"β={b}")
        ax[0].plot(g.noise_scale,g.joint_sd,ls="--",c=ax[0].lines[-1].get_color())
    ax[0].set(xlabel="Noise multiplier",ylabel="Rate SD bound",title="Fisher bound • solid fixed nuisance; dashed joint")
    ax[0].legend()
    ax[1].plot(mc.noise_scale,mc.empirical_sd,"o-",c=teal,label="Monte Carlo SD")
    ax[1].plot(mc.noise_scale,mc.conditional_bound,"s--",c=gray,label="Conditional bound")
    ax[1].set(xlabel="Noise multiplier",ylabel="Rate SD",title="Ideal-model estimator check");ax[1].legend()
    save(fig,"04_information_bounds")
    if len(stress):
        fig,ax=plt.subplots(1,2,figsize=(11,4))
        ax[0].bar(stress.scenario,stress.rmse,color=teal);ax[0].set(title="Hybrid error under shifts",ylabel="RMSE");ax[0].tick_params(axis="x",rotation=20)
        ax[1].bar(stress.scenario,stress.acceptance,color=blue,label="Accepted frames")
        ax[1].scatter(stress.scenario,stress.frame_coverage,c=amber,label="Interval coverage",zorder=3)
        ax[1].set(ylim=(0,1.05),title="Availability and coverage",ylabel="Proportion");ax[1].tick_params(axis="x",rotation=20);ax[1].legend()
        save(fig,"05_stress_tests")

def write_dashboard(path,test,perf,stress,summary):
    """Offline, no external dependencies; records include only synthetic held-out data."""
    fields=["subject","session","device","time_s","flow_true","flow_hybrid","flow_filtered","lower","upper","qc_pass","motion"]
    data=test[fields].round(5).to_json(orient="records")
    html="""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Neurophysiology | Synthetic inference benchmark</title><style>
:root{font-family:system-ui,sans-serif;color:#173047;background:#eef3f5}body{max-width:1120px;margin:auto;padding:30px}h1{font-size:clamp(25px,4vw,40px);line-height:1.1;margin:12px 0}p{line-height:1.5;color:#526475}.tag{font-size:12px;font-weight:700;letter-spacing:1px;color:#007e80}main{display:grid;gap:18px}.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(155px,1fr));gap:12px}.card,section{background:white;border:1px solid #d9e3e8;border-radius:14px;padding:20px}.card strong{font-size:26px;display:block;margin-top:4px}.card small{color:#586578}label{font-weight:600;font-size:14px}select{padding:8px;border:1px solid #99acb7;border-radius:7px;background:white;margin:0 16px 8px 8px}canvas{width:100%;height:330px;display:block}.legend{display:flex;gap:16px;flex-wrap:wrap;font-size:13px;color:#526475}.sw{display:inline-block;width:13px;height:3px;vertical-align:middle;margin-right:5px}table{border-collapse:collapse;width:100%;font-size:14px}td,th{text-align:right;padding:10px;border-bottom:1px solid #edf0f2}td:first-child,th:first-child{text-align:left}h2{font-size:19px;margin:0 0 14px}.scroll{overflow:auto}footer{font-size:12px;color:#586578;margin:20px 0}
</style></head><body><div class="tag">RESEARCH DEMONSTRATION • SYNTHETIC DATA ONLY</div>
<h1>Optical neurophysiology inference</h1><p>Held-out subject monitoring, model evaluation and robustness. Relative flow is arbitrary-unit simulated data, not a clinical measurement.</p><main>
<div class="cards" id="cards"></div><section><h2>Explore a held-out session</h2><label for="subject">Subject</label><select id="subject"></select><label for="session">Session</label><select id="session"></select><p id="sessioninfo"></p><canvas id="plot" aria-label="Relative flow traces over time" role="img"></canvas><div class="legend"><span><i class="sw" style="background:#586578"></i>Reference</span><span><i class="sw" style="background:#007e80"></i>Hybrid</span><span><i class="sw" style="background:#b5632c"></i>Causal filter</span><span>Shaded: calibrated interval • gaps: QC abstention</span></div></section>
<section class="scroll"><h2>Held-out model comparison</h2><table id="metrics"></table></section><section class="scroll"><h2>External synthetic stress scenarios</h2><table id="stress"></table></section></main>
<footer>No patient data, product specifications, or clinical thresholds. Intervals are calibrated on synthetic subjects; device and model shifts may break coverage. Not for clinical use.</footer>
<script>const rows=__DATA__, metrics=__METRICS__, stress=__STRESS__, summary=__SUMMARY__;
const $=id=>document.getElementById(id), fmt=x=>x==null?"—":Number(x).toFixed(3),pct=x=>x==null?"—":(100*x).toFixed(1)+"%";
const cards=[["Test subjects",summary.n_test_subjects],["Accepted frames",pct(summary.acceptance)],["Hybrid RMSE",fmt(metrics.find(x=>x.model==="flow_hybrid").rmse)],["Simultaneous coverage",pct(summary.subject_simultaneous_coverage)]];
$("cards").innerHTML=cards.map(([a,b])=>'<div class="card"><small>'+a+'</small><strong>'+b+'</strong></div>').join("");
function options(id,values){$(id).replaceChildren(...values.map(v=>{let o=document.createElement("option");o.value=v;o.textContent=v;return o}))}
options("subject",[...new Set(rows.map(r=>r.subject))]);function sessions(){options("session",[...new Set(rows.filter(r=>r.subject===$("subject").value).map(r=>r.session))]);draw()}
function draw(){const d=rows.filter(r=>r.subject===$("subject").value&&r.session==+$("session").value);if(!d.length)return;
$("sessioninfo").textContent="Device "+d[0].device+" • "+pct(d.filter(r=>r.qc_pass).length/d.length)+" accepted • "+d.length+" frames";
const c=$("plot"),w=c.clientWidth,h=330,ratio=devicePixelRatio||1;c.width=w*ratio;c.height=h*ratio;const ctx=c.getContext("2d");ctx.scale(ratio,ratio);
const vals=d.flatMap(r=>[r.flow_true,r.flow_hybrid,r.flow_filtered,r.lower,r.upper]).filter(Number.isFinite),lo=Math.min(...vals)-.03,hi=Math.max(...vals)+.03;
const x=i=>45+i*(w-62)/(d.length-1),y=v=>15+(hi-v)*(h-52)/(hi-lo);ctx.font="12px system-ui";ctx.fillStyle="#586578";ctx.strokeStyle="#e1e9ec";
for(let i=0;i<=4;i++){let v=lo+i*(hi-lo)/4;ctx.beginPath();ctx.moveTo(45,y(v));ctx.lineTo(w-17,y(v));ctx.stroke();ctx.fillText(v.toFixed(2),3,y(v)+4)}
for(let i=0;i<d.length-1;i++){let a=d[i],b=d[i+1];if([a.lower,a.upper,b.lower,b.upper].every(Number.isFinite)){ctx.fillStyle="rgba(0,126,128,.14)";ctx.beginPath();ctx.moveTo(x(i),y(a.lower));ctx.lineTo(x(i),y(a.upper));ctx.lineTo(x(i+1),y(b.upper));ctx.lineTo(x(i+1),y(b.lower));ctx.closePath();ctx.fill()}}
for(const [key,color] of [["flow_true","#586578"],["flow_hybrid","#007e80"],["flow_filtered","#b5632c"]]){ctx.strokeStyle=color;ctx.lineWidth=1.7;ctx.beginPath();let prev=false;d.forEach((r,i)=>{if(!Number.isFinite(r[key])){prev=false;return}if(prev)ctx.lineTo(x(i),y(r[key]));else ctx.moveTo(x(i),y(r[key]));prev=true});ctx.stroke()}
ctx.fillStyle="#586578";for(let i=0;i<d.length;i+=60)ctx.fillText(d[i].time_s+" s",x(i),h-10)}
$("subject").onchange=sessions;$("session").onchange=draw;window.addEventListener("resize",draw);sessions();
function table(id,heads,data){$(id).innerHTML="<thead><tr>"+heads.map(x=>"<th>"+x+"</th>").join("")+"</tr></thead><tbody>"+data.map(row=>"<tr>"+row.map(x=>"<td>"+x+"</td>").join("")+"</tr>").join("")+"</tbody>"}
table("metrics",["Model","Frames","RMSE","MAE","Bias"],metrics.map(r=>[r.model,r.n,fmt(r.rmse),fmt(r.mae),fmt(r.bias)]));
table("stress",["Scenario","RMSE","Accepted","Frame coverage","Subject coverage"],stress.map(r=>[r.scenario,fmt(r.rmse),pct(r.acceptance),pct(r.frame_coverage),pct(r.subject_simultaneous_coverage)]));
</script></body></html>"""
    for key,value in [("__DATA__",data),("__METRICS__",perf.to_json(orient="records")),("__STRESS__",stress.to_json(orient="records")),("__SUMMARY__",json.dumps(summary,allow_nan=False))]:
        html=html.replace(key,value)
    (path/"dashboard.html").write_text(html,encoding="utf-8")

def raw_intensity_demo(path, seed=21):
    """Independent educational raw-count to g2 example, not the benchmark generator.
    Complex Gaussian AR(1) field; its intensity correlation has exponential decay.
    """
    rng=np.random.default_rng(seed); n=65536; dt=.02; rate=.9
    rho=np.exp(-rate*dt)
    white=(rng.standard_normal(n)+1j*rng.standard_normal(n))/np.sqrt(2)
    field=signal.lfilter([np.sqrt(1-rho*rho)],[1,-rho],white)
    counts=rng.poisson(40*np.abs(field)**2+5).astype(float)
    v=counts-counts.mean()
    ac=signal.fftconvolve(v,v[::-1],mode="full")[n-1:n-1+126]/np.arange(n,n-126,-1)
    g2=1+ac/counts.mean()**2
    lag=np.arange(len(g2))*dt
    # Skip zero lag because shot noise contributes a spike.
    beta=(40/45)**2
    est,*_=fit_rate(g2[1:][None,:],0.,beta,1.,lag[1:])
    # Dependence across estimated lags invalidates independent-lag Fisher intervals here.
    fig,ax=plt.subplots(1,2,figsize=(11,3.7))
    ax[0].plot(np.arange(500)*dt,counts[:500],lw=.8,c="#335d9b")
    ax[0].set(xlabel="Normalised sample time",ylabel="Photon-count surrogate",title="Synthetic fluctuating intensity")
    ax[1].plot(lag[1:],g2[1:],c="#335d9b",label="FFT autocorrelation")
    ax[1].plot(lag[1:],forward(est,0.,beta,lag[1:])[0],c="#007e80",label=f"Fit rate {est[0]:.3f}")
    ax[1].plot(lag[1:],forward(rate,0.,beta,lag[1:]),ls="--",c="#586578",label="Simulated rate 0.900")
    ax[1].set(xlabel="Normalised lag",ylabel="g₂",title="Intensity → autocorrelation → fit");ax[1].legend(fontsize=8)
    fig.tight_layout();fig.savefig(Path(path)/"00_raw_intensity.png",dpi=150);plt.close(fig)
    return dict(simulated_rate=rate,fitted_rate=float(est[0]),samples=n,dt=dt)

def calibration_challenge(phantom, seed=95):
    """New phantom rates not used to fit calibration. Same curves compared against
    universal A calibration and matching device calibration; no clinical reference."""
    rng=np.random.default_rng(seed); rows=[]
    for dev,(offset,beta) in DEVICES.items():
        truth=np.repeat([.65,1.05,1.85],40)
        y=forward(truth,offset,beta)+rng.normal(size=(len(truth),len(TAU)))*noise_sd()
        for label,p in [("universal_A",phantom.loc["A"]),("device_specific",phantom.loc[dev])]:
            pred,*_=fit_rate(y,p.offset,p.beta)
            rows.append(dict(device=dev,calibration=label,rmse=float(np.sqrt(np.mean((pred-truth)**2))),
                             bias=float(np.mean(pred-truth))))
    return pd.DataFrame(rows)
