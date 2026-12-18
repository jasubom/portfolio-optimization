"""Portfolio risk models and constrained optimization (annualized excess returns)."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.optimize import minimize

def synthetic_returns(seed=2026, months=240):
    """Independent illustrative data, not observations of real securities."""
    rng = np.random.default_rng(seed)
    market = rng.normal(.006, .04, months)
    factors = rng.normal(0, .025, (months, 2))
    betas = np.array([.65, .9, 1.1, .8, 1.2, 1.35])
    alpha = np.array([.001, .003, .006, .004, .007, .002])
    loadings = np.array([[.5,.2],[.5,-.3],[-.5,.1],[-.2,.5],[.5,.6],[-.2,-.5]])
    residuals = rng.normal(0, .025, (months, len(betas)))
    x = market[:, None] * betas + alpha + factors @ loadings.T + residuals
    # Values are excess returns; market is benchmark, not an investable asset.
    names = [f"Asset_{i+1}" for i in range(len(betas))]
    return pd.DataFrame(x, columns=names), pd.Series(market, name="Market"), pd.Series([36, 45, 61, 32, 72, 55], index=names, name="ESG")

def estimate_models(excess, market, periods=12):
    """Full sample covariance vs. single-index covariance with diagonal residuals."""
    if len(excess) != len(market) or len(excess) < 3 or not excess.index.equals(market.index):
        raise ValueError("Returns and market must be aligned and have at least 3 rows.")
    if not np.isfinite(excess.to_numpy()).all() or not np.isfinite(market.to_numpy()).all():
        raise ValueError("Handle missing/nonfinite observations before estimation.")
    x, m = excess.to_numpy(), market.to_numpy()
    market_variance = np.var(m, ddof=1)
    if market_variance <= 0:
        raise ValueError("Benchmark variance must be positive.")
    mu = x.mean(axis=0) * periods
    cov_mm = np.cov(x, rowvar=False, ddof=1) * periods
    beta = ((x-x.mean(axis=0)).T @ (m-m.mean())) / ((len(m)-1)*market_variance)
    alpha = x.mean(axis=0) - beta * m.mean()
    epsilon = x - alpha - m[:, None] * beta
    cov_im = periods * (market_variance * np.outer(beta, beta) + np.diag(epsilon.var(axis=0, ddof=1)))
    return mu, {"Markowitz": cov_mm, "Single-index": cov_im}, pd.DataFrame({"beta":beta,"annual_alpha":alpha*periods,"annual_residual_vol":epsilon.std(axis=0, ddof=1)*np.sqrt(periods)}, index=excess.columns)

@dataclass
class Constraints:
    lower: float = 0.
    upper: float = 1.
    exposure_cap: float | None = None
    esg_cap: float | None = None
    delta: float = .001

def risk(w, cov):
    return np.sqrt(max(w @ cov @ w, 0.))

def sharpe(w, mu, cov):
    vol = risk(w, cov)
    return w @ mu / vol if vol > 1e-12 else -np.inf

def gross(w, delta):
    return np.sqrt(w*w+delta*delta).sum()

def feasible(w, esg, rules, tol=1e-6):
    return (abs(w.sum()-1) <= tol and np.all(w >= rules.lower-tol) and
        np.all(w <= rules.upper+tol) and
        (rules.exposure_cap is None or gross(w, rules.delta) <= rules.exposure_cap+tol) and
        (rules.esg_cap is None or w @ esg <= rules.esg_cap+tol))

def solve(mu, cov, esg, rules, objective, *, starts=None, target_return=None, target_risk=None):
    """Return best feasible local solution over supplied starts, failing explicitly."""
    n = len(mu)
    cons = [{"type":"eq","fun":lambda w:w.sum()-1}]
    if rules.exposure_cap is not None:
        cons.append({"type":"ineq","fun":lambda w:rules.exposure_cap-gross(w,rules.delta)})
    if rules.esg_cap is not None:
        cons.append({"type":"ineq","fun":lambda w:rules.esg_cap-w@esg})
    if target_return is not None:
        cons.append({"type":"eq","fun":lambda w:w@mu-target_return})
    if target_risk is not None:
        cons.append({"type":"eq","fun":lambda w:w@cov@w-target_risk**2})
    objectives = {"min_variance":lambda w:w@cov@w,"max_sharpe":lambda w:-sharpe(w,mu,cov),
                  "max_return":lambda w:-w@mu,"min_return":lambda w:w@mu}
    f = objectives[objective]
    seeds = [np.full(n,1/n),np.eye(n)[np.argmin(esg)]]
    if starts is not None:
        seeds = list(starts) + seeds
    best = None
    for initial in seeds:
        r = minimize(f, initial, method="SLSQP", bounds=[(rules.lower,rules.upper)]*n,
                     constraints=cons, options={"ftol":1e-10,"maxiter":400})
        w = r.x
        if (r.success and feasible(w,esg,rules) and
           (target_return is None or abs(w@mu-target_return) < 1e-6) and
           (target_risk is None or abs(risk(w,cov)-target_risk) < 1e-5) and
           (best is None or r.fun < best.fun)):
            best = r
    if best is None:
        raise RuntimeError(f"No validated solution for {objective}, return={target_return}, risk={target_risk}")
    return best.x

def summarize(w, mu, cov, esg):
    return {"annual_excess_return":float(w@mu),"annual_volatility":float(risk(w,cov)),
            "sharpe":float(sharpe(w,mu,cov)),"weighted_esg":float(w@esg),
            "gross_exposure":float(np.abs(w).sum())}

def frontier(mu,cov,esg,rules,points=24):
    """Minimum variance by target return across feasible return interval."""
    low=solve(mu,cov,esg,rules,"min_return")
    high=solve(mu,cov,esg,rules,"max_return")
    rows=[]
    for t in np.linspace(low@mu, high@mu, points):
        fraction=(t-low@mu)/(high@mu-low@mu) if high@mu>low@mu else 0
        w=solve(mu,cov,esg,rules,"min_variance",starts=[(1-fraction)*low+fraction*high],target_return=t)
        rows.append(summarize(w,mu,cov,esg))
    return pd.DataFrame(rows)

def fixed_risk_envelope(mu,cov,esg,rules,points=12,seed=12):
    """Multistart local upper/lower returns at fixed risk.
    
    The sampled maximum risk is only a feasible lower bound on the true maximum.
    The equality-constrained optimization is nonconvex, so these are local
    feasible envelopes, not guaranteed global extrema.
    """
    rng=np.random.default_rng(seed)
    n=len(mu)
    gmv=solve(mu,cov,esg,rules,"min_variance")
    candidates=[solve(mu,cov,esg,rules,o) for o in ("min_return","max_return")]
    candidates += [w for w in np.eye(n) if feasible(w,esg,rules)]
    for _ in range(150):
        w=rng.dirichlet(np.ones(n)) if rules.lower==0 else rng.normal(1/n,.35,n)
        w+=(1-w.sum())/n
        if feasible(w,esg,rules): candidates.append(w)
    candidates.sort(key=lambda w:risk(w,cov),reverse=True)
    lower,upper=risk(gmv,cov),risk(candidates[0],cov)
    rows=[]
    for target in np.linspace(lower,upper,points)[1:]:
        starts=[]
        for end in candidates:
            if risk(end,cov)+1e-9<target: continue
            v=end-gmv
            a=v@cov@v; b=2*gmv@cov@v; c=gmv@cov@gmv-target*target
            if a<=1e-14: continue
            t=(-b+np.sqrt(max(b*b-4*a*c,0)))/(2*a)
            if -1e-8<=t<=1+1e-8:
                starts.append(gmv+t*v)
            if len(starts)>=6: break
        if not starts: continue
        try:
            lo=solve(mu,cov,esg,rules,"min_return",starts=starts,target_risk=target)
            hi=solve(mu,cov,esg,rules,"max_return",starts=starts,target_risk=target)
            if (hi@mu)+1e-6 < lo@mu: continue
            rows.append({"annual_volatility":target,"lower_excess_return":lo@mu,"upper_excess_return":hi@mu})
        except RuntimeError:
            # Unresolved nonconvex target is omitted rather than fabricated.
            continue
    return pd.DataFrame(rows)
