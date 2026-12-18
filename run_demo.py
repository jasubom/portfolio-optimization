"""Generate a reproducible model comparison and visualizations."""
from pathlib import Path
import warnings
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from src.portfolio import *
warnings.filterwarnings("ignore", message="Values in x were outside bounds")
out=Path(__file__).resolve().parent/"results"
out.mkdir(exist_ok=True)
x, market, scores=synthetic_returns()
mu, models, regressions=estimate_models(x,market)
esg=scores.to_numpy()
rows, curves, envelopes=[],[],[]
fig,axes=plt.subplots(2,2,figsize=(12,9),sharex=False,sharey=False)
for name,cov in models.items():
    baseline=solve(mu,cov,esg,Constraints(),"max_sharpe")
    leveraged=Constraints(-.5,1.5,2)
    leveraged_sharpe=solve(mu,cov,esg,leveraged,"max_sharpe",starts=[baseline])
    scenarios={"Long only":Constraints(),
               "Long only + ESG ceiling":Constraints(esg_cap=max(esg.min()+1, .90*(baseline@esg))),
               "Long/short":leveraged,
               "Long/short + ESG ceiling":Constraints(-.5,1.5,2,max(esg.min()+1,.90*(leveraged_sharpe@esg)))}
    for (label,rules),ax in zip(scenarios.items(),axes.flat):
        gmv=solve(mu,cov,esg,rules,"min_variance",starts=[baseline])
        tangency=solve(mu,cov,esg,rules,"max_sharpe",starts=[gmv,baseline])
        for objective,w in [("GMV",gmv),("Max Sharpe",tangency)]:
            rows.append({"model":name,"scenario":label,"objective":objective,**summarize(w,mu,cov,esg)})
        f=frontier(mu,cov,esg,rules)
        f["model"], f["scenario"]=name,label
        curves.append(f)
        envelope=fixed_risk_envelope(mu,cov,esg,rules,points=10)
        envelope["model"], envelope["scenario"] = name,label
        envelopes.append(envelope)
        color="#007A87" if name=="Markowitz" else "#DE783B"
        ax.plot(100*f.annual_volatility,100*f.annual_excess_return, color=color,linewidth=1.8,label=name)
        ax.scatter(100*risk(gmv,cov),100*gmv@mu,color=color,marker="o",s=32,zorder=3)
        ax.scatter(100*risk(tangency,cov),100*tangency@mu,color=color,marker="*",s=110,zorder=3)
        ax.set_title(label,loc="left",fontweight="bold")
        ax.grid(alpha=.2)
        ax.set_xlabel("Annualized volatility (%)")
        ax.set_ylabel("Annualized excess return (%)")
        ax.legend(frameon=False,fontsize=9)
fig.suptitle("Markowitz vs. Single-Index | Synthetic market data",fontweight="bold",fontsize=16)
fig.tight_layout(rect=[0,0,1,.95])
fig.savefig(out/"frontiers.png",dpi=150,bbox_inches="tight")
pd.DataFrame(rows).to_csv(out/"portfolio_summary.csv",index=False)
pd.concat(curves,ignore_index=True).to_csv(out/"minimum_variance_frontiers.csv",index=False)
pd.concat(envelopes,ignore_index=True).to_csv(out/"fixed_risk_local_envelopes.csv",index=False)
regressions.to_csv(out/"index_regression_parameters.csv")
print(pd.DataFrame(rows).round(4).to_string(index=False))
