# Portfolio Optimization: Markowitz vs. Single-Index

A reproducible quantitative finance portfolio project adapted from my Fall 2026 graduate Capital Markets & Investments project at Columbia University.

## Research question
How do full-covariance and single-factor risk models change the risk–return trade-off when portfolio constraints are introduced?

## Methodology
- Estimate annualized mean excess returns and sample covariance from monthly observations.
- Estimate asset betas, alphas and residual variances using a market index factor; compare full and single-index covariance matrices.
- Solve global minimum variance (GMV) and maximum Sharpe ratio portfolios using SciPy's SLSQP optimizer.
- Compare long-only, ESG-score-constrained, long/short (gross-exposure limited) and combined constraint scenarios.
- Trace minimum-variance frontiers across feasible return targets and validate portfolio feasibility.
- Estimate local upper/lower return envelopes at fixed risk using feasible multistart initializations.
- Produce reproducible charts and CSV summaries.

The market factor is a benchmark rather than an investable security in this demo. The index covariance is beta × beta-transpose × market variance plus a diagonal residual-variance matrix. Sharpe ratios use annualized excess returns divided by annualized volatility. ESG scores and ceilings are fictional constraints, not sustainability ratings or recommendations.

## Demonstration

![Four-panel model comparison using synthetic data](results/frontiers.png)

Circles indicate minimum-variance portfolios; stars indicate maximum-Sharpe portfolios. Curves show the minimum-volatility portfolio at each target return (including lower-return, inefficient branches). These are in-sample model illustrations, not backtest performance.

## Reproduce
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python run_demo.py
python -m unittest discover -s tests -v
```

Open `notebooks/model_comparison.ipynb` for an interactive walkthrough. Output tables and charts are saved to `results/`.

## Repository structure
- `src/portfolio.py`: estimation, objective functions, constraints and frontier solver.
- `run_demo.py`: synthetic experiment and visualizations.
- `tests/`: numerical and feasibility checks.
- `notebooks/`: interactive worked demonstration.
- `results/`: generated illustrative outputs.

## Data and academic integrity
This portfolio edition uses a seeded, entirely synthetic dataset. It does not include licensed Bloomberg observations or scores, instructor spreadsheets, exam prompts, submitted coursework, or real portfolio weights. The implementation is adapted/refactored from the analytical methods in my graduate project, not a copy of the original submission. The fixed-risk CSV reports only validated local solutions, not guaranteed global extrema; targets that cannot be resolved are omitted. Its maximum sampled risk is not a global bound.

Limitations: historical estimates can be unstable; the single-index model ignores residual cross-correlation; constrained nonlinear objectives may have local optima. The demonstration is for technical education, not investment recommendations.
