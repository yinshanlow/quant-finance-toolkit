# Quant Finance Toolkit

## At a glance

A Python library covering derivatives pricing, portfolio risk, fixed income and
AI-augmented research, plus a C++ Monte Carlo kernel. Every module is tested,
cross-checked against an independent method, and says plainly where its model
breaks.

| Part | Module | What's inside |
|---|---|---|
| A | [`pricing/`](pricing/README.md) | Black-Scholes, binomial tree, Monte Carlo + variance reduction, Crank-Nicolson PDE, barrier and Asian exotics |
| D | [`risk/`](risk/README.md) | Markowitz optimization, VaR (3 methods) + Kupiec backtest, CVaR, stress testing |
| E | [`ai_augmented/`](ai_augmented/README.md) | ML signal model benchmarked against a simple baseline, SHAP interpretability, LLM research assistant |
| B | [`advanced_models/`](advanced_models/README.md) | Heston and Merton jump-diffusion smiles vs. Black-Scholes, discrete delta-hedging P&L study |
| F | [`perf/`](perf/README.md) | Part A's Monte Carlo kernel in C++ (single- and multi-threaded) via pybind11, benchmarked against NumPy |
| C | [`fixed_income/`](fixed_income/README.md) | Bond pricing, duration and convexity, yield curve bootstrapping, Vasicek short-rate model |

All six parts are complete and tested. Parts are listed in the order they were
built (A, D, E, B, F, C), foundations first.

**Run it:**

```bash
pip install -r requirements.txt
python -m pytest tests/ -v              # full test suite
streamlit run app/streamlit_app.py      # interactive dashboard over the same code
```

Full setup, per-module commands and the C++ build are in [Quick start](#quick-start).

---

## Gallery

One figure per module. Click through to each module's README for the full
write-up.

<table>
  <tr>
    <td width="50%" valign="top">
      <a href="pricing/README.md"><img src="pricing/figures/mc_variance_reduction.png" width="400" alt="Monte Carlo variance reduction"></a><br>
      <b>Pricing.</b> Spread of the Monte Carlo price across 30 runs: naive 0.0418, antithetic 0.0269, control variate 0.0141 (66% lower).
    </td>
    <td width="50%" valign="top">
      <a href="risk/README.md"><img src="risk/figures/efficient_frontier.png" width="400" alt="Markowitz efficient frontier"></a><br>
      <b>Risk.</b> Markowitz frontier on real AAPL, MSFT, GOOGL, AMZN and SPY data, with the min-variance and max-Sharpe portfolios marked.
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <a href="ai_augmented/README.md"><img src="ai_augmented/figures/signal_comparison.png" width="400" alt="Baseline vs XGBoost signal comparison"></a><br>
      <b>AI-augmented.</b> Out of sample, the unfit momentum baseline (IC +0.023, Sharpe 0.53) beats XGBoost (IC -0.030, Sharpe 0.20).
    </td>
    <td width="50%" valign="top">
      <a href="advanced_models/README.md"><img src="advanced_models/figures/volatility_smile_comparison.png" width="400" alt="Volatility smile comparison"></a><br>
      <b>Advanced models.</b> Black-Scholes implied vol is flat by construction; Heston skews from 25.4% to 15.1% across strikes, and Merton adds its own skew.
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <a href="perf/README.md"><img src="perf/figures/cpp_speedup.png" width="400" alt="C++ vs NumPy speedup"></a><br>
      <b>Performance.</b> Single-threaded C++ is slower than vectorized NumPy at scale; the multi-threaded kernel is 3-4.6x faster.
    </td>
    <td width="50%" valign="top">
      <a href="fixed_income/README.md"><img src="fixed_income/figures/bootstrapped_curve.png" width="400" alt="Bootstrapped zero curve"></a><br>
      <b>Fixed income.</b> Zero curve bootstrapped from par-bond quotes sits below the par curve at every maturity, as it should for an upward-sloping curve.
    </td>
  </tr>
</table>

## How the modules connect

Later modules reuse earlier ones, and often exist to show where an earlier
model breaks.

```mermaid
flowchart LR
    A["pricing/ (Part A)"]
    B["advanced_models/ (Part B)"]
    F["perf/ (Part F)"]
    D["risk/ (Part D)"]
    E["ai_augmented/ (Part E)"]
    C["fixed_income/ (Part C)"]
    Q["quant-research-lab (sibling repo)"]
    V["model-validation-framework (sibling repo)"]

    A -->|"bs_price and bs_greeks as the flat-vol benchmark"| B
    A -->|"naive Monte Carlo loop rewritten in C++"| F
    D -->|"real market data pipeline"| E
    E -.->|"ML vs. baseline retested at scale"| Q
    V -.->|"independently validates"| A
    V -.->|"independently validates"| D
```

`fixed_income/` is self-contained but uses the same cross-check pattern: two
independent ways of computing each number, tested against each other.

## Where each model breaks

Each module states its assumptions and where they fail, usually shown by a
later module rather than just asserted:

- **Constant volatility (Part A).** Part B plots Heston and Merton smiles
  against Black-Scholes' flat line on the same option chain.
- **Binomial tree accuracy (Part A).** Convergence to Black-Scholes is
  plotted and enforced by a test, not left as an exercise.
- **VaR under stress (Part D).** All three VaR methods performed similarly on
  this dataset, against the textbook expectation. The more robust finding:
  **every method's breach rate roughly triples in a real high-volatility
  window**, a procyclicality problem shared by all trailing-window models.
- **ML signals (Part E).** XGBoost does *not* beat a simple hand-crafted
  baseline out of sample. The result is reported as it came out.
- **"Rewrite it in C++" (Part F).** A naive single-threaded C++ loop is
  *slower* than vectorized NumPy, which already calls SIMD-vectorized C. Only
  the multi-threaded version delivers the 3-4.6x speedup.

## Quick start

```bash
git clone https://github.com/yinshanlow/quant-finance-toolkit.git && cd quant-finance-toolkit
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Part A: derivatives pricing (no network needed)
python -m pytest tests/test_black_scholes.py tests/test_binomial_tree.py \
    tests/test_monte_carlo.py tests/test_pde_solver.py tests/test_exotics.py -v
python -m pricing.generate_figures

# Part D: risk management (fetches real market data; falls back to
# clearly-labeled synthetic data if no network access)
python -m pytest tests/test_var.py tests/test_cvar.py tests/test_portfolio.py -v
python -m risk.generate_figures

# Part E: AI-augmented research (downloads a small embedding model on first run)
python -m pytest tests/test_ai_augmented.py tests/test_research_assistant.py -v
python -m ai_augmented.generate_figures

# Part B: beyond Black-Scholes (no network needed)
python -m pytest tests/test_heston.py tests/test_merton.py tests/test_delta_hedging.py -v
python -m advanced_models.generate_figures

# Part F: C++ performance component (needs a C++ compiler; skips cleanly without one)
cd perf && python setup.py build_ext --inplace && cd ..
python -m pytest tests/test_perf.py -v
python -m perf.benchmark

# Part C: fixed income (no network needed)
python -m pytest tests/test_bonds.py tests/test_yield_curve.py tests/test_short_rate.py -v
python -m fixed_income.generate_figures

# Or run everything:
python -m pytest tests/ -v

# Interactive dashboard (calls the same tested functions, nothing reimplemented)
streamlit run app/streamlit_app.py
```

The research assistant runs in mock mode by default. For live LLM answers,
copy `.env.example` to `.env` and set `ANTHROPIC_API_KEY`.

Each module's README covers the model, its assumptions, a worked example,
and where it breaks down.

## Skills demonstrated

| Competency | Where it's shown |
|---|---|
| Options pricing, numerical methods (trees, PDE, Monte Carlo) | `pricing/`: five pricing methods, cross-validated against each other |
| Stochastic calculus, PDEs | `pricing/pde_solver.py` (Crank-Nicolson), `advanced_models/` (Heston SDEs, Merton jump-diffusion) |
| C++ for performance-critical pricing | `perf/`: Part A's Monte Carlo kernel in C++ (single- and multi-threaded) via pybind11, benchmarked with an honest result |
| Risk management, VaR, portfolio construction | `risk/`: Markowitz optimization, three VaR methods with a Kupiec backtest, CVaR, stress testing |
| AI/ML applied to quant research | `ai_augmented/`: ML signal benchmarked against a baseline, SHAP on two models, LLM research assistant with documented failure modes |
| Model interpretability | `ai_augmented/interpretability.py`: SHAP on the signal model and a purpose-built volatility model |
| Model validation | `risk/var.py`'s Kupiec backtest; pre-registration, block bootstrap, BH-FDR and permutation checks in `quant-research-lab` |
| Fixed income, rates | `fixed_income/`: bond risk metrics, yield curve bootstrapping, Vasicek short-rate model |

## Why this exists

Two goals shaped the toolkit:

1. **Solid classical foundations.** Options pricing, PDEs, numerical methods
   and stochastic calculus underpin quant research, and C++ is still the
   standard for performance-critical pricing. Parts A and F cover these.
2. **AI/ML as a core part, not an add-on.** Research and trading teams
   increasingly use in-house ML for signals, interpretability and risk
   tooling. Part E treats that as core, which is what sets this apart from a
   generic derivatives-pricing course repo.

## Related repos

- [`quant-research-lab`](https://github.com/yinshanlow/quant-research-lab):
  goes deep on one pre-registered question (does an ML signal beat this
  toolkit's hand-crafted baseline?) with walk-forward validation, block
  bootstrap, BH-FDR and permutation tests. This repo goes broad; that one
  goes deep. Kept separate on purpose.
- [`model-validation-framework`](https://github.com/yinshanlow/model-validation-framework):
  independent validation reports on this toolkit's VaR suite and
  Black-Scholes pricer, pinned to a specific commit.

## Disclaimer

All market data is real (fetched from Yahoo Finance) unless a figure or
output explicitly says "SYNTHETIC". That label is applied automatically when
live data is unavailable, never silently. The
`ai_augmented/research_assistant/` corpus is fictional analyst-note-style
text written for this project, not real reporting. Nothing in this
repository is investment advice.
