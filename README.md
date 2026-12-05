# Adversarial Market-Making Agent (Yubi Engineering Campus Challenge — Problem Statement 3)

> **Simulation Notice**: Because the supplied Yubi Engineering Campus Challenge PDF does not specify an official exchange API, market data wire schema, or tournament protocol, all simulations and benchmarks run on a **deterministic local event-driven simulator** using **explicitly labeled synthetic market data** (`is_synthetic=True`). An isolated `YubiIntegrationAdapter` stub is provided for future official integration.

---

## 1. Project Overview
An automated, deterministic, risk-aware market-making agent engineered to capture bid-ask spread in normal markets while dynamically defending against adverse selection, toxic informed order flow, extreme volatility, and liquidity shocks.

## 2. Problem Statement
*Architect an automated market-making agent capable of executing profitable quoting strategies while remaining resilient against adverse selection and toxic order flow.*

## 3. Core Features
- **Strict L1/L2 Market Data & Order Book Engine**: Rejects crossed books, negative/zero quantities, duplicate sequences, out-of-order timestamps, and stale feeds (`src/market/`).
- **Causal Fair-Value & Avellaneda-Stoikov Pricing**: Exact `Decimal` tick/lot alignment with inventory-skewed reservation prices and dynamic cost/toxicity-adjusted spreads (`src/strategy/`).
- **Composite Toxic Order-Flow Detector**: 0–100 bounded heuristic score combining order-book imbalance, trade-flow imbalance, volatility spikes, volume intensity, momentum, aggressive direction, and post-fill adverse drift with hysteresis & cooldown recovery (`src/risk/toxicity.py`).
- **Independent Risk Gatekeeper**: Hard pre-trade, exposure, volatility, spread, drawdown, daily-loss, rate, and emergency kill-switch controls that override all strategy outputs (`src/risk/risk_manager.py`).
- **Idempotent Execution & Event-Driven Simulator**: State-machine order lifecycle, lock-protected `execution_id` deduplication, partial fills, slippage, fees, and 15 adversarial stress scenarios (`src/execution/`, `src/simulation/`).
- **Streamlit Quantitative Terminal**: Dark-theme interactive dashboard connected directly to the simulator (`dashboard/app.py`).

## 4. System Architecture

```mermaid
flowchart LR
    MD["MarketSnapshot (L1/L2 + Trade)"] --> VAL["MarketDataValidator & OrderBook"]
    VAL --> ANA["MarketAnalyzer & VolatilityEstimator"]
    ANA --> FV["FairValueEngine"]
    ANA --> TOX["ToxicityDetector (0-100 + Hysteresis)"]
    INV["InventoryManager (Decimal WAC)"] --> PR["AvellanedaStoikovPricer & SpreadOptimizer"]
    FV --> PR
    TOX --> PR
    PR --> RM["Independent RiskManager (Overrides + Kill Switch)"]
    INV --> RM
    RM --> EX["ExecutionEngine & OrderManager"]
    EX --> FP["Idempotent FillProcessor (execution_id lock)"]
    FP --> INV
    FP --> PNL["PnLLedger (Exact Reconciliation)"]
    EX --> ADP["ExchangeAdapter"]
    ADP --> SIM["LocalSimulatorAdapter (Seeded)"]
    ADP -.-> YUBI["YubiIntegrationAdapter (Stub)"]
```

## 5. Technology Stack
- **Language**: Python (tested on `3.14.6`; pinned `requirements.txt` & `Dockerfile`)
- **Quantitative Computing**: `numpy`, `pandas`, `scipy`, `decimal.Decimal`
- **Dashboard**: `streamlit`, `plotly`
- **Testing & Quality**: `pytest`, `hypothesis`, `ruff`
- **Configuration & Packaging**: `PyYAML`, `Makefile`, `Dockerfile`

## 6. Mathematical Models
1. **Order Book Microstructure**:
   - Mid Price: $M = \frac{\text{Best Bid} + \text{Best Ask}}{2}$
   - Order-Book Imbalance: $I = \frac{Q_b - Q_a}{Q_b + Q_a}$
   - Weighted Mid Price: $WM = \frac{\text{Best Ask} \cdot Q_b + \text{Best Bid} \cdot Q_a}{Q_b + Q_a}$
   - Log Return & Rolling Volatility: $r_t = \ln(P_t / P_{t-1})$, $\sigma = \text{std}(r_{t-w+1:t}, \text{ddof}=1)$
2. **Causal Fair Value**:
   - Baseline $M + \alpha \cdot I \cdot \text{spread}$, enhanced with weighted-mid anchoring, multi-level imbalance, trade-flow imbalance, short-term momentum, and volatility/liquidity damping.
3. **Avellaneda-Stoikov Quoting**:
   - Reservation Price: $r = S - q \gamma \sigma_{\text{price}}^2 \tau$, where $\sigma_{\text{price}} = S \cdot \sigma_{\text{return}}$.
   - Optimal Spread: $\delta = \gamma \sigma_{\text{price}}^2 \tau + \frac{2}{\gamma}\ln\left(1 + \frac{\gamma}{\kappa}\right)$, augmented with transaction-cost, volatility, liquidity, and toxicity multipliers, bounded by `[min_spread_ticks, max_spread_ticks]`.
   - *Assumptions & Limitations*: Assumes stationary Brownian mid-price and exponential arrival intensity $\lambda(\delta)=Ae^{-\kappa\delta}$; outside these assumptions (informed jumps, liquidity vacuums), the toxicity engine and risk circuit breakers take precedence.
4. **Toxicity Score (0–100 Heuristic)**:
   - Weighted aggregation of 7 deadband-normalized `[0, 1]` indicators (not a calibrated probability). Levels: `0–24 LOW`, `25–49 MODERATE`, `50–74 HIGH`, `75–100 CRITICAL` with hysteresis margin and cooldown ticks.

## 7. System Workflow
1. Validate incoming L1/L2 snapshot chronologically (`sequence_id`, `timestamp`, non-crossed book).
2. Match resting simulator orders against current snapshot (zero look-ahead) and process fills idempotently.
3. Compute causal `MarketFeatures`, fair value, and toxicity state.
4. Compute reservation price, dynamic spread, and inventory-tapered order intents.
5. Pass intents through `RiskManager` (hard caps, rate limits, drawdown/loss kill switch).
6. Refresh non-matching open quotes selectively (preserving queue priority) and reconcile `PnLLedger`.

## 8. Installation
```bash
git clone <your-repo-url>
cd yubi-market-maker
make install
```

Or via Docker:
```bash
docker build -t yubi-market-maker .
docker run --rm yubi-market-maker
```

## 9. Execution Commands
```bash
make install     # Create .venv and install exact pinned dependencies
make lint        # Run Ruff static checks
make test        # Run all 27 unit, adversarial, concurrency, and Hypothesis invariant tests
make run         # Run 3-strategy backtest + 15 adversarial stress scenarios (< 5 seconds)
make benchmark   # Profile 5,000-event throughput and p50/p95/p99 latencies
make dashboard   # Launch interactive Streamlit quantitative terminal
```

## 10. Dashboard Instructions
Run `make dashboard` and open the displayed local URL (`http://localhost:8501`). Use the sidebar to switch between `data/sample_market_data.csv` and 12 synthetic scenarios, choose active strategy mode, adjust seed/steps, and scrub the replay cursor across tabs: **Overview**, **Market Analysis**, **Strategy Monitor**, **Risk Management**, **Toxicity Monitor**, **Backtesting**, and **Event Log**.

## 11. Testing & Invariants
`make test` executes 29 automated tests across 9 test modules verifying:
- `bid < ask` and exact `tick_size` alignment (Hypothesis property tests)
- Inventory limits never breached (`|position| <= max_position`)
- Idempotent fill deduplication under 8-thread concurrency (`FillProcessor`)
- Invalid market data cannot emit quotes
- Strict zero look-ahead bias (prefix truncation invariance)
- Exact `Decimal` P&L reconciliation (`cash + MTM == realized + unrealized - fees`)
- All 15 adversarial stress scenarios passing invariants.

## 12. Backtesting & 13. Empirical Performance Results
Measured on `data/sample_market_data.csv` (`1,000` synthetic mixed-regime ticks, `seed=42`, `annualization_periods_per_year=252`):

| Strategy Mode | Net P&L ($) | Max Drawdown ($) | Sharpe Ratio | Fill Rate | Avg Inv Util | Inv Volatility |
|---|---:|---:|---:|---:|---:|---:|
| `FIXED_SPREAD` | -326.45 | 1624.12 | -0.37 | 30.83% | 84.28% | 36.43 |
| `ADAPTIVE_NO_TOXICITY` | 701.88 | 98.84 | 3.16 | 22.79% | 21.06% | 26.47 |
| `ADVERSARIAL_AGENT` | **577.48** | **93.89** | **3.19** | 22.02% | **20.00%** | **26.14** |

- **Toxicity Detection (`ADVERSARIAL_AGENT`)**: `TP=167, FP=82, TN=748, FN=3` (`Precision=0.671`, `Recall=0.982`).
- **Accounting Reconciliation Max Discrepancy**: `1.92E-23`.
- **5,000-Event Benchmark** (`macOS-26.5.2-arm64`, Python `3.14.6`):
  - Runtime: `3.26s` (`1,535.53 events/sec`)
  - Strategy decision latency: `p50=25.42 µs`, `p95=27.92 µs`, `p99=31.04 µs`
  - Risk validation latency: `p50=6.92 µs`, `p95=7.62 µs`, `p99=9.67 µs`
  - End-to-end step latency (incl. simulator matching & telemetry): `avg=641.90 µs`, `p95=1,095.92 µs`, `p99=1,154.89 µs`

## 14. Sample Outputs
Running `make run` generates:
- `results/strategy_comparison.csv`
- `results/backtest_summary.json`
- `results/adversarial_stress_results.csv`
Running `make benchmark` generates `results/benchmark_results.json`.

## 15. Limitations
- Market simulation uses synthetic L2 snapshots and probabilistic passive fills; it does not model full queue-position FIFO depth across competing resting makers.
- The 0–100 toxicity score is a deterministic heuristic requiring recalibration when migrating to real asset tick sizes and arrival rates.

## 16. Future Official Yubi Integration
Implement `YubiIntegrationAdapter` in `src/execution/adapters.py` (`submit_order`, `cancel_order`, `match_step`) and a matching feed normalizer producing `MarketSnapshot` objects once official Yubi API specifications and credentials are supplied.
