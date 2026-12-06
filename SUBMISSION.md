# Submission Header: Problem 3 – Adversarial Market-Making Agent

**Candidate Name:** [Anand Raj]  
**Institution & Roll Identifier:** [VIT-AP | 23BCE8348]  
**GitHub Repository Link:** [https://github.com/9110038762/ADVERSARIAL-MARKET-MAKING-AGENT]  
**Target Commit Hash:** [734fa0140c2324570f1bb197dbe0e94fd46cac16]

## 1. Problem Definition
Market makers earn the bid-ask spread by providing continuous two-sided liquidity, but face severe adverse selection when informed traders sweep stale quotes ahead of directional price jumps or toxic order-flow bursts. The challenge is to build a deterministic, risk-bounded automated market-making system that remains profitable in normal conditions while detecting toxic flow early and protecting capital under extreme stress.

## 2. Solution Approach with Use Case
**Workflow:**
1. Validate incoming L1/L2 snapshots and trades chronologically, rejecting crossed, stale, duplicate, or zero-quantity feeds.
2. Match resting venue orders strictly against current snapshots without look-ahead bias and process fills idempotently.
3. Extract causal microstructure features (`MarketAnalyzer`, `VolatilityEstimator`) and compute fair value (`FairValueEngine`).
4. Score order-flow toxicity (`0–100`) with hysteresis recovery (`ToxicityDetector`) and adjust spread/size posture.
5. Compute Avellaneda-Stoikov reservation prices and tick-aligned quotes (`AvellanedaStoikovPricer`).
6. Validate every quote through an independent `RiskManager` enforcing hard limits and an emergency kill switch before selective quote refresh in `ExecutionEngine`.

**Trade-off:** We prioritize deterministic heuristic transparency and strict invariant enforcement over opaque ML predictors, sacrificing theoretical max spread capture during calm-to-toxic transitions (`$577.48` vs `$701.88`) to achieve lower drawdown (`$93.89` vs `$98.84`), lower inventory risk, and higher Sharpe (`3.19` vs `3.16`).

## 3. User Interface Design
A dark-theme Streamlit + Plotly quantitative terminal (`dashboard/app.py`) clearly labeled **SIMULATED DATA** connects directly to `MarketSimulator`. It provides a tick-replay slider and seven tabs: Overview, Market Analysis (price, fair value, imbalance, volatility), Strategy Monitor (reservation price, dynamic spread, explanation), Risk Management (inventory, exposure, drawdown, kill switch), Toxicity Monitor (0–100 timeline, action), Backtesting (equity curves across 3 strategies), and filtered Event Log.

## 4. System Architecture & Technical Approach
- **Exact vs Statistical Arithmetic:** `Decimal` governs prices, tick/lot rounding, fees, and `PnLLedger` reconciliation; `float` with explicit tolerances handles log returns, EWMA/rolling volatility, and Avellaneda-Stoikov pricing: $r = S - q\gamma\sigma_{\text{price}}^2\tau$ and $\delta = \gamma\sigma_{\text{price}}^2\tau + \frac{2}{\gamma}\ln(1+\frac{\gamma}{\kappa})$, where $\sigma_{\text{price}} = S\cdot\sigma_{\text{ret}}$.
- **Data Structures:** Bounded `deque` windows ($O(1)$ append), `RLock`-guarded `OrderManager` state machine (`CREATED→SUBMITTED→OPEN→PARTIALLY_FILLED/FILLED/CANCELLED/REJECTED`), and `set[str]` idempotency keys in `FillProcessor`.
- **Venue Isolation:** `ExchangeAdapter` separates `LocalSimulatorAdapter` from the unimplemented `YubiIntegrationAdapter` stub (no exchange endpoints invented).

## 5. Invariants, Concurrency & Edge Conditions
Verified via 29 Pytest & Hypothesis tests (`tests/`) and 15 stress scenarios:
- `bid < ask` and exact `tick_size` alignment across arbitrary Hypothesis inputs.
- `|position| <= max_position`, notional/gross caps, and kill-switch order blocking.
- Thread-safe `FillProcessor` verified under 8 concurrent threads (16 duplicate deliveries → exactly 1 fill applied).
- Exact `Decimal` reconciliation (`cash + MTM == realized + unrealized - fees`, max error `1.92E-23`).
- Zero look-ahead bias verified via prefix-truncation invariance.
- Targeted stress tests: price jumps, informed sweeps, extreme volatility, liquidity disappearance, rapid imbalance reversal, duplicate fills, partial fills, market shutdown, execution delays, high arrival intensity, and kill-switch recovery.

## 6. Empirical Benchmarks & Performance Metrics
Environment: `macOS-26.5.2-arm64`, Python `3.14.6`, synthetic mixed-regime tape (`1,000` ticks, `seed=42`, `tick=0.01`, `annualization=252`):
- `FIXED_SPREAD`: Net P&L `-$326.45`, Max Drawdown `$1,624.12`, Sharpe `-0.37`, Inv Util `84.28%`.
- `ADAPTIVE_NO_TOXICITY`: Net P&L `$701.88`, Max Drawdown `$98.84`, Sharpe `3.16`, Inv Util `21.06%`.
- `ADVERSARIAL_AGENT`: Net P&L `$577.48`, Max Drawdown `$93.89`, Sharpe `3.19`, Inv Util `20.00%`, Toxicity `Precision=0.671`, `Recall=0.982`.
- **5,000-Event Latency Benchmark**: `1,535.53 events/sec` (`3.26s` total); strategy `p50=25.42 µs`, `p95=27.92 µs`, `p99=31.04 µs`; risk `p50=6.92 µs`, `p95=7.62 µs`, `p99=9.67 µs`; end-to-end step `avg=641.90 µs`, `p99=1,154.89 µs`.

## 7. Trade-Off Analysis & Scalability Limits
- **Trade-offs:** `Decimal` exactness and full per-tick `StepRecord` snapshots prioritize auditability over raw C-speed loops; bounded rolling windows keep memory $O(W)$ per instrument.
- **10× Bottlenecks & Remediation:** At `15,000+ events/sec`, Python `Decimal` instantiation, per-step object allocation, and synchronous logging become bottlenecks. Remediation: convert inner simulation loops to fixed-point `int64` ticks, batch lock acquisitions via ring buffers/async logging, and vectorize/Cythonize L2 matching.

## 8. AI Assistance Audit Log
- **Tools:** Antigravity CLI Coding Assistant.
- **Defect Found & Fixed:** Initial AI-suggested `kappa=1.50` assumed tick-normalized units while `SpreadOptimizer` used price units, producing `$1.27` spreads (`1.21%` fill rate) and breaking partial-fill Scenario 11. Additionally, `RiskManager` re-triggered the kill switch every tick while active and `MarketSimulator` double-counted replaced open orders near `max_position`. Recalibrated `kappa=50.0`, gated kill-switch transitions, and implemented queue-preserving selective quote refresh—validated by all 29 passing tests and 15 stress scenarios.
