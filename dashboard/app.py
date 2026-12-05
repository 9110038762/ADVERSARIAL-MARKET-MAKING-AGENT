"""Interactive Quantitative Trading Terminal (Streamlit + Plotly)."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import sys

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.analytics.reporting import compare_strategies, comparison_dataframe
from src.simulation.market_generator import generate_synthetic_market, load_market_csv
from src.simulation.simulator import MarketSimulator
from src.strategy.market_maker import StrategyMode
from src.utils.validation import load_yaml_config, to_decimal


st.set_page_config(
    page_title="Yubi Adversarial Market-Making Terminal",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Dark trading terminal theme overrides
st.markdown(
    """
    <style>
    .stApp { background-color: #0b0f17; color: #e2e8f0; }
    .sim-badge {
        display: inline-block;
        padding: 4px 10px;
        border-radius: 4px;
        background-color: #7c2d12;
        color: #fed7aa;
        font-weight: 700;
        font-size: 12px;
        letter-spacing: 0.06em;
        border: 1px solid #ea580c;
    }
    .status-pill-ok {
        padding: 3px 8px; border-radius: 4px; background: #064e3b; color: #6ee7b7; font-weight: 600;
    }
    .status-pill-warn {
        padding: 3px 8px; border-radius: 4px; background: #78350f; color: #fcd34d; font-weight: 600;
    }
    .status-pill-crit {
        padding: 3px 8px; border-radius: 4px; background: #7f1d1d; color: #fca5a5; font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def run_terminal_simulation(
    scenario: str,
    seed: int,
    num_steps: int,
    strategy_name: str,
    use_sample_csv: bool,
):
    settings = load_yaml_config(ROOT_DIR / "config" / "settings.yaml")
    risk_cfg = load_yaml_config(ROOT_DIR / "config" / "risk_limits.yaml")
    tick_size = to_decimal(settings["instrument"]["tick_size"], "tick_size")
    csv_path = ROOT_DIR / "data" / "sample_market_data.csv"

    if use_sample_csv and csv_path.exists():
        steps = load_market_csv(csv_path, tick_size=tick_size)
    else:
        steps = generate_synthetic_market(
            num_steps=num_steps,
            seed=seed,
            symbol=str(settings["instrument"]["symbol"]),
            initial_price=to_decimal(settings["simulation"]["initial_mid_price"], "initial_mid_price"),
            tick_size=tick_size,
            scenario=scenario,
        )

    mode = StrategyMode(strategy_name)
    sim = MarketSimulator(settings=settings, risk_config=risk_cfg, seed_override=seed)
    primary = sim.run(steps, strategy_mode=mode, scenario_name=scenario)
    comparison = compare_strategies(settings, risk_cfg, steps, scenario_name=scenario, seed=seed)

    scenario_rows = []
    for sc_name in ["normal", "trending_up", "high_volatility", "informed_buyers", "informed_sellers", "liquidity_shortage"]:
        sc_steps = generate_synthetic_market(num_steps=200, seed=seed, scenario=sc_name)
        sc_res = MarketSimulator(settings=settings, risk_config=risk_cfg, seed_override=seed).run(
            sc_steps, strategy_mode=mode, scenario_name=sc_name
        )
        scenario_rows.append(
            {
                "scenario": sc_name,
                "net_pnl": round(sc_res.metrics.net_pnl, 2),
                "max_drawdown": round(sc_res.metrics.max_drawdown, 2),
                "sharpe_ratio": round(sc_res.metrics.sharpe_ratio, 2),
                "fill_rate": round(sc_res.metrics.fill_rate, 3),
                "adverse_cost": round(sc_res.metrics.adverse_selection_cost, 2),
            }
        )
    scenario_df = pd.DataFrame(scenario_rows)
    return primary, comparison, scenario_df, settings, risk_cfg


def main() -> None:
    st.markdown(
        '<span class="sim-badge">SIMULATED DATA — DETERMINISTIC LOCAL MARKET SIMULATOR</span>',
        unsafe_allow_html=True,
    )
    st.title("Yubi Adversarial Market-Making Agent Terminal")

    with st.sidebar:
        st.header("Simulation Controls")
        use_sample_csv = st.checkbox("Use data/sample_market_data.csv", value=True)
        scenario = st.selectbox(
            "Synthetic Market Scenario",
            [
                "mixed_realistic",
                "normal",
                "trending_up",
                "trending_down",
                "mean_reverting",
                "high_volatility",
                "sudden_jump_up",
                "sudden_jump_down",
                "liquidity_shortage",
                "informed_buyers",
                "informed_sellers",
                "market_shutdown",
            ],
            disabled=use_sample_csv,
        )
        strategy_name = st.selectbox(
            "Active Strategy Mode",
            [
                StrategyMode.ADVERSARIAL_AGENT.value,
                StrategyMode.ADAPTIVE_NO_TOXICITY.value,
                StrategyMode.FIXED_SPREAD.value,
            ],
        )
        seed = st.number_input("Random Seed", min_value=1, max_value=99999, value=42, step=1)
        num_steps = st.slider("Simulation Steps", min_value=150, max_value=2000, value=1000, step=50)

    primary, comparison, scenario_df, settings, risk_cfg = run_terminal_simulation(
        scenario=scenario,
        seed=int(seed),
        num_steps=int(num_steps),
        strategy_name=strategy_name,
        use_sample_csv=use_sample_csv,
    )

    df = pd.DataFrame([asdict(s) for s in primary.steps])
    if df.empty:
        st.error("No simulation steps produced.")
        return

    step_idx = st.slider(
        "Replay Tick Cursor (Inspect Point-in-Time State)",
        min_value=1,
        max_value=len(df),
        value=len(df),
    )
    cur = df.iloc[step_idx - 1]
    sub_df = df.iloc[:step_idx]

    # A. OVERVIEW
    st.subheader("A. Overview")
    c1, c2, c3, c4, c5, c6, c7, c8, c9 = st.columns(9)
    c1.metric("Mid Price", f"${cur['mid_price']:.2f}")
    c2.metric("Best Bid", f"${cur['best_bid']:.2f}")
    c3.metric("Best Ask", f"${cur['best_ask']:.2f}")
    c4.metric("Mkt Spread", f"${cur['market_spread']:.2f}")
    c5.metric("Fair Value", f"${cur['fair_value']:.2f}")
    c6.metric("Inventory", f"{cur['position']:.0f}")
    c7.metric("Net P&L", f"${cur['net_pnl']:.2f}")
    c8.metric("Toxicity", f"{cur['toxicity_score']:.1f} ({cur['toxicity_level']})")
    risk_status = "KILL-SWITCH" if cur["kill_switch_active"] else "NORMAL"
    c9.metric("Risk Status", risk_status)

    tab_mkt, tab_strat, tab_risk, tab_tox, tab_bt, tab_log = st.tabs(
        [
            "B. Market Analysis",
            "C. Strategy Monitor",
            "D. Risk Management",
            "E. Toxicity Monitor",
            "F. Backtesting",
            "G. Event Log",
        ]
    )

    # B. MARKET ANALYSIS
    with tab_mkt:
        st.markdown(f"**Detected Regime at Tick {int(cur['sequence_id'])}:** `{cur['market_regime']}` (Ground-truth tag: `{cur['regime_label']}`)")
        fig_mkt = make_subplots(
            rows=4,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.05,
            row_heights=[0.42, 0.20, 0.19, 0.19],
            subplot_titles=("Mid Price, Fair Value & Quoted Bid/Ask", "Bid-Ask Spread ($)", "Order-Book & Trade Flow Imbalance", "Rolling Volatility"),
        )
        fig_mkt.add_trace(go.Scatter(x=sub_df["sequence_id"], y=sub_df["mid_price"], name="Mid Price", line=dict(color="#38bdf8")), row=1, col=1)
        fig_mkt.add_trace(go.Scatter(x=sub_df["sequence_id"], y=sub_df["fair_value"], name="Fair Value", line=dict(color="#facc15", dash="dot")), row=1, col=1)
        fig_mkt.add_trace(go.Scatter(x=sub_df["sequence_id"], y=sub_df["quoted_bid"], name="Agent Bid", line=dict(color="#34d399", width=1)), row=1, col=1)
        fig_mkt.add_trace(go.Scatter(x=sub_df["sequence_id"], y=sub_df["quoted_ask"], name="Agent Ask", line=dict(color="#f87171", width=1)), row=1, col=1)

        fig_mkt.add_trace(go.Scatter(x=sub_df["sequence_id"], y=sub_df["market_spread"], name="Market Spread", line=dict(color="#94a3b8")), row=2, col=1)
        fig_mkt.add_trace(go.Scatter(x=sub_df["sequence_id"], y=sub_df["order_book_imbalance"], name="Book Imbalance", line=dict(color="#a78bfa")), row=3, col=1)
        fig_mkt.add_trace(go.Scatter(x=sub_df["sequence_id"], y=sub_df["trade_flow_imbalance"], name="Trade Flow Imbalance", line=dict(color="#fb923c")), row=3, col=1)
        fig_mkt.add_trace(go.Scatter(x=sub_df["sequence_id"], y=sub_df["rolling_volatility"], name="Rolling Volatility", line=dict(color="#f472b6")), row=4, col=1)
        fig_mkt.update_layout(template="plotly_dark", height=760, margin=dict(l=20, r=20, t=40, b=20))
        st.plotly_chart(fig_mkt, width="stretch")

    # C. STRATEGY MONITOR
    with tab_strat:
        s1, s2, s3, s4, s5, s6 = st.columns(6)
        s1.metric("Suggested Bid", f"${cur['quoted_bid']:.2f}" if pd.notna(cur["quoted_bid"]) else "PAUSED")
        s2.metric("Suggested Ask", f"${cur['quoted_ask']:.2f}" if pd.notna(cur["quoted_ask"]) else "PAUSED")
        s3.metric("Bid Qty", f"{cur['quoted_bid_qty']:.0f}")
        s4.metric("Ask Qty", f"{cur['quoted_ask_qty']:.0f}")
        s5.metric("Reservation Price", f"${cur['reservation_price']:.4f}")
        s6.metric("Dynamic Spread", f"${cur['dynamic_spread']:.2f}")
        st.info(f"**Strategy Explanation:** {cur['strategy_explanation']}")

        fig_sp = go.Figure()
        fig_sp.add_trace(go.Scatter(x=sub_df["sequence_id"], y=sub_df["dynamic_spread"], name="Agent Dynamic Spread", line=dict(color="#22d3ee")))
        fig_sp.add_trace(go.Scatter(x=sub_df["sequence_id"], y=sub_df["market_spread"], name="Market Touch Spread", line=dict(color="#94a3b8", dash="dot")))
        fig_sp.update_layout(template="plotly_dark", title="Dynamic Spread Adaptation Over Time", height=360)
        st.plotly_chart(fig_sp, width="stretch")

    # D. RISK MANAGEMENT
    with tab_risk:
        r1, r2, r3, r4, r5, r6 = st.columns(6)
        r1.metric("Utilization", f"{cur['utilization'] * 100:.1f}%")
        r2.metric("Gross Exposure", f"${cur['gross_exposure']:.2f}")
        r3.metric("Net Exposure", f"${cur['net_exposure']:.2f}")
        r4.metric("Max Loss Limit", f"${risk_cfg['limits']['max_daily_loss']}")
        r5.metric("Current Drawdown", f"${cur['drawdown']:.2f}")
        r6.metric("Risk Incidents", f"{primary.metrics.risk_incidents}")

        fig_inv = make_subplots(rows=2, cols=1, shared_xaxes=True, subplot_titles=("Inventory Trajectory", "Net P&L & Drawdown"))
        fig_inv.add_trace(go.Scatter(x=sub_df["sequence_id"], y=sub_df["position"], name="Position", line=dict(color="#38bdf8")), row=1, col=1)
        fig_inv.add_hline(y=float(risk_cfg["limits"]["max_position"]), line_dash="dash", line_color="#ef4444", row=1, col=1)
        fig_inv.add_hline(y=-float(risk_cfg["limits"]["max_position"]), line_dash="dash", line_color="#ef4444", row=1, col=1)
        fig_inv.add_trace(go.Scatter(x=sub_df["sequence_id"], y=sub_df["net_pnl"], name="Net P&L", line=dict(color="#34d399")), row=2, col=1)
        fig_inv.add_trace(go.Scatter(x=sub_df["sequence_id"], y=-sub_df["drawdown"], name="-Drawdown", line=dict(color="#f87171")), row=2, col=1)
        fig_inv.update_layout(template="plotly_dark", height=520)
        st.plotly_chart(fig_inv, width="stretch")

    # E. TOXICITY MONITOR
    with tab_tox:
        t1, t2, t3, t4 = st.columns(4)
        t1.metric("Toxicity Score", f"{cur['toxicity_score']:.1f} / 100")
        t2.metric("Classification", cur["toxicity_level"])
        t3.metric("Adverse Selection Cost", f"${primary.metrics.adverse_selection_cost:.2f}")
        t4.metric("TP / FP / FN", f"{primary.toxicity_confusion['tp']} / {primary.toxicity_confusion['fp']} / {primary.toxicity_confusion['fn']}")
        st.warning(f"**Recommended Protective Action:** {cur['recommended_action']}")

        col_t1, col_t2 = st.columns([2, 1])
        with col_t1:
            fig_tox = go.Figure()
            fig_tox.add_trace(go.Scatter(x=sub_df["sequence_id"], y=sub_df["toxicity_score"], name="Toxicity Score (0-100)", fill="tozeroy", line=dict(color="#f59e0b")))
            fig_tox.add_hline(y=25, line_dash="dot", line_color="#facc15", annotation_text="MODERATE (25)")
            fig_tox.add_hline(y=50, line_dash="dot", line_color="#fb923c", annotation_text="HIGH (50)")
            fig_tox.add_hline(y=75, line_dash="dot", line_color="#ef4444", annotation_text="CRITICAL (75)")
            fig_tox.update_layout(template="plotly_dark", title="Composite Toxicity Score Timeline", yaxis=dict(range=[0, 100]), height=360)
            st.plotly_chart(fig_tox, width="stretch")
        with col_t2:
            comps = cur.get("toxicity_components") or {}
            if isinstance(comps, dict) and comps:
                comp_df = pd.DataFrame({"indicator": list(comps.keys()), "value": list(comps.values())})
                fig_comp = go.Figure(go.Bar(x=comp_df["value"], y=comp_df["indicator"], orientation="h", marker_color="#fb923c"))
                fig_comp.update_layout(template="plotly_dark", title="Contributing Indicators [0-1]", xaxis=dict(range=[0, 1]), height=360)
                st.plotly_chart(fig_comp, width="stretch")

        st.markdown("**Recent Adverse-Selection Events**")
        if primary.adverse_selection_events:
            adv_df = pd.DataFrame([asdict(e) for e in primary.adverse_selection_events[-25:]])
            st.dataframe(adv_df, width="stretch")
        else:
            st.write("No significant post-fill adverse selection events detected.")

    # F. BACKTESTING
    with tab_bt:
        st.markdown("**Strategy Comparison (Identical Seeded Tape)**")
        comp_df = comparison_dataframe(comparison)
        st.dataframe(comp_df, width="stretch")

        fig_bt = go.Figure()
        for mode, res in comparison.items():
            eq = [float(p.net_pnl) for p in res.pnl_history]
            seqs = [p.sequence_id for p in res.pnl_history]
            fig_bt.add_trace(go.Scatter(x=seqs, y=eq, name=mode.value))
        fig_bt.update_layout(template="plotly_dark", title="Strategy Equity Curves (Identical Seeded Tape)", xaxis_title="Sequence ID", yaxis_title="Net P&L ($)", height=400)
        st.plotly_chart(fig_bt, width="stretch")

        st.markdown("**Market Scenario Comparisons**")
        st.dataframe(scenario_df, width="stretch")

    # G. EVENT LOG
    with tab_log:
        events_df = pd.DataFrame([asdict(e) for e in primary.execution_events])
        if events_df.empty:
            st.write("No execution events recorded.")
        else:
            filter_types = st.multiselect(
                "Filter Event Types",
                options=sorted(events_df["event_type"].unique().tolist()),
                default=sorted(events_df["event_type"].unique().tolist()),
            )
            filtered = events_df[events_df["event_type"].isin(filter_types)].tail(250)
            st.dataframe(filtered, width="stretch")


if __name__ == "__main__":
    main()
