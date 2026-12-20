import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

HERE = Path(__file__).parent
ASSETS = HERE / "assets"
FIGS = HERE.parent / "reports" / "figures"

summary = json.loads((ASSETS / "summary.json").read_text())
sub = pd.read_csv(ASSETS / "subgroups.csv")
pitch = pd.read_csv(ASSETS / "product_vs_pitch.csv")
qini = pd.read_csv(ASSETS / "qini.csv")
model = json.loads((ASSETS / "model.json").read_text())

st.set_page_config(page_title="Who Benefits from Commitment Savings?", layout="wide")
st.title("Who benefits from a commitment savings account?")
st.caption("Causal ML on a randomized experiment with 1,777 clients of a Philippine bank "
           "(Ashraf, Karlan & Yin, 2006). Built by Aishwarya Nair.")

tab1, tab2, tab3, tab4 = st.tabs(
    ["Experiment results", "Who benefits", "Targeting simulator", "Client lookup"])

# ---------- Tab 1: Experiment results ----------
with tab1:
    c1, c2, c3 = st.columns(3)
    c1.metric("Clients (offer vs. control)", f"{summary['n']:,}")
    c2.metric("Control group: savings grew >20%", f"{summary['control_rate']:.1%}")
    c3.metric("Effect of the offer", f"+{summary['ate'] * 100:.1f} points",
              help=f"95% CI {summary['ci_low'] * 100:.1f} to {summary['ci_high'] * 100:.1f} points")
    st.subheader("Is it the product or just the pitch?")
    st.dataframe(pitch, hide_index=True)
    st.write("The savings pep talk alone had no significant effect. "
             "The locked account itself drove most of the gain.")
    if (FIGS / "ate.png").exists():
        st.image(str(FIGS / "ate.png"), width=500)

# ---------- Tab 2: Who benefits ----------
with tab2:
    st.subheader("Effect of the offer by group")
    st.dataframe(sub.round(3), hide_index=True)
    if (FIGS / "subgroups.png").exists():
        st.image(str(FIGS / "subgroups.png"), width=600)
    st.caption("The offer helped nearly every group. Differences between groups mostly "
               "have overlapping confidence intervals, so treat them as patterns to test, not proof.")

# ---------- Tab 3: Targeting simulator ----------
with tab3:
    st.subheader("Who should the bank offer the account to?")
    cost = st.slider("Cost per offer (pesos, assumption)", 0, 200, 50, 5)
    value = st.slider("Value to the bank per extra saver (pesos, assumption)", 0, 2000, 500, 50)

    n = summary["n"]
    share = qini["share_targeted"]
    extra = qini["extra_savers"]
    total = extra.iloc[-1]
    chart = pd.DataFrame({
        "Target by model": value * extra - cost * share * n,
        "Target at random": value * share * total - cost * share * n,
    })
    chart.index = share
    chart.index.name = "Share of clients offered"
    st.line_chart(chart)

    best = chart["Target by model"].idxmax()
    st.write(f"Under these assumptions, profit peaks when offering the account to about "
             f"**{best:.0%}** of clients (estimated profit {chart['Target by model'].max():,.0f} pesos).")
    st.caption("The model's targeting edge was not statistically reliable in this sample of "
               f"{n:,} clients, so treat this as an illustration of the approach.")

# ---------- Tab 4: Client lookup ----------
with tab4:
    st.subheader("Predicted benefit for one client")
    prof = dict(model["medians"])   # unlisted features stay at typical values
    a_lo, a_hi = model["ranges"]["age"]
    e_lo, e_hi = model["ranges"]["yearsed"]

    c1, c2 = st.columns(2)
    prof["female"] = c1.radio("Gender", [1, 0], format_func=lambda v: "Woman" if v else "Man")
    prof["age"] = c1.slider("Age", int(a_lo), int(a_hi), int(prof["age"]))
    prof["married"] = c1.radio("Married?", [1, 0], format_func=lambda v: "Yes" if v else "No")
    prof["active"] = c2.radio("Account active?", [1, 0], format_func=lambda v: "Yes" if v else "No")
    prof["yearsed"] = c2.slider("Years of education", int(e_lo), int(e_hi), int(prof["yearsed"]))
    bal = c2.number_input("Starting balance (dataset units)", min_value=0.0,
                          value=float(np.expm1(prof["log_totbal"])), step=100.0)
    prof["log_totbal"] = float(np.log1p(bal))

    def prob(profile, treated):
        x = np.array([profile[f] for f in model["features"]] + [treated], dtype=float)
        z = (x - np.array(model["mean"])) / np.array(model["scale"])
        return 1 / (1 + np.exp(-(model["intercept"] + z @ np.array(model["coef"]))))

    p1, p0 = prob(prof, 1), prob(prof, 0)
    m1, m2, m3 = st.columns(3)
    m1.metric("Chance savings grow >20%, no offer", f"{p0:.0%}")
    m2.metric("With the offer", f"{p1:.0%}")
    m3.metric("Predicted uplift", f"{(p1 - p0) * 100:+.1f} points")
    st.caption("Individual predictions from a small sample are uncertain. "
               "Use them as a ranking, not a guarantee.")