"""Streamlit digital twin for convective drying of a rice grain.

Core: parametric hybrid PI-DeepONet (analytic reference + learned correction), trained data-free.
Optional: finite element reference solution of the same equations for comparison.
Run locally:  streamlit run app.py
"""
import io
import os
import sys
import time

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "twin"))
MODEL_DIR = os.path.join(ROOT, "model")
MODEL_TAG = "T1200_hybrid_twin8"
T_OUT = np.linspace(0.0, 1200.0, 49)          # output times (every 25 s)

st.set_page_config(page_title="Rice grain drying digital twin", page_icon="🌾", layout="wide")


# ------------------------------------------------------------------ model (loaded once per server)
@st.cache_resource(show_spinner="Loading the trained PI-DeepONet ...")
def load_model():
    import prediction as tw
    tw.load(MODEL_DIR, tag=MODEL_TAG)
    tw.predict(3.0, 1.2, 333.15, 2.0, 0.1, M0=0.415, times=T_OUT)   # JIT warm-up (same shapes as the app)
    return tw


tw = load_model()
R = tw.PARAM_RANGES


# ------------------------------------------------------------------ helpers
def db_to_wb(m):
    return 100.0 * m / (1.0 + m)


def wb_to_db(w_pct):
    w = w_pct / 100.0
    return w / (1.0 - w)


def grf_sensors(mean, std, length, seed):
    """Gaussian random field at the 81 sensors, standardised: exact mean and standard deviation."""
    xy = tw.SENSOR_XY
    K = np.exp(-0.5 * ((xy[:, None] - xy[None]) ** 2).sum(-1) / length ** 2) + 1e-6 * np.eye(len(xy))
    q = np.linalg.cholesky(K) @ np.random.RandomState(seed).randn(len(xy))
    return mean + std * (q - q.mean()) / (q.std() + 1e-12)


@st.cache_data(show_spinner=False, max_entries=64)
def run_twin(a, b, Tg, v, RH, m0):
    t0 = time.perf_counter()
    out = tw.predict(a, b, Tg, v, RH, M0=np.asarray(m0), times=T_OUT)
    out["query_s"] = time.perf_counter() - t0
    return out


@st.cache_data(show_spinner=False, max_entries=16)
def run_fem(a, b, Tg, v, RH, m0):
    import reference as ref
    t0 = time.perf_counter()
    out = ref.solve(a, b, Tg, v, RH, M0=np.asarray(m0), times=T_OUT)
    out["query_s"] = time.perf_counter() - t0
    return out


def time_to_target(t, m_mean, target):
    below = np.nonzero(m_mean <= target)[0]
    if len(below) == 0:
        return None
    k = below[0]
    if k == 0:
        return 0.0
    t1, t2, m1, m2 = t[k - 1], t[k], m_mean[k - 1], m_mean[k]
    return float(t1 + (m1 - target) * (t2 - t1) / (m1 - m2))


def max_gradient(pts_mm, tri, f):
    """Largest |grad f| over the triangles (f per node, gradient per mm)."""
    x, y = pts_mm[tri, 0], pts_mm[tri, 1]
    z = f[tri]
    det = (x[:, 1] - x[:, 0]) * (y[:, 2] - y[:, 0]) - (x[:, 2] - x[:, 0]) * (y[:, 1] - y[:, 0])
    ok = np.abs(det) > 1e-14
    gx = ((z[:, 1] - z[:, 0]) * (y[:, 2] - y[:, 0]) - (z[:, 2] - z[:, 0]) * (y[:, 1] - y[:, 0]))[ok] / det[ok]
    gy = ((z[:, 2] - z[:, 0]) * (x[:, 1] - x[:, 0]) - (z[:, 1] - z[:, 0]) * (x[:, 2] - x[:, 0]))[ok] / det[ok]
    return float(np.sqrt(gx ** 2 + gy ** 2).max())


def field_figure(pts, tri, panels, suptitle=None):
    """panels: list of (values, label, cmap, vmin, vmax)."""
    tr = mtri.Triangulation(pts[:, 0], pts[:, 1], tri)
    fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 2.9), constrained_layout=True, squeeze=False)
    for ax, (vals, lab, cmap, lo, hi) in zip(axes[0], panels):
        im = ax.tripcolor(tr, vals, shading="gouraud", cmap=cmap, vmin=lo, vmax=hi)
        ax.set_aspect("equal")
        ax.set_xlabel("x (mm)")
        ax.set_ylabel("y (mm)")
        fig.colorbar(im, ax=ax, label=lab, shrink=0.9)
    if suptitle:
        fig.suptitle(suptitle, fontsize=11)
    return fig


def show(fig):
    st.pyplot(fig)
    plt.close(fig)


def axis_profiles(res, k, a_mm, b_mm, n=161):
    tr = mtri.Triangulation(res["pts_mm"][:, 0], res["pts_mm"][:, 1], res["tri"])
    s = np.linspace(-0.995, 0.995, n)
    out = {}
    for name, xs, ys in (("major", s * a_mm, 0 * s), ("minor", 0 * s, s * b_mm)):
        out[name] = {q: np.asarray(mtri.LinearTriInterpolator(tr, res[q][k])(xs, ys)) for q in ("T", "M")}
        out[name]["s"] = s
    return out


# ------------------------------------------------------------------ sidebar: inputs
st.sidebar.title("🌾 Inputs")
st.sidebar.caption("All sliders are limited to the range the model was trained on.")

st.sidebar.subheader("Grain (elliptical cross-section)")
a = st.sidebar.slider("Semi-major axis a (mm)", R["a_mm"][0], R["a_mm"][1], 3.00, 0.01,
                      help="Half the grain length. 2a = 5.0-7.5 mm covers short to long-grain rice.")
b_hi = min(R["b_mm"][1], a - 0.01)
b = st.sidebar.slider("Semi-minor axis b (mm)", R["b_mm"][0], b_hi, min(1.20, b_hi), 0.01,
                      help="Half the grain width; must be smaller than a.")

st.sidebar.subheader("Drying air")
Tg_C = st.sidebar.slider("Air temperature (°C)", R["T_gas_K"][0] - 273.15, R["T_gas_K"][1] - 273.15, 60.0, 0.5)
v = st.sidebar.slider("Air velocity (m/s)", R["v_gas"][0], R["v_gas"][1], 2.0, 0.05)
RH_pct = st.sidebar.slider("Relative humidity of the drying air (%)", 100 * R["RH"][0], 100 * R["RH"][1], 10.0, 0.5)

st.sidebar.subheader("Initial moisture")
m_mean = st.sidebar.slider("Mean initial moisture (kg/kg dry basis)", R["M0_mean"][0], R["M0_mean"][1], 0.415, 0.005, format="%.3f",
                           help="0.25-0.45 d.b. is about 20-31 % wet basis (freshly harvested paddy).")
st.sidebar.caption(f"= {db_to_wb(m_mean):.1f} % wet basis")
field_kind = st.sidebar.radio("Spatial distribution", ["Uniform", "Random field (GRF)", "Upload 81 sensor values"],
                              help="The network reads the initial field at 81 fixed sensors inside the grain.")
upload_msg = None
if field_kind == "Uniform":
    m0 = np.full(len(tw.SENSOR_XY), m_mean)
elif field_kind == "Random field (GRF)":
    std = st.sidebar.slider("Standard deviation", 0.0, float(tw.SIG_M0), float(tw.SIG_M0), 0.001)
    ell = st.sidebar.slider("Correlation length (in x/a, y/b)", 0.25, 1.0, 0.45, 0.05,
                            help="Small: many small wet and dry patches. Large: one smooth gradient.")
    seed = st.sidebar.number_input("Random seed", 0, 99999, 7, 1)
    m0 = grf_sensors(m_mean, std, ell, int(seed))
else:
    tmpl = pd.DataFrame({"x_over_a": tw.SENSOR_XY[:, 0], "y_over_b": tw.SENSOR_XY[:, 1],
                         "M0_db": np.full(len(tw.SENSOR_XY), m_mean)})
    st.sidebar.download_button("Download sensor template (CSV)", tmpl.to_csv(index=False), "sensor_template.csv")
    up = st.sidebar.file_uploader("CSV with a column M0_db (81 rows, template order)", type="csv")
    m0 = np.full(len(tw.SENSOR_XY), m_mean)
    if up is not None:
        try:
            vals = pd.read_csv(up)["M0_db"].to_numpy(float)
            if len(vals) != len(tw.SENSOR_XY):
                upload_msg = f"Expected {len(tw.SENSOR_XY)} values, got {len(vals)}; using a uniform field."
            else:
                m0 = vals
        except Exception as e:                                   # noqa: BLE001
            upload_msg = f"Could not read the file ({e}); using a uniform field."
m0 = np.asarray(m0, float)

st.sidebar.subheader("Storage target")
target_wb = st.sidebar.slider("Safe storage moisture (% wet basis)", 10.0, 20.0, 14.0, 0.5)
target_db = wb_to_db(target_wb)

Tg = Tg_C + 273.15
RH = RH_pct / 100.0

# ------------------------------------------------------------------ input checks
warnings = []
if upload_msg:
    warnings.append(upload_msg)
dev = m0 - m0.mean()
if abs(m0.mean() - m_mean) > 0.005 and field_kind == "Upload 81 sensor values":
    warnings.append(f"The uploaded field has mean {m0.mean():.3f}; the twin uses this mean, not the slider value.")
if not (R["M0_mean"][0] - 1e-3 <= m0.mean() <= R["M0_mean"][1] + 1e-3):
    warnings.append(f"Mean initial moisture {m0.mean():.3f} is outside the trained range "
                    f"{R['M0_mean'][0]}-{R['M0_mean'][1]}: results are extrapolated.")
if dev.std() > 1.1 * tw.SIG_M0:
    warnings.append(f"The field varies more (std {dev.std():.3f}) than the trained fields (std up to {tw.SIG_M0}): "
                    "results are extrapolated.")
meq = float(tw.meq_of(Tg, RH))
if m0.min() <= meq + 0.01:
    warnings.append("Part of the initial field is at or below the equilibrium moisture of this air; it is clipped.")

# ------------------------------------------------------------------ prediction
res = run_twin(round(a, 4), round(b, 4), round(Tg, 3), round(v, 4), round(RH, 5), tuple(np.round(m0, 6)))
t = res["times"]
Mm, Tm = res["M_mean"], res["T_mean"]
M0bar, Me = float(Mm[0]), res["M_e"]
removed = 100 * (Mm[0] - Mm[-1]) / (Mm[0] - Me)
t_tar = time_to_target(t, Mm, target_db)
w = res["node_w"]
wet_frac_end = 100 * float(w @ (res["M"][-1] > target_db))
grad_end = max_gradient(res["pts_mm"], res["tri"], res["M"][-1])

# ------------------------------------------------------------------ header
st.title("Digital twin of rice-grain drying")
st.markdown(
    "Internal **temperature** and **moisture** of a rice kernel during convective drying, predicted by a "
    "physics-informed DeepONet trained only on the governing heat and mass transfer equations "
    "(no simulation data). Change the grain, the drying air or the initial moisture on the left: "
    f"one prediction of the full fields takes about **{1000 * res['query_s']:.0f} ms**.")
for m in warnings:
    st.warning(m)

c = st.columns(3)
c[0].metric(f"Mean moisture at 20 min ({db_to_wb(Mm[-1]):.1f} % w.b.)", f"{Mm[-1]:.3f} kg/kg d.b.")
c[1].metric("Removable moisture removed", f"{removed:.1f} %",
            help="Share of the moisture above the equilibrium value M_e that has left the grain.")
c[2].metric(f"Time until mean reaches {target_wb:g} % w.b.",
            "> 20 min (not reached)" if t_tar is None else f"{t_tar / 60:.1f} min")
c = st.columns(3)
c[0].metric(f"Area still wetter than {target_wb:g} % w.b.", f"{wet_frac_end:.0f} % of cross-section",
            help="At 20 min. Share of the cross-section whose local moisture is above the storage target "
                 "(a wet-core indicator: mould growth depends on the local, not the mean, moisture).")
c[1].metric("Mean grain temperature at 20 min", f"{Tm[-1] - 273.15:.1f} °C (air {Tg_C:.1f} °C)")
c[2].metric("Steepest moisture gradient at 20 min", f"{grad_end:.2f} kg/kg per mm",
            help="Largest |grad M|; steep gradients drive shrinkage stresses and fissuring.")
st.caption(f"Equilibrium moisture of this air M_e = {Me:.3f} d.b. ({db_to_wb(Me):.1f} % w.b.) · heat transfer "
           f"coefficient h = {res['h']:.1f} W/m²K · grain {2 * a:.2f} × {2 * b:.2f} mm")

tabs = st.tabs(["Drying curves", "Internal fields", "Axis profiles", "Initial moisture", "Check against FEM",
                "About the model"])

# ------------------------------------------------------------------ tab: curves
with tabs[0]:
    rate = -np.gradient(Mm, t) * 60.0
    fig = make_subplots(rows=1, cols=3, subplot_titles=("Mean moisture (kg/kg d.b.)", "Mean temperature (°C)",
                                                        "Drying rate (kg/kg d.b. per min)"))
    fig.add_trace(go.Scatter(x=t / 60, y=Mm, name="moisture", line=dict(width=3, color="#1F6F78")), 1, 1)
    fig.add_hline(y=Me, line_dash="dot", line_color="gray", annotation_text="M_e", row=1, col=1)
    fig.add_hline(y=target_db, line_dash="dash", line_color="#A23B2A", annotation_text="target", row=1, col=1)
    fig.add_trace(go.Scatter(x=t / 60, y=Tm - 273.15, name="temperature", line=dict(width=3, color="#C26A1B")), 1, 2)
    fig.add_hline(y=Tg_C, line_dash="dot", line_color="gray", annotation_text="air", row=1, col=2)
    fig.add_trace(go.Scatter(x=t[1:] / 60, y=rate[1:], name="rate", line=dict(width=3, color="#5B4E9B")), 1, 3)
    fig.update_yaxes(type="log", row=1, col=3)
    fig.update_xaxes(title_text="time (min)")
    fig.update_layout(height=380, showlegend=False, margin=dict(t=40, b=10))
    st.plotly_chart(fig, width="stretch")
    df = pd.DataFrame({"time_s": t, "M_mean_db": Mm, "M_mean_wb_pct": db_to_wb(Mm), "T_mean_K": Tm,
                       "drying_rate_db_per_min": rate})
    st.download_button("Download drying curves (CSV)", df.to_csv(index=False), "drying_curves.csv")

# ------------------------------------------------------------------ tab: fields
with tabs[1]:
    ts = st.select_slider("Time (s)", options=[int(x) for x in t], value=600)
    k = int(np.argmin(np.abs(t - ts)))
    pts, tri = res["pts_mm"], res["tri"]
    show(field_figure(pts, tri, [(res["T"][k] - 273.15, "T (°C)", "inferno", None, None),
                                      (res["M"][k], "M (kg/kg d.b.)", "viridis", None, None)]))
    st.caption(f"t = {t[k]:.0f} s · T {res['T'][k].min() - 273.15:.2f}-{res['T'][k].max() - 273.15:.2f} °C · "
               f"M {res['M'][k].min():.3f}-{res['M'][k].max():.3f} d.b. · max |grad M| "
               f"{max_gradient(pts, tri, res['M'][k]):.2f} per mm")
    buf = io.BytesIO()
    np.savez_compressed(buf, times_s=t, pts_mm=pts, tri=tri, T_K=res["T"], M_db=res["M"])
    st.download_button("Download all fields (NPZ)", buf.getvalue(), "fields.npz")

# ------------------------------------------------------------------ tab: profiles
with tabs[2]:
    tp = st.select_slider("Time (s) ", options=[int(x) for x in t], value=1200)
    k = int(np.argmin(np.abs(t - tp)))
    pr = axis_profiles(res, k, a, b)
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Moisture (kg/kg d.b.)", "Temperature (°C)"))
    for name, dash in (("major", "solid"), ("minor", "dash")):
        lab = "major axis (x/a)" if name == "major" else "minor axis (y/b)"
        fig.add_trace(go.Scatter(x=pr[name]["s"], y=pr[name]["M"], name=lab, line=dict(dash=dash, color="#1F6F78")), 1, 1)
        fig.add_trace(go.Scatter(x=pr[name]["s"], y=pr[name]["T"] - 273.15, name=lab, showlegend=False,
                                 line=dict(dash=dash, color="#C26A1B")), 1, 2)
    fig.update_xaxes(title_text="normalised position (centre = 0, wall = ±1)")
    fig.update_layout(height=380, margin=dict(t=40, b=10), legend=dict(orientation="h", y=-0.25))
    st.plotly_chart(fig, width="stretch")

# ------------------------------------------------------------------ tab: initial field
with tabs[3]:
    fig = field_figure(res["pts_mm"], res["tri"], [(res["M"][0], "initial M (kg/kg d.b.)", "viridis", None, None)])
    ax = fig.axes[0]
    ax.plot(tw.SENSOR_XY[:, 0] * a, tw.SENSOR_XY[:, 1] * b, ".", color="white", ms=3)
    show(fig)
    st.caption(f"Mean {m0.mean():.3f}, min {m0.min():.3f}, max {m0.max():.3f} kg/kg d.b. White dots: the 81 "
               "sensors whose values the network reads; the field between them is a smooth interpolation.")

# ------------------------------------------------------------------ tab: FEM check
with tabs[4]:
    st.markdown("Solve the same equations with the finite element reference (P1 elements, backward Euler) and "
                "compare. This takes a few seconds to a minute on the shared server.")
    if st.button("Run FEM for the current inputs"):
        with st.spinner("Solving with FEM ..."):
            fem = run_fem(round(a, 4), round(b, 4), round(Tg, 3), round(v, 4), round(RH, 5), tuple(np.round(m0, 6)))
        wn = fem["node_w"]
        eT = np.sqrt(((res["T"] - fem["T"]) ** 2) @ wn) / (Tg - tw.T0) * 100
        eM = np.sqrt(((res["M"] - fem["M"]) ** 2) @ wn) / (M0bar - Me) * 100
        cc = st.columns(4)
        cc[0].metric("T error at 20 min (% of heating range)", f"{eT[-1]:.2f} %")
        cc[1].metric("M error at 20 min (% of drying range)", f"{eM[-1]:.2f} %")
        cc[2].metric("FEM time", f"{fem['query_s']:.1f} s")
        cc[3].metric(f"Twin time ({fem['query_s'] / res['query_s']:.0f}× faster)", f"{1000 * res['query_s']:.0f} ms")
        fig = make_subplots(rows=1, cols=3, subplot_titles=("Mean moisture (d.b.)", "Mean temperature (°C)",
                                                            "Error over time (%)"))
        fig.add_trace(go.Scatter(x=t / 60, y=Mm, name="PI-DeepONet", line=dict(color="#1F6F78", width=3)), 1, 1)
        fig.add_trace(go.Scatter(x=t[::2] / 60, y=fem["M_mean"][::2], name="FEM", mode="markers",
                                 marker=dict(color="#A23B2A", symbol="circle-open", size=8)), 1, 1)
        fig.add_trace(go.Scatter(x=t / 60, y=Tm - 273.15, showlegend=False, line=dict(color="#1F6F78", width=3)), 1, 2)
        fig.add_trace(go.Scatter(x=t[::2] / 60, y=fem["T_mean"][::2] - 273.15, showlegend=False, mode="markers",
                                 marker=dict(color="#A23B2A", symbol="circle-open", size=8)), 1, 2)
        fig.add_trace(go.Scatter(x=t[1:] / 60, y=eT[1:], name="T error", line=dict(color="#C26A1B")), 1, 3)
        fig.add_trace(go.Scatter(x=t[1:] / 60, y=eM[1:], name="M error", line=dict(color="#5B4E9B")), 1, 3)
        fig.update_xaxes(title_text="time (min)")
        fig.update_layout(height=380, margin=dict(t=40, b=10), legend=dict(orientation="h", y=-0.25))
        st.plotly_chart(fig, width="stretch")
        dM = np.abs(res["M"][-1] - fem["M"][-1])
        show(field_figure(res["pts_mm"], res["tri"], [
            (res["M"][-1], "M twin", "viridis", fem["M"][-1].min(), fem["M"][-1].max()),
            (fem["M"][-1], "M FEM", "viridis", fem["M"][-1].min(), fem["M"][-1].max()),
            (dM, "|ΔM|", "magma", 0, None)], suptitle="Moisture at 20 min"))

# ------------------------------------------------------------------ tab: about
with tabs[5]:
    st.markdown(f"""
**Model.** Hybrid physics-informed DeepONet (Das, Changdar, Mukhopadhyay and De). For each input the closures
(heat and mass transfer coefficients, equilibrium moisture) and an analytic reference (moisture boundary layer in a
temperature-dependent diffusion clock, coupled to a lumped energy balance) are computed; a DeepONet with
{tw.META['N_PARAMS']:,} weights adds a correction trained only on the residuals of the coupled heat and moisture
equations. The initial condition is satisfied exactly.

**Inputs (trained ranges).** a {R['a_mm'][0]}-{R['a_mm'][1]} mm · b {R['b_mm'][0]}-{R['b_mm'][1]} mm ·
air {R['T_gas_K'][0] - 273.15:.0f}-{R['T_gas_K'][1] - 273.15:.0f} °C · {R['v_gas'][0]}-{R['v_gas'][1]} m/s ·
RH {100 * R['RH'][0]:.0f}-{100 * R['RH'][1]:.0f} % · mean initial moisture {R['M0_mean'][0]}-{R['M0_mean'][1]} d.b.
with spatial fluctuations up to a standard deviation of {tw.SIG_M0}. Drying time 0-{tw.T_END / 60:.0f} min.

**Accuracy.** Against FEM on validation cases inside the box: temperature within about 0.3 % of the heating range,
moisture within about 3 % of the drying range at 20 min. Errors are larger near the corners of the box
(small grains with hot, dry air; cool air; humid air). Use the *Check against FEM* tab for any input.

**Limits.** Two-dimensional cross-section, constant drying conditions, uniform initial temperature
{tw.T0 - 273.15:.0f} °C, no shrinkage; material properties and closures follow Liu et al. (2026) and have not been
validated experimentally here. Indicators such as the wet-area share and the moisture gradient are model outputs,
not food-safety or quality certifications.
""")
