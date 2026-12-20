# prediction.py -- parametric PI-DeepONet digital twin for 2-D rice-grain drying (architecture + prediction)
# Works with v7 models (5 parameters, fixed mean moisture 0.415) and v8 models (6th parameter = mean M0).
# Usage:
#   import prediction as tw
#   tw.load("/content/drive/MyDrive/grain_twin_model", tag="T1200_hybrid_twin8")
#   out = tw.predict(a_mm=3.2, b_mm=1.1, T_gas_K=338.15, v_gas=1.5, RH=0.15, M0=0.30, times=[0, 600, 1200])
#   M0 = float (uniform), array of the 81 sensor values (e.g. a GRF), or f(x/a, y/b). Its mean sets M_ref.
import os, glob, json, math, time
import numpy as np
import jax, jax.numpy as jnp
import equinox as eqx
from scipy.spatial import Delaunay
from scipy.special import erfcx as sp_erfcx
from jax.scipy.special import erfc as jerfc

_LOADED = False

# ------------------------------------------------------------------ loading
def load(model_dir, tag=None):
    """Read <model_dir>/pideeponet_twin_<tag>.eqx + _meta.json (newest if tag is None)."""
    global _LOADED, META, params, static
    if tag is None:
        cands = sorted(glob.glob(os.path.join(model_dir, "pideeponet_twin_*.eqx")), key=os.path.getmtime)
        if not cands:
            raise FileNotFoundError(f"no pideeponet_twin_*.eqx in {model_dir}")
        w_file = cands[-1]
    else:
        w_file = os.path.join(model_dir, f"pideeponet_twin_{tag}.eqx")
    with open(w_file[:-4] + "_meta.json") as f:
        META = json.load(f)
    g = globals()
    for k in ("ABLATION", "T_END", "CP_P", "K_P", "H_T", "D0", "E_A", "R_GAS", "RHO_P", "T0", "M_REF", "SIG_M0",
              "RBF_LENGTH", "TAU_C", "DIST_EPS", "N_TAB", "N_SUB", "LATENT", "BRANCH_WIDTH", "BRANCH_DEPTH",
              "TRUNK_WIDTH", "TRUNK_DEPTH", "FEM_DT"):
        g[k] = META[k]
    g["T_END"] = float(META["T_END"])
    g["PARAM_NAMES"] = tuple(META["PARAM_NAMES"])
    g["PARAM_RANGES"] = {k: tuple(v) for k, v in META["PARAM_RANGES"].items()}
    g["P_LO"] = np.array([PARAM_RANGES[k][0] for k in PARAM_NAMES])
    g["P_HI"] = np.array([PARAM_RANGES[k][1] for k in PARAM_NAMES])
    g["HAS_M0"] = "M0_mean" in PARAM_NAMES                      # v8 model
    g["SENSOR_XY"] = np.array(META["SENSOR_XY"]); g["SENSOR"] = jnp.asarray(SENSOR_XY, dtype=jnp.float32)
    g["N_SENSOR"] = len(SENSOR_XY)
    g["MESH"] = tuple(META["FEM_MESH"])
    g["ALPHA"] = K_P/(RHO_P*CP_P)
    g["TAB_Q_NP"] = np.linspace(0.0, 1.0, N_TAB); g["TAB_Q"] = jnp.asarray(TAB_Q_NP, dtype=jnp.float32)
    if META["MATMUL_PRECISION"] != "default":
        jax.config.update("jax_default_matmul_precision", META["MATMUL_PRECISION"])
    _LOADED = True
    pc = META["PAPER_CASE"]
    n_feat = int(_trunk(jnp.zeros(3), context(pc["a_mm"], pc["b_mm"], pc["T_gas_K"], pc["v_gas"], pc["RH"],
                                               pc.get("M0_mean", M_REF))[1]).shape[0])
    assert n_feat == META["N_FEAT"], "prediction.py does not match the saved model (trunk features)"
    model = eqx.tree_deserialise_leaves(w_file, DeepONet(N_SENSOR + len(PARAM_NAMES), n_feat, jax.random.PRNGKey(0)))
    params, static = eqx.partition(model, eqx.is_array)
    assert sum(x.size for x in jax.tree_util.tree_leaves(params)) == META["N_PARAMS"], "parameter count mismatch"
    print(f"Loaded {os.path.basename(w_file)} | model {ABLATION} | T_END {T_END:g} s | valid box: "
          + ", ".join(f"{k} {lo:g}-{hi:g}" for k, (lo, hi) in PARAM_RANGES.items())
          + ("  [QUICK_TEST model]" if META.get("QUICK_TEST") else ""))
    return META

# ------------------------------------------------------------------ closures (paper Eqs. 3-11, Table 1)
def gas_props(Tk):
    c = np.asarray(Tk, np.float64) - 273.15
    return dict(cp=4.834e-4*c*c - 0.02218*c + 1007.0, mu=-3.238e-11*c*c + 4.839e-8*c + 1.73e-5,
                rho=8.666e-6*c*c - 0.004318*c + 1.288, k=-2.401e-8*c*c + 7.554e-5*c + 0.02364)

def D_of(T):
    return D0*np.exp(-E_A/(R_GAS*np.maximum(T, 250.0)))

def meq_of(Tg, RH):
    return 0.2939 - 0.04602*np.log(-(np.asarray(Tg) - 273.0)*np.log(np.asarray(RH)))

def sherwood(D, sh_a, nu_g):
    return 2.0 + sh_a*(nu_g/D)**(1.0/3.0)

def _rk4_one(Tg, mref, meq, sh_a, nu_g, d_p, pa, kconv, ts, rec):
    """Same RK4 drying clock for ONE case with plain float64 scalars (about 10x less Python overhead than arrays)."""
    klat = H_T/CP_P; d0, ea, rg = float(D0), float(E_A), float(R_GAS); third = 1.0/3.0
    dm0 = pa*(mref - meq)/d_p
    def rhs(T, S):
        Dv = d0*math.exp(-ea/(rg*(T if T > 250.0 else 250.0)))
        Sh = 2.0 + sh_a*(nu_g/Dv)**third
        dM = -dm0*Sh*Dv*float(sp_erfcx(Sh*math.sqrt(S if S > 0.0 else 0.0)/d_p))
        return kconv*(Tg - T) + klat*dM, Dv, dM
    T, S, M = float(T0), 0.0, mref
    out = np.zeros((N_TAB, 3)); out[0] = (T, S, M)
    for i in range(1, len(ts)):
        dt = ts[i] - ts[i-1]; h2 = 0.5*dt
        a1, b1, c1 = rhs(T, S)
        a2, b2, c2 = rhs(T + h2*a1, S + h2*b1)
        a3, b3, c3 = rhs(T + h2*a2, S + h2*b2)
        a4, b4, c4 = rhs(T + dt*a3, S + dt*b3)
        T += dt/6.0*(a1 + 2*a2 + 2*a3 + a4); S += dt/6.0*(b1 + 2*b2 + 2*b3 + b4); M += dt/6.0*(c1 + 2*c2 + 2*c3 + c4)
        j = rec.get(i)
        if j is not None:
            out[j] = (T, S, M)
    return out

def _lumped_tables(c):
    """Self-consistent lumped drying clock (RK4), the analytic base of the hybrid model."""
    N = len(c["a"]); kconv = c["h"]*c["perim"]/(RHO_P*CP_P*c["area"]); klat = H_T/CP_P
    tq = T_END*TAB_Q_NP**2
    ts = np.unique(np.concatenate([[0.0], np.geomspace(1e-4, T_END, N_SUB), tq]))
    rec = {int(i): j for j, i in enumerate(np.searchsorted(ts, tq))}
    if N == 1:                                           # single query (digital-twin use): fast scalar path
        o = _rk4_one(float(c["Tg"][0]), float(c["mref"][0]), float(c["meq"][0]), float(c["sh_a"][0]), float(c["nu_g"][0]),
                     float(c["d_p"][0]), float(c["perim"][0]/c["area"][0]), float(kconv[0]), ts.tolist(), rec)
        return _tables_from(c, o[:, 0][None], o[:, 1][None])
    def rhs(y):
        T, S, M = y; Dv = D_of(T); Sh = sherwood(Dv, c["sh_a"], c["nu_g"])
        dM = -(c["perim"]/c["area"])*(Sh*Dv/c["d_p"])*(c["mref"] - c["meq"])*sp_erfcx(Sh*np.sqrt(np.maximum(S, 0))/c["d_p"])
        return np.array([kconv*(c["Tg"] - T) + klat*dM, Dv, dM])
    y = np.array([np.full(N, T0), np.zeros(N), c["mref"].copy()])
    out = np.zeros((N_TAB, 3, N)); out[0] = y
    for i in range(1, len(ts)):
        dt = ts[i] - ts[i-1]
        k1 = rhs(y); k2 = rhs(y + 0.5*dt*k1); k3 = rhs(y + 0.5*dt*k2); k4 = rhs(y + dt*k3)
        y = y + dt/6.0*(k1 + 2*k2 + 2*k3 + k4)
        if i in rec:
            out[rec[i]] = y
    return _tables_from(c, out[:, 0].T, out[:, 1].T)

def _tables_from(c, Tb, Sb):
    Db = D_of(Tb); th = (Tb - T0)/c["dT"][:, None]; b2 = c["b"][:, None]**2
    heat = 1.0 - np.exp(-TAB_Q_NP[None]**2/c["tau_lump"][:, None])
    return dict(tab_S=Sb/b2, tab_H=sherwood(Db, c["sh_a"][:, None], c["nu_g"][:, None])*np.sqrt(Sb)/c["d_p"][:, None],
                tab_DND=Db*T_END/b2, tab_LAT=(heat - th)/(c["lat"][:, None]*c["g_pb"][:, None]))

def build_contexts(P):
    """P: (N,6) [a_mm, b_mm, T_gas_K, v_gas, RH, M0_mean] -> dict of per-case closures and non-dimensional groups.
    For a v7 model the 6th column is ignored in the branch scaling (its training used M_ref = 0.415)."""
    P = np.atleast_2d(np.asarray(P, np.float64))
    a, b, Tg, v, RH, mref = P[:, 0]*1e-3, P[:, 1]*1e-3, P[:, 2], P[:, 3], P[:, 4], P[:, 5]
    gp = gas_props(Tg); d_p = 2.0*np.sqrt(a*b)
    Re = gp["rho"]*v*d_p/gp["mu"]; Pr = gp["cp"]*gp["mu"]/gp["k"]
    h = 2.0*gp["k"]/d_p*0.3387*Pr**(1/3)*Re**0.5/(1.0 + (0.0468/Pr)**(2/3))**0.25
    meq = meq_of(Tg, RH)
    dT = Tg - T0; area = np.pi*a*b; perim = np.pi*(3*(a + b) - np.sqrt((3*a + b)*(a + 3*b)))
    sh_a, nu_g = 0.552*Re**0.5, gp["mu"]/gp["rho"]
    Df = D_of(np.stack([np.full_like(Tg, T0 - 10.0), T0 + 0.5*(Tg - T0), Tg], -1))
    c = dict(a=a, b=b, ba=b/a, Tg=Tg, dT=dT, meq=meq, h=h, d_p=d_p, sh_a=sh_a, nu_g=nu_g, Re=Re, area=area,
             perim=perim, mref=mref, lat=H_T*(mref - meq)/(CP_P*dT), ct_nd=ALPHA*T_END/b**2, bi_t=h*b/K_P,
             tau_lump=(RHO_P*CP_P*area/(h*perim))/T_END, g_pb=perim*b/area, dnd_feat=Df*T_END/b[:, None]**2,
             bi_feat=sherwood(Df, sh_a[:, None], nu_g[:, None])*b[:, None]/d_p[:, None],
             pn=2.0*(P[:, :len(PARAM_NAMES)] - P_LO)/(P_HI - P_LO) - 1.0)
    c.update(_lumped_tables(c))
    return c

JAX_KEYS = ("a", "b", "ba", "dT", "meq", "mref", "lat", "ct_nd", "bi_t", "tau_lump", "g_pb", "dnd_feat", "bi_feat", "pn",
            "tab_S", "tab_H", "tab_DND", "tab_LAT")

def context(a_mm, b_mm, T_gas_K, v_gas, RH, M0_mean):
    """Returns (numpy context of one case, jax context of one case). v7 models always use M_ref = 0.415."""
    c = build_contexts([[a_mm, b_mm, T_gas_K, v_gas, RH, M0_mean if HAS_M0 else M_REF]])
    return {k: v[0] for k, v in c.items()}, {k: jnp.asarray(c[k][0], dtype=jnp.float32) for k in JAX_KEYS}

# ------------------------------------------------------------------ network
def jerfcx(z):
    small = z < 8.0; zs = jnp.where(small, z, 0.0); zl = jnp.where(small, 8.0, z); iz2 = 1.0/(zl*zl)
    big = (1.0/(zl*math.sqrt(math.pi)))*(1.0 - 0.5*iz2 + 0.75*iz2*iz2 - 1.875*iz2*iz2*iz2)
    return jnp.where(small, jnp.exp(zs*zs)*jerfc(zs), big)

def _layer(d, s, bi_s):
    eta = d/(2.0*s); bad = eta < -5.0; e = jnp.where(bad, 0.0, eta)
    return jnp.where(bad, 0.0, jerfc(e) - jnp.exp(-e*e)*jerfcx(e + bi_s))

def _wall_distance(xh, yh, ba):
    rr = jnp.sqrt(xh*xh + yh*yh + DIST_EPS**2); qq = jnp.sqrt(ba*ba*xh*xh + yh*yh + DIST_EPS**2)
    return (1.0 - xh*xh - yh*yh)/(1.0 + rr)*(rr/qq)

def _ref_state(tau, c):
    q = jnp.clip(jnp.sqrt(tau + 1e-20), 0.0, 1.0)
    return [jnp.interp(q, TAB_Q, c[k]) for k in ("tab_S", "tab_H", "tab_DND", "tab_LAT")]

def _curvature(xh, yh, a, b):
    rr = jnp.sqrt(xh*xh + yh*yh + DIST_EPS**2); cc, ss = xh/rr, yh/rr
    den = a*a*ss*ss + b*b*cc*cc + 0.5*(a*a + b*b)*(1.0 - cc*cc - ss*ss)
    return (a*b)/den**1.5/(a/(b*b))

def _trunk(p, c):
    xh, yh, tau = p[0], p[1], p[2]
    if ABLATION == "pure":
        return jnp.stack([xh, yh, tau, jnp.sqrt(tau + 1e-6), 1.0 - xh*xh - yh*yh])
    d = _wall_distance(xh, yh, c["ba"]); _, H, _, lat_ = _ref_state(tau, c); kap = _curvature(xh, yh, c["a"], c["b"])
    st = jnp.sqrt(c["ct_nd"]*tau + 1e-20)
    f = [xh, yh, tau, jnp.sqrt(tau + 1e-6), 1.0 - xh*xh - yh*yh, d, jnp.exp(-tau/c["tau_lump"]), jerfcx(H),
         lat_*5.0, _layer(d, st, c["bi_t"]*st), kap, kap*d]
    for i in range(3):
        s = jnp.sqrt(c["dnd_feat"][i]*tau + 1e-20); f.append(_layer(d, s, c["bi_feat"][i]*s))
    return jnp.stack(f)

class DeepONet(eqx.Module):
    bT: eqx.nn.MLP
    bM: eqx.nn.MLP
    tT: eqx.nn.MLP
    tM: eqx.nn.MLP
    biasT: jax.Array
    biasM: jax.Array

    def __init__(self, n_in, n_feat, key):
        k = jax.random.split(key, 4)
        mk = lambda i, o, w, d, kk: eqx.nn.MLP(i, o, w, d, activation=jnp.tanh, key=kk)
        self.bT = mk(n_in, LATENT, BRANCH_WIDTH, BRANCH_DEPTH, k[0]); self.bM = mk(n_in, LATENT, BRANCH_WIDTH, BRANCH_DEPTH, k[1])
        self.tT = mk(n_feat, LATENT, TRUNK_WIDTH, TRUNK_DEPTH, k[2]); self.tM = mk(n_feat, LATENT, TRUNK_WIDTH, TRUNK_DEPTH, k[3])
        self.biasT = jnp.zeros(()); self.biasM = jnp.zeros(())

    def fields(self, cT, cM, ms, c, p):
        scale = 0.0 if ABLATION == "base_only" else 1.0
        f = _trunk(p, c)
        rawT = scale*(jnp.dot(self.tT(f), cT)/math.sqrt(LATENT) + self.biasT)
        rawM = scale*(jnp.dot(self.tM(f), cM)/math.sqrt(LATENT) + self.biasM)
        gg = 1.0 - jnp.exp(-p[2]/TAU_C)
        w = jnp.exp(-0.5*((p[0] - SENSOR[:, 0])**2 + (p[1] - SENSOR[:, 1])**2)/RBF_LENGTH**2)
        mu0 = (jnp.dot(w/(w.sum() + 1e-12), ms) - c["meq"])/(c["mref"] - c["meq"])
        if ABLATION == "pure":
            return jnp.stack([gg*rawT, mu0 + gg*rawM])
        S, H, dnd, latent = _ref_state(p[2], c)
        phi = _layer(_wall_distance(p[0], p[1], c["ba"]), jnp.sqrt(S + 1e-20), H)
        theta = (gg*rawT + (c["lat"]*dnd/c["ct_nd"])*mu0*phi + 1.0 - jnp.exp(-p[2]/c["tau_lump"])
                 - c["lat"]*c["g_pb"]*mu0*latent)
        return jnp.stack([theta, mu0*(1.0 - phi) + gg*rawM])

@jax.jit
def _predict_jit(params, ms, c, P):
    m = eqx.combine(params, static)
    u = jnp.concatenate([(ms - c["mref"])/SIG_M0, c["pn"]]); cT, cM = m.bT(u), m.bM(u)
    out = jax.vmap(lambda p: m.fields(cT, cM, ms, c, p))(P)
    return T0 + c["dT"]*out[:, 0], c["meq"] + (c["mref"] - c["meq"])*out[:, 1]

# ------------------------------------------------------------------ helpers
def mesh(a_m, b_m):
    """Graded P1 mesh of the ellipse (same as the FEM). Returns pts_hat (x/a, y/b), pts (m), triangles, wall edges."""
    n_rings, n_theta, grade = MESH
    pts = [np.zeros((1, 2))]
    for j in range(1, n_rings + 1):
        r = 1.0 - (1.0 - j/n_rings)**grade
        nj = n_theta if j == n_rings else max(6, int(round(n_theta*r)))
        th = 2*np.pi*(np.arange(nj) + (0.5 if j % 2 else 0.0))/nj
        pts.append(np.column_stack([r*np.cos(th), r*np.sin(th)]))
    ph = np.vstack(pts); pp = ph*np.array([a_m, b_m])
    bn = np.arange(len(ph) - n_theta, len(ph))
    return ph, pp, Delaunay(pp/b_m).simplices, np.column_stack([bn, np.roll(bn, -1)])

def m0_sensors(M0, meq):
    """M0: float (uniform), callable f(xh, yh) with xh=x/a, yh=y/b, or array of the sensor values."""
    if M0 is None:
        m = np.full(N_SENSOR, M_REF)
    elif callable(M0):
        m = np.array([M0(x, y) for x, y in SENSOR_XY], np.float64)
    else:
        m = np.broadcast_to(np.asarray(M0, np.float64), (N_SENSOR,))
    return np.clip(m, meq + 1e-3, 0.65).astype(np.float32)

def check_box(a_mm, b_mm, T_gas_K, v_gas, RH, M0_mean):
    if b_mm >= a_mm:
        raise ValueError("need b < a")
    if not HAS_M0 and abs(M0_mean - M_REF) > 0.01:
        print(f"WARNING: this (v7) model was trained with mean M0 = {M_REF}; mean {M0_mean:.3f} is extrapolation")
    for k, v in zip(PARAM_NAMES, (a_mm, b_mm, T_gas_K, v_gas, RH, M0_mean)):
        lo, hi = PARAM_RANGES[k]
        tol = 1e-3*(hi - lo)
        if not lo - tol <= v <= hi + tol:
            print(f"WARNING: {k} = {v:g} outside the training range {lo:g}-{hi:g} (extrapolation)")

def predict(a_mm, b_mm, T_gas_K, v_gas, RH, M0=None, times=None):
    """T (K) and M (d.b.) fields on the grain mesh at the given times (s, 0..T_END).
    Returns dict: times, pts_mm, tri, T [nt, nodes], M [nt, nodes], T_mean, M_mean, M_e, M_ref, h, wall_s."""
    assert _LOADED, "call load(model_dir) first"
    times = np.linspace(0.0, T_END, 49) if times is None else np.asarray(sorted(times), np.float64)
    if times.min() < 0 or times.max() > T_END:
        raise ValueError(f"times must lie in [0, {T_END:g}] s")
    cn, cj, ms = prepare(a_mm, b_mm, T_gas_K, v_gas, RH, M0)
    ph, pp, tri, _ = mesh(cn["a"], cn["b"])
    P = np.concatenate([np.column_stack([ph, np.full(len(ph), t/T_END)]) for t in times]).astype(np.float32)
    t0 = time.perf_counter()
    T, M = jax.block_until_ready(_predict_jit(params, jnp.asarray(ms), cj, jnp.asarray(P)))
    wall = time.perf_counter() - t0
    T = np.asarray(T, np.float64).reshape(len(times), -1); M = np.asarray(M, np.float64).reshape(len(times), -1)
    e1, e2 = pp[tri[:, 1]] - pp[tri[:, 0]], pp[tri[:, 2]] - pp[tri[:, 0]]
    w = np.bincount(tri.ravel(), weights=np.repeat(np.abs(e1[:, 0]*e2[:, 1] - e1[:, 1]*e2[:, 0])/6, 3), minlength=len(pp))
    w = w/w.sum()
    return dict(times=times, pts_mm=pp*1e3, tri=tri, T=T, M=M, T_mean=T @ w, M_mean=M @ w, node_w=w,
                M0_sensors=ms, M_e=float(cn["meq"]), M_ref=float(cn["mref"]), h=float(cn["h"]), wall_s=wall)

def prepare(a_mm, b_mm, T_gas_K, v_gas, RH, M0):
    """Sensor values of M0 (clipped above M_e), their mean (= M_ref) and the case context."""
    ms = m0_sensors(M0, float(meq_of(T_gas_K, RH)))
    check_box(a_mm, b_mm, T_gas_K, v_gas, RH, float(ms.mean()))
    cn, cj = context(a_mm, b_mm, T_gas_K, v_gas, RH, float(ms.mean()))
    return cn, cj, ms

def tracked(fn, *args, **kw):
    """Run fn and measure wall time + energy/CO2 with CodeCarbon (None if CodeCarbon is unavailable)."""
    tr = None
    try:
        from codecarbon import EmissionsTracker
        tr = EmissionsTracker(save_to_file=False, log_level="error"); tr.start()
    except Exception:
        tr = None
    t0 = time.perf_counter(); res = fn(*args, **kw); wall = time.perf_counter() - t0
    e = c = None
    if tr is not None:
        try:
            tr.stop(); d = tr.final_emissions_data; e, c = float(d.energy_consumed), float(d.emissions)
        except Exception:
            pass
    return res, dict(wall_s=wall, energy_kwh=e, co2_kg=c)
