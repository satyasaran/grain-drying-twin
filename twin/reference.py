# reference.py -- FEM reference solver (paper Eqs. 1-11) for the same grain / air conditions as prediction.py
# Usage (after prediction.load(...)):
#   import reference as ref
#   fem = ref.solve(a_mm=3.2, b_mm=1.1, T_gas_K=338.15, v_gas=1.5, RH=0.15, M0=0.42, times=[0, 600, 1200])
# P1 finite elements, backward Euler: moisture first (D_eff and h_m lagged in T), then heat. Same mesh as prediction.
# Fast version: the sparsity pattern is assembled once; every step only refills the matrix values and the
# moisture system (symmetric positive definite, mass dominated) is solved by Jacobi-preconditioned CG with a
# warm start. The heat matrix is constant for a fixed dt and is LU-factorised once per distinct dt.
import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.linalg import splu
import prediction as tw

CG_RTOL = 1e-11          # relative residual of the moisture solve (tight: same answer as a direct solve)
CG_MAXIT = 500

def _rbf(sensor_vals, xy_hat):
    d2 = ((xy_hat[:, None, :] - tw.SENSOR_XY[None, :, :])**2).sum(-1)
    w = np.exp(-0.5*d2/tw.RBF_LENGTH**2); w /= w.sum(1, keepdims=True) + 1e-12
    return w @ sensor_vals.astype(np.float64)

def _positions(P, r, c):
    """Index of every (r, c) entry inside the CSR data array of pattern P (columns sorted per row)."""
    pos = np.empty(len(r), np.int64)
    for k in range(len(r)):
        lo, hi = P.indptr[r[k]], P.indptr[r[k] + 1]
        pos[k] = lo + np.searchsorted(P.indices[lo:hi], c[k])
    return pos

def _pcg(A, b, x0, dinv):
    x = x0.copy(); r = b - A @ x; nb = np.linalg.norm(b) + 1e-300
    if np.linalg.norm(r) <= CG_RTOL*nb:
        return x
    z = dinv*r; p = z.copy(); rz = r @ z
    for _ in range(CG_MAXIT):
        Ap = A @ p; al = rz/(p @ Ap); x += al*p; r -= al*Ap
        if np.linalg.norm(r) <= CG_RTOL*nb:
            break
        z = dinv*r; rz_new = r @ z; p = z + (rz_new/rz)*p; rz = rz_new
    return x

def solve(a_mm, b_mm, T_gas_K, v_gas, RH, M0=None, times=None):
    """FEM T (K) and M (d.b.) on the prediction mesh at the given times. Same output layout as prediction.predict."""
    c, _, ms = tw.prepare(a_mm, b_mm, T_gas_K, v_gas, RH, M0)
    times = np.linspace(0.0, tw.T_END, 49) if times is None else np.asarray(sorted(times), np.float64)
    ph, pp, tri, bedges = tw.mesh(c["a"], c["b"])
    n = len(pp)
    x, y = pp[tri, 0], pp[tri, 1]
    a2 = (x[:, 1]-x[:, 0])*(y[:, 2]-y[:, 0]) - (x[:, 2]-x[:, 0])*(y[:, 1]-y[:, 0])
    keep = np.abs(a2) > 1e-18; tri, x, y, a2 = tri[keep], x[keep], y[keep], a2[keep]
    area = np.abs(a2)/2
    bb = np.stack([y[:, 1]-y[:, 2], y[:, 2]-y[:, 0], y[:, 0]-y[:, 1]], 1)/a2[:, None]
    cc = np.stack([x[:, 2]-x[:, 1], x[:, 0]-x[:, 2], x[:, 1]-x[:, 0]], 1)/a2[:, None]
    Kloc = area[:, None, None]*(bb[:, :, None]*bb[:, None, :] + cc[:, :, None]*cc[:, None, :])
    kr = np.broadcast_to(tri[:, :, None], (len(tri), 3, 3)).ravel()
    kc = np.broadcast_to(tri[:, None, :], (len(tri), 3, 3)).ravel()
    ml = np.bincount(tri.ravel(), weights=np.repeat(area/3, 3), minlength=n)
    i, j = bedges[:, 0], bedges[:, 1]
    Ledge = np.linalg.norm(pp[i] - pp[j], axis=1)
    br, bc = np.concatenate([i, j, i, j]), np.concatenate([i, j, j, i])
    ar = np.arange(n)

    # one sparsity pattern for every matrix (stiffness + boundary mass + diagonal)
    P = coo_matrix((np.ones(len(kr) + len(br) + n), (np.r_[kr, br, ar], np.r_[kc, bc, ar])), shape=(n, n)).tocsr()
    P.sum_duplicates(); P.sort_indices()
    pk, pb, pd = _positions(P, kr, kc), _positions(P, br, bc), _positions(P, ar, ar)
    nnz = P.nnz
    def fill(k_w=None, b_w=None, d_w=None):
        v = np.zeros(nnz)
        if k_w is not None: v += np.bincount(pk, weights=k_w, minlength=nnz)
        if b_w is not None: v += np.bincount(pb, weights=b_w, minlength=nnz)
        if d_w is not None: v += np.bincount(pd, weights=d_w, minlength=nnz)
        return csr_matrix((v, P.indices, P.indptr), shape=(n, n))
    def edge_w(L):                                           # boundary mass entries for edge weights L
        return np.concatenate([L/3, L/3, L/6, L/6])
    def edge_vec(L):                                         # row sums of the boundary mass
        return np.bincount(i, weights=L/2, minlength=n) + np.bincount(j, weights=L/2, minlength=n)

    Kflat = Kloc.ravel()
    Bw, Bone = edge_w(Ledge), edge_vec(Ledge)

    ft = np.concatenate([[0.0], np.geomspace(0.02, 5.0, 40), np.arange(6.0, tw.T_END + 0.5*tw.FEM_DT, tw.FEM_DT),
                         times, [tw.T_END]])
    ft = np.unique(np.round(ft[ft <= tw.T_END + 1e-9], 6))
    store = {round(t, 6) for t in times}
    T = np.full(n, tw.T0); M = _rbf(ms, ph)
    out = {0.0: (T.copy(), M.copy())}; heat_lu = {}; t_prev = 0.0
    for t_new in ft[1:]:
        dt = t_new - t_prev
        Dtri = tw.D_of(T[tri].mean(1))
        Dedge = tw.D_of(0.5*(T[i] + T[j]))
        Lm = Ledge*tw.sherwood(Dedge, c["sh_a"], c["nu_g"])*Dedge/c["d_p"]
        Am = fill(k_w=np.repeat(Dtri, 9)*Kflat, b_w=edge_w(Lm), d_w=ml/dt)
        Mnew = _pcg(Am, ml*M/dt + c["meq"]*edge_vec(Lm), M, 1.0/Am.diagonal())
        k = round(dt, 10)
        if k not in heat_lu:
            heat_lu[k] = splu(fill(k_w=tw.K_P*Kflat, b_w=c["h"]*Bw, d_w=(tw.RHO_P*tw.CP_P/dt)*ml).tocsc())
        rhs = (tw.RHO_P*tw.CP_P/dt)*ml*T + tw.RHO_P*tw.H_T*ml*(Mnew - M)/dt + c["h"]*c["Tg"]*Bone
        T, M, t_prev = heat_lu[k].solve(rhs), Mnew, t_new
        if round(t_new, 6) in store:
            out[round(t_new, 6)] = (T.copy(), M.copy())
    Ts = np.array([out[round(t, 6)][0] for t in times]); Ms = np.array([out[round(t, 6)][1] for t in times])
    w = ml/ml.sum()
    return dict(times=times, pts_mm=pp*1e3, tri=tri, T=Ts, M=Ms, T_mean=Ts @ w, M_mean=Ms @ w, node_w=w)
