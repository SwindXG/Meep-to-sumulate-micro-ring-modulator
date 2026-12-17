#!/usr/bin/env python3
"""
bent_mode.py —— 肋形環的真實 3D 共振模（全向量有限差分，圓柱座標、場 ∝ exp(imφ)），不需 Meep。

解 ∇×∇×E = (ω/c)² ε E，Yee 交錯網格，格線對齊所有材料邊界，r、z 方向用複數座標拉伸的 PML 吸收漏光。
複數本徵頻率直接給出 Q_bend = −Re ω / (2 Im ω)。m 取實數並調整到指定波長，所以不受共振階數影響。
長度單位 µm，c = 1。

  solve(R, w, h, slab, lam)  → dict(Q, n_eff, n_g, x, P)
      x = r − R；P(x) = 每 µm 的 ∫矽 n|E|² r dz / ∬ ε|E|² r dr dz（見 rib_correct.py 的微擾式）
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla

N_SI, N_OX = 3.476, 1.444


def _axis(points, steps):
    """分段均勻格線：points 為各段端點，steps 為各段目標間距。"""
    out = [np.array([points[0]])]
    for a, b, d in zip(points[:-1], points[1:], steps):
        n = max(1, int(round((b - a) / d)))
        out.append(a + (b - a) * np.arange(1, n + 1) / n)
    return np.concatenate(out)


def _stretch(u, lo, hi, d_pml, smax):
    """複數座標 ũ(u)：兩端 d_pml 內虛部以三次方增加（lo 或 hi 為 None 表示該端不放 PML）。"""
    v = u.astype(complex)
    if hi is not None:
        t = np.clip((u - (hi - d_pml)) / d_pml, 0, None)
        v += 1j * smax * d_pml * t ** 3 / 3
    if lo is not None:
        t = np.clip(((lo + d_pml) - u) / d_pml, 0, None)
        v -= 1j * smax * d_pml * t ** 3 / 3
    return v


def _build(R, w, h, slab, d, inner, outer, zout, d_pml, smax):
    rlo, rhi, zc = R - w / 2 - inner, R + w / 2 + outer + d_pml, h / 2
    if rlo <= 0.05:
        rlo = 0.05
    r = _axis([rlo, R - w / 2 - 0.2, R + w / 2 + 0.2, rhi], [2 * d, d, 2 * d])
    zs = [-zc - zout - d_pml, -zc - 0.2, -zc] + ([-zc + slab] if 0 < slab < h else []) + [zc, zc + 0.2, zc + zout + d_pml]
    z = _axis(zs, [4 * d, d] + ([d] if 0 < slab < h else []) + [d, d, 4 * d])
    rm, zm = (r[1:] + r[:-1]) / 2, (z[1:] + z[:-1]) / 2
    # 每個網格單元的 ε
    in_rib = (np.abs(rm - R) < w / 2)[:, None] & (np.abs(zm) < zc)[None, :]
    in_slab = np.broadcast_to(((zm > -zc) & (zm < -zc + slab))[None, :], in_rib.shape)
    cell = np.where(in_rib | in_slab, N_SI ** 2, N_OX ** 2)
    st = lambda u, axis: _stretch(u, *((None, rhi) if axis == "r" else (z[0], z[-1])), d_pml, smax)
    return r, z, rm, zm, cell, st


def _pad(v):
    return np.concatenate([v[:1], v, v[-1:]])


def _operator(g, m):
    r, z, rm, zm, cell, st = g
    nr, nz = len(r), len(z)
    Rn, Rm, Zn, Zm = st(r, "r"), st(rm, "r"), st(z, "z"), st(zm, "z")
    I = sp.identity
    # 節點→中點、中點→節點 的差分（外側場為 0：PEC）
    def d_nm(u):
        return sp.diags([-1 / np.diff(u), 1 / np.diff(u)], [0, 1], shape=(len(u) - 1, len(u)))
    def d_mn(um, u):
        e = _pad(um).copy()
        e[0], e[-1] = 2 * u[0] - um[0], 2 * u[-1] - um[-1]
        q = 1 / np.diff(e)
        return sp.diags([q, -q[1:]], [0, -1], shape=(len(u), len(um)))
    k = lambda a, b: sp.kron(a, b, format="csr")
    Dr, Dz, Drt, Dzt = d_nm(Rn), d_nm(Zn), d_mn(Rm, Rn), d_mn(Zm, Zn)
    dg = lambda v: sp.diags(v)
    Inr, Inz, Imr, Imz = I(nr), I(nz), I(nr - 1), I(nz - 1)
    # E: Er(mid r, node z)、Ep(node, node)、Ez(node r, mid z)；H: Hr(node, mid)、Hp(mid, mid)、Hz(mid, node)
    Ce = sp.bmat([
        [None, -k(Inr, Dz), k(dg(1j * m / Rn), Imz)],
        [k(Imr, Dz), None, -k(Dr, Imz)],
        [k(dg(-1j * m / Rm), Inz), k(dg(1 / Rm) @ Dr @ dg(Rn), Inz), None]], format="csr")
    Ch = sp.bmat([
        [None, -k(Imr, Dzt), k(dg(1j * m / Rm), Inz)],
        [k(Inr, Dzt), None, -k(Drt, Inz)],
        [k(dg(-1j * m / Rn), Imz), k(dg(1 / Rn) @ Drt @ dg(Rm), Imz), None]], format="csr")
    # 切向分量落在邊界上時，用兩側單元寬度加權平均（算術平均，對切向場正確）
    def avg(a, u, axis):
        wd = np.diff(u)
        wd = np.concatenate([wd[:1], wd, wd[-1:]])
        a = np.concatenate([a.take([0], axis), a, a.take([-1], axis)], axis)
        sh = [1, 1]
        sh[axis] = -1
        lo, hi = wd[:-1].reshape(sh), wd[1:].reshape(sh)
        n = a.shape[axis]
        return (a.take(range(n - 1), axis) * lo + a.take(range(1, n), axis) * hi) / (lo + hi)
    e_r = avg(cell, z, 1)
    e_z = avg(cell, r, 0)
    e_p = avg(e_r, r, 0)
    eps = np.concatenate([e_r.ravel(), e_p.ravel(), e_z.ravel()])
    return sp.diags(1 / eps) @ (Ch @ Ce), (nr, nz)


def _mode(g, m, lam, R, w, h):
    """在 lam 附近找能量最集中在肋的模；回傳 (複數 k0, E 三分量)。"""
    A, (nr, nz) = _operator(g, m)
    k2 = (2 * np.pi / lam) ** 2
    val, vec = sla.eigs(A.tocsc(), k=6, sigma=k2, tol=1e-9)
    r, z, rm, zm = g[:4]
    best = None
    for v, u in zip(val, vec.T):
        a = (nr - 1) * nz
        Er, Ep, Ez = u[:a].reshape(nr - 1, nz), u[a:a + nr * nz].reshape(nr, nz), u[a + nr * nz:].reshape(nr, nz - 1)
        k = np.sqrt(v)
        e2 = np.abs(Er) ** 2
        wz = np.gradient(z)
        ins = ((np.abs(rm - R) < w / 2)[:, None] & (np.abs(z) < h / 2)[None, :])
        cells = np.diff(r)[:, None] * wz[None, :]
        te = e2 / 1.0
        near = np.abs(rm - R) < w / 2 + 0.5                      # 判別用：TE 分量集中在肋內的程度
        tot = (te * cells)[near].sum() + (np.abs(Ez) ** 2 * np.diff(z)[None, :] * np.gradient(r)[:, None])[np.abs(r - R) < w / 2 + 0.5].sum()
        score = (te * ins * cells).sum() / tot / (1 + abs(k.real / np.sqrt(k2) - 1) * 10) * (1 if abs(k.imag) < 0.02 * k.real else 0)
        # 基模：肋中央附近 Er 沒有節點
        c = Er[np.abs(rm - R) < w / 2][:, np.argmin(np.abs(z))]
        score *= abs((c / c[np.argmax(np.abs(c))]).sum()) / len(c)
        if best is None or score > best[0]:
            best = (score, k, Er, Ep, Ez)
    return best[1:]


def solve(R, w=0.5, h=0.22, slab=0.09, lam=1.532, d=0.01, inner=1.3, outer=1.3, zout=0.6, d_pml=0.6, smax=6.0, n0=2.5):
    g = _build(R, w, h, slab, d, inner, outer, zout, d_pml, smax)
    k0 = 2 * np.pi / lam
    m, ms, ks = n0 * k0 * R, [], []
    for it in range(8):
        k, Er, Ep, Ez = _mode(g, m, lam, R, w, h)
        ms.append(m)
        ks.append(k.real)
        if abs(k.real / k0 - 1) < 1e-5:
            break
        slope = (ms[-1] - ms[-2]) / (ks[-1] - ks[-2]) if it else 3.9 * R
        m += slope * (k0 - k.real)
    else:
        raise RuntimeError("m 沒有收斂")
    k_b = _mode(g, m * 1.002, lam, R, w, h)[0]
    ng = m * 0.002 / R / (k_b.real - k.real)
    # 能量分布（只積到肋外 1 µm，排除輻射場）
    r, z, rm, zm, cell, _ = g
    er = np.abs(Er) ** 2
    ep = np.abs(Ep) ** 2
    ez = np.abs(Ez) ** 2
    to_mz = lambda a: (a[:, 1:] + a[:, :-1]) / 2
    to_mr = lambda a: (a[1:] + a[:-1]) / 2
    e2 = to_mz(er) + to_mr(to_mz(ep)) + to_mr(ez)                # 各單元中心的 |E|²
    ok = np.abs(rm - R) < w / 2 + 1.0
    dz = np.diff(z)[None, :]
    si = cell > 5
    den = (cell * e2 * dz * rm[:, None] * np.diff(r)[:, None])[ok].sum()
    P = (N_SI * e2 * si * dz).sum(1) * rm / den
    return dict(Q=float(-k.real / (2 * k.imag)), n_eff=float(m / (k0 * R)), n_g=float(ng), x=rm[ok] - R, P=P[ok], m=float(m))
