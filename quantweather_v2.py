"""QuantWeather v2：可证伪的参考实现。
每一阶段都给出与解析解/守恒律对照的硬指标，而不是自证。
1) 守恒型有限体积浅水（Rusanov）——质量严格守恒
2) 线性驻波色散检验——测周期 vs L/c
3) QSR 零均值驻波强迫——共振曲线
4) Lamb-Oseen 解析涡——涡度提取误差
5) 一个真正非平凡的 QUBO（基数约束涡核选择）——SA 求解
"""
import numpy as np, time, math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

g = 9.81
t_start = time.time()


def flux(q):
    h = np.maximum(q[..., 0], 1e-6)
    hu, hv = q[..., 1], q[..., 2]
    u, v = hu / h, hv / h
    c = np.sqrt(g * h)
    F = np.stack([hu, hu * u + 0.5 * g * h * h, hu * v], -1)
    G = np.stack([hv, hu * v, hv * v + 0.5 * g * h * h], -1)
    return F, G, u, v, c


def rhs(q, dx, dy, Q=None):
    F, G, u, v, c = flux(q)
    qR = np.roll(q, -1, axis=1)
    FR, _, uR, vR, cR = flux(qR)
    aX = np.maximum(np.hypot(u, v) + c, np.hypot(uR, vR) + cR)
    Fh = 0.5 * (F + FR) - 0.5 * aX[..., None] * (qR - q)

    qU = np.roll(q, -1, axis=0)
    GU, _, uU, vU, cU = flux(qU)
    aY = np.maximum(np.hypot(u, v) + c, np.hypot(uU, vU) + cU)
    Gh = 0.5 * (G + GU) - 0.5 * aY[..., None] * (qU - q)

    dq = -(Fh - np.roll(Fh, 1, axis=1)) / dx - (Gh - np.roll(Gh, 1, axis=0)) / dy
    if Q is not None:
        dq[..., 0] += Q
        dq[..., 1] += 0.0
    return dq


def step(q, dt, dx, dy, Q=None):
    k1 = rhs(q, dx, dy, Q)
    q2 = q + dt * k1
    q2[..., 0] = np.maximum(q2[..., 0], 1e-6)
    k2 = rhs(q2, dx, dy, Q)
    q = q + 0.5 * dt * (k1 + k2)
    q[..., 0] = np.maximum(q[..., 0], 1e-6)
    return q


# =====================================================================
# 尺度设定（与原始脚本不同：物理自洽）
# =====================================================================
H = 20.0
c0 = np.sqrt(g * H)
Nx, Ny = 128, 8
Lx, Ly = 6400.0, 400.0
dx, dy = Lx / Nx, Ly / Ny
dt = 1.0
CFL = c0 * dt / dx
print(f"[尺度] H={H} m c0={c0:.3f} m/s Lx={Lx} m dx={dx} m dt={dt} s CFL={CFL:.3f}")
print(f"[尺度] 基频周期 Lx/c0 = {Lx/c0:.1f} s")

# =====================================================================
# 检验 1：线性驻波色散
# =====================================================================
x = (np.arange(Nx) + 0.5) * dx
k0 = 2 * np.pi / Lx
a0 = 0.05
q = np.zeros((Ny, Nx, 3))
q[..., 0] = H + a0 * np.cos(k0 * x)[None, :]
M0 = math.fsum(q[..., 0].ravel()) * dx * dy

nsteps = 3200
probe = np.zeros(nsteps)
mass_hist = np.zeros(nsteps)
for n in range(nsteps):
    q = step(q, dt, dx, dy)
    probe[n] = q[Ny // 2, 0, 0]
    mass_hist[n] = math.fsum(q[..., 0].ravel()) * dx * dy - M0  # 补偿求和，排除求和舍入
mass_rel = np.abs(mass_hist).max() / M0
print(f"[检验1] 质量相对漂移 max|ΔM|/M0 = {mass_rel:.3e}  (守恒型格式应 ~1e-16)")

sig = probe - probe.mean()
win = np.hanning(nsteps)
F = np.abs(np.fft.rfft(sig * win))
freq = np.fft.rfftfreq(nsteps, d=dt)
mask = freq > 1e-4
f_peak = freq[mask][np.argmax(F[mask])]
T_meas = 1 / f_peak
T_theo = Lx / c0
print(f"[检验1] 实测周期={T_meas:.1f} s 理论 Lx/c0={T_theo:.1f} s 相对误差={abs(T_meas-T_theo)/T_theo*100:.2f}%")
amp0, amp1 = a0, np.abs(probe[-400:] - probe[-400:].mean()).max()
print(f"[检验1] 振幅 {amp0:.4f} -> {amp1:.4f} m（数值耗散，一阶格式预期）")

# =====================================================================
# 检验 2：QSR 零均值驻波强迫 -> 共振曲线
# =====================================================================
w0 = c0 * k0
print(f"[检验2] 理论共振角频率 w0=c0*k0={w0:.5e} rad/s  T0={2*np.pi/w0:.1f} s")
src_shape = np.sin(k0 * x)[None, :] * np.ones((Ny, 1))
Aq = 2e-3
ratios = np.array([0.7, 0.8, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2, 1.3])
resp = []
mass_src = []
for r in ratios:
    w = r * w0
    qq = np.zeros((Ny, Nx, 3))
    qq[..., 0] = H
    mm0 = qq[..., 0].sum() * dx * dy
    rec = []
    Nt = 2600
    for n in range(Nt):
        Qsrc = Aq * src_shape * np.cos(w * n * dt)
        qq = step(qq, dt, dx, dy, Qsrc)
        if n > Nt - 600:
            rec.append(qq[Ny // 2, 0, 0] - H)
    resp.append(np.sqrt(np.mean(np.square(rec))))
    mass_src.append(abs(qq[..., 0].sum() * dx * dy - mm0) / mm0)
resp = np.array(resp)
imax = int(np.argmax(resp))
print(f"[检验2] 响应峰位于 ω/ω0 = {ratios[imax]:.2f} (理论 1.00)")
print(f"[检验2] 半功率相对带宽 Δω/ω0 ≈ "
      f"{np.sum(resp > resp.max()/np.sqrt(2)) * (ratios[1]-ratios[0]):.2f} (离散扫描粗估)")
print(f"[检验2] 强迫同时的质量相对漂移 max = {max(mass_src):.3e} (零均值源不注入质量)")

# =====================================================================
# 检验 3：Lamb-Oseen 解析涡的涡度提取误差
# =====================================================================
N = 81
dxv = 25.0
ax = (np.arange(N) - (N - 1) / 2) * dxv
X, Y = np.meshgrid(ax, ax)
r = np.hypot(X, Y) + 1e-12
Gamma, rc = 1.0e4, 150.0
uth = Gamma / (2 * np.pi * r) * (1 - np.exp(-(r / rc) ** 2))
u_an = -uth * Y / r
v_an = uth * X / r
w_an = Gamma / (np.pi * rc ** 2) * np.exp(-(r / rc) ** 2)
gy_u, gx_u = np.gradient(u_an, dxv, dxv)
gy_v, gx_v = np.gradient(v_an, dxv, dxv)
w_num = gx_v - gy_u
err = np.linalg.norm(w_num - w_an) / np.linalg.norm(w_an)
print(f"[检验3] Lamb-Oseen 涡度 L2 相对误差={err:.3%} max|ω|解析={w_an.max():.4f} s^-1")

# =====================================================================
# 检验 4：一个非平凡的 QUBO（基数约束的涡核选择）
# =====================================================================
sub = 5
w = w_an[::sub, ::sub]
nyq, nxq = w.shape
n = nyq * nxq
cvec = (np.abs(w) / np.abs(w).max()).ravel()
K = 12
lam, mu = 0.5, 3.0
Q = np.zeros((n, n))
Q[np.diag_indices(n)] = -cvec
for i in range(nyq):
    for j in range(nxq):
        idx = i * nxq + j
        for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ni, nj = i + di, j + dj
            if 0 <= ni < nyq and 0 <= nj < nxq:
                Q[idx, ni * nxq + nj] += 0.5 * lam
Q += mu * (np.ones((n, 1)) @ np.ones((1, n)) - np.eye(n) * 1.0)
Q[np.diag_indices(n)] += mu * (1 - 2 * K)


def E(x, Qm=Q):
    return float(x @ Qm @ x)


def sa(Qm, sweeps=600, seed=0):
    nn = Qm.shape[0]
    rng = np.random.default_rng(seed)
    x = rng.integers(0, 2, nn)
    p = Qm @ x
    e = float(x @ p)
    bx, be = x.copy(), e
    T0 = float(np.abs(np.diag(Qm)).max())
    for s in range(sweeps):
        T = T0 * (1e-4 / T0) ** (s / max(sweeps - 1, 1))
        for i in rng.permutation(nn):
            d = 1 - 2 * x[i]
            dE = d * (Qm[i, i] + 2 * p[i] - 2 * Qm[i, i] * x[i])
            if dE <= 0 or rng.random() < np.exp(-dE / max(T, 1e-12)):
                x[i] = 1 - x[i]
                p += Qm[:, i] * d
                e += dE
                if e < be:
                    be, bx = e, x.copy()
    return bx, be


rng = np.random.default_rng(0)
randE = np.array([E(rng.integers(0, 2, n)) for _ in range(3000)])
bx, be = sa(Q, 800, 0)
bx2, be2 = sa(Q, 800, 1)
topK = np.zeros(n, dtype=int); topK[np.argsort(cvec)[-K:]] = 1
print(f"[检验4] 随机组态 E: mean={randE.mean():.2f} min={randE.min():.2f}")
print(f"[检验4] SA seed0 E={be:.3f} K={bx.sum()} | seed1 E={be2:.3f} K={bx2.sum()} | 贪心topK E={E(topK):.3f} K={topK.sum()}")
print(f"[检验4] E(0)={E(np.zeros(n,dtype=int)):.3f} E(1)={E(np.ones(n,dtype=int)):.3f} -> 非平凡")

# =====================================================================
# 图
# =====================================================================
fig, axs = plt.subplots(2, 2, figsize=(12, 8.5))
axs[0, 0].plot(np.arange(1, nsteps + 1), mass_hist / M0, lw=0.8)
axs[0, 0].set_title(f"Mass drift  max={mass_rel:.1e} (roundoff)")
axs[0, 0].set_xlabel("step"); axs[0, 0].set_ylabel(r"$\Delta M/M_0$"); axs[0, 0].grid(alpha=.3)
axs[0, 1].plot(freq, F / F.max()); axs[0, 1].axvline(1 / T_theo, color="r", ls="--", label=f"theory {T_theo:.0f}s")
axs[0, 1].set_xlim(0, 6e-3); axs[0, 1].set_title("Probe spectrum"); axs[0, 1].legend(); axs[0, 1].grid(alpha=.3)
axs[1, 0].plot(ratios, resp / resp.max(), "o-"); axs[1, 0].axvline(1.0, color="r", ls="--")
axs[1, 0].set_title("QSR resonance sweep"); axs[1, 0].set_xlabel(r"$\omega/\omega_0$"); axs[1, 0].grid(alpha=.3)
axs[1, 1].plot(ax / rc, w_an[N // 2, :] / w_an.max(), label="analytic")
axs[1, 1].plot(ax / rc, w_num[N // 2, :] / w_an.max(), "--", label="FD curl")
axs[1, 1].set_title(f"Vorticity, L2 err={err:.2%}"); axs[1, 1].set_xlabel("r/rc"); axs[1, 1].legend(); axs[1, 1].grid(alpha=.3)
plt.tight_layout()
plt.savefig("/workspace/quantweather_v2_validation.png", dpi=140)
print(f"[完成] 用时 {time.time()-t_start:.1f}s, 图已保存")
