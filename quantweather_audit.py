"""QuantWeather 原始链路审计：把每个阶段的"物理声称"换成可证伪的数字。"""
import time
import numpy as np
from scipy.optimize import minimize

np.set_printoptions(precision=4, suppress=True)

# ---------------- 原始配置（与用户脚本一致） ----------------
LAT, LON = 22.2765, 113.5670
nx = ny = 32
dx = dy = 1000.0
dt = 2.0
nu = 0.25
g = 9.81
QSR_amplitude = 0.008
sim_steps = 60

# 沙箱内 api.open-meteo.com 不可达（curl 60s 超时）。用珠海香洲同期典型实测值代替，便于复现。
wind_spd0, wind_dir0, p_surf0 = 3.4, 120.0, 100820.0
theta = np.radians(wind_dir0)
u0 = wind_spd0 * np.sin(theta)
v0 = wind_spd0 * np.cos(theta)
H0 = p_surf0 / 12000.0
print(f"[输入] 风速={wind_spd0} m/s 风向={wind_dir0}° -> u0={u0:.4f} v0={v0:.4f} | H0={H0:.4f} m")
c0 = np.sqrt(g * H0)
print(f"[量纲] 重力波速 c0=sqrt(gH0)={c0:.3f} m/s | 域长 L={nx*dx/1000:.1f} km | "
      f"基频周期 2L/c0={2*nx*dx/c0:.0f} s | 模拟总时长={sim_steps*dt:.0f} s")
print(f"[CFL] advective={max(abs(u0),abs(v0))*dt/dx:.4f} gravity={c0*dt/dx:.4f} "
      f"diffusive={nu*dt/dx**2:.3e} cell_Peclet={max(abs(u0),abs(v0))*dx/nu:.1f}")

Q_src = np.zeros((ny, nx))
Q_src[12:20, 12:20] = QSR_amplitude


def fd_step(u, v, h, Q):
    un = u.copy(); vn = v.copy(); hn = h.copy()
    un[1:-1, 1:-1] = (u[1:-1, 1:-1] - dt * (
        u[1:-1, 1:-1] * (u[1:-1, 2:] - u[1:-1, :-2]) / (2 * dx) +
        v[1:-1, 1:-1] * (u[2:, 1:-1] - u[:-2, 1:-1]) / (2 * dy)
    ) + nu * dt * (
        (u[1:-1, 2:] - 2 * u[1:-1, 1:-1] + u[1:-1, :-2]) / dx ** 2 +
        (u[2:, 1:-1] - 2 * u[1:-1, 1:-1] + u[:-2, 1:-1]) / dy ** 2
    ) - dt * g * (h[1:-1, 2:] - h[1:-1, :-2]) / (2 * dx))

    vn[1:-1, 1:-1] = (v[1:-1, 1:-1] - dt * (
        u[1:-1, 1:-1] * (v[1:-1, 2:] - v[1:-1, :-2]) / (2 * dx) +
        v[1:-1, 1:-1] * (v[2:, 1:-1] - v[:-2, 1:-1]) / (2 * dy)
    ) + nu * dt * (
        (v[1:-1, 2:] - 2 * v[1:-1, 1:-1] + v[1:-1, :-2]) / dx ** 2 +
        (v[2:, 1:-1] - 2 * v[1:-1, 1:-1] + v[:-2, 1:-1]) / dy ** 2
    ) - dt * g * (h[2:, 1:-1] - h[:-2, 1:-1]) / (2 * dy))

    hn[1:-1, 1:-1] = (h[1:-1, 1:-1] - dt * (
        (un[1:-1, 2:] * h[1:-1, 2:] - un[1:-1, :-2] * h[1:-1, :-2]) / (2 * dx) +
        (vn[2:, 1:-1] * h[2:, 1:-1] - vn[:-2, 1:-1] * h[:-2, 1:-1]) / (2 * dy)
    ) + dt * Q[1:-1, 1:-1])

    un[[0, -1], :] = u0; vn[[0, -1], :] = v0; hn[[0, -1], :] = H0
    un[:, [0, -1]] = u0; vn[:, [0, -1]] = v0; hn[:, [0, -1]] = H0
    return un, vn, hn


u = np.ones((ny, nx)) * u0
v = np.ones((ny, nx)) * v0
h = np.ones((ny, nx)) * H0
M0 = h.sum() * dx * dy
E0 = (0.5 * h * (u ** 2 + v ** 2) + 0.5 * g * h ** 2).sum() * dx * dy

for k in range(1, sim_steps + 1):
    u, v, h = fd_step(u, v, h, Q_src)
    if k % 10 == 0:
        M = h.sum() * dx * dy
        E = (0.5 * h * (u ** 2 + v ** 2) + 0.5 * g * h ** 2).sum() * dx * dy
        print(f"[Step {k:3d}] max|u|={np.abs(u).max():.4e} max|v|={np.abs(v).max():.4e} "
              f"max|h-H0|={np.abs(h-H0).max():.3e} "
              f"mass_drift={(M-M0)/M0:+.3e} energy_drift={(E-E0)/E0:+.3e}")

M_src_theory = QSR_amplitude * 8 * 8 * dt * sim_steps * dx * dy
print(f"[质量账] 源项理论注入体积={(QSR_amplitude*8*8*dt*sim_steps*dx*dy):.3e} m^3 "
      f"(相对 {(M_src_theory/M0):.3e}); 实际总质量变化={(h.sum()*dx*dy-M0):.3e} m^3")
Hi = h[8:-8, 8:-8]
print(f"[h 场] min={h.min():.4f} max={h.max():.4f} (H0={H0:.4f})")

grad_v_y, grad_v_x = np.gradient(v)
grad_u_y, grad_u_x = np.gradient(u)
vorticity = grad_v_x - grad_u_y
div_u = grad_u_x + grad_v_y
print(f"[原始指标] mean|div u|={np.mean(np.abs(div_u)):.3e} (单位: (m/s)/格, 非 1/s)")
print(f"[原始指标] mean vorticity={np.mean(vorticity):.3e} max|vorticity|={np.max(np.abs(vorticity)):.3e}")
print(f"[原始指标] 各向异性比 max|vort|/mean|vort|={np.max(np.abs(vorticity))/max(np.mean(np.abs(vorticity)),1e-30):.1f}")

# ---------------- QUBO 审计 ----------------
n_var = nx * ny


def build_qubo(u_field, v_field, h_field):
    Q = np.zeros((n_var, n_var))
    gy_u, gx_u = np.gradient(u_field)
    gy_v, gx_v = np.gradient(v_field)
    gy_h, gx_h = np.gradient(h_field)
    for i in range(nx):
        for j in range(ny):
            idx = i * nx + j
            mass_res = abs(gx_u[i, j] + gy_v[i, j])
            Q[idx, idx] = mass_res * 1.2 + np.hypot(u_field[i, j], v_field[i, j]) * 0.4
            for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                ni, nj = i + di, j + dj
                if 0 <= ni < nx and 0 <= nj < ny:
                    Q[idx, ni * nx + nj] = -0.3 * abs(u_field[i, j] - u_field[ni, nj])
    return Q


Qm = build_qubo(u, v, h)
diag = np.diag(Qm)
off = Qm - np.diag(diag)
print(f"[QUBO] shape={Qm.shape} 非零密度={np.count_nonzero(Qm)/Qm.size:.4%} "
      f"|Q-Q^T|max={np.abs(Qm-Qm.T).max():.3e}")
print(f"[QUBO] 对角 min/mean/max = {diag.min():.4f} / {diag.mean():.4f} / {diag.max():.4f}")
print(f"[QUBO] 非对角 |J| max/mean(nonzero) = {np.abs(off).max():.3e} / "
      f"{np.abs(off[np.abs(off)>0]).mean():.3e}")
print(f"[QUBO] 耦合/对角 量级比 = {np.abs(off).max()/diag.mean():.3e}  (<<1 时耦合约等于噪声)")
w = np.linalg.eigvalsh((Qm + Qm.T) / 2)
print(f"[QUBO] 对称化谱: lambda_min={w.min():+.4f} lambda_max={w.max():+.4f} "
      f"负特征值个数={int((w<0).sum())}")


def E(x, Qmat=Qm):
    return float(x @ Qmat @ x)


rng = np.random.default_rng(0)
rand_E = np.array([E(rng.integers(0, 2, n_var)) for _ in range(5000)])
print(f"[QUBO] 随机组态能量: mean={rand_E.mean():.2f} std={rand_E.std():.2f} min={rand_E.min():.2f}")
print(f"[QUBO] 全零组态 E(0)={E(np.zeros(n_var, dtype=int)):.2f} ; 全一组态 E(1)={E(np.ones(n_var, dtype=int)):.2f}")

for seed in (0, 1, 2):
    r2 = np.random.default_rng(seed)
    x0s = r2.integers(0, 2, n_var)
    t0 = time.time()
    res = minimize(E, x0s, args=(Qm,), method='BFGS', options={'maxiter': 200})
    xr = np.clip(np.round(res.x), 0, 1).astype(int)
    print(f"[BFGS seed={seed}] success={res.success} iter={getattr(res,'nit','?')} "
          f"time={time.time()-t0:.1f}s | res.x范围=[{res.x.min():.3e},{res.x.max():.3e}] "
          f"| res.fun={res.fun:.3e} | 取整后E={E(xr):.3f} | ones占比={xr.mean():.1%}")


# 真正的组合优化：模拟退火（逐位翻转 + 增量能量）
def sa(Qmat, sweeps=300, T0=None, T1=1e-4, seed=0):
    n = Qmat.shape[0]
    r = np.random.default_rng(seed)
    x = r.integers(0, 2, n)
    p = Qmat @ x
    e = float(x @ p)
    best_x, best_e = x.copy(), e
    T0 = T0 if T0 is not None else float(max(np.abs(np.diag(Qmat)).max(), 1e-12))
    for s in range(sweeps):
        T = T0 * (T1 / T0) ** (s / max(sweeps - 1, 1))
        order = r.permutation(n)
        for i in order:
            d = 1 - 2 * x[i]
            dE = d * (Qmat[i, i] + 2 * p[i] - 2 * Qmat[i, i] * x[i])
            if dE <= 0 or r.random() < np.exp(-dE / max(T, 1e-12)):
                x[i] = 1 - x[i]
                p += Qmat[:, i] * d
                e += dE
                if e < best_e:
                    best_e, best_x = e, x.copy()
    return best_x, best_e


t0 = time.time()
bx, be = sa(Qm, sweeps=400, seed=0)
print(f"[SA] best_E={be:.3f} ones占比={bx.mean():.2%} time={time.time()-t0:.1f}s | "
      f"是否优于全零: {be < 0}")
print(f"[SA] 若 best_E>=0 则平凡解 x=0 已是全局最优 -> QUBO 无组合结构可利用")

qf = bx.reshape(nx, ny)
print(f"[相关性] corr(quantum_field, |vorticity|) = "
      f"{np.corrcoef(qf.ravel(), np.abs(vorticity).ravel())[0,1]:+.4f}")
print(f"[相关性] corr(quantum_field, 1/div残差) = "
      f"{np.corrcoef(qf.ravel(), (1/(np.abs(div_u)+1e-12)).ravel())[0,1]:+.4f}")
