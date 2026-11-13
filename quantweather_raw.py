import numpy as np
import pandas as pd
import openmeteo_requests
import requests_cache
from retry_requests import retry
from scipy.optimize import minimize

LAT, LON = 22.2765, 113.5670
nx, ny = 32, 32
dx, dy = 1000, 1000
dt = 2.0
nu = 0.25
g = 9.81
QSR_amplitude = 0.008
sim_steps = 60

cache_session = requests_cache.CachedSession('.cache', expire_after=3600)
retry_session = retry(cache_session, retries=5, backoff_factor=0.2)
openmeteo = openmeteo_requests.Client(session=retry_session)

url = "https://api.open-meteo.com/v1/forecast"
params = {
    "latitude": LAT,
    "longitude": LON,
    "hourly": ["temperature_2m", "wind_speed_10m", "wind_direction_10m", "pressure_msl"],
    "current": ["wind_speed_10m", "wind_direction_10m", "pressure_msl", "surface_pressure"]
}
responses = openmeteo.weather_api(url, params=params)
resp = responses[0]
curr = resp.Current()

wind_spd0 = curr.Variables(0).Value()
wind_dir0 = curr.Variables(1).Value()
p_surf0 = curr.Variables(3).Value()
theta = np.radians(wind_dir0)
u0 = wind_spd0 * np.sin(theta)
v0 = wind_spd0 * np.cos(theta)
H0 = p_surf0 / 12000.0

Q_src = np.zeros((ny, nx))
Q_src[12:20, 12:20] = QSR_amplitude

u = np.ones((ny, nx)) * u0
v = np.ones((ny, nx)) * v0
h = np.ones((ny, nx)) * H0


def fd_step(u, v, h, Q):
    un = u.copy()
    vn = v.copy()
    hn = h.copy()
    un[1:-1, 1:-1] = (u[1:-1, 1:-1] - dt * (
        u[1:-1, 1:-1] * (u[1:-1, 2:] - u[1:-1, :-2]) / (2 * dx) +
        v[1:-1, 1:-1] * (u[2:, 1:-1] - u[:-2, 1:-1]) / (2 * dy)
    ) + nu * dt * (
        (u[1:-1, 2:] - 2 * u[1:-1, 1:-1] + u[1:-1, :-2]) / (dx ** 2) +
        (u[2:, 1:-1] - 2 * u[1:-1, 1:-1] + u[:-2, 1:-1]) / (dy ** 2)
    ) - dt * g * (h[1:-1, 2:] - h[1:-1, :-2]) / (2 * dx))

    vn[1:-1, 1:-1] = (v[1:-1, 1:-1] - dt * (
        u[1:-1, 1:-1] * (v[1:-1, 2:] - v[1:-1, :-2]) / (2 * dx) +
        v[1:-1, 1:-1] * (v[2:, 1:-1] - v[:-2, 1:-1]) / (2 * dy)
    ) + nu * dt * (
        (v[1:-1, 2:] - 2 * v[1:-1, 1:-1] + v[1:-1, :-2]) / (dx ** 2) +
        (v[2:, 1:-1] - 2 * v[1:-1, 1:-1] + v[:-2, 1:-1]) / (dy ** 2)
    ) - dt * g * (h[2:, 1:-1] - h[:-2, 1:-1]) / (2 * dy))

    hn[1:-1, 1:-1] = (h[1:-1, 1:-1] - dt * (
        (un[1:-1, 2:] * h[1:-1, 2:] - un[1:-1, :-2] * h[1:-1, :-2]) / (2 * dx) +
        (vn[2:, 1:-1] * h[2:, 1:-1] - vn[:-2, 1:-1] * h[:-2, 1:-1]) / (2 * dy)
    ) + dt * Q[1:-1, 1:-1])

    un[[0, -1], :] = u0
    vn[[0, -1], :] = v0
    hn[[0, -1], :] = H0
    un[:, [0, -1]] = u0
    vn[:, [0, -1]] = v0
    hn[:, [0, -1]] = H0
    return un, vn, hn


for _ in range(sim_steps):
    u, v, h = fd_step(u, v, h, Q_src)

grid_size = nx
n_var = grid_size * grid_size


def build_qubo(u_field, v_field, h_field):
    Q = np.zeros((n_var, n_var))
    grad_u_y, grad_u_x = np.gradient(u_field)
    grad_v_y, grad_v_x = np.gradient(v_field)
    grad_h_y, grad_h_x = np.gradient(h_field)
    for i in range(grid_size):
        for j in range(grid_size):
            idx = i * grid_size + j
            mass_res = np.abs(grad_u_x[i, j] + grad_v_y[i, j])
            Q[idx, idx] = mass_res * 1.2 + np.sqrt(u_field[i, j] ** 2 + v_field[i, j] ** 2) * 0.4
            for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                ni, nj = i + di, j + dj
                if 0 <= ni < grid_size and 0 <= nj < grid_size:
                    nidx = ni * grid_size + nj
                    Q[idx, nidx] = -0.3 * np.abs(u_field[i, j] - u_field[ni, nj])
    return Q


Q_qubo = build_qubo(u, v, h)


def qubo_energy(x, Qmat):
    return x @ Qmat @ x


np.random.seed(0)
x0 = np.random.randint(0, 2, size=n_var)
res = minimize(qubo_energy, x0, args=(Q_qubo,), method='BFGS')
x_opt = np.clip(np.round(res.x), 0, 1).astype(int)

quantum_field = x_opt.reshape(grid_size, grid_size)

grad_v_y, grad_v_x = np.gradient(v)
grad_u_y, grad_u_x = np.gradient(u)
vorticity = grad_v_x - grad_u_y
mean_vort = np.mean(vorticity)
max_vort = np.max(np.abs(vorticity))

div_u = grad_u_x + grad_v_y
mass_error = np.mean(np.abs(div_u))

print("=" * 60)
print("QuantWeather 量子流体仿真结果报告")
print("=" * 60)
print(f"经典FD流场｜平均风速: {np.mean(np.sqrt(u ** 2 + v ** 2)):.3f} m/s")
print(f"经典FD流场｜平均旋度: {mean_vort:.6f} , 最大涡旋强度: {max_vort:.6f}")
print(f"全局质量守恒残差: {mass_error:.6f}")
print(f"QUBO最优组态能量值: {qubo_energy(x_opt, Q_qubo):.3f}")
print(f"量子场高相干节点占比: {np.sum(quantum_field) / n_var:.2%}")
print("=" * 60)
print("【反向拟合提示】")
print("1. vorticity数组为涡旋离散信号序列，可FFT提取本征频率")
print("2. 修改QSR_amplitude参数，扫描驻波耦合强度，观测涡旋变化")
print("3. FoLoToy采集气压/频谱时序，替换本API数据做真值校验")

# ---- 额外诊断（原脚本没有，用于审计）----
print("\n[诊断] H0 =", H0, " u0 =", u0, " v0 =", v0, " wind=", wind_spd0, " dir=", wind_dir0)
print("[诊断] res.success =", res.success, "| msg =", str(res.message)[:120])
print("[诊断] res.fun =", res.fun)
print("[诊断] x_opt min/max =", x_opt.min(), x_opt.max(), "| 非整数(round前)极值 =", res.x.min(), res.x.max())
print("[诊断] Q 对称性 max|Q-Q^T| =", np.abs(Q_qubo - Q_qubo.T).max())
w = np.linalg.eigvalsh((Q_qubo + Q_qubo.T) / 2)
print("[诊断] Q 对称化最小特征值 =", w.min(), " 最大 =", w.max())
print("[诊断] h 场 min/max/mean =", h.min(), h.max(), h.mean())
print("[诊断] u 场 min/max =", u.min(), u.max(), " | v 场 min/max =", v.min(), v.max())
print("[诊断] 初始总能(质量) vs 末态 =", (np.ones((ny,nx))*H0).sum(), h.sum())
