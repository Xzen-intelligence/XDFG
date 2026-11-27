"""
Exp G — Plotly 交互式 HTML 报告生成器
重新生成所需数据（k_true 漂移 + 噪声梯度 + 策略对比），不依赖旧 CSV
"""
import sys, math
sys.path.insert(0, "/workspace")
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from xzen_v4_core import (
    SIMULATION_MODE, TruthObs, TruthSource, XZENAgent,
    FalsifyStrategy, GaussianNoiseInjector, SimulationHistory,
)

assert SIMULATION_MODE

# ════════════════════════════════════════════════════════════════════════════════
# 数据 1: k_true 漂移（Landau logistic）
# ════════════════════════════════════════════════════════════════════════════════
def k_true_landau(R, k_high=15.0, k_low=8.44, R_c=0.50, w=0.04):
    return k_low + (k_high - k_low) / (1.0 + math.exp(-(R - R_c) / w))

R_list = list(np.arange(0.25, 1.51, 0.05))
k_vals = [k_true_landau(R) for R in R_list]
dev_vals = [abs(-15.0 - (-k)) for k in k_vals]
severe_flags = [d > 3.96 for d in dev_vals]
passed_flags = [d <= 1.8 for d in dev_vals]

# ════════════════════════════════════════════════════════════════════════════════
# 数据 2: 噪声梯度鲁棒性（重跑）
# ════════════════════════════════════════════════════════════════════════════════
boundary_dataset = [
    {"id":"B01","input":{"R":1.0,"gamma":1,"dist":0.7,"sst":27.0,"cape":2300,"tide":-0.38,"press":1008},
     "truth":{"energy_curvature_conserve":-13.30,"grid_sigma_range":143.20,"extreme_event_alert":0.59}},
    {"id":"B02","input":{"R":0.6,"gamma":2,"dist":0.15,"sst":26.8,"cape":2100,"tide":-0.30,"press":1010},
     "truth":{"energy_curvature_conserve":-14.60,"grid_sigma_range":540.00,"extreme_event_alert":0.57}},
    {"id":"B03","input":{"R":0.7,"gamma":1,"dist":8.0,"sst":27.3,"cape":2500,"tide":-0.42,"press":1006},
     "truth":{"energy_curvature_conserve":-14.10,"grid_sigma_range":41.50,"extreme_event_alert":0.63}},
    {"id":"B04","input":{"R":0.45,"gamma":1,"dist":0.6,"sst":27.5,"cape":2400,"tide":-0.40,"press":1007},
     "truth":{"energy_curvature_conserve":-9.90,"grid_sigma_range":152.00,"extreme_event_alert":0.61}},
    {"id":"B05","input":{"R":0.55,"gamma":1,"dist":0.55,"sst":26.9,"cape":2250,"tide":-0.36,"press":1009},
     "truth":{"energy_curvature_conserve":-14.50,"grid_sigma_range":158.00,"extreme_event_alert":0.60}},
    {"id":"B06","input":{"R":0.65,"gamma":2,"dist":0.65,"sst":29.2,"cape":4200,"tide":-0.85,"press":988},
     "truth":{"energy_curvature_conserve":-13.80,"grid_sigma_range":272.00,"extreme_event_alert":0.84}},
    {"id":"B07","input":{"R":0.5,"gamma":0,"dist":0.4,"sst":26.2,"cape":1100,"tide":-0.22,"press":1013},
     "truth":{"energy_curvature_conserve":-14.70,"grid_sigma_range":18.50,"extreme_event_alert":0.41}},
    {"id":"B08","input":{"R":0.9,"gamma":1,"dist":0.6,"sst":27.1,"cape":2350,"tide":-0.37,"press":1007},
     "truth":{"energy_curvature_conserve":-13.90,"grid_sigma_range":82.00,"extreme_event_alert":0.62}},
]

noise_levels = [0.0, 0.01, 0.02, 0.05, 0.08, 0.12, 0.20]
ew_hit_rates = []
fix_ham_counts = []
avg_decays = []
for std_r in noise_levels:
    injector = GaussianNoiseInjector(std_ratio=max(std_r, 1e-9), seed=42)
    hist = SimulationHistory(f"/tmp/_noise_{std_r}.jsonl")
    agent = XZENAgent(strategy=FalsifyStrategy.CONSERVATIVE, history=hist)
    hits, fix_n, decays = 0, 0, []
    for s in boundary_dataset:
        clean = TruthObs(values=s["truth"], source=TruthSource.MANUAL_SANDBOX)
        noisy = injector.apply(clean) if std_r > 0 else clean
        r = agent.run_cycle(s["id"], s["input"], noisy)
        decays.append(r.decay_factor)
        if r.hamilton_correction: fix_n += 1
        for pr in r.per_prophecy:
            if pr["prophecy"] == "extreme_event_alert":
                hits += int(pr["passed"])
    ew_hit_rates.append(hits / len(boundary_dataset) * 100)
    fix_ham_counts.append(fix_n)
    avg_decays.append(sum(decays) / len(decays))

# ════════════════════════════════════════════════════════════════════════════════
# 数据 3: 策略对比衰减分布（重跑）
# ════════════════════════════════════════════════════════════════════════════════
case_ids = [s["id"] for s in boundary_dataset]
decay_cons, decay_agg = [], []
for s in boundary_dataset:
    truth = TruthObs(values=s["truth"], source=TruthSource.MANUAL_SANDBOX)
    a1 = XZENAgent(strategy=FalsifyStrategy.CONSERVATIVE, history=SimulationHistory("/tmp/_c.jsonl"))
    r1 = a1.run_cycle(s["id"], s["input"], truth)
    decay_cons.append(r1.decay_factor)
    a2 = XZENAgent(strategy=FalsifyStrategy.AGGRESSIVE, history=SimulationHistory("/tmp/_a.jsonl"))
    r2 = a2.run_cycle(s["id"], s["input"], truth)
    decay_agg.append(r2.decay_factor)

# ════════════════════════════════════════════════════════════════════════════════
# 数据 4: 多轮迭代累积衰减轨迹（B04）
# ════════════════════════════════════════════════════════════════════════════════
cycles = list(range(1, 11))
cons_amp = [0.65 ** c for c in cycles]
agg_amp = [0.50 ** c for c in cycles]

# ════════════════════════════════════════════════════════════════════════════════
# 构建 Plotly 报告
# ════════════════════════════════════════════════════════════════════════════════
fig = make_subplots(
    rows=3, cols=2,
    subplot_titles=(
        "<b>Exp E · k_true Landau logistic 相变过渡</b>",
        "<b>Exp E · deviation vs R + 严重失效阈值</b>",
        "<b>Exp C · 噪声梯度 → EW 命中率</b>",
        "<b>Exp C · 噪声梯度 → 平均衰减 / fix_ham 计数</b>",
        "<b>Exp A · 保守 vs 激进 单轮衰减对比</b>",
        "<b>Exp H · B04 多轮累积振幅衰减轨迹</b>",
    ),
    specs=[
        [{"type": "scatter"}, {"type": "scatter"}],
        [{"type": "scatter"}, {"type": "scatter"}],
        [{"type": "bar"},     {"type": "scatter"}],
    ],
    vertical_spacing=0.10,
    horizontal_spacing=0.10,
)

# (1,1) k_true 轨迹
fig.add_trace(go.Scatter(x=R_list, y=k_vals, mode="lines+markers",
                         name="k_true(R)", line=dict(color="steelblue", width=2.5),
                         marker=dict(size=5)), row=1, col=1)
fig.add_hline(y=15.0, line_dash="dash", line_color="gray",
              annotation_text="k_model=15", row=1, col=1)
# 严重失效区高亮
severe_R = [R for R, s in zip(R_list, severe_flags) if s]
severe_k = [k for k, s in zip(k_vals, severe_flags) if s]
if severe_R:
    fig.add_trace(go.Scatter(x=severe_R, y=severe_k, mode="markers",
                             name="严重失效区", marker=dict(color="red", size=10, symbol="x")), row=1, col=1)
# B04 锚点
fig.add_trace(go.Scatter(x=[0.45], y=[k_true_landau(0.45)], mode="markers+text",
                         name="B04 锚点", marker=dict(color="darkred", size=14, symbol="star"),
                         text=["B04"], textposition="top center"), row=1, col=1)

# (1,2) deviation
fig.add_trace(go.Scatter(x=R_list, y=dev_vals, mode="lines+markers",
                         name="|pred-truth|", line=dict(color="crimson", width=2.5),
                         fill="tozeroy", fillcolor="rgba(220,20,60,0.1)"), row=1, col=2)
fig.add_hline(y=1.8, line_dash="dash", line_color="orange",
              annotation_text="tolerance=1.8", row=1, col=2)
fig.add_hline(y=3.96, line_dash="dash", line_color="red",
              annotation_text="severe=3.96", row=1, col=2)

# (2,1) 噪声 → EW 命中率
fig.add_trace(go.Scatter(x=[n*100 for n in noise_levels], y=ew_hit_rates,
                         mode="lines+markers", name="EW命中率",
                         line=dict(color="green", width=2.5),
                         marker=dict(size=8)), row=2, col=1)
fig.add_hline(y=87.5, line_dash="dot", line_color="lightgray",
              annotation_text="纯净基线 87.5%", row=2, col=1)

# (2,2) 噪声 → 平均衰减 + fix_ham
fig.add_trace(go.Scatter(x=[n*100 for n in noise_levels], y=avg_decays,
                         mode="lines+markers", name="平均衰减",
                         line=dict(color="purple", width=2)), row=2, col=2)
fig.add_trace(go.Scatter(x=[n*100 for n in noise_levels], y=fix_ham_counts,
                         mode="lines+markers", name="fix_ham计数",
                         line=dict(color="red", width=2, dash="dot"),
                         yaxis="y2"), row=2, col=2)

# (3,1) 策略对比
fig.add_trace(go.Bar(x=case_ids, y=decay_cons, name="conservative",
                     marker_color="lightblue", opacity=0.85), row=3, col=1)
fig.add_trace(go.Bar(x=case_ids, y=decay_agg, name="aggressive",
                     marker_color="salmon", opacity=0.85), row=3, col=1)

# (3,2) 多轮累积衰减
fig.add_trace(go.Scatter(x=cycles, y=cons_amp, mode="lines+markers",
                         name="cons (0.65^n)", line=dict(color="steelblue", width=2.5)), row=3, col=2)
fig.add_trace(go.Scatter(x=cycles, y=agg_amp, mode="lines+markers",
                         name="agg (0.50^n)", line=dict(color="crimson", width=2.5)), row=3, col=2)
fig.add_hline(y=0.01, line_dash="dot", line_color="gray",
              annotation_text="1% 残余振幅", row=3, col=2)

# 轴标签
fig.update_xaxes(title_text="R (曲率半径)", row=1, col=1)
fig.update_yaxes(title_text="k_true", row=1, col=1)
fig.update_xaxes(title_text="R", row=1, col=2)
fig.update_yaxes(title_text="deviation", row=1, col=2)
fig.update_xaxes(title_text="噪声 σ/|v| (%)", row=2, col=1)
fig.update_yaxes(title_text="EW 命中率 (%)", row=2, col=1)
fig.update_xaxes(title_text="噪声 σ/|v| (%)", row=2, col=2)
fig.update_yaxes(title_text="衰减系数", row=2, col=2)
fig.update_xaxes(title_text="案例", row=3, col=1)
fig.update_yaxes(title_text="单轮衰减", row=3, col=1)
fig.update_xaxes(title_text="迭代轮次", row=3, col=2)
fig.update_yaxes(title_text="累积振幅 (log)", type="log", row=3, col=2)

fig.update_layout(
    title=dict(
        text="<b>XZEN‑AGENT V4 仿真实验综合报告</b><br>"
             "<sub>SIMULATION_MODE=True · 全内存仿真 · 无量子硬件 · 6 视图</sub>",
        x=0.5, font=dict(size=18),
    ),
    height=1200,
    showlegend=True,
    template="plotly_white",
    font=dict(family="Arial, sans-serif", size=12),
)

out_html = "/workspace/xzen_report.html"
fig.write_html(out_html, include_plotlyjs="cdn")
print(f"✅ Plotly 交互式报告: {out_html}")
print(f"   6 子图: k_true轨迹 / deviation / 噪声命中率 / 噪声衰减 / 策略对比 / 多轮累积")

# 同时导出 PNG（需 kaleido）
try:
    fig.write_image("/workspace/xzen_report.png", width=1400, height=1200, scale=2)
    print(f"✅ PNG 静态版: /workspace/xzen_report.png")
except Exception as e:
    print(f"⚠️ PNG 导出需要 kaleido: pip install kaleido ({type(e).__name__})")
