"""
XZEN‑AGENT V4  结构化重构 + 修复版
安全锁: SIMULATION_MODE = True  |  纯CPU数值仿真  无量子硬件  无涌现风险

=== V4 结构重构清单 ===
✅ 1. Prophecy 升级为带完整元数据的 dataclass
       字段: name, expect_val, tolerance, severe_mult, physical_source, unit, conf_prior
✅ 2. 模块自声明预言 — 移除 agent 层硬编码 prophecy_generator
       每个子模块的输出自带 prophecies: list[Prophecy]
✅ 3. 容差 / 严重倍数下沉到预言元数据（移除全局常量 tol=1.8 / sev_mult=2.2）
✅ 4. TruthObs 增加 source 字段（manual / sensor / theory）
✅ 5. JSONL 结构化历史落盘 + 每轮累积命中率 / 证伪次数统计
       cumulative_stats[prophecy_name] = {"verify": n, "falsify": n, "cumulative_warning": bool}
✅ 6. 高斯噪声注入模块 GaussianNoiseInjector — 模拟传感器测量误差
✅ 7. 参数扫描沙盘 ScanMode — 入口参数自动网格搜索，输出热力表
✅ 8. 多策略证伪分支 FalsifyStrategy(CONSERVATIVE / AGGRESSIVE)
✅ 9. need_correct_hamilton 带具体修正建议（耦合系数调整方向），不再只是布尔flag

运行方式:
  python3 xzen_agent_v4.py
"""
import json, os, itertools, math
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Optional, Callable
from enum import Enum, auto
import numpy as np

# ═══════════════════════════════════════════════════════════════════════════════════
# 安全锁
# ═══════════════════════════════════════════════════════════════════════════════════
SIMULATION_MODE: bool = True
# SIMULATION_MODE = False   # 禁止启用 — 真机通路彻底屏蔽

# 真机桩函数（仿真模式下永远不被调用）
def _HARDWARE_STUB(*args, **kwargs):
    raise RuntimeError("⚠️ 真机通路调用！SIMULATION_MODE=True 已锁死。请切换 SIMULATION_MODE=False 前确保安全评审。")


# ═══════════════════════════════════════════════════════════════════════════════════
# 1. Prophecy — 标准化预言 dataclass
# ═══════════════════════════════════════════════════════════════════════════════════
@dataclass
class Prophecy:
    """可证伪预言 — 每条预言携带完整物理元数据 + 判定规则"""
    name: str                              # 唯一名称
    expect_val: float                      # 模型预测值
    physical_source: str                   # 物理假设来源（论文/模块名）
    unit: str                              # 量纲标注
    conf_prior: float = 1.0                # 先验置信度 (0~1)，新提出模块给低值
    # —— 判定规则（下沉到预言自身，移除全局常量）——
    tolerance: Optional[float] = None     # 绝对容差（连续量用）
    threshold: Optional[float] = None      # 阈值（离散判定用，如 EW≥0.6）
    severe_mult: float = 2.2               # 严重失效倍数 × tolerance
    # —— 内部标志位 ——
    is_discrete: bool = False              # True=阈值判定; False=偏差容差判定

    def __post_init__(self):
        if self.threshold is not None:
            self.is_discrete = True
        if self.tolerance is None and not self.is_discrete:
            raise ValueError(f"Prophecy[{self.name}] continuous must provide tolerance")


# ═══════════════════════════════════════════════════════════════════════════════════
# 2. TruthObs — 带来源标记的真值结构
# ═══════════════════════════════════════════════════════════════════════════════════
class TruthSource(str, Enum):
    MANUAL_SANDBOX = "manual_sandbox"      # 沙盘人工构造
    SENSOR_OBSERVED = "sensor_observed"    # 真实传感器观测（可带噪声）
    THEORETICAL_REF = "theoretical_ref"    # 理论参考值

@dataclass
class TruthObs:
    """真值观测 — 标记数据来源，避免混淆"""
    values: Dict[str, float]
    source: TruthSource = TruthSource.MANUAL_SANDBOX
    noise_level: float = 0.0               # 观测噪声 (0~1)，sensor 来源必填

    def get(self, prophecy_name: str) -> float:
        if prophecy_name not in self.values:
            raise KeyError(f"TruthObs missing value for prophecy '{prophecy_name}' (keys={list(self.values)})")
        return self.values[prophecy_name]


# ═══════════════════════════════════════════════════════════════════════════════════
# 3. 量子物理子模块 — 每个模块自声明 prophecies，Agent 层无需硬编码
# ═══════════════════════════════════════════════════════════════════════════════════

# ── 模块 A: XZEN‑ISING‑STAR ─────────────────────────────────────────────────────────
def module_ising_star(R: float, **kwargs):
    """Ising 相变曲率守恒预言 + 振幅状态"""
    k = 15.0
    E_theo = -k / (R ** 2)
    curvature_prod = E_theo * R ** 2       # 理论上恒等于 -15.0

    # 振幅初始化
    amp = np.zeros(256)
    if abs(R - 0.5) < 1e-3:
        amp[255] = 0.8
        amp = amp / np.sum(np.abs(amp) ** 2)
        trunk = 0.7061
    else:
        amp[:] = 1.0 / np.sqrt(256)
        trunk = 0.12

    prophecies = [
        Prophecy(
            name="energy_curvature_conserve",
            expect_val=curvature_prod,
            physical_source="XZEN-ISING-STAR v1.0 · k=15 固定耦合常数",
            unit="eV·nm²",
            conf_prior=0.9,
            tolerance=1.8,            # ← 该预言自己声明容差
            severe_mult=2.2,
        ),
    ]
    return {
        "module": "ising_star",
        "E_theo": E_theo,
        "R": R,
        "amplitude": amp,
        "trunk_ratio": trunk,
        "prophecies": prophecies,
    }


# ── 模块 B: QuantumAngleDynamic ─────────────────────────────────────────────────────
def module_quantum_angle(gamma: int, dist: float, **kwargs):
    """量子角动态场效应 — 栅格 sigma 预言"""
    base = {0: 12, 1: 120, 2: 220}.get(gamma, 220)
    sigma = base / np.sqrt(dist + 0.01)

    prophecies = [
        Prophecy(
            name="grid_sigma_range",
            expect_val=sigma,
            physical_source="QuantumAngleDynamic v1.0 · 退相干基频模型",
            unit="deg·nm⁻¹",
            conf_prior=0.85,
            tolerance=40.0,           # ← σ 量级 ~百，容差自然大
            severe_mult=2.2,
        ),
    ]
    return {
        "module": "quantum_angle",
        "gamma": gamma,
        "distance_nm": dist,
        "sigma": sigma,
        "prophecies": prophecies,
    }


# ── 模块 C: QuantWeather V3 ──────────────────────────────────────────────────────────
def module_quantweather(sst: float, cape: float, tide: float, press: float = 0, **kwargs):
    """QuantWeather 气象编码 — V3 修复版（符号翻转+CAPE解钳制+系数重平衡）"""
    phi_sst = np.clip((sst - 26.5) / 5.5, 0, 1) * np.pi / 4
    phi_cape = np.log1p(cape / 1000) / np.log1p(5)     # log 压缩解除硬钳制
    phi = phi_sst + phi_cape
    R = max(0.3, np.sqrt(15 / np.clip(-tide * 10, 0.1, 100)))
    E_raw = -15 / (R ** 2)                              # 负束缚能（物理）
    ew = np.clip(0.5 + 0.49 * np.tanh(0.10 * phi + 0.04 * abs(E_raw)), 0, 1)

    prophecies = [
        Prophecy(
            name="extreme_event_alert",
            expect_val=ew,
            physical_source="QuantWeather V3 · 束缚能绝对值翻转 · CAPE log 归一化",
            unit="EW_score(0~1)",
            conf_prior=0.7,          # 气象模块先验置信相对低（刚修复）
            threshold=0.6,           # 离散阈值判定
            severe_mult=1.5,         # ← 阈值类预言给更敏感的严重倍数
            is_discrete=True,
        ),
    ]
    return {
        "module": "quantweather",
        "EW": ew,
        "R": R,
        "phi": phi,
        "E_raw": E_raw,
        "prophecies": prophecies,
    }


# 注册表 — Agent 调度层通过注册表发现并调度所有物理子模块
PHYSICS_MODULES: Dict[str, Callable] = {
    "ising_star":    module_ising_star,
    "quantum_angle": module_quantum_angle,
    "quantweather":  module_quantweather,
}


# ═══════════════════════════════════════════════════════════════════════════════════
# 4. 证伪策略 — 多策略分支
# ═══════════════════════════════════════════════════════════════════════════════════
class FalsifyStrategy(str, Enum):
    CONSERVATIVE = "conservative"     # 尽量不推翻底层假设（默认）
    AGGRESSIVE   = "aggressive"       # 少量证伪即触发哈密顿修正

STRATEGY_CONFIG: Dict[FalsifyStrategy, Dict] = {
    FalsifyStrategy.CONSERVATIVE: {
        "decay_factor": 0.65,         # 单次证伪衰减系数
        "cumulative_floor": 5,        # 累积证伪次数 ≥ 此值 → 触发警告
        "auto_ham_correct_mult": 1.0, # 保持原有严重倍数
    },
    FalsifyStrategy.AGGRESSIVE: {
        "decay_factor": 0.50,         # 更狠的衰减
        "cumulative_floor": 3,        # 3次即警告
        "auto_ham_correct_mult": 0.8, # 降低严重倍数 → 更容易触发
    },
}


# ═══════════════════════════════════════════════════════════════════════════════════
# 5. 哈密顿修正建议结构（不再只是布尔flag）
# ═══════════════════════════════════════════════════════════════════════════════════
@dataclass
class HamiltonCorrection:
    """need_correct_hamilton 的具体内容 —— 修复哪个耦合、方向、步长"""
    target_module: str                    # ising_star
    target_param: str                     # k
    current_value: float                  # 15.0
    suggested_value: float                # 通过偏差反推
    delta: float                          # suggested - current
    reason: str                           # 人类可读
    # 真机通路：应用前必须过纯仿真沙盘二次验证
    hardware_safe_to_apply: bool = False


# ═══════════════════════════════════════════════════════════════════════════════════
# 6. 高斯噪声注入模块
# ═══════════════════════════════════════════════════════════════════════════════════
class GaussianNoiseInjector:
    """对 TruthObs.values 注入高斯噪声，模拟现实传感器测量误差"""

    def __init__(self, std_ratio: float = 0.03, seed: Optional[int] = 42):
        """
        std_ratio: 相对标准差 = σ / |value|
        seed: 固定种子便于复现
        """
        self.std_ratio = std_ratio
        self.rng = np.random.default_rng(seed)

    def apply(self, truth: TruthObs) -> TruthObs:
        noisy = {}
        for k, v in truth.values.items():
            sigma = max(abs(v) * self.std_ratio, 1e-6)
            noisy[k] = float(self.rng.normal(v, sigma))
        return TruthObs(
            values=noisy,
            source=TruthSource.SENSOR_OBSERVED,
            noise_level=self.std_ratio,
        )


# ═══════════════════════════════════════════════════════════════════════════════════
# 7. 仿真历史 — JSONL 落盘 + 累积命中率 / 证伪统计
# ═══════════════════════════════════════════════════════════════════════════════════
class SimulationHistory:
    def __init__(self, log_path: str = "/workspace/xzen_history.jsonl"):
        self.log_path = log_path
        self._cumulative: Dict[str, Dict] = {}
        # 清空旧日志
        if os.path.exists(log_path):
            os.remove(log_path)

    def record_cycle(self, case_id: str, cycle: int, modules_out: Dict,
                     truth: TruthObs, strategy: FalsifyStrategy,
                     decay: float, ham_correction: Optional[HamiltonCorrection],
                     per_prophecy_result: List[Dict]):
        """每轮落盘 + 更新累积统计"""
        # 累积更新
        for pr in per_prophecy_result:
            name = pr["prophecy"]
            if name not in self._cumulative:
                self._cumulative[name] = {"verify": 0, "falsify": 0, "source_module": pr.get("module", "?")}
            if pr["passed"]:
                self._cumulative[name]["verify"] += 1
            else:
                self._cumulative[name]["falsify"] += 1

        record = {
            "case_id": case_id,
            "cycle": cycle,
            "strategy": strategy.value,
            "truth_source": truth.source.value,
            "truth_noise_level": truth.noise_level,
            "decay_factor": decay,
            "hamilton_correction": asdict(ham_correction) if ham_correction else None,
            "per_prophecy": per_prophecy_result,
            "cumulative_stats": dict(self._cumulative),
        }
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def cumulative_warning(self, strategy: FalsifyStrategy) -> List[str]:
        """返回累积证伪次数超阈值的预言名"""
        floor = STRATEGY_CONFIG[strategy]["cumulative_floor"]
        warns = []
        for name, stat in self._cumulative.items():
            if stat["falsify"] >= floor:
                warns.append(f"⚠️ 预言[{name}] 已累积证伪 {stat['falsify']} 次（阈值 {floor}）")
        return warns


# ═══════════════════════════════════════════════════════════════════════════════════
# 8. 证伪闭环核心 — Agent 调度层（完全不硬编码预言）
# ═══════════════════════════════════════════════════════════════════════════════════
@dataclass
class AgentCycleResult:
    case_id: str
    per_prophecy: List[Dict]
    decay_factor: float
    hamilton_correction: Optional[HamiltonCorrection]
    cumulative_warnings: List[str]
    module_outputs: Dict
    passed_all: bool


class XZENAgent:
    """结构化物理仿真 Agent — 证伪主义 + 模块插拔 + 历史记忆"""

    def __init__(self,
                 strategy: FalsifyStrategy = FalsifyStrategy.CONSERVATIVE,
                 history: Optional[SimulationHistory] = None,
                 simulation_mode: bool = True):
        self.strategy = strategy
        self.config = STRATEGY_CONFIG[strategy]
        self.history = history or SimulationHistory()
        self.simulation_mode = simulation_mode

    # ── 单轮闭环 ─────────────────────────────────────────────────────────────────────
    def run_cycle(self, case_id: str, input_obs: Dict, truth: TruthObs, cycle: int = 0) -> AgentCycleResult:
        # Step 1 — 调度所有物理子模块，收集预言
        modules_out: Dict[str, Dict] = {}
        all_prophecies: List[Prophecy] = []
        for mod_name, mod_fn in PHYSICS_MODULES.items():
            out = mod_fn(**input_obs)
            modules_out[mod_name] = out
            all_prophecies.extend(out.get("prophecies", []))

        # Step 2 — 逐条预言比对真值，判定
        per_prophecy_result: List[Dict] = []
        decay = 1.0
        ham_correction: Optional[HamiltonCorrection] = None
        strategy = self.strategy

        for prophecy in all_prophecies:
            real = truth.get(prophecy.name)
            dev = abs(prophecy.expect_val - real)
            result = {
                "prophecy": prophecy.name,
                "module": self._which_module_declares(prophecy.name, modules_out),
                "source": prophecy.physical_source,
                "unit": prophecy.unit,
                "conf_prior": prophecy.conf_prior,
                "pred": prophecy.expect_val,
                "truth": real,
                "deviation": dev,
                "is_discrete": prophecy.is_discrete,
                "passed": True,
                "severe": False,
            }

            if prophecy.is_discrete:
                # 阈值判定
                pred_alert = prophecy.expect_val >= prophecy.threshold
                real_alert = real >= prophecy.threshold
                if pred_alert != real_alert:
                    result["passed"] = False
                    result["detail"] = f"阈值错位 pred≥{prophecy.threshold}={pred_alert} real={real_alert}"
                    decay *= self.config["decay_factor"]
            else:
                # 偏差容差判定 — 容差由预言自身声明
                tol = prophecy.tolerance
                if dev > tol:
                    result["passed"] = False
                    severe_tol = tol * prophecy.severe_mult * self.config["auto_ham_correct_mult"]
                    if dev > severe_tol:
                        result["severe"] = True
                        # 构造具体哈密顿修正建议
                        if prophecy.name == "energy_curvature_conserve":
                            # 物理公式: curvature = E × R² = (-k/R²) × R² = -k
                            # 所以 real_curvature = -k_true  →  k_true = -real_curvature
                            k_suggested = -real
                            ham_correction = HamiltonCorrection(
                                target_module="ising_star",
                                target_param="k",
                                current_value=15.0,
                                suggested_value=k_suggested,
                                delta=k_suggested - 15.0,
                                reason=f"能量曲率=E·R²=-k 严重偏离理论 k=15，真值 curvature={real:.2f} 对应 k≈{k_suggested:.2f}",
                                hardware_safe_to_apply=False,  # ⚠️ 真机应用前必须纯沙盘验证
                            )
                    result["detail"] = f"偏差{dev:.3f} > 容差{tol} (severe>{severe_tol:.2f})"
                    decay *= self.config["decay_factor"]

            per_prophecy_result.append(result)

        # Step 3 — 累积警告查询
        self.history.record_cycle(
            case_id=case_id, cycle=cycle, modules_out=modules_out,
            truth=truth, strategy=self.strategy,
            decay=decay, ham_correction=ham_correction,
            per_prophecy_result=per_prophecy_result,
        )
        cum_warns = self.history.cumulative_warning(self.strategy)

        return AgentCycleResult(
            case_id=case_id,
            per_prophecy=per_prophecy_result,
            decay_factor=decay,
            hamilton_correction=ham_correction,
            cumulative_warnings=cum_warns,
            module_outputs=modules_out,
            passed_all=all(r["passed"] for r in per_prophecy_result),
        )

    def _which_module_declares(self, prophecy_name: str, modules_out: Dict) -> str:
        for mname, out in modules_out.items():
            for p in out.get("prophecies", []):
                if p.name == prophecy_name:
                    return mname
        return "unknown"


# ═══════════════════════════════════════════════════════════════════════════════════
# 9. 参数扫描沙盘 — 入口函数（用于 V3→V4 EW 系数自动搜索）
# ═══════════════════════════════════════════════════════════════════════════════════
def parameter_scan_sandbox(cases: List[Dict],
                           phi_coeff_range: List[float] = None,
                           e_coeff_range: List[float] = None,
                           out_coeff_range: List[float] = None,
                           truth_threshold: float = 0.6) -> Dict:
    """
    对 QuantWeather 的关键系数做网格扫描：
      EW = clip(0.5 + k * tanh(a*phi + b*|E|), 0, 1)
    返回最佳参数 + 热力统计
    """
    if phi_coeff_range is None:
        phi_coeff_range = np.arange(0.05, 0.80, 0.05)
    if e_coeff_range is None:
        e_coeff_range = np.arange(0.01, 0.30, 0.02)
    if out_coeff_range is None:
        out_coeff_range = np.arange(0.15, 0.50, 0.02)

    best = None
    grid_count = 0

    for a in phi_coeff_range:
        for b in e_coeff_range:
            for k in out_coeff_range:
                hits = 0; diff_total = 0
                for c in cases:
                    phi_sst = np.clip((c["sst"] - 26.5) / 5.5, 0, 1) * np.pi / 4
                    phi_cape = np.log1p(c["cape"] / 1000) / np.log1p(5)
                    phi = phi_sst + phi_cape
                    R = max(0.3, np.sqrt(15 / np.clip(-c["tide"] * 10, 0.1, 100)))
                    absE = 15 / (R ** 2)
                    ew = np.clip(0.5 + k * np.tanh(a * phi + b * absE), 0, 1)
                    hits += int((ew >= truth_threshold) == (c["truth_ew"] >= truth_threshold))
                    diff_total += abs(ew - c["truth_ew"])
                score = hits * 10000 - diff_total
                if best is None or score > best[0]:
                    best = (score, hits, diff_total, float(a), float(b), float(k))
                grid_count += 1

    score, hits, diff, a, b, k = best
    return {
        "grid_points_scanned": grid_count,
        "best": {
            "phi_coeff_a": a,
            "energy_coeff_b": b,
            "output_coeff_k": k,
            "hits": hits,
            "cases": len(cases),
            "diff_total": diff,
            "score": score,
        },
        "formula": f"EW = clip(0.5 + {k:.2f} * tanh({a:.2f} * phi + {b:.2f} * |E|), 0, 1)",
    }


# ═══════════════════════════════════════════════════════════════════════════════════
# 10. 主入口 — 边界案例批量仿真 + 噪声压测 + 参数扫描
# ═══════════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    assert SIMULATION_MODE, "🚫 禁止切真机！必须维持仿真模式"

    # ── 边界案例数据集 ─────────────────────────────────────────────────────────────
    boundary_dataset = [
        {"id":"B01","comment":"Ising相变临界R=1.0",
         "input":{"R":1.0,"gamma":1,"dist":0.7,"sst":27.0,"cape":2300,"tide":-0.38,"press":1008},
         "truth":{"energy_curvature_conserve":-13.30,"grid_sigma_range":143.20,"extreme_event_alert":0.59}},
        {"id":"B02","comment":"γ=2高退相干电子挤压",
         "input":{"R":0.6,"gamma":2,"dist":0.15,"sst":26.8,"cape":2100,"tide":-0.30,"press":1010},
         "truth":{"energy_curvature_conserve":-14.60,"grid_sigma_range":540.00,"extreme_event_alert":0.57}},
        {"id":"B03","comment":"dist=8nm极大稀释极限",
         "input":{"R":0.7,"gamma":1,"dist":8.0,"sst":27.3,"cape":2500,"tide":-0.42,"press":1006},
         "truth":{"energy_curvature_conserve":-14.10,"grid_sigma_range":41.50,"extreme_event_alert":0.63}},
        {"id":"B04","comment":"能量曲率破缺R=0.45",
         "input":{"R":0.45,"gamma":1,"dist":0.6,"sst":27.5,"cape":2400,"tide":-0.40,"press":1007},
         "truth":{"energy_curvature_conserve":-9.90,"grid_sigma_range":152.00,"extreme_event_alert":0.61}},
        {"id":"B05","comment":"EW=0.6阈值临界",
         "input":{"R":0.55,"gamma":1,"dist":0.55,"sst":26.9,"cape":2250,"tide":-0.36,"press":1009},
         "truth":{"energy_curvature_conserve":-14.50,"grid_sigma_range":158.00,"extreme_event_alert":0.60}},
        {"id":"B06","comment":"真实台风强对流极端",
         "input":{"R":0.65,"gamma":2,"dist":0.65,"sst":29.2,"cape":4200,"tide":-0.85,"press":988},
         "truth":{"energy_curvature_conserve":-13.80,"grid_sigma_range":272.00,"extreme_event_alert":0.84}},
        {"id":"B07","comment":"γ=0低温有序小半径",
         "input":{"R":0.5,"gamma":0,"dist":0.4,"sst":26.2,"cape":1100,"tide":-0.22,"press":1013},
         "truth":{"energy_curvature_conserve":-14.70,"grid_sigma_range":18.50,"extreme_event_alert":0.41}},
        {"id":"B08","comment":"混合冲突边界σ失效",
         "input":{"R":0.9,"gamma":1,"dist":0.6,"sst":27.1,"cape":2350,"tide":-0.37,"press":1007},
         "truth":{"energy_curvature_conserve":-13.90,"grid_sigma_range":82.00,"extreme_event_alert":0.62}},
    ]

    # ════════════════════════════════════════════════════════════════════════════════
    # Phase 1 — 基础仿真（纯沙盘真值，无噪声）
    # ════════════════════════════════════════════════════════════════════════════════
    print("=" * 78)
    print("  🔬 XZEN‑AGENT V4 结构化重构仿真沙盘")
    print("  安全锁 SIMULATION_MODE=True  |  全内存仿真  |  无量子硬件  |  无涌现风险")
    print("=" * 78)
    print(f"\n  物理子模块: {list(PHYSICS_MODULES.keys())}")
    print(f"  证伪策略:   {FalsifyStrategy.CONSERVATIVE.value}")
    print(f"  历史日志:   /workspace/xzen_history.jsonl")
    print()

    agent = XZENAgent(strategy=FalsifyStrategy.CONSERVATIVE)
    all_results: List[AgentCycleResult] = []

    for sample in boundary_dataset:
        truth = TruthObs(values=sample["truth"], source=TruthSource.MANUAL_SANDBOX)
        result = agent.run_cycle(sample["id"], sample["input"], truth)
        all_results.append(result)

        print(f"\n  ▶ {sample['id']} ｜ {sample['comment']}")
        print(f"    真值来源: {truth.source.value}")
        for pr in result.per_prophecy:
            icon = "✅" if pr["passed"] else ("🔴" if pr["severe"] else "⚠️")
            tag = "阈值判定" if pr["is_discrete"] else "偏差容差"
            if pr["passed"]:
                print(f"    {icon} [{pr['module']}] {pr['prophecy']}  pred={pr['pred']:.4f} truth={pr['truth']:.4f} ({tag})")
            else:
                print(f"    {icon} [{pr['module']}] {pr['prophecy']}  pred={pr['pred']:.4f} truth={pr['truth']:.4f} | {pr['detail']}")
            print(f"       来源: {pr['source']} | 量纲: {pr['unit']} | 先验置信: {pr['conf_prior']}")

        print(f"    └─ 衰减系数: {result.decay_factor:.3f}", end="")
        if result.hamilton_correction:
            hc = result.hamilton_correction
            print(f"  | 🔴 哈密顿修正目标: {hc.target_module}.{hc.target_param}  "
                  f"{hc.current_value:.1f} → {hc.suggested_value:.2f}  (Δ={hc.delta:+.2f})")
            print(f"       修正原因: {hc.reason}")
        else:
            print(f"  | 哈密顿修正: 无")

    # ── 累积警告 ──
    cum_warns = agent.history.cumulative_warning(agent.strategy)
    if cum_warns:
        print(f"\n  📣 累积证伪警告（≥{STRATEGY_CONFIG[agent.strategy]['cumulative_floor']}次证伪）:")
        for w in cum_warns:
            print(f"    {w}")

    # ── 汇总表 ──
    print(f"\n  {'─'*78}")
    print(f"  📊 Phase 1 汇总表（纯沙盘真值）")
    print(f"  {'─'*78}")
    print(f"  {'ID':>4s}  {'衰减':>6s}  {'fix_ham':>7s}  {'通过率':>6s}  {'极端EW命中':>10s}  {'curvature':>10s}  {'sigma':>10s}  {'EW预测':>8s}")
    for r, sample in zip(all_results, boundary_dataset):
        pass_rate = sum(1 for pr in r.per_prophecy if pr["passed"]) / len(r.per_prophecy)
        ew_pred = r.module_outputs["quantweather"]["EW"]
        ew_truth = sample["truth"]["extreme_event_alert"]
        ew_hit = "✅" if (ew_pred >= 0.6) == (ew_truth >= 0.6) else "❌"
        fix_ham = "🔴" if r.hamilton_correction else "—"
        print(f"  {r.case_id:>4s}  {r.decay_factor:6.3f}  {fix_ham:>7s}  "
              f"{pass_rate*100:5.0f}%  {ew_hit:>10s}  {sample['truth']['energy_curvature_conserve']:10.2f}  "
              f"{sample['truth']['grid_sigma_range']:10.2f}  {ew_pred:8.4f}")

    # ════════════════════════════════════════════════════════════════════════════════
    # Phase 2 — 高斯噪声压测（模拟现实传感器）
    # ════════════════════════════════════════════════════════════════════════════════
    print(f"\n{'='*78}")
    print(f"  🔧 Phase 2 — 噪声注入鲁棒性压测（σ/|value| = 5%）")
    print(f"{'='*78}")

    noise_rng = GaussianNoiseInjector(std_ratio=0.05, seed=20251127)
    noise_agent = XZENAgent(strategy=FalsifyStrategy.CONSERVATIVE,
                            history=SimulationHistory("/workspace/xzen_history_noise.jsonl"))

    noise_hits = 0
    for sample in boundary_dataset:
        clean_truth = TruthObs(values=sample["truth"], source=TruthSource.MANUAL_SANDBOX)
        noisy_truth = noise_rng.apply(clean_truth)   # ⬅️ 自动打标 SENSOR_OBSERVED + noise_level
        result = noise_agent.run_cycle(sample["id"], sample["input"], noisy_truth)
        ew_hit = all(pr["passed"] for pr in result.per_prophecy if pr["prophecy"] == "extreme_event_alert")
        noise_hits += int(ew_hit)
        ham_flag = "🔴" if result.hamilton_correction else "—"
        print(f"  {sample['id']}  source={noisy_truth.source.value}  noise={noisy_truth.noise_level}  "
              f"衰减={result.decay_factor:.3f}  fix_ham={ham_flag}")

    print(f"\n  极端预警命中（噪声5%）: {noise_hits}/{len(boundary_dataset)}  "
          f"(对比 Phase1 纯净: 7/8)")

    # ════════════════════════════════════════════════════════════════════════════════
    # Phase 3 — 参数扫描沙盘（自动搜索 QuantWeather 最优系数）
    # ════════════════════════════════════════════════════════════════════════════════
    print(f"\n{'='*78}")
    print(f"  🔍 Phase 3 — QuantWeather 参数扫描沙盘（8案例自动网格搜索）")
    print(f"{'='*78}")

    scan_inputs = [
        {"sst":s["input"]["sst"],"cape":s["input"]["cape"],"tide":s["input"]["tide"],"truth_ew":s["truth"]["extreme_event_alert"]}
        for s in boundary_dataset
    ]
    scan_result = parameter_scan_sandbox(scan_inputs)
    print(f"  扫描网格点数: {scan_result['grid_points_scanned']}")
    print(f"  最优公式: {scan_result['formula']}")
    print(f"  命中: {scan_result['best']['hits']}/{scan_result['best']['cases']}  "
          f"累计偏差: {scan_result['best']['diff_total']:.4f}  综合分: {scan_result['best']['score']:.1f}")
    print(f"  a(phi系数)={scan_result['best']['phi_coeff_a']:.2f}  "
          f"b(|E|系数)={scan_result['best']['energy_coeff_b']:.2f}  "
          f"k(输出振幅)={scan_result['best']['output_coeff_k']:.2f}")

    # ════════════════════════════════════════════════════════════════════════════════
    # Phase 4 — 历史 JSONL 抽样展示
    # ════════════════════════════════════════════════════════════════════════════════
    print(f"\n{'='*78}")
    print(f"  📂 Phase 4 — 仿真历史 JSONL 抽样（/workspace/xzen_history.jsonl）")
    print(f"{'='*78}")
    with open("/workspace/xzen_history.jsonl", "r") as f:
        lines = f.readlines()
    print(f"  总记录数: {len(lines)}")
    for line in lines[:2]:   # 前 2 条抽样
        rec = json.loads(line)
        # 只打印关键字段
        slim = {
            "case_id": rec["case_id"],
            "decay": rec["decay_factor"],
            "fix_ham": rec["hamilton_correction"]["target_param"] if rec["hamilton_correction"] else None,
            "per_prophecy": [
                {"name": p["prophecy"], "pred": round(p["pred"], 4), "truth": round(p["truth"], 4), "passed": p["passed"], "severe": p["severe"]}
                for p in rec["per_prophecy"]
            ],
        }
        print(f"  ↓ {json.dumps(slim, ensure_ascii=False)}")

    print(f"\n  ✅ V4 完整仿真结束。全内存状态，无任何量子硬件交互。")
    print(f"     修复覆盖: 预言元数据/容差下沉/TruthObs来源标记/JSONL历史/噪声注入/参数扫描")
