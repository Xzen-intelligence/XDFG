"""
XZEN‑AGENT V4 Core — 精简重建版
安全锁: SIMULATION_MODE=True  纯CPU仿真  无量子硬件
"""
import json, os
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Optional, Callable
from enum import Enum
import numpy as np

SIMULATION_MODE: bool = True

# ── Prophecy dataclass ──────────────────────────────────────────────────────────
@dataclass
class Prophecy:
    name: str
    expect_val: float
    physical_source: str
    unit: str
    conf_prior: float = 1.0
    tolerance: Optional[float] = None
    threshold: Optional[float] = None
    severe_mult: float = 2.2
    is_discrete: bool = False
    def __post_init__(self):
        if self.threshold is not None:
            self.is_discrete = True
        if self.tolerance is None and not self.is_discrete:
            raise ValueError(f"Prophecy[{self.name}] continuous requires tolerance")

# ── TruthObs ────────────────────────────────────────────────────────────────────
class TruthSource(str, Enum):
    MANUAL_SANDBOX = "manual_sandbox"
    SENSOR_OBSERVED = "sensor_observed"
    THEORETICAL_REF = "theoretical_ref"

@dataclass
class TruthObs:
    values: Dict[str, float]
    source: TruthSource = TruthSource.MANUAL_SANDBOX
    noise_level: float = 0.0
    def get(self, k: str) -> float:
        if k not in self.values:
            raise KeyError(f"TruthObs missing '{k}' (keys={list(self.values)})")
        return self.values[k]

# ── 物理子模块 ──────────────────────────────────────────────────────────────────
def module_ising_star(R: float, **kwargs):
    k = 15.0
    E = -k / (R ** 2)
    curv = E * R ** 2
    amp = np.zeros(256)
    if abs(R - 0.5) < 1e-3:
        amp[255] = 0.8; amp /= np.sum(np.abs(amp) ** 2); trunk = 0.7061
    else:
        amp[:] = 1.0 / np.sqrt(256); trunk = 0.12
    return {
        "module": "ising_star", "E_theo": E, "R": R, "amplitude": amp, "trunk_ratio": trunk,
        "prophecies": [Prophecy(
            name="energy_curvature_conserve", expect_val=curv,
            physical_source="XZEN-ISING-STAR v1.0 · k=15", unit="eV·nm²",
            conf_prior=0.9, tolerance=1.8, severe_mult=2.2,
        )],
    }

def module_quantum_angle(gamma: int, dist: float, **kwargs):
    base = {0: 12, 1: 120, 2: 220}.get(gamma, 220)
    sigma = base / np.sqrt(dist + 0.01)
    return {
        "module": "quantum_angle", "gamma": gamma, "distance_nm": dist, "sigma": sigma,
        "prophecies": [Prophecy(
            name="grid_sigma_range", expect_val=sigma,
            physical_source="QuantumAngleDynamic v1.0", unit="deg·nm⁻¹",
            conf_prior=0.85, tolerance=40.0, severe_mult=2.2,
        )],
    }

def module_quantweather(sst: float, cape: float, tide: float, press: float = 0, **kwargs):
    phi_sst = np.clip((sst - 26.5) / 5.5, 0, 1) * np.pi / 4
    phi_cape = np.log1p(cape / 1000) / np.log1p(5)
    phi = phi_sst + phi_cape
    R = max(0.3, np.sqrt(15 / np.clip(-tide * 10, 0.1, 100)))
    E = -15 / (R ** 2)
    ew = np.clip(0.5 + 0.49 * np.tanh(0.10 * phi + 0.04 * abs(E)), 0, 1)
    return {
        "module": "quantweather", "EW": ew, "R": R, "phi": phi, "E_raw": E,
        "prophecies": [Prophecy(
            name="extreme_event_alert", expect_val=ew,
            physical_source="QuantWeather V3", unit="EW_score(0~1)",
            conf_prior=0.7, threshold=0.6, severe_mult=1.5, is_discrete=True,
        )],
    }

PHYSICS_MODULES: Dict[str, Callable] = {
    "ising_star": module_ising_star,
    "quantum_angle": module_quantum_angle,
    "quantweather": module_quantweather,
}

# ── 策略 ────────────────────────────────────────────────────────────────────────
class FalsifyStrategy(str, Enum):
    CONSERVATIVE = "conservative"
    AGGRESSIVE = "aggressive"

STRATEGY_CONFIG = {
    FalsifyStrategy.CONSERVATIVE: {"decay_factor": 0.65, "cumulative_floor": 5, "auto_ham_correct_mult": 1.0},
    FalsifyStrategy.AGGRESSIVE:   {"decay_factor": 0.50, "cumulative_floor": 3, "auto_ham_correct_mult": 0.8},
}

# ── HamiltonCorrection ──────────────────────────────────────────────────────────
@dataclass
class HamiltonCorrection:
    target_module: str
    target_param: str
    current_value: float
    suggested_value: float
    delta: float
    reason: str
    hardware_safe_to_apply: bool = False

# ── 噪声注入 ────────────────────────────────────────────────────────────────────
class GaussianNoiseInjector:
    def __init__(self, std_ratio: float = 0.03, seed: Optional[int] = 42):
        self.std_ratio = std_ratio
        self.rng = np.random.default_rng(seed)
    def apply(self, truth: TruthObs) -> TruthObs:
        noisy = {}
        for k, v in truth.values.items():
            sigma = max(abs(v) * self.std_ratio, 1e-6)
            noisy[k] = float(self.rng.normal(v, sigma))
        return TruthObs(values=noisy, source=TruthSource.SENSOR_OBSERVED, noise_level=self.std_ratio)

# ── 历史落盘 ────────────────────────────────────────────────────────────────────
class SimulationHistory:
    def __init__(self, log_path: str = "/workspace/xzen_history.jsonl"):
        self.log_path = log_path
        self._cumulative: Dict[str, Dict] = {}
        if os.path.exists(log_path):
            os.remove(log_path)
    def record_cycle(self, case_id, cycle, modules_out, truth, strategy, decay, ham_correction, per_prophecy_result):
        for pr in per_prophecy_result:
            n = pr["prophecy"]
            if n not in self._cumulative:
                self._cumulative[n] = {"verify": 0, "falsify": 0}
            self._cumulative[n]["verify" if pr["passed"] else "falsify"] += 1
        rec = {
            "case_id": case_id, "cycle": cycle, "strategy": strategy.value,
            "truth_source": truth.source.value, "noise_level": truth.noise_level,
            "decay_factor": decay,
            "hamilton_correction": asdict(ham_correction) if ham_correction else None,
            "per_prophecy": per_prophecy_result,
            "cumulative_stats": dict(self._cumulative),
        }
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    def cumulative_warning(self, strategy):
        floor = STRATEGY_CONFIG[strategy]["cumulative_floor"]
        return [f"⚠️ 预言[{n}] 已累积证伪 {s['falsify']} 次（阈值{floor}）"
                for n, s in self._cumulative.items() if s["falsify"] >= floor]

# ── Agent 主类 ──────────────────────────────────────────────────────────────────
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
    def __init__(self, strategy=FalsifyStrategy.CONSERVATIVE, history=None, simulation_mode=True):
        self.strategy = strategy
        self.config = STRATEGY_CONFIG[strategy]
        self.history = history or SimulationHistory()
        self.simulation_mode = simulation_mode

    def run_cycle(self, case_id, input_obs, truth, cycle=0):
        modules_out = {}
        all_props = []
        for mname, mfn in PHYSICS_MODULES.items():
            out = mfn(**input_obs)
            modules_out[mname] = out
            all_props.extend(out.get("prophecies", []))

        per_prop = []
        decay = 1.0
        ham = None
        for p in all_props:
            real = truth.get(p.name)
            dev = abs(p.expect_val - real)
            mod = next((m for m, o in modules_out.items() if any(x.name == p.name for x in o["prophecies"])), "?")
            res = {
                "prophecy": p.name, "module": mod, "source": p.physical_source, "unit": p.unit,
                "conf_prior": p.conf_prior, "pred": p.expect_val, "truth": real,
                "deviation": dev, "is_discrete": p.is_discrete, "passed": True, "severe": False,
            }
            if p.is_discrete:
                pa = p.expect_val >= p.threshold
                ra = real >= p.threshold
                if pa != ra:
                    res["passed"] = False
                    res["detail"] = f"阈值错位 pred≥{p.threshold}={pa} real={ra}"
                    decay *= self.config["decay_factor"]
            else:
                tol = p.tolerance
                if dev > tol:
                    res["passed"] = False
                    sev_tol = tol * p.severe_mult * self.config["auto_ham_correct_mult"]
                    if dev > sev_tol:
                        res["severe"] = True
                        if p.name == "energy_curvature_conserve":
                            k_sug = -real
                            ham = HamiltonCorrection(
                                target_module="ising_star", target_param="k",
                                current_value=15.0, suggested_value=k_sug, delta=k_sug - 15.0,
                                reason=f"曲率=E·R²=-k 严重偏离 k=15，真值curv={real:.2f} → k≈{k_sug:.2f}",
                                hardware_safe_to_apply=False,
                            )
                    res["detail"] = f"偏差{dev:.3f} > 容差{tol}"
                    decay *= self.config["decay_factor"]
            per_prop.append(res)

        self.history.record_cycle(case_id, cycle, modules_out, truth, self.strategy, decay, ham, per_prop)
        warns = self.history.cumulative_warning(self.strategy)
        return AgentCycleResult(
            case_id=case_id, per_prophecy=per_prop, decay_factor=decay,
            hamilton_correction=ham, cumulative_warnings=warns,
            module_outputs=modules_out, passed_all=all(r["passed"] for r in per_prop),
        )
