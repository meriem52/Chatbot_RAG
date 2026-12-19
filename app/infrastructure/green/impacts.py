# app/infrastructure/green/impacts.py
"""
Environmental impact of one LLM call: energy, CO2 and water.

Two methods, chosen from the provider:

* Cloud API (gemini, openai, mistral, groq, ...): EcoLogits
  (https://ecologits.ai). It estimates the energy of the datacenter GPUs
  from the model size and the number of generated tokens, then applies
  the PUE/WUE of the provider and the electricity mix of the datacenter.
  Results are ranges (min / max) because the size of closed models is
  only known approximately.

* Local model (ollama): measured. Energy = average power of the machine
  x duration of the call. The GPU power is sampled with NVML when an
  NVIDIA GPU is present; otherwise the configured power
  (PAPERLENS_GREEN_LOCAL_POWER_W) is used. CO2 and water come from the
  electricity mix of the configured zone (EcoLogits factors, so both
  methods use the same data).

Every result has the same shape, so logs, UI and reports treat API and
local calls the same way:

    {
      "method": "ecologits" | "measured" | "estimated",
      "model_ref": "google/gemini-2.5-flash",
      "zone": "FRA",
      "energy_wh": {"min": .., "max": .., "mid": ..},
      "gco2eq":    {"min": .., "max": .., "mid": ..},
      "water_ml":  {"min": .., "max": .., "mid": ..},
      "warnings": [...]
    }

EcoLogits is optional: when it is missing the API impacts are None and a
single warning is logged. Nothing here may break an answer.
"""

from __future__ import annotations

import logging
import threading
import time
import warnings
from typing import Any

logger = logging.getLogger("paperlens.infrastructure.green")

# PaperLens provider -> EcoLogits model namespace (developer of the model).
_NAMESPACES = {
    "gemini": "google",
    "openai": "openai",
    "mistral": "mistralai",
}

# Open-weight models served by groq/openrouter/ollama are not in the
# EcoLogits catalogue under their exact name: use the closest registered
# open model of the same size (dense, same parameter count).
_OPEN_PROXIES = (
    ("70b", "meta-llama/Meta-Llama-3.1-70B-Instruct"),
    ("8b", "meta-llama/Meta-Llama-3.1-8B-Instruct"),
)

_missing_logged = False


# ----------------------------------------------------------------------
# Public API
# ----------------------------------------------------------------------


def api_impacts(
    provider: str,
    model: str,
    output_tokens: int,
    input_tokens: int = 0,
    latency_s: float | None = None,
    zone: str = "",
    override: str = "",
) -> dict[str, Any] | None:
    """EcoLogits estimate for one call to a cloud API."""
    try:
        from ecologits.estimations import text_impacts
        from ecologits.tracers.utils import llm_impacts
    except ImportError:
        _log_missing()
        return None

    ref = override.strip() or _ecologits_ref(provider, model)
    if ref is None:
        logger.debug("EcoLogits: no reference for %s/%s", provider, model)
        return None

    latency = latency_s if latency_s and latency_s > 0 else None
    zone = zone.strip() or None

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if ref.startswith("huggingface_hub:"):
                # Open-weight proxy: only the older interface accepts
                # the Hugging Face hosting provider.
                result = llm_impacts(
                    provider="huggingface_hub",
                    model_name=ref.split(":", 1)[1],
                    output_token_count=output_tokens,
                    request_latency=latency,
                    electricity_mix_zone=zone or "WOR",
                )
            else:
                result = text_impacts(
                    ref,
                    input_tokens=max(int(input_tokens), 0),
                    output_tokens=max(int(output_tokens), 0),
                    datacenter_location=zone,
                    request_latency=latency,
                )
    except Exception as exc:  # never break an answer for a metric
        logger.warning("EcoLogits estimate failed for %s: %s", ref, exc)
        return None

    if getattr(result, "errors", None):
        logger.warning("EcoLogits: %s", result.errors[0].message)
        return None
    if result.energy is None:
        return None

    return {
        "method": "ecologits",
        "model_ref": ref,
        "zone": zone or "provider default",
        "energy_wh": _range(result.energy.value, 1000.0),
        "gco2eq": _range(result.gwp.value, 1000.0),
        "water_ml": _range(result.wcf.value, 1000.0) if result.wcf else None,
        "warnings": [w.code for w in (result.warnings or [])],
    }


def local_impacts(
    duration_s: float,
    zone: str = "FRA",
    power_w: float = 65.0,
    measured_gpu_wh: float | None = None,
    base_power_w: float = 25.0,
) -> dict[str, Any]:
    """Energy, CO2 and water of a call to a model running on this machine.

    measured_gpu_wh: GPU energy measured with NVML during the call. The
    rest of the machine (CPU, RAM, screen off) is counted with
    base_power_w. Without measurement the whole machine is counted with
    power_w.
    """
    hours = max(duration_s, 0.0) / 3600.0
    if measured_gpu_wh is not None:
        energy_wh = measured_gpu_wh + base_power_w * hours
        method = "measured"
    else:
        energy_wh = power_w * hours
        method = "estimated"

    gwp_kg_per_kwh, wue_l_per_kwh, mix_warnings = mix_factors(zone)
    kwh = energy_wh / 1000.0
    return {
        "method": method,
        "model_ref": "local",
        "zone": zone,
        "energy_wh": _point(energy_wh),
        "gco2eq": _point(kwh * gwp_kg_per_kwh * 1000.0),
        "water_ml": _point(kwh * wue_l_per_kwh * 1000.0),
        "warnings": mix_warnings,
    }


def mix_factors(zone: str) -> tuple[float, float, list[str]]:
    """(kgCO2eq/kWh, L/kWh, warnings) of an electricity mix zone.

    Factors come from the EcoLogits repository (ADEME Base Empreinte and
    the WRI water data). Falls back to the world average.
    """
    try:
        from ecologits.electricity_mix_repository import electricity_mixes
        mix = electricity_mixes.find_electricity_mix(zone=zone.upper())
        if mix is None:
            mix = electricity_mixes.find_electricity_mix(zone="WOR")
        return mix.gwp, mix.wue, [w.code for w in (mix.warnings or [])]
    except Exception:
        _log_missing()
        # World averages used by EcoLogits 0.12 (kgCO2eq/kWh, L/kWh).
        return 0.45829, 3.908, ["ecologits-missing-world-mix"]


def format_impacts(impacts: dict[str, Any] | None) -> str:
    """One-line human summary, e.g. '0.52 Wh · 0.22 gCO2e · 2.1 mL'."""
    if not impacts:
        return "impact non disponible"
    parts = [
        _fmt_range(impacts["energy_wh"], "Wh"),
        _fmt_range(impacts["gco2eq"], "gCO2e"),
    ]
    if impacts.get("water_ml"):
        parts.append(_fmt_range(impacts["water_ml"], "mL d'eau"))
    return " · ".join(parts) + f" ({impacts['method']}, {impacts['zone']})"


class GpuPowerSampler:
    """Sample the GPU power with NVML while a call runs.

        with GpuPowerSampler() as sampler:
            response = client.chat(...)
        sampler.energy_wh   # None when no NVIDIA GPU / no pynvml
    """

    def __init__(self, interval_s: float = 0.25, gpu_index: int = 0) -> None:
        self.interval_s = interval_s
        self.gpu_index = gpu_index
        self.energy_wh: float | None = None
        self._samples: list[float] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._nvml: Any = None
        self._handle: Any = None
        self._t0 = 0.0

    def __enter__(self) -> "GpuPowerSampler":
        try:
            import pynvml
            pynvml.nvmlInit()
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(self.gpu_index)
            self._nvml = pynvml
        except Exception:
            return self
        self._t0 = time.perf_counter()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        if self._thread is None:
            return
        self._stop.set()
        self._thread.join(timeout=2)
        elapsed = time.perf_counter() - self._t0
        if self._samples:
            mean_w = sum(self._samples) / len(self._samples)
            self.energy_wh = mean_w * elapsed / 3600.0
        try:
            self._nvml.nvmlShutdown()
        except Exception:
            pass

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                mw = self._nvml.nvmlDeviceGetPowerUsage(self._handle)
                self._samples.append(mw / 1000.0)
            except Exception:
                return
            self._stop.wait(self.interval_s)


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------


def _ecologits_ref(provider: str, model: str) -> str | None:
    provider = provider.lower().strip()
    name = model.strip()
    if provider in _NAMESPACES:
        return f"{_NAMESPACES[provider]}/{name.split('/')[-1]}"
    lowered = name.lower()
    for marker, proxy in _OPEN_PROXIES:
        if marker in lowered.replace(":", "-"):
            return f"huggingface_hub:{proxy}"
    return None


def _range(value: Any, scale: float) -> dict[str, float]:
    low = getattr(value, "min", value)
    high = getattr(value, "max", value)
    low, high = float(low) * scale, float(high) * scale
    return {"min": low, "max": high, "mid": (low + high) / 2}


def _point(value: float) -> dict[str, float]:
    return {"min": value, "max": value, "mid": value}


def _fmt_range(r: dict[str, float], unit: str) -> str:
    if abs(r["max"] - r["min"]) <= 0.05 * max(r["mid"], 1e-12):
        return f"{_num(r['mid'])} {unit}"
    return f"{_num(r['min'])}–{_num(r['max'])} {unit}"


def _num(x: float) -> str:
    if x >= 10:
        return f"{x:.0f}"
    if x >= 1:
        return f"{x:.1f}"
    return f"{x:.2g}"


def _log_missing() -> None:
    global _missing_logged
    if not _missing_logged:
        logger.warning(
            "EcoLogits is not installed: pip install ecologits "
            "(environmental impacts disabled for API calls)"
        )
        _missing_logged = True
