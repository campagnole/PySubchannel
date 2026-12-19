"""Conversão determinística de grandezas físicas (SI padrão + unidades explícitas) — Anel 3.

Números puros em arquivos de entrada são sempre interpretados estritamente no SI
(alinhado a ``docs/PHYSICS_SPEC.md``). Opcionalmente, o usuário pode informar
strings legíveis com unidade explícita (ex.: ``"15.5 MPa"``, ``"296 C"``,
``"12.6 mm"``, ``"24 kW/m"``, ``"3411 MW"``), convertidas aqui para ``float64`` SI.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

_NUM_UNIT_RE = re.compile(
    r"^\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*(.*?)\s*$"
)


@dataclass(frozen=True)
class QuantitySpec:
    """Especificação de uma grandeza física aceita pelo parser de entrada."""

    name: str
    unit_si: str
    display_units: tuple[str, ...]
    # Mapa unidade -> (fator_multiplicativo, offset_aditivo_apos_fator)
    # Valor SI = raw_num * scale + offset
    converters: dict[str, tuple[float, float]]


def _linear_map(factors: dict[str, float]) -> dict[str, tuple[float, float]]:
    return {k: (v, 0.0) for k, v in factors.items()}


QUANTITIES: dict[str, QuantitySpec] = {
    "length": QuantitySpec(
        name="comprimento",
        unit_si="m",
        display_units=("m", "mm", "cm", "in"),
        converters=_linear_map(
            {
                "m": 1.0,
                "mm": 1.0e-3,
                "cm": 1.0e-2,
                "in": 0.0254,
                "inch": 0.0254,
            }
        ),
    ),
    "pressure": QuantitySpec(
        name="pressão",
        unit_si="Pa",
        display_units=("Pa", "kPa", "MPa", "bar"),
        converters=_linear_map(
            {
                "Pa": 1.0,
                "pa": 1.0,
                "kPa": 1.0e3,
                "kpa": 1.0e3,
                "MPa": 1.0e6,
                "mpa": 1.0e6,
                "bar": 1.0e5,
                "BAR": 1.0e5,
            }
        ),
    ),
    "temperature": QuantitySpec(
        name="temperatura",
        unit_si="K",
        display_units=("K", "C", "°C"),
        converters={
            "K": (1.0, 0.0),
            "k": (1.0, 0.0),
            "C": (1.0, 273.15),
            "c": (1.0, 273.15),
            "°C": (1.0, 273.15),
            "°c": (1.0, 273.15),
            "degC": (1.0, 273.15),
            "degc": (1.0, 273.15),
        },
    ),
    "linear_power": QuantitySpec(
        name="potência linear",
        unit_si="W/m",
        display_units=("W/m", "kW/m", "MW/m"),
        converters=_linear_map(
            {
                "W/m": 1.0,
                "w/m": 1.0,
                "kW/m": 1.0e3,
                "kw/m": 1.0e3,
                "MW/m": 1.0e6,
                "mw/m": 1.0e6,
            }
        ),
    ),
    "power": QuantitySpec(
        name="potência térmica",
        unit_si="W",
        display_units=("W", "kW", "MW"),
        converters=_linear_map(
            {
                "W": 1.0,
                "w": 1.0,
                "kW": 1.0e3,
                "kw": 1.0e3,
                "MW": 1.0e6,
                "mw": 1.0e6,
            }
        ),
    ),
    "mass_flow": QuantitySpec(
        name="vazão mássica",
        unit_si="kg/s",
        display_units=("kg/s", "kg/h", "t/h"),
        converters=_linear_map(
            {
                "kg/s": 1.0,
                "kg/h": 1.0 / 3600.0,
                "kg/hr": 1.0 / 3600.0,
                "t/h": 1000.0 / 3600.0,
                "t/hr": 1000.0 / 3600.0,
            }
        ),
    ),
    "mass_flux": QuantitySpec(
        name="fluxo mássico",
        unit_si="kg/(m²·s)",
        display_units=("kg/(m^2*s)", "kg/m2s", "kg/(m²·s)"),
        converters=_linear_map(
            {
                "kg/(m^2*s)": 1.0,
                "kg/(m2*s)": 1.0,
                "kg/m2s": 1.0,
                "kg/m^2s": 1.0,
                "kg/(m2.s)": 1.0,
                "kg/(m^2.s)": 1.0,
                "kg/(m²·s)": 1.0,
                "kg/(m²*s)": 1.0,
                "kg/m²s": 1.0,
                "kg/m2/s": 1.0,
            }
        ),
    ),
    "htc": QuantitySpec(
        name="condutância / HTC",
        unit_si="W/(m²·K)",
        display_units=("W/(m^2*K)", "W/m2K", "kW/(m^2*K)"),
        converters=_linear_map(
            {
                "W/(m^2*K)": 1.0,
                "W/(m2*K)": 1.0,
                "W/m2K": 1.0,
                "W/(m2.K)": 1.0,
                "W/(m^2.K)": 1.0,
                "W/(m²·K)": 1.0,
                "W/(m²*K)": 1.0,
                "W/m²K": 1.0,
                "kW/(m^2*K)": 1.0e3,
                "kW/(m2*K)": 1.0e3,
                "kW/m2K": 1.0e3,
                "kW/(m²·K)": 1.0e3,
            }
        ),
    ),
    "conductivity": QuantitySpec(
        name="condutividade térmica",
        unit_si="W/(m·K)",
        display_units=("W/(m*K)", "W/mK", "W/(m·K)"),
        converters=_linear_map(
            {
                "W/(m*K)": 1.0,
                "W/mK": 1.0,
                "W/(m.K)": 1.0,
                "W/(m·K)": 1.0,
            }
        ),
    ),
    "velocity": QuantitySpec(
        name="velocidade",
        unit_si="m/s",
        display_units=("m/s",),
        converters=_linear_map({"m/s": 1.0}),
    ),
    "area": QuantitySpec(
        name="área",
        unit_si="m²",
        display_units=("m^2", "cm^2", "mm^2"),
        converters=_linear_map(
            {
                "m^2": 1.0,
                "m2": 1.0,
                "m²": 1.0,
                "cm^2": 1.0e-4,
                "cm2": 1.0e-4,
                "cm²": 1.0e-4,
                "mm^2": 1.0e-6,
                "mm2": 1.0e-6,
                "mm²": 1.0e-6,
            }
        ),
    ),
    "enthalpy": QuantitySpec(
        name="entalpia específica",
        unit_si="J/kg",
        display_units=("J/kg", "kJ/kg", "MJ/kg"),
        converters=_linear_map(
            {
                "J/kg": 1.0,
                "j/kg": 1.0,
                "kJ/kg": 1.0e3,
                "kj/kg": 1.0e3,
                "MJ/kg": 1.0e6,
                "mj/kg": 1.0e6,
            }
        ),
    ),
    "acceleration": QuantitySpec(
        name="aceleração",
        unit_si="m/s²",
        display_units=("m/s^2", "m/s2"),
        converters=_linear_map({"m/s^2": 1.0, "m/s2": 1.0, "m/s²": 1.0}),
    ),
    "angle_deg": QuantitySpec(
        name="ângulo",
        unit_si="°",
        display_units=("deg", "°", "rad"),
        converters=_linear_map(
            {
                "deg": 1.0,
                "°": 1.0,
                "graus": 1.0,
                "rad": 180.0 / math.pi,
            }
        ),
    ),
    "time": QuantitySpec(
        name="tempo",
        unit_si="s",
        display_units=("s", "ms", "min", "h", "d", "yr"),
        converters=_linear_map(
            {
                "s": 1.0,
                "sec": 1.0,
                "ms": 1.0e-3,
                "min": 60.0,
                "h": 3600.0,
                "hr": 3600.0,
                "d": 86400.0,
                "day": 86400.0,
                "yr": 3.1536e7,
                "year": 3.1536e7,
                "ano": 3.1536e7,
            }
        ),
    ),
    "inv_time": QuantitySpec(
        name="taxa / inverso do tempo",
        unit_si="1/s",
        display_units=("1/s", "s^-1", "s-1"),
        converters=_linear_map({"1/s": 1.0, "s^-1": 1.0, "s-1": 1.0, "Hz": 1.0}),
    ),
    "reactivity": QuantitySpec(
        name="reatividade",
        unit_si="dk/k",
        display_units=("dk/k", "pcm"),
        converters=_linear_map(
            {
                "dk/k": 1.0,
                "1": 1.0,
                "pcm": 1.0e-5,
                "PCM": 1.0e-5,
            }
        ),
    ),
    "reactivity_per_temp": QuantitySpec(
        name="coeficiente de reatividade por temperatura",
        unit_si="dk/(k·K)",
        display_units=("dk/k/K", "pcm/K", "pcm/C"),
        converters=_linear_map(
            {
                "dk/k/K": 1.0,
                "dk/(k*K)": 1.0,
                "1/K": 1.0,
                "pcm/K": 1.0e-5,
                "pcm/C": 1.0e-5,
                "pcm/°C": 1.0e-5,
            }
        ),
    ),
    "reactivity_per_density": QuantitySpec(
        name="coeficiente de reatividade por densidade",
        unit_si="dk/(k·kg/m³)",
        display_units=("dk/k/(kg/m^3)", "pcm/(kg/m^3)"),
        converters=_linear_map(
            {
                "dk/k/(kg/m^3)": 1.0,
                "dk/k/(kg/m3)": 1.0,
                "m^3/kg": 1.0,
                "pcm/(kg/m^3)": 1.0e-5,
                "pcm/(kg/m3)": 1.0e-5,
            }
        ),
    ),
}


def parse_quantity(raw: Any, quantity: str | None = None) -> tuple[float | None, str | None]:
    """Interpreta um número puro (SI) ou string com unidade opcional para ``float64`` SI.

    Retorna ``(valor_si, None)`` em caso de sucesso, ou ``(None, motivo_erro)`` em falha.
    Rejeita explicitamente booleanos (``True``/``False``) e valores não finitos.
    """
    if isinstance(raw, bool):
        return None, f"Esperado um número, mas foi recebido o booleano {raw!r}."

    if isinstance(raw, (int, float)):
        val = float(raw)
        if not math.isfinite(val):
            return None, f"Valor numérico deve ser finito (recebido {raw!r})."
        return val, None

    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return None, "String vazia onde um número é esperado."
        match = _NUM_UNIT_RE.match(text)
        if match is None:
            return None, f"Não foi possível interpretar {raw!r} como número."
        num_str, unit_str = match.group(1), match.group(2).strip()
        num = float(num_str)
        if not math.isfinite(num):
            return None, f"Valor numérico deve ser finito (recebido {raw!r})."
        if not unit_str:
            return num, None

        if quantity is None or quantity not in QUANTITIES:
            return (
                None,
                f"Unidade inesperada {unit_str!r} em campo adimensional (informe apenas o número).",
            )

        qspec = QUANTITIES[quantity]
        # Remove espaços internos extras em unidades compostas como "kW / m" -> "kW/m"
        unit_compact = re.sub(r"\s+", "", unit_str)
        conv = qspec.converters.get(unit_compact)
        if conv is None:
            accepted = ", ".join(qspec.display_units)
            return (
                None,
                f"Unidade {unit_str!r} incompatível para {qspec.name} "
                f"(esperado número em {qspec.unit_si} ou uma das unidades: {accepted}).",
            )
        scale, offset = conv
        return num * scale + offset, None

    return None, f"Tipo inválido ({type(raw).__name__}): esperado número."
