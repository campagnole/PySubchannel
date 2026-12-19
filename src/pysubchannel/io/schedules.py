"""Cronogramas temporais (inline, CSV, `.npz` e `.h5` fatiado) para o modo transiente (Anel 3)."""

from __future__ import annotations

import csv
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from pysubchannel.io.units import parse_quantity


@dataclass(frozen=True)
class TimeSchedule:
    """Curva escalar `f(t)` em SI com interpolação `linear` ou `step` e clamping seguro."""

    times: NDArray[np.float64]
    values: NDArray[np.float64]
    interpolation: str = "linear"

    def __post_init__(self) -> None:
        t_arr = np.ascontiguousarray(np.asarray(self.times, dtype=np.float64))
        v_arr = np.ascontiguousarray(np.asarray(self.values, dtype=np.float64))
        if t_arr.ndim != 1 or v_arr.ndim != 1 or t_arr.shape[0] != v_arr.shape[0] or t_arr.size < 1:
            raise ValueError("TimeSchedule requer vetores 1D não vazios de mesmo tamanho.")
        if np.any(~np.isfinite(t_arr)) or np.any(~np.isfinite(v_arr)):
            raise ValueError("TimeSchedule contém valores não finitos (NaN ou Inf).")
        if t_arr.size >= 2 and np.any(np.diff(t_arr) <= 0.0):
            raise ValueError("O vetor de tempos do TimeSchedule deve ser estritamente crescente.")
        interp = self.interpolation.strip().lower()
        if interp not in ("linear", "step"):
            raise ValueError(f"Interpolação inválida: '{self.interpolation}'. Use 'linear' ou 'step'.")
        object.__setattr__(self, "times", t_arr)
        object.__setattr__(self, "values", v_arr)
        object.__setattr__(self, "interpolation", interp)

    @classmethod
    def from_pairs(
        cls,
        pairs: Sequence[Sequence[Any]],
        *,
        interpolation: str = "linear",
        value_quantity: str | None = None,
        beta_eff: float | None = None,
    ) -> TimeSchedule:
        times: list[float] = []
        values: list[float] = []
        for idx, row in enumerate(pairs):
            if len(row) != 2:
                raise ValueError(f"Par [{idx}] inválido: esperado [t, valor], recebido {row!r}.")
            t_val, t_err = parse_quantity(row[0], "time")
            if t_val is None:
                raise ValueError(f"Tempo inválido no par [{idx}]: {t_err}")
            v_val = _parse_schedule_value(row[1], value_quantity, beta_eff)
            times.append(float(t_val))
            values.append(float(v_val))
        return cls(
            times=np.asarray(times, dtype=np.float64),
            values=np.asarray(values, dtype=np.float64),
            interpolation=interpolation,
        )

    @classmethod
    def from_csv(
        cls,
        path: str | Path,
        *,
        interpolation: str = "linear",
        value_quantity: str | None = None,
        beta_eff: float | None = None,
    ) -> TimeSchedule:
        src = Path(path)
        if not src.is_file():
            raise FileNotFoundError(f"Arquivo CSV de cronograma não encontrado: {src}")
        times: list[float] = []
        values: list[float] = []
        with src.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.reader(fh)
            for row_idx, row in enumerate(reader):
                if not row or not row[0].strip() or row[0].strip().startswith("#"):
                    continue
                if len(row) < 2:
                    raise ValueError(f"Linha {row_idx + 1} inválida em {src}: esperado 2 colunas.")
                c0 = row[0].strip()
                c1 = row[1].strip()
                # Pula cabeçalho textual na primeira linha válida
                if not times:
                    t_try, _ = parse_quantity(c0, "time")
                    if t_try is None:
                        continue
                t_val, t_err = parse_quantity(c0, "time")
                if t_val is None:
                    raise ValueError(f"Tempo inválido na linha {row_idx + 1} de {src}: {t_err}")
                v_val = _parse_schedule_value(c1, value_quantity, beta_eff)
                times.append(float(t_val))
                values.append(float(v_val))
        if not times:
            raise ValueError(f"Nenhum dado numérico encontrado em {src}.")
        return cls(
            times=np.asarray(times, dtype=np.float64),
            values=np.asarray(values, dtype=np.float64),
            interpolation=interpolation,
        )

    def evaluate(self, t_s: float) -> float:
        t = float(t_s)
        if t <= float(self.times[0]):
            return float(self.values[0])
        if t >= float(self.times[-1]):
            return float(self.values[-1])
        if self.interpolation == "step":
            idx = int(np.searchsorted(self.times, t, side="right")) - 1
            idx = max(0, min(idx, int(self.values.shape[0]) - 1))
            return float(self.values[idx])
        return float(np.interp(t, self.times, self.values))

    def to_pairs(self) -> list[list[float]]:
        return [[float(t), float(v)] for t, v in zip(self.times, self.values, strict=True)]


def _parse_schedule_value(
    raw: Any,
    quantity: str | None,
    beta_eff: float | None,
) -> float:
    if quantity == "reactivity" and isinstance(raw, str):
        s = raw.strip()
        low = s.lower()
        for suffix in ("dollar", "dollars", "$"):
            if low.endswith(suffix):
                num_str = s[: -len(suffix)].strip()
                if num_str.startswith(("+$", "-$")):
                    num_str = num_str[0] + num_str[2:].strip()
                elif num_str.startswith("$"):
                    num_str = num_str[1:].strip()
                if beta_eff is None or beta_eff <= 0.0:
                    raise ValueError("Unidade '$' requer cinética pontual ativa (beta_eff > 0).")
                return float(num_str) * float(beta_eff)
        if s.startswith(("+$", "-$")):
            if beta_eff is None or beta_eff <= 0.0:
                raise ValueError("Unidade '$' requer cinética pontual ativa (beta_eff > 0).")
            return float(s[0] + s[2:].strip()) * float(beta_eff)
        if s.startswith("$"):
            if beta_eff is None or beta_eff <= 0.0:
                raise ValueError("Unidade '$' requer cinética pontual ativa (beta_eff > 0).")
            return float(s[1:].strip()) * float(beta_eff)
    val, err = parse_quantity(raw, quantity)
    if val is None:
        raise ValueError(f"Valor inválido no cronograma: {err}")
    return float(val)


class PowerField3DSchedule:
    """Cronograma de potência 3D `q'(t, z, ...)` via `.npz` ou `.h5` com leitura fatiada."""

    def __init__(self, path: str | Path, *, interpolation: str = "linear") -> None:
        src = Path(path)
        if not src.is_file():
            raise FileNotFoundError(f"Arquivo de potência 3D não encontrado: {src}")
        interp = interpolation.strip().lower()
        if interp not in ("linear", "step"):
            raise ValueError(f"Interpolação inválida: '{interpolation}'. Use 'linear' ou 'step'.")
        self.path = src
        self.interpolation = interp
        self._suffix = src.suffix.lower()
        self._npz_power: NDArray[np.float64] | None = None
        self._h5_file: Any = None
        self._h5_ds: Any = None
        self._cache_idx: tuple[int, int] | None = None
        self._cache_slices: tuple[NDArray[np.float64], NDArray[np.float64]] | None = None

        if self._suffix == ".npz":
            with np.load(src, allow_pickle=False) as data:
                if "times" not in data or "power" not in data:
                    raise ValueError(f"Arquivo `.npz` deve conter chaves 'times' e 'power': {src}")
                self.times = np.ascontiguousarray(data["times"], dtype=np.float64)
                self._npz_power = np.ascontiguousarray(data["power"], dtype=np.float64)
                self.field_shape = tuple(int(s) for s in self._npz_power.shape[1:])
        elif self._suffix in (".h5", ".hdf5"):
            try:
                import h5py  # type: ignore[import-not-found]
            except ImportError as exc:
                raise ImportError(
                    "Leitura de potência 3D `.h5` requer `h5py`. "
                    'Instale com `pip install -e ".[viz]"`.'
                ) from exc
            self._h5_file = h5py.File(src, "r")
            if "times" not in self._h5_file or "power" not in self._h5_file:
                self._h5_file.close()
                self._h5_file = None
                raise ValueError(f"Arquivo `.h5` deve conter datasets 'times' e 'power': {src}")
            self.times = np.ascontiguousarray(self._h5_file["times"][:], dtype=np.float64)
            self._h5_ds = self._h5_file["power"]
            self.field_shape = tuple(int(s) for s in self._h5_ds.shape[1:])
        else:
            raise ValueError(
                f"Formato não suportado para power_3d_file: '{src.suffix}'. Use `.npz` ou `.h5`."
            )

        if self.times.ndim != 1 or self.times.size < 1:
            self.close()
            raise ValueError("Dataset 'times' deve ser 1D e não vazio.")
        if self.times.size >= 2 and np.any(np.diff(self.times) <= 0.0):
            self.close()
            raise ValueError("Dataset 'times' deve ser estritamente crescente.")
        if len(self.field_shape) not in (2, 3):
            self.close()
            raise ValueError(
                f"Dataset 'power' deve ter shape (n_t, n_z, n_ch/n_rods) ou (n_t, n_z, n_r, n_r), "
                f"recebido {(int(self.times.size),) + self.field_shape}."
            )
        n_t_power = (
            int(self._npz_power.shape[0])
            if self._npz_power is not None
            else int(self._h5_ds.shape[0])
        )
        if n_t_power != int(self.times.size):
            self.close()
            raise ValueError(
                f"Dataset 'power' tem {n_t_power} instantes, mas 'times' tem {int(self.times.size)}."
            )

    def _get_slice(self, idx: int) -> NDArray[np.float64]:
        if self._npz_power is not None:
            return self._npz_power[idx]
        return np.ascontiguousarray(self._h5_ds[idx], dtype=np.float64)

    def evaluate(self, t_s: float) -> NDArray[np.float64]:
        t = float(t_s)
        n_t = int(self.times.shape[0])
        if t <= float(self.times[0]):
            return self._get_slice(0).copy()
        if t >= float(self.times[-1]):
            return self._get_slice(n_t - 1).copy()

        hi = int(np.searchsorted(self.times, t, side="right"))
        lo = max(0, hi - 1)
        hi = min(n_t - 1, lo + 1)
        if self.interpolation == "step" or lo == hi:
            return self._get_slice(lo).copy()

        if self._cache_idx != (lo, hi) or self._cache_slices is None:
            self._cache_slices = (self._get_slice(lo), self._get_slice(hi))
            self._cache_idx = (lo, hi)
        s0, s1 = self._cache_slices
        w = (t - float(self.times[lo])) / (float(self.times[hi]) - float(self.times[lo]))
        return np.ascontiguousarray((1.0 - w) * s0 + w * s1, dtype=np.float64)

    def close(self) -> None:
        if self._h5_file is not None:
            try:
                self._h5_file.close()
            finally:
                self._h5_file = None
                self._h5_ds = None
                self._cache_idx = None
                self._cache_slices = None

    def __enter__(self) -> PowerField3DSchedule:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
