"""Core inlet flow distribution generators and normalizers (Ring 3).

Implements §12.12.4 of `docs/PHYSICS_SPEC.md`:
  - `uniform`: f_a = 1.0 across all active assemblies
  - `imported`: user-provided assembly flow factors (CSV, matrix, or coord map),
    strictly validated positive and area-weighted normalized to 1.0
  - `center_deviation`: exact center-anchored radial flow profile:
        f_a = 1 + (delta / 100) * (1 - g(r_hat_a) / <g>_A)
    conserving total core mass flow to machine precision (< 1e-12) for positive,
    negative, and zero deviation percentages.
"""

from __future__ import annotations

import csv
import io
import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

VALID_DEVIATION_SHAPES: frozenset[str] = frozenset({"linear", "parabolic", "cosine"})


def _radial_shape_value(r_hat: float, shape: str) -> float:
    if shape == "linear":
        return r_hat
    if shape == "parabolic":
        return r_hat * r_hat
    if shape == "cosine":
        return 1.0 - math.cos(0.5 * math.pi * r_hat)
    raise ValueError(
        f"Invalid center-deviation shape '{shape}'. Expected one of {sorted(VALID_DEVIATION_SHAPES)}."
    )


def generate_center_deviation_flow_factors(
    assembly_coords: Sequence[tuple[int, int]],
    *,
    core_shape: tuple[int, int],
    deviation_pct: float,
    assembly_areas: Mapping[tuple[int, int], float] | None = None,
    shape: str = "linear",
) -> dict[tuple[int, int], float]:
    """Generate exact mass-conserving assembly inlet flow factors from a center deviation %.

    Parameters
    ----------
    assembly_coords :
        Active assembly `(ay, ax)` coordinates in the full-core index grid.
    core_shape :
        `(n_ay, n_ax)` full-core grid dimensions (used to locate the geometric center).
    deviation_pct :
        Signed percentage flow deviation at the core center (`> 0` concentrates flow toward
        the center, `< 0` shifts flow toward the periphery, `0` yields uniform `1.0`).
    assembly_areas :
        Optional open flow area [m^2] per `(ay, ax)` assembly (defaults to uniform `1.0`).
    shape :
        Monotonic radial weighting profile: `"linear"` (default), `"parabolic"`, or `"cosine"`.
    """
    coords = [(int(ay), int(ax)) for ay, ax in assembly_coords]
    if not coords:
        raise ValueError("Cannot generate center-deviation flow profile for an empty core.")
    if not math.isfinite(deviation_pct):
        raise ValueError(f"deviation_pct must be finite, got {deviation_pct!r}.")

    shape_key = shape.strip().lower()
    if shape_key not in VALID_DEVIATION_SHAPES:
        raise ValueError(
            f"Invalid shape '{shape}'. Use one of {sorted(VALID_DEVIATION_SHAPES)}."
        )

    n_ay, n_ax = int(core_shape[0]), int(core_shape[1])
    if n_ay < 1 or n_ax < 1:
        raise ValueError(f"Invalid core_shape {core_shape}: dimensions must be >= 1.")

    areas = np.array(
        [
            float(assembly_areas[c]) if (assembly_areas is not None and c in assembly_areas) else 1.0
            for c in coords
        ],
        dtype=np.float64,
    )
    if np.any(~np.isfinite(areas)) or np.any(areas <= 0.0):
        raise ValueError("All assembly areas must be finite and strictly positive.")

    if abs(deviation_pct) <= 1.0e-15 or len(coords) == 1:
        return {c: 1.0 for c in coords}

    # Geometric center in (ay, ax) index coordinates
    cy = 0.5 * (n_ay - 1)
    cx = 0.5 * (n_ax - 1)
    radii = np.array(
        [math.hypot(float(ay) - cy, float(ax) - cx) for ay, ax in coords],
        dtype=np.float64,
    )
    r_max = float(np.max(radii))
    if r_max <= 1.0e-15:
        return {c: 1.0 for c in coords}

    r_hat = radii / r_max
    g_vals = np.array([_radial_shape_value(float(rh), shape_key) for rh in r_hat], dtype=np.float64)
    a_tot = float(np.sum(areas))
    g_mean = float(np.sum(areas * g_vals) / a_tot)
    if g_mean <= 1.0e-15:
        return {c: 1.0 for c in coords}

    # u_a = 1 - g(r_hat_a) / <g>_A has exact area-weighted mean 0 and u(center) = 1
    u_vals = 1.0 - (g_vals / g_mean)
    delta = float(deviation_pct) / 100.0
    factors = 1.0 + delta * u_vals

    min_f = float(np.min(factors))
    if min_f <= 1.0e-6:
        # Compute admissible range so the diagnostic message is immediately actionable
        neg_u = u_vals[u_vals < -1.0e-12]
        pos_u = u_vals[u_vals > 1.0e-12]
        max_pos_pct = float(np.min(-100.0 / neg_u)) if neg_u.size > 0 else 99.9
        max_neg_pct = float(np.max(-100.0 / pos_u)) if pos_u.size > 0 else -99.9
        raise ValueError(
            f"Center deviation {deviation_pct:+.2f}% produces non-positive inlet flow factor "
            f"(min factor = {min_f:.4f}). Valid strictly-positive range for this core and "
            f"shape='{shape_key}' is ({max_neg_pct:+.1f}%, {max_pos_pct:+.1f}%)."
        )

    # Exact final normalization guard (eliminates floating-point drift at ~1e-16)
    weighted_mean = float(np.sum(areas * factors) / a_tot)
    factors = factors / weighted_mean

    return {c: float(factors[idx]) for idx, c in enumerate(coords)}


def parse_imported_flow_profile(
    raw: str | Mapping[Any, Any] | Sequence[Sequence[float]],
    active_coords: Sequence[tuple[int, int]],
    *,
    assembly_areas: Mapping[tuple[int, int], float] | None = None,
    normalize: bool = True,
) -> dict[tuple[int, int], float]:
    """Parse and validate an imported core inlet flow profile (CSV, matrix, or coord map).

    Accepts:
      - Mapping `{"ay,ax": factor}` or `{(ay, ax): factor}`
      - 2D numeric matrix matching core grid shape
      - CSV/text string containing either `ay,ax,factor` rows, `ay,ax: factor` pairs,
        or a whitespace/comma-separated 2D matrix of factors.
    """
    coords = [(int(ay), int(ax)) for ay, ax in active_coords]
    if not coords:
        raise ValueError("Cannot import flow profile for an empty core.")
    coord_set = set(coords)
    parsed: dict[tuple[int, int], float] = {}

    if isinstance(raw, Mapping):
        for k, v in raw.items():
            if isinstance(k, tuple) and len(k) == 2:
                ck = (int(k[0]), int(k[1]))
            else:
                parts = [p.strip() for p in str(k).replace("(", "").replace(")", "").split(",") if p.strip()]
                if len(parts) != 2:
                    raise ValueError(f"Invalid assembly coordinate '{k}' in imported flow profile.")
                ck = (int(parts[0]), int(parts[1]))
            fv = float(v)
            if not math.isfinite(fv) or fv <= 0.0:
                raise ValueError(f"Imported flow factor at {ck} must be finite and > 0, got {v!r}.")
            if ck in coord_set:
                parsed[ck] = fv
    elif isinstance(raw, str):
        text = raw.strip()
        if not text:
            raise ValueError("Imported flow profile text is empty.")
        lines = [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.strip().startswith("#")]
        if any((":" in ln or "=" in ln) for ln in lines):
            for tok in text.replace("\n", ";").split(";"):
                tok = tok.strip()
                if not tok or tok.startswith("#"):
                    continue
                sep = ":" if ":" in tok else "="
                cs, vs = tok.split(sep, 1)
                int_parts = [int(p.strip()) for p in cs.split(",") if p.strip()]
                if len(int_parts) != 2:
                    raise ValueError(f"Invalid flow profile coordinate '{cs}'.")
                fv = float(vs.strip())
                if not math.isfinite(fv) or fv <= 0.0:
                    raise ValueError(f"Flow factor at {tuple(int_parts)} must be > 0, got {fv}.")
                ck = (int_parts[0], int_parts[1])
                if ck in coord_set:
                    parsed[ck] = fv
        else:
            # Check for CSV header or ay,ax,factor triples vs 2D numeric matrix
            reader = list(csv.reader(io.StringIO("\n".join(lines))))
            first = [c.strip().lower() for c in reader[0]]
            is_triple_header = len(first) >= 3 and any(h in first[0] for h in ("ay", "row", "y"))
            data_rows = reader[1:] if is_triple_header else reader
            if is_triple_header or (len(data_rows) == len(coords) and all(len(r) == 3 for r in data_rows)):
                for row in data_rows:
                    if len(row) < 3:
                        continue
                    ck = (int(row[0].strip()), int(row[1].strip()))
                    fv = float(row[2].strip())
                    if not math.isfinite(fv) or fv <= 0.0:
                        raise ValueError(f"Flow factor at {ck} must be > 0, got {fv}.")
                    if ck in coord_set:
                        parsed[ck] = fv
            else:
                matrix_vals: list[list[float]] = []
                for line_row in lines:
                    tokens = [t for t in line_row.replace(",", " ").split() if t]
                    matrix_vals.append([float(t) for t in tokens])
                for ay, ax in coords:
                    if ay < len(matrix_vals) and ax < len(matrix_vals[ay]):
                        fv = matrix_vals[ay][ax]
                        if not math.isfinite(fv) or fv <= 0.0:
                            raise ValueError(f"Flow factor at {(ay, ax)} must be > 0, got {fv}.")
                        parsed[(ay, ax)] = fv
    else:
        # 2D sequence
        mat = [list(r) for r in raw]
        for ay, ax in coords:
            if ay < len(mat) and ax < len(mat[ay]):
                fv = float(mat[ay][ax])
                if not math.isfinite(fv) or fv <= 0.0:
                    raise ValueError(f"Flow factor at {(ay, ax)} must be > 0, got {fv}.")
                parsed[(ay, ax)] = fv

    if not parsed:
        raise ValueError("Imported flow profile did not match any active core assembly coordinates.")

    # Fill any unspecified active coordinates with 1.0 before normalization
    factors = np.array([parsed.get(c, 1.0) for c in coords], dtype=np.float64)
    if normalize:
        areas = np.array(
            [
                float(assembly_areas[c]) if (assembly_areas is not None and c in assembly_areas) else 1.0
                for c in coords
            ],
            dtype=np.float64,
        )
        mean_f = float(np.sum(areas * factors) / float(np.sum(areas)))
        if mean_f <= 0.0:
            raise ValueError("Area-weighted mean of imported flow factors must be positive.")
        factors = factors / mean_f

    return {c: float(factors[idx]) for idx, c in enumerate(coords)}
