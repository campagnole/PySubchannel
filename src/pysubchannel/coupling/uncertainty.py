"""Estimativa de incerteza de discretização multifísica — GCI / Richardson (v0.5.0).

Implementa o procedimento de Celik et al. (2008, *ASME J. Fluids Eng.*, 130, 078001)
e a combinação de incertezas numéricas adotada no acoplamento 1:1 de Vieira et al.
(2020, *Annals of Nuclear Energy*, 148, 107718):

    U_num = sqrt(U_d^2 + U_MC^2 + U_iter^2)
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from pysubchannel.coupling.mesh_mapper import MeshMapper


@dataclass(frozen=True)
class GCIScalarResult:
    """Resultado do cálculo GCI para uma grandeza de interesse (QoI) escalar."""

    name: str
    phi_fine: float
    phi_mid: float
    phi_coarse: float
    h_fine: float
    h_mid: float
    h_coarse: float
    r21: float
    r32: float
    apparent_order_p: float
    convergence_type: str  # "monotonic" | "oscillatory" | "converged_exact"
    phi_ext_21: float
    e_approx_21: float
    e_ext_21: float
    gci_fine_21: float
    u_discretization: float
    u_mc: float
    u_iter: float
    u_numerical_total: float
    safety_factor: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "phi_fine": self.phi_fine,
            "phi_mid": self.phi_mid,
            "phi_coarse": self.phi_coarse,
            "h_fine": self.h_fine,
            "h_mid": self.h_mid,
            "h_coarse": self.h_coarse,
            "r21": self.r21,
            "r32": self.r32,
            "apparent_order_p": self.apparent_order_p,
            "convergence_type": self.convergence_type,
            "phi_ext_21": self.phi_ext_21,
            "e_approx_21": self.e_approx_21,
            "e_ext_21": self.e_ext_21,
            "gci_fine_21": self.gci_fine_21,
            "u_discretization": self.u_discretization,
            "u_mc": self.u_mc,
            "u_iter": self.u_iter,
            "u_numerical_total": self.u_numerical_total,
            "safety_factor": self.safety_factor,
        }


@dataclass(frozen=True)
class GCIProfileResult:
    """Resultado do cálculo GCI ponto-a-ponto ao longo de um perfil axial."""

    name: str
    z_common: NDArray[np.float64]
    phi_fine_common: NDArray[np.float64]
    phi_ext_common: NDArray[np.float64]
    gci_local: NDArray[np.float64]
    u_discretization_local: NDArray[np.float64]
    u_numerical_local: NDArray[np.float64]
    gci_l2: float
    gci_max: float
    gci_mean: float
    apparent_order_median: float
    oscillatory_fraction: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "z_common": self.z_common.tolist(),
            "phi_fine_common": self.phi_fine_common.tolist(),
            "phi_ext_common": self.phi_ext_common.tolist(),
            "gci_local": self.gci_local.tolist(),
            "u_discretization_local": self.u_discretization_local.tolist(),
            "u_numerical_local": self.u_numerical_local.tolist(),
            "gci_l2": self.gci_l2,
            "gci_max": self.gci_max,
            "gci_mean": self.gci_mean,
            "apparent_order_median": self.apparent_order_median,
            "oscillatory_fraction": self.oscillatory_fraction,
        }


@dataclass(frozen=True)
class DiscretizationUncertaintyReport:
    """Relatório completo de incerteza de discretização (3 malhas, Vieira et al., 2020)."""

    mesh_sizes: tuple[float, float, float]
    scalars: dict[str, GCIScalarResult]
    profiles: dict[str, GCIProfileResult]

    def summary_dict(self) -> dict[str, Any]:
        return {
            "mesh_sizes": list(self.mesh_sizes),
            "scalars": {k: v.to_dict() for k, v in self.scalars.items()},
            "profiles": {k: v.to_dict() for k, v in self.profiles.items()},
        }


def _solve_apparent_order(
    e32: float,
    e21: float,
    r21: float,
    r32: float,
    *,
    max_iter: int = 200,
    tol: float = 1.0e-10,
    p_min: float = 0.05,
    p_max: float = 10.0,
) -> tuple[float, float]:
    """Resolve ordem aparente `p` via iteração de ponto fixo (Celik et al., 2008)."""
    ratio = e32 / e21
    s = 1.0 if ratio > 0.0 else -1.0
    ln_r21 = math.log(r21)
    abs_ratio = max(abs(ratio), 1.0e-30)
    p = max(p_min, min(p_max, abs(math.log(abs_ratio)) / ln_r21))

    if abs(r21 - r32) <= 1.0e-12 * max(r21, r32):
        # Caso uniforme (q(p) = 0 exato)
        return p, s

    for _ in range(max_iter):
        num = r21 ** p - s
        den = r32 ** p - s
        if num <= 0.0 or den <= 0.0:
            break
        q_p = math.log(num / den)
        p_new = abs(math.log(abs_ratio) + q_p) / ln_r21
        p_new = max(p_min, min(p_max, p_new))
        if abs(p_new - p) < tol:
            p = p_new
            break
        p = 0.5 * p + 0.5 * p_new
    return p, s


def compute_gci_scalar(
    phi_fine: float,
    phi_mid: float,
    phi_coarse: float,
    h_fine: float,
    h_mid: float,
    h_coarse: float,
    *,
    name: str = "qoi",
    safety_factor: float = 1.25,
    oscillatory_safety_factor: float = 3.0,
    mc_sigma: float = 0.0,
    mc_coverage_k: float = 2.0,
    u_iter: float = 0.0,
) -> GCIScalarResult:
    """Calcula GCI fino, extrapolação de Richardson e incerteza numérica combinada."""
    if not (0.0 < h_fine < h_mid < h_coarse):
        raise ValueError(
            f"Tamanhos de malha devem satisfazer 0 < h_fine < h_mid < h_coarse; "
            f"recebido ({h_fine}, {h_mid}, {h_coarse})."
        )
    r21 = float(h_mid / h_fine)
    r32 = float(h_coarse / h_mid)
    e32 = float(phi_coarse - phi_mid)
    e21 = float(phi_mid - phi_fine)
    scale = max(abs(phi_fine), abs(phi_mid), abs(phi_coarse), 1.0e-30)
    u_mc = float(abs(mc_coverage_k) * max(mc_sigma, 0.0))
    u_it = float(max(u_iter, 0.0))

    if abs(e21) <= 1.0e-14 * scale:
        return GCIScalarResult(
            name=name,
            phi_fine=float(phi_fine),
            phi_mid=float(phi_mid),
            phi_coarse=float(phi_coarse),
            h_fine=float(h_fine),
            h_mid=float(h_mid),
            h_coarse=float(h_coarse),
            r21=r21,
            r32=r32,
            apparent_order_p=0.0,
            convergence_type="converged_exact",
            phi_ext_21=float(phi_fine),
            e_approx_21=0.0,
            e_ext_21=0.0,
            gci_fine_21=0.0,
            u_discretization=0.0,
            u_mc=u_mc,
            u_iter=u_it,
            u_numerical_total=math.hypot(u_mc, u_it),
            safety_factor=float(safety_factor),
        )

    if abs(e32) <= 1.0e-14 * scale:
        p = 1.0
        s = 1.0
        conv_type = "oscillatory"
        fs = float(oscillatory_safety_factor)
    else:
        p, s = _solve_apparent_order(e32, e21, r21, r32)
        if s > 0.0:
            conv_type = "monotonic"
            fs = float(safety_factor)
        else:
            conv_type = "oscillatory"
            fs = float(oscillatory_safety_factor)

    denom_r = max(r21 ** p - 1.0, 1.0e-12)
    phi_ext = (r21 ** p * phi_fine - phi_mid) / denom_r
    e_a = abs(phi_fine - phi_mid) / max(abs(phi_fine), 1.0e-30)
    e_ext = abs(phi_ext - phi_fine) / max(abs(phi_ext), 1.0e-30)
    gci_fine = (fs * e_a) / denom_r
    u_disc = gci_fine * abs(phi_fine)
    u_num = math.sqrt(u_disc * u_disc + u_mc * u_mc + u_it * u_it)

    return GCIScalarResult(
        name=name,
        phi_fine=float(phi_fine),
        phi_mid=float(phi_mid),
        phi_coarse=float(phi_coarse),
        h_fine=float(h_fine),
        h_mid=float(h_mid),
        h_coarse=float(h_coarse),
        r21=r21,
        r32=r32,
        apparent_order_p=float(p),
        convergence_type=conv_type,
        phi_ext_21=float(phi_ext),
        e_approx_21=float(e_a),
        e_ext_21=float(e_ext),
        gci_fine_21=float(gci_fine),
        u_discretization=float(u_disc),
        u_mc=u_mc,
        u_iter=u_it,
        u_numerical_total=float(u_num),
        safety_factor=fs,
    )


def compute_gci_profile(
    z_fine: NDArray[np.float64],
    y_fine: NDArray[np.float64],
    z_mid: NDArray[np.float64],
    y_mid: NDArray[np.float64],
    z_coarse: NDArray[np.float64],
    y_coarse: NDArray[np.float64],
    *,
    name: str = "profile",
    safety_factor: float = 1.25,
    oscillatory_safety_factor: float = 3.0,
    mc_sigma_fine: NDArray[np.float64] | None = None,
    mc_coverage_k: float = 2.0,
    u_iter: float = 0.0,
) -> GCIProfileResult:
    """Calcula GCI ponto-a-ponto projetando malhas média/grossa na malha fina via `MeshMapper`."""
    zf = np.asarray(z_fine, dtype=np.float64).ravel()
    zm = np.asarray(z_mid, dtype=np.float64).ravel()
    zc = np.asarray(z_coarse, dtype=np.float64).ravel()
    yf = np.asarray(y_fine, dtype=np.float64).ravel()
    ym = np.asarray(y_mid, dtype=np.float64).ravel()
    yc = np.asarray(y_coarse, dtype=np.float64).ravel()

    h_f = float(np.mean(np.diff(zf)))
    h_m = float(np.mean(np.diff(zm)))
    h_c = float(np.mean(np.diff(zc)))
    if not (0.0 < h_f < h_m < h_c):
        raise ValueError("As malhas devem satisfazer h_fine < h_mid < h_coarse.")

    ym_on_f = MeshMapper.from_axial_grids(zm, zf).map_intensive_field(ym)
    yc_on_f = MeshMapper.from_axial_grids(zc, zf).map_intensive_field(yc)
    z_common = np.ascontiguousarray(0.5 * (zf[:-1] + zf[1:]), dtype=np.float64)

    n = int(yf.size)
    phi_ext = np.empty(n, dtype=np.float64)
    gci_loc = np.empty(n, dtype=np.float64)
    u_disc_loc = np.empty(n, dtype=np.float64)
    u_num_loc = np.empty(n, dtype=np.float64)
    orders: list[float] = []
    n_osc = 0

    for i in range(n):
        sig_i = float(mc_sigma_fine[i]) if mc_sigma_fine is not None else 0.0
        res = compute_gci_scalar(
            float(yf[i]),
            float(ym_on_f[i]),
            float(yc_on_f[i]),
            h_f,
            h_m,
            h_c,
            name=f"{name}[{i}]",
            safety_factor=safety_factor,
            oscillatory_safety_factor=oscillatory_safety_factor,
            mc_sigma=sig_i,
            mc_coverage_k=mc_coverage_k,
            u_iter=u_iter,
        )
        phi_ext[i] = res.phi_ext_21
        gci_loc[i] = res.gci_fine_21
        u_disc_loc[i] = res.u_discretization
        u_num_loc[i] = res.u_numerical_total
        if res.convergence_type != "converged_exact":
            orders.append(res.apparent_order_p)
        if res.convergence_type == "oscillatory":
            n_osc += 1

    return GCIProfileResult(
        name=name,
        z_common=z_common,
        phi_fine_common=np.ascontiguousarray(yf, dtype=np.float64),
        phi_ext_common=phi_ext,
        gci_local=gci_loc,
        u_discretization_local=u_disc_loc,
        u_numerical_local=u_num_loc,
        gci_l2=float(np.sqrt(np.mean(gci_loc * gci_loc))),
        gci_max=float(np.max(gci_loc)),
        gci_mean=float(np.mean(gci_loc)),
        apparent_order_median=float(np.median(orders)) if orders else 0.0,
        oscillatory_fraction=float(n_osc / max(n, 1)),
    )


def run_gci_discretization_study(
    run_mesh_fn: Callable[[int], dict[str, Any]],
    mesh_levels: Sequence[int],
    *,
    scalar_keys: Sequence[str] = (),
    profile_keys: Sequence[str] = (),
    domain_length: float = 1.0,
    safety_factor: float = 1.25,
    oscillatory_safety_factor: float = 3.0,
    mc_coverage_k: float = 2.0,
) -> DiscretizationUncertaintyReport:
    """Executa estudo sistemático de 3 malhas e gera `DiscretizationUncertaintyReport`.

    `run_mesh_fn(n_z)` deve retornar um dicionário contendo:
      - `"scalars"`: `dict[str, float]`
      - `"scalar_mc_sigma"` (opcional): `dict[str, float]`
      - `"z_nodes"` (se `profile_keys` não vazio): array `(n_z + 1,)`
      - `"profiles"` (se `profile_keys` não vazio): `dict[str, NDArray]`
      - `"profile_mc_sigma"` (opcional): `dict[str, NDArray]`
    """
    levels = sorted(int(v) for v in mesh_levels)
    if len(levels) != 3 or len(set(levels)) != 3 or levels[0] < 1:
        raise ValueError(
            f"mesh_levels deve conter exatamente 3 resoluções distintas >= 1, recebido {mesh_levels}."
        )
    n_coarse, n_mid, n_fine = levels
    h_coarse = float(domain_length) / float(n_coarse)
    h_mid = float(domain_length) / float(n_mid)
    h_fine = float(domain_length) / float(n_fine)

    out_c = run_mesh_fn(n_coarse)
    out_m = run_mesh_fn(n_mid)
    out_f = run_mesh_fn(n_fine)

    s_keys = list(scalar_keys) if scalar_keys else list(out_f.get("scalars", {}).keys())
    scalars: dict[str, GCIScalarResult] = {}
    for key in s_keys:
        sig_map = out_f.get("scalar_mc_sigma", {}) or {}
        u_it_map = out_f.get("scalar_u_iter", {}) or {}
        scalars[key] = compute_gci_scalar(
            float(out_f["scalars"][key]),
            float(out_m["scalars"][key]),
            float(out_c["scalars"][key]),
            h_fine,
            h_mid,
            h_coarse,
            name=key,
            safety_factor=safety_factor,
            oscillatory_safety_factor=oscillatory_safety_factor,
            mc_sigma=float(sig_map.get(key, 0.0)),
            mc_coverage_k=mc_coverage_k,
            u_iter=float(u_it_map.get(key, 0.0)),
        )

    p_keys = list(profile_keys) if profile_keys else list(out_f.get("profiles", {}).keys())
    profiles: dict[str, GCIProfileResult] = {}
    for key in p_keys:
        p_sig_map = out_f.get("profile_mc_sigma", {}) or {}
        profiles[key] = compute_gci_profile(
            out_f["z_nodes"],
            out_f["profiles"][key],
            out_m["z_nodes"],
            out_m["profiles"][key],
            out_c["z_nodes"],
            out_c["profiles"][key],
            name=key,
            safety_factor=safety_factor,
            oscillatory_safety_factor=oscillatory_safety_factor,
            mc_sigma_fine=p_sig_map.get(key),
            mc_coverage_k=mc_coverage_k,
        )

    return DiscretizationUncertaintyReport(
        mesh_sizes=(h_fine, h_mid, h_coarse),
        scalars=scalars,
        profiles=profiles,
    )
