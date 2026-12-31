"""Persistence and loading of `<workdir>/<NAME>_RES/` result bundles (Ring 3, v0.5.3).

Each executed simulation (via GUI or CLI) creates a `<NAME>_RES/` subfolder inside the
working directory containing:
  - `manifest.json`         — lightweight metadata, YAML SHA-256, KPIs, and mesh dimensions
  - `input_snapshot.yaml`   — exact copy of the executed YAML file
  - `checkpoint.npz`        — full `SessionCheckpoint` (incl. `geom_z_nodes`) for IC/restart
  - `gui_result.json`       — payload ready for instant GUI visualization (optional)
  - `transient_frames.json` — decimated frames for transient playback in the GUI (optional)
  - `core_drilldowns.json`  — per-assembly drill-down data for cores (optional)
  - `summary.json`, CSVs, and on-demand subfolders (`vtk/`, `dakota/`, `coupling/`)
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from pysubchannel import __version__
from pysubchannel.session import SessionCheckpoint, SubchannelSession

RESULT_MANIFEST_VERSION = 1
RESULT_DIR_SUFFIX = "_RES"


def sanitize_case_stem(name_or_path: str | Path) -> str:
    """Extracts a safe *stem* to form the `<STEM>_RES` folder name."""
    raw = str(name_or_path).strip()
    if raw.lower().endswith((".yaml", ".yml", ".json")) or "/" in raw or "\\" in raw:
        raw = Path(raw).stem
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw).strip("_.")
    if cleaned.upper().endswith(RESULT_DIR_SUFFIX) and len(cleaned) > len(RESULT_DIR_SUFFIX):
        cleaned = cleaned[: -len(RESULT_DIR_SUFFIX)].rstrip("_")
    return cleaned or "pysubchannel_case"


def resolve_result_dir(case_stem_or_path: str | Path, workdir: str | Path) -> Path:
    """Returns the canonical `<workdir>/<NAME>_RES/` path for a case."""
    stem = sanitize_case_stem(case_stem_or_path)
    return (Path(workdir).resolve() / f"{stem}{RESULT_DIR_SUFFIX}").resolve()


def compute_yaml_sha256(yaml_text: str) -> str:
    """Computes the normalized SHA-256 (LF, stripped) of a YAML text."""
    normalized = yaml_text.replace("\r\n", "\n").replace("\r", "\n").strip()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _sanitize_json(val: Any) -> Any:
    if isinstance(val, float):
        return val if math.isfinite(val) else None
    if isinstance(val, np.floating):
        fv = float(val)
        return fv if math.isfinite(fv) else None
    if isinstance(val, np.integer):
        return int(val)
    if isinstance(val, np.bool_):
        return bool(val)
    if isinstance(val, dict):
        return {str(k): _sanitize_json(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_sanitize_json(v) for v in val]
    return val


def _atomic_write_text(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)
    return path


def _atomic_write_json(path: Path, payload: Any, *, indent: int | None = None) -> Path:
    text = json.dumps(
        _sanitize_json(payload),
        ensure_ascii=False,
        allow_nan=False,
        indent=indent,
    )
    return _atomic_write_text(path, text)


def resolve_checkpoint_path(source: str | Path, *, base_dir: Path | None = None) -> Path:
    """Resolves a `*_RES` folder or `.npz` file path to an existing `checkpoint.npz`."""
    raw = Path(source)
    if not raw.is_absolute() and base_dir is not None:
        cand = (base_dir / raw).resolve()
    else:
        cand = raw.resolve()

    if cand.is_dir():
        direct = cand / "checkpoint.npz"
        if direct.is_file():
            return direct
        ckpt_dir = cand / "checkpoints"
        if ckpt_dir.is_dir():
            snaps = sorted(ckpt_dir.glob("*.npz"))
            if snaps:
                return snaps[-1]
        npzs = sorted(cand.glob("*ckpt*.npz"))
        if npzs:
            return npzs[-1]
        raise FileNotFoundError(
            f"Result folder '{cand}' does not contain a usable `checkpoint.npz` as initial condition."
        )

    if cand.is_file():
        return cand

    # Fallback: if relative path to base_dir did not exist, try relative to cwd
    if not raw.is_absolute() and raw.resolve().exists():
        return resolve_checkpoint_path(raw.resolve(), base_dir=None)

    raise FileNotFoundError(f"Initial condition file or folder not found: '{source}'.")


def _extract_kpis_preview(session: SubchannelSession, converged: bool) -> dict[str, Any]:
    st = session.state
    geom = session.geom
    t_out_max = float(np.max(st.temperature[-1, :])) if st.temperature.size else 0.0
    alpha_max = float(np.max(st.void_fraction)) if st.void_fraction.size else 0.0
    dp_kpa = float(np.mean(st.pressure_drop_total[-1, :])) * 1e-3 if st.pressure_drop_total.size else 0.0
    fin_dnbr = st.dnbr[np.isfinite(st.dnbr) & (st.dnbr < 1.0e6)]
    min_dnbr: float | None = float(np.min(fin_dnbr)) if fin_dnbr.size > 0 else None
    return {
        "converged": bool(converged),
        "t_out_max_k": round(t_out_max, 2),
        "alpha_max": round(alpha_max, 4),
        "min_dnbr": round(min_dnbr, 3) if min_dnbr is not None else None,
        "delta_p_kpa": round(dp_kpa, 2),
        "n_z": int(geom.n_z),
        "n_ch": int(geom.n_ch),
        "n_gap": int(geom.n_gap),
    }


def save_result_bundle(
    res_dir: str | Path,
    *,
    case_stem: str,
    case_name: str,
    case_file: str | Path | None,
    yaml_text: str,
    session: SubchannelSession,
    mode: str,
    is_transient: bool,
    converged: bool,
    t_final_s: float = 0.0,
    gui_payload: dict[str, Any] | None = None,
    transient_frames: list[dict[str, Any]] | None = None,
    core_drilldowns: dict[str, dict[str, Any]] | None = None,
    extra_files: dict[str, Path] | None = None,
) -> dict[str, Path]:
    """Atomically saves a complete `<NAME>_RES/` bundle and returns the written files."""
    target = Path(res_dir).resolve()
    target.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}

    snap_path = _atomic_write_text(target / "input_snapshot.yaml", yaml_text)
    written["input_snapshot"] = snap_path

    ckpt_path = session.save_checkpoint().save_npz(target / "checkpoint.npz", compressed=True)
    written["checkpoint"] = ckpt_path

    has_gui_result = False
    if gui_payload is not None:
        gui_path = _atomic_write_json(target / "gui_result.json", gui_payload)
        written["gui_result"] = gui_path
        has_gui_result = True

    has_transient_frames = False
    if transient_frames:
        tf_path = _atomic_write_json(target / "transient_frames.json", transient_frames)
        written["transient_frames"] = tf_path
        has_transient_frames = True

    has_core_drilldowns = False
    if core_drilldowns:
        cd_path = _atomic_write_json(target / "core_drilldowns.json", core_drilldowns)
        written["core_drilldowns"] = cd_path
        has_core_drilldowns = True

    files_map: dict[str, str] = {k: v.name for k, v in written.items()}
    if extra_files:
        for k, p in extra_files.items():
            rp = Path(p).resolve()
            try:
                files_map[k] = str(rp.relative_to(target)).replace("\\", "/")
            except ValueError:
                files_map[k] = str(rp)

    manifest: dict[str, Any] = {
        "manifest_version": RESULT_MANIFEST_VERSION,
        "pysubchannel_version": __version__,
        "case_stem": case_stem,
        "case_name": case_name,
        "case_file": str(Path(case_file).resolve()) if case_file is not None else None,
        "input_sha256": compute_yaml_sha256(yaml_text),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "mode": mode,
        "is_transient": bool(is_transient),
        "n_z": int(session.geom.n_z),
        "n_ch": int(session.geom.n_ch),
        "n_gap": int(session.geom.n_gap),
        "converged": bool(converged),
        "t_final_s": float(t_final_s),
        "has_checkpoint": True,
        "has_gui_result": has_gui_result,
        "has_transient_frames": has_transient_frames,
        "has_core_drilldowns": has_core_drilldowns,
        "kpis_preview": _extract_kpis_preview(session, converged),
        "files": files_map,
    }
    manifest_path = _atomic_write_json(target / "manifest.json", manifest, indent=2)
    written["manifest"] = manifest_path
    return written


def inspect_result_dir(res_dir: str | Path) -> dict[str, Any] | None:
    """Reads only the `manifest.json` of a `*_RES` folder (returns `None` if invalid)."""
    target = Path(res_dir).resolve()
    mpath = target / "manifest.json"
    if not target.is_dir() or not mpath.is_file():
        return None
    try:
        data = json.loads(mpath.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return None
        if int(data.get("manifest_version", -1)) != RESULT_MANIFEST_VERSION:
            return None
        data["result_dir"] = str(target)
        data["dir_name"] = target.name
        data["has_checkpoint"] = (target / "checkpoint.npz").is_file()
        data["has_gui_result"] = (target / "gui_result.json").is_file()
        return data
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        return None


def list_result_dirs(workdir: str | Path, *, max_depth: int = 1) -> list[dict[str, Any]]:
    """Lists valid `*_RES` folders in `workdir` (newest first).

    With `max_depth >= 2`, also includes results saved in direct subfolders of
    `workdir` (for example `<workdir>/test_case_2a_coupled_run/test_case_2a_RES/`).
    """
    root = Path(workdir).resolve()
    if not root.is_dir():
        return []
    items: list[dict[str, Any]] = []
    seen: set[str] = set()

    def _collect(folder: Path, depth: int) -> None:
        try:
            children = list(folder.iterdir())
        except OSError:
            return
        for child in children:
            if not child.is_dir() or child.name.startswith("."):
                continue
            if child.name.endswith(RESULT_DIR_SUFFIX):
                meta = inspect_result_dir(child)
                if meta is not None:
                    key = str(child.resolve())
                    if key not in seen:
                        seen.add(key)
                        try:
                            meta["rel_dir"] = child.resolve().relative_to(root).as_posix()
                        except ValueError:
                            meta["rel_dir"] = child.name
                        items.append(meta)
                continue
            if depth < max_depth:
                _collect(child, depth + 1)

    _collect(root, 1)
    items.sort(key=lambda d: str(d.get("created_at", "")), reverse=True)
    return items


def load_result_bundle(
    res_dir: str | Path,
    *,
    current_yaml_text: str | None = None,
) -> dict[str, Any]:
    """Loads manifest, YAML snapshot, GUI result, transient frames, and drill-downs."""
    target = Path(res_dir).resolve()
    manifest = inspect_result_dir(target)
    if manifest is None:
        raise FileNotFoundError(f"Valid result folder not found: '{target}'.")

    snap_path = target / "input_snapshot.yaml"
    snap_yaml = snap_path.read_text(encoding="utf-8") if snap_path.is_file() else ""

    gui_result: dict[str, Any] | None = None
    gr_path = target / "gui_result.json"
    if gr_path.is_file():
        gui_result = json.loads(gr_path.read_text(encoding="utf-8"))

    transient_frames: list[dict[str, Any]] = []
    tf_path = target / "transient_frames.json"
    if tf_path.is_file():
        loaded_tf = json.loads(tf_path.read_text(encoding="utf-8"))
        if isinstance(loaded_tf, list):
            transient_frames = loaded_tf

    core_drilldowns: dict[str, dict[str, Any]] = {}
    cd_path = target / "core_drilldowns.json"
    if cd_path.is_file():
        loaded_cd = json.loads(cd_path.read_text(encoding="utf-8"))
        if isinstance(loaded_cd, dict):
            core_drilldowns = loaded_cd

    is_stale = False
    if current_yaml_text is not None:
        is_stale = compute_yaml_sha256(current_yaml_text) != str(manifest.get("input_sha256", ""))

    return {
        "result_dir": str(target),
        "manifest": manifest,
        "input_snapshot_yaml": snap_yaml,
        "gui_result": gui_result,
        "transient_frames": transient_frames,
        "core_drilldowns": core_drilldowns,
        "is_stale": is_stale,
    }


def inspect_checkpoint_compatibility(
    source: str | Path,
    target_n_z: int,
    target_n_ch: int,
    target_n_gap: int,
    *,
    base_dir: Path | None = None,
) -> dict[str, Any]:
    """Inspects only the metadata of a checkpoint (`.npz` or `*_RES`) and checks compatibility."""
    try:
        ckpt_path = resolve_checkpoint_path(source, base_dir=base_dir)
    except FileNotFoundError as exc:
        return {
            "ok": False,
            "status": "missing",
            "checkpoint_path": str(source),
            "message": str(exc),
        }

    try:
        with np.load(ckpt_path, allow_pickle=False) as data:
            if "meta_json" not in data:
                return {
                    "ok": False,
                    "status": "invalid",
                    "checkpoint_path": str(ckpt_path),
                    "message": f"Invalid `.npz` file (missing meta_json): '{ckpt_path}'.",
                }
            meta = json.loads(str(data["meta_json"].item()))
            src_n_z = int(meta["n_z"])
            src_n_ch = int(meta["n_ch"])
            src_n_gap = int(meta["n_gap"])
            src_time = float(meta.get("time", 0.0))
            has_fuel = bool(meta.get("has_fuel", False))
            has_kinetics = bool(meta.get("has_kinetics", False))
    except Exception as exc:  # noqa: BLE001
        return {
            "ok": False,
            "status": "invalid",
            "checkpoint_path": str(ckpt_path),
            "message": f"Failed to read checkpoint '{ckpt_path}': {exc}",
        }

    if (src_n_ch, src_n_gap) != (int(target_n_ch), int(target_n_gap)):
        return {
            "ok": False,
            "status": "incompatible",
            "checkpoint_path": str(ckpt_path),
            "src_n_z": src_n_z,
            "src_n_ch": src_n_ch,
            "src_n_gap": src_n_gap,
            "src_time_s": src_time,
            "has_fuel": has_fuel,
            "has_kinetics": has_kinetics,
            "message": (
                f"Incompatible: source has (n_ch={src_n_ch}, n_gap={src_n_gap}), "
                f"current case requires (n_ch={target_n_ch}, n_gap={target_n_gap})."
            ),
        }

    if src_n_z == int(target_n_z):
        return {
            "ok": True,
            "status": "exact",
            "checkpoint_path": str(ckpt_path),
            "src_n_z": src_n_z,
            "src_n_ch": src_n_ch,
            "src_n_gap": src_n_gap,
            "src_time_s": src_time,
            "has_fuel": has_fuel,
            "has_kinetics": has_kinetics,
            "message": f"Exact match ({src_n_z}x{src_n_ch}, t={src_time:.2f} s).",
        }

    return {
        "ok": True,
        "status": "axial_interpolation",
        "checkpoint_path": str(ckpt_path),
        "src_n_z": src_n_z,
        "src_n_ch": src_n_ch,
        "src_n_gap": src_n_gap,
        "src_time_s": src_time,
        "has_fuel": has_fuel,
        "has_kinetics": has_kinetics,
        "message": (
            f"Compatible with automatic axial interpolation (n_z: {src_n_z} -> {target_n_z}, "
            f"n_ch={src_n_ch}, t={src_time:.2f} s)."
        ),
    }


def load_checkpoint_from_source(source: str | Path, *, base_dir: Path | None = None) -> tuple[SessionCheckpoint, Path]:
    """Resolves and loads a `SessionCheckpoint` from a `*_RES` folder or `.npz` file."""
    ckpt_path = resolve_checkpoint_path(source, base_dir=base_dir)
    return SessionCheckpoint.load_npz(ckpt_path), ckpt_path
