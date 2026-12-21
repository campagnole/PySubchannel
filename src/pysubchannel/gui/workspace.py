"""Gerenciador de pasta de trabalho (`workdir`), caso ativo e recentes da GUI (Anel 3, v0.5.3)."""

from __future__ import annotations

import ctypes
import json
import os
import string
from pathlib import Path
from typing import Any

from pysubchannel.io.examples_catalog import get_examples_root, is_path_inside_examples
from pysubchannel.io.result_store import (
    RESULT_DIR_SUFFIX,
    inspect_result_dir,
    list_result_dirs,
    resolve_result_dir,
)

DEFAULT_STATE_FILE = Path.home() / ".pysubchannel" / "gui_state.json"
_MAX_RECENT_WORKDIRS = 10
_MAX_RECENT_FILES = 15


def _list_windows_drives() -> list[str]:
    if os.name != "nt":
        return []
    try:
        bitmask = int(ctypes.windll.kernel32.GetLogicalDrives())  # type: ignore[attr-defined]
        return [f"{letter}:\\" for i, letter in enumerate(string.ascii_uppercase) if bitmask & (1 << i)]
    except Exception:  # noqa: BLE001
        drives: list[str] = []
        for letter in string.ascii_uppercase:
            root = Path(f"{letter}:\\")
            if root.exists():
                drives.append(str(root))
        return drives


class WorkspaceManager:
    """Mantém pasta de trabalho, arquivo ativo, flag de exemplo protegido e histórico."""

    def __init__(
        self,
        initial_workdir: str | Path | None = None,
        *,
        state_file: Path | None = None,
        persist_state: bool = True,
    ) -> None:
        self._persist = bool(persist_state)
        self._state_file = state_file if state_file is not None else DEFAULT_STATE_FILE
        self._recent_workdirs: list[str] = []
        self._recent_files: list[str] = []
        self._active_file: Path | None = None
        self._active_is_example: bool = False

        loaded_workdir: Path | None = None
        if self._persist and self._state_file.is_file():
            try:
                raw = json.loads(self._state_file.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    w = raw.get("last_workdir")
                    if isinstance(w, str) and w.strip() and Path(w).is_dir():
                        loaded_workdir = Path(w).resolve()
                    rw = raw.get("recent_workdirs", [])
                    if isinstance(rw, list):
                        self._recent_workdirs = [str(x) for x in rw if isinstance(x, str)][:_MAX_RECENT_WORKDIRS]
                    rf = raw.get("recent_files", [])
                    if isinstance(rf, list):
                        self._recent_files = [str(x) for x in rf if isinstance(x, str)][:_MAX_RECENT_FILES]
            except (OSError, json.JSONDecodeError, TypeError, ValueError):
                pass

        if initial_workdir is not None:
            wd = Path(initial_workdir).resolve()
        elif loaded_workdir is not None:
            wd = loaded_workdir
        else:
            wd = Path.cwd().resolve()

        self._workdir = wd
        self._workdir.mkdir(parents=True, exist_ok=True)
        self._push_recent_workdir(self._workdir)
        self._save_state()

    @property
    def workdir(self) -> Path:
        return self._workdir

    @property
    def active_file(self) -> Path | None:
        return self._active_file

    @property
    def active_is_example(self) -> bool:
        return self._active_is_example

    def _push_recent_workdir(self, path: Path) -> None:
        s = str(path.resolve())
        self._recent_workdirs = [s, *[x for x in self._recent_workdirs if x != s]][:_MAX_RECENT_WORKDIRS]

    def _push_recent_file(self, path: Path) -> None:
        s = str(path.resolve())
        self._recent_files = [s, *[x for x in self._recent_files if x != s]][:_MAX_RECENT_FILES]

    def _save_state(self) -> None:
        if not self._persist:
            return
        try:
            self._state_file.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "last_workdir": str(self._workdir),
                "recent_workdirs": self._recent_workdirs,
                "recent_files": self._recent_files,
            }
            self._state_file.write_text(
                json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
            )
        except OSError:
            pass

    def set_workdir(self, path: str | Path) -> Path:
        target = Path(path).expanduser().resolve()
        if target.exists() and not target.is_dir():
            raise ValueError(f"O caminho informado não é um diretório: '{target}'.")
        target.mkdir(parents=True, exist_ok=True)
        self._workdir = target
        self._push_recent_workdir(target)
        self._save_state()
        return self._workdir

    def set_active_file(self, path: str | Path, *, is_example: bool = False) -> Path:
        target = Path(path).resolve()
        self._active_file = target
        self._active_is_example = bool(is_example)
        if target.is_file():
            self._push_recent_file(target)
            self._save_state()
        return target

    def clear_active_file(self) -> None:
        self._active_file = None
        self._active_is_example = False

    def active_result_dir(self, fallback_stem: str | None = None) -> Path:
        if self._active_file is not None:
            return resolve_result_dir(self._active_file, self._workdir)
        if fallback_stem:
            return resolve_result_dir(fallback_stem, self._workdir)
        return self._workdir

    def list_results(self) -> list[dict[str, Any]]:
        return list_result_dirs(self._workdir, max_depth=2)

    def get_state_dict(self) -> dict[str, Any]:
        active_res = (
            str(resolve_result_dir(self._active_file, self._workdir))
            if self._active_file is not None
            else None
        )
        return {
            "workdir": str(self._workdir),
            "active_file": str(self._active_file) if self._active_file is not None else None,
            "active_filename": self._active_file.name if self._active_file is not None else None,
            "active_stem": self._active_file.stem if self._active_file is not None else None,
            "active_is_example": bool(self._active_is_example),
            "active_result_dir": active_res,
            "recent_workdirs": [w for w in self._recent_workdirs if Path(w).is_dir()],
            "recent_files": [f for f in self._recent_files if Path(f).is_file()],
        }

    def get_shortcuts(self) -> list[dict[str, str]]:
        """Retorna atalhos rápidos deduplicados para o navegador de arquivos embutido."""
        home = Path.home()
        candidates: list[tuple[str, Path]] = [
            ("Pasta de Trabalho", self._workdir),
            ("Exemplos", get_examples_root()),
            ("Usuário", home),
            ("Documentos", home / "Documents"),
            ("Área de Trabalho", home / "Desktop"),
        ]
        shortcuts: list[dict[str, str]] = []
        seen: set[str] = set()
        for label, p in candidates:
            try:
                if not p.is_dir():
                    continue
                resolved = str(p.resolve())
            except OSError:
                continue
            key = os.path.normcase(resolved)
            if key in seen:
                continue
            seen.add(key)
            shortcuts.append({"label": label, "path": resolved})
        return shortcuts

    def create_directory(self, parent_path: str | Path, name: str) -> Path:
        """Cria uma subpasta direta dentro de `parent_path` (bloqueia traversal e `examples/`)."""
        raw_name = (name or "").strip()
        if (
            not raw_name
            or raw_name in (".", "..")
            or "/" in raw_name
            or "\\" in raw_name
            or ".." in raw_name
        ):
            raise ValueError(
                f"Nome de pasta inválido: {name!r}. Use apenas o nome simples sem '/', '\\\\' ou '..'."
            )
        parent = Path(parent_path).expanduser().resolve()
        if not parent.is_dir():
            raise ValueError(f"Diretório pai inexistente: '{parent}'.")
        target = (parent / raw_name).resolve()
        if parent not in target.parents:
            raise ValueError("A nova pasta precisa ser filha direta do diretório informado.")
        if is_path_inside_examples(target):
            raise ValueError("Não é permitido criar pastas dentro do diretório protegido `examples/`.")
        target.mkdir(parents=False, exist_ok=True)
        return target

    def list_directory(
        self,
        path: str | Path | None = None,
        *,
        file_filter: str = "yaml",
    ) -> dict[str, Any]:
        """Lista pastas, arquivos e atalhos para o navegador de arquivos web embutido."""
        if path is None or not str(path).strip():
            current = self._workdir
        else:
            cand = Path(str(path)).expanduser()
            current = cand.resolve() if cand.is_dir() else self._workdir

        allowed_ext: tuple[str, ...] | None
        if file_filter == "yaml":
            allowed_ext = (".yaml", ".yml", ".json")
        elif file_filter == "npz":
            allowed_ext = (".npz",)
        elif file_filter == "dirs":
            allowed_ext = ()
        else:
            allowed_ext = None

        dirs_out: list[dict[str, Any]] = []
        files_out: list[dict[str, Any]] = []
        try:
            children = sorted(current.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
        except OSError as exc:
            return {
                "current_dir": str(current),
                "parent_dir": str(current.parent) if current.parent != current else None,
                "drives": _list_windows_drives(),
                "shortcuts": self.get_shortcuts(),
                "dirs": [],
                "files": [],
                "error": f"Sem permissão para listar '{current}': {exc}",
            }

        for item in children:
            if item.name.startswith("."):
                continue
            try:
                if item.is_dir():
                    is_res = item.name.endswith(RESULT_DIR_SUFFIX) and inspect_result_dir(item) is not None
                    dirs_out.append(
                        {
                            "name": item.name,
                            "path": str(item),
                            "is_result_dir": is_res,
                        }
                    )
                elif item.is_file() and allowed_ext != ():
                    if allowed_ext is None or item.suffix.lower() in allowed_ext:
                        files_out.append(
                            {
                                "name": item.name,
                                "path": str(item),
                                "size_bytes": item.stat().st_size,
                            }
                        )
            except OSError:
                continue

        parent_dir = str(current.parent) if current.parent != current else None
        return {
            "current_dir": str(current),
            "parent_dir": parent_dir,
            "drives": _list_windows_drives(),
            "shortcuts": self.get_shortcuts(),
            "dirs": dirs_out,
            "files": files_out,
        }
