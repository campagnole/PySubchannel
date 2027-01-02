from __future__ import annotations

import argparse
import gzip
import json
import mimetypes
import socket
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, quote, unquote, urlparse

from pysubchannel import __version__
from pysubchannel.gui.service import (
    SimulationService,
    get_databases_catalog,
    read_example_payload,
)
from pysubchannel.io.examples_catalog import list_examples_by_theme
from pysubchannel.io.schema import InputValidationError

STATIC_DIR = Path(__file__).resolve().parent / "static"


def _rewrite_artifact_urls(payload: dict[str, Any]) -> dict[str, Any]:
    """Ensures safe URL encoding on `/api/download-artifact?path=...` links."""

    def _rewrite_list(items: Any) -> None:
        if isinstance(items, list):
            for item in items:
                if isinstance(item, dict) and item.get("path"):
                    p = str(item["path"]).replace("\\", "/")
                    item["download_url"] = f"/api/download-artifact?path={quote(p, safe='')}"

    _rewrite_list(payload.get("files"))
    meta = payload.get("meta")
    if isinstance(meta, dict):
        _rewrite_list(meta.get("artifacts"))
    nested_res = payload.get("result")
    if isinstance(nested_res, dict):
        res_meta = nested_res.get("meta")
        if isinstance(res_meta, dict):
            _rewrite_list(res_meta.get("artifacts"))
    if isinstance(payload.get("download_url"), str) and payload["download_url"].startswith("/api/download-artifact?path="):
        raw_p = payload["download_url"].removeprefix("/api/download-artifact?path=")
        payload["download_url"] = f"/api/download-artifact?path={quote(unquote(raw_p), safe='')}"
    return payload


class _PySubchannelHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        service: SimulationService,
    ) -> None:
        self.service = service
        super().__init__(server_address, _PySubchannelHandler)

    def shutdown_request(self, request: socket.socket | tuple[bytes, socket.socket]) -> None:
        """Graceful TCP half-close before closing socket to prevent Winsock RST on large bodies."""
        if isinstance(request, socket.socket):
            try:
                request.shutdown(socket.SHUT_WR)
                request.settimeout(1.0)
                while request.recv(4096):
                    pass
            except OSError:
                pass
        self.close_request(request)


class _PySubchannelHandler(BaseHTTPRequestHandler):
    server: _PySubchannelHTTPServer  # type: ignore[assignment]

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _write_chunked(self, body: bytes) -> None:
        mv = memoryview(body)
        chunk_size = 65536
        for off in range(0, len(body), chunk_size):
            self.wfile.write(mv[off : off + chunk_size])
        self.wfile.flush()

    def _send_json(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, allow_nan=False, separators=(",", ":")).encode("utf-8")
        accept_enc = str(self.headers.get("Accept-Encoding", "")).lower()
        use_gzip = len(body) > 4096 and "gzip" in accept_enc
        if use_gzip:
            body = gzip.compress(body, compresslevel=4)
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        if use_gzip:
            self.send_header("Content-Encoding", "gzip")
            self.send_header("Vary", "Accept-Encoding")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        self._write_chunked(body)

    def _send_bytes(
        self,
        status: HTTPStatus,
        body: bytes,
        content_type: str,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        self._write_chunked(body)

    def _serve_static(self, rel_path: str) -> None:
        target = (STATIC_DIR / rel_path).resolve()
        if not target.is_file() or STATIC_DIR.resolve() not in target.parents:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Static file not found."})
            return
        mime, _ = mimetypes.guess_type(str(target))
        if target.suffix == ".js":
            mime = "application/javascript; charset=utf-8"
        elif target.suffix == ".css":
            mime = "text/css; charset=utf-8"
        elif target.suffix == ".html":
            mime = "text/html; charset=utf-8"
        elif mime is None:
            mime = "application/octet-stream"
        self._send_bytes(HTTPStatus.OK, target.read_bytes(), mime)

    def _serve_download_file(self, fpath: Path) -> None:
        resolved = fpath.resolve()
        wd_root = self.server.service.workspace.workdir.resolve()
        res_root = self.server.service.last_result_dir
        in_workdir = resolved == wd_root or wd_root in resolved.parents
        in_loaded_res = res_root is not None and (
            resolved == res_root.resolve() or res_root.resolve() in resolved.parents
        )
        explicitly_allowed = self.server.service.is_allowed_artifact_path(resolved)
        if not resolved.is_file() or not (in_workdir or in_loaded_res or explicitly_allowed):
            self._send_json(
                HTTPStatus.FORBIDDEN,
                {"error": "Access denied: file is outside the active workspace."},
            )
            return
        ext = resolved.suffix.lower()
        if ext in (".vtu", ".vtm", ".pvd", ".xml"):
            ctype = "application/xml; charset=utf-8"
        elif ext == ".csv":
            ctype = "text/csv; charset=utf-8"
        elif ext in (".zip", ".fmu"):
            ctype = "application/zip"
        elif ext == ".npz":
            ctype = "application/octet-stream"
        elif ext == ".json":
            ctype = "application/json; charset=utf-8"
        else:
            ctype = "text/plain; charset=utf-8"
        self._send_bytes(
            HTTPStatus.OK,
            resolved.read_bytes(),
            ctype,
            extra_headers={"Content-Disposition": f'attachment; filename="{resolved.name}"'},
        )

    def _stream_sse(self, event_iter: Any) -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.end_headers()
        try:
            for ev in event_iter:
                if isinstance(ev, dict) and ev.get("type") == "done" and isinstance(ev.get("result"), dict):
                    _rewrite_artifact_urls(ev["result"])
                chunk = f"data: {json.dumps(ev, allow_nan=False, separators=(',', ':'))}\n\n".encode()
                self._write_chunked(chunk)
        except (BrokenPipeError, ConnectionResetError, OSError):
            return

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)

        if path in ("/", "/index.html"):
            self._serve_static("index.html")
            return

        if path.startswith("/static/"):
            self._serve_static(path.removeprefix("/static/").lstrip("/"))
            return

        if path == "/api/bootstrap":
            self._send_json(HTTPStatus.OK, self.server.service.get_bootstrap_payload())
            return

        if path == "/api/models":
            category = (qs.get("category", [""])[0] or "").strip() or None
            try:
                models_catalog = self.server.service.get_models_catalog(category)
                self._send_json(HTTPStatus.OK, {"models": models_catalog})
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return

        if path == "/api/examples":
            self._send_json(HTTPStatus.OK, {"themes": list_examples_by_theme()})
            return

        if path == "/api/examples/read":
            ex_id = (qs.get("id", [""])[0] or "").strip()
            try:
                self._send_json(HTTPStatus.OK, read_example_payload(ex_id))
            except FileNotFoundError as exc:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return

        if path == "/api/workspace":
            self._send_json(
                HTTPStatus.OK,
                {
                    "workspace": self.server.service.workspace.get_state_dict(),
                    "results_in_workdir": self.server.service.workspace.list_results(),
                },
            )
            return

        if path == "/api/fs/list":
            req_path = (qs.get("path", [""])[0] or "").strip() or None
            file_filter = (qs.get("filter", ["yaml"])[0] or "yaml").strip().lower()
            self._send_json(
                HTTPStatus.OK,
                self.server.service.workspace.list_directory(req_path, file_filter=file_filter),
            )
            return

        if path == "/api/results/list":
            self._send_json(
                HTTPStatus.OK,
                {"results": self.server.service.workspace.list_results()},
            )
            return

        if path == "/api/download-artifact":
            raw_p = (qs.get("path", [""])[0] or "").strip()
            if not raw_p:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Missing 'path' parameter."})
                return
            self._serve_download_file(Path(unquote(raw_p)))
            return

        if path == "/api/databases":
            self._send_json(HTTPStatus.OK, get_databases_catalog())
            return

        if path == "/api/grid-presets":
            self._send_json(HTTPStatus.OK, self.server.service.list_grid_presets())
            return

        if path == "/api/presets":
            cat = (qs.get("category") or [""])[0].strip() or None
            try:
                self._send_json(HTTPStatus.OK, self.server.service.list_workflow_presets(cat))
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return

        if path == "/api/grid-analyzer/summary":
            try:
                from pysubchannel.grid_analyzer import (
                    REGRESSION_METHODS,
                    SAT_PROPS,
                    SP_HEAT_TRANSFER_MODELS,
                    SP_PRESSURE_MODELS,
                    SP_SFI_MODELS,
                    list_unique_grids,
                    load_literature_catalog,
                    load_spacer_grid_dataset,
                )

                rows = load_spacer_grid_dataset()
                grids = list_unique_grids(rows)
                catalog = load_literature_catalog()
                grid_types = sorted({str(r.get("grid_type", "")) for r in rows if r.get("grid_type")})
                origins = sorted({str(r.get("data_origin", "")) for r in rows if r.get("data_origin")})
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "n_rows": len(rows),
                        "n_grids": len(grids),
                        "n_published_grids": sum(
                            1 for g in grids if "Published" in str(g.get("data_origin", ""))
                        ),
                        "grid_types": grid_types,
                        "data_origins": origins,
                        "grids": grids,
                        "literature_catalog": catalog,
                        "pressure_models": list(SP_PRESSURE_MODELS.keys()),
                        "htc_models": list(SP_HEAT_TRANSFER_MODELS.keys()),
                        "sfi_models": list(SP_SFI_MODELS.keys()),
                        "regression_methods": list(REGRESSION_METHODS),
                        "sat_pressures": list(SAT_PROPS.keys()),
                    },
                )
            except Exception as exc:  # noqa: BLE001
                self._send_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {"error": f"Failed to load Spacer Grid Analyzer dataset: {exc}"},
                )
            return

        if path == "/api/coupling/status":
            try:
                self._send_json(HTTPStatus.OK, self.server.service.get_coupling_status())
            except Exception as exc:  # noqa: BLE001
                self._send_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {"error": f"Failed to retrieve coupling status: {exc}"},
                )
            return

        if path == "/api/parallel/info":
            try:
                self._send_json(HTTPStatus.OK, self.server.service.get_parallel_info())
            except Exception as exc:  # noqa: BLE001
                self._send_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {"error": f"Failed to detect parallel environment: {exc}"},
                )
            return

        if path.startswith("/api/transient/frame/"):
            raw_idx = unquote(path.removeprefix("/api/transient/frame/")).strip()
            try:
                idx = int(raw_idx)
                self._send_json(HTTPStatus.OK, self.server.service.get_transient_frame(idx))
            except (ValueError, RuntimeError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return

        if path == "/api/core/assembly":
            try:
                ay = int(qs.get("ay", [""])[0])
                ax = int(qs.get("ax", [""])[0])
                drill = self.server.service.get_last_core_assembly_drilldown(ay, ax)
                self._send_json(HTTPStatus.OK, drill)
            except (ValueError, KeyError, RuntimeError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return

        if path.startswith("/api/simulate/status/"):
            job_id = unquote(path.removeprefix("/api/simulate/status/")).strip()
            try:
                self._send_json(HTTPStatus.OK, self.server.service.get_simulation_job_status(job_id))
            except KeyError as exc:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
            return

        if path.startswith("/api/simulate/stream/"):
            job_id = unquote(path.removeprefix("/api/simulate/stream/")).strip()
            try:
                event_iter = self.server.service.iter_simulation_events(job_id)
            except KeyError as exc:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
                return
            self._stream_sse(event_iter)
            return

        if path.startswith("/api/study/status/"):
            job_id = unquote(path.removeprefix("/api/study/status/")).strip()
            try:
                self._send_json(HTTPStatus.OK, self.server.service.get_study_status(job_id))
            except KeyError as exc:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
            return

        if path.startswith("/api/study/stream/"):
            job_id = unquote(path.removeprefix("/api/study/stream/")).strip()
            try:
                event_iter = self.server.service.iter_study_events(job_id)
            except KeyError as exc:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
                return
            self._stream_sse(event_iter)
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Route not found: {path}"})

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path

        content_len = int(self.headers.get("Content-Length", "0") or "0")
        if content_len > 4_000_000:
            self._send_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "Payload too large."})
            return

        raw_body = self.rfile.read(content_len) if content_len > 0 else b"{}"
        try:
            body_dict = json.loads(raw_body.decode("utf-8")) if raw_body.strip() else {}
            if not isinstance(body_dict, dict):
                raise TypeError("JSON body must be an object.")
        except (UnicodeDecodeError, json.JSONDecodeError, TypeError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid JSON: {exc}"})
            return

        svc = self.server.service

        if path == "/api/workspace/workdir":
            raw_p = str(body_dict.get("path", "")).strip()
            if not raw_p:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Provide workspace 'path'."})
                return
            try:
                self._send_json(HTTPStatus.OK, svc.set_workdir(raw_p))
            except (ValueError, OSError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return

        if path == "/api/fs/mkdir":
            raw_parent = str(body_dict.get("parent") or svc.workspace.workdir).strip()
            raw_name = str(body_dict.get("name", "")).strip()
            file_filter = str(body_dict.get("filter", "yaml")).strip().lower()
            try:
                created = svc.workspace.create_directory(raw_parent, raw_name)
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "ok": True,
                        "path": str(created),
                        "listing": svc.workspace.list_directory(created, file_filter=file_filter),
                    },
                )
            except (ValueError, OSError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return

        if path == "/api/case/new":
            kind = str(body_dict.get("kind", "bundle")).strip()
            self._send_json(HTTPStatus.OK, svc.new_case(kind))
            return

        if path == "/api/case/open":
            raw_p = str(body_dict.get("path", "")).strip()
            if not raw_p:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Provide YAML file 'path'."})
                return
            try:
                self._send_json(HTTPStatus.OK, _rewrite_artifact_urls(svc.open_case(raw_p)))
            except FileNotFoundError as exc:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
            except Exception as exc:  # noqa: BLE001
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Failed to open case: {exc}"})
            return

        if path == "/api/case/open-content":
            yaml_text = body_dict.get("yaml", "")
            filename = str(body_dict.get("filename", "caso_importado.yaml") or "caso_importado.yaml").strip()
            if not isinstance(yaml_text, str):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Field 'yaml' must be a string."})
                return
            try:
                self._send_json(HTTPStatus.OK, _rewrite_artifact_urls(svc.open_case_content(filename, yaml_text)))
            except Exception as exc:  # noqa: BLE001
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Failed to import case: {exc}"})
            return

        if path == "/api/case/save":
            yaml_text = body_dict.get("yaml", "")
            if not isinstance(yaml_text, str):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Field 'yaml' must be a string."})
                return
            try:
                self._send_json(HTTPStatus.OK, svc.save_case(yaml_text))
            except Exception as exc:  # noqa: BLE001
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"Failed to save: {exc}"})
            return

        if path == "/api/case/save-as":
            yaml_text = body_dict.get("yaml", "")
            target_path = str(body_dict.get("path", "")).strip()
            keep_ex = bool(body_dict.get("keep_as_example", False))
            if not isinstance(yaml_text, str) or not target_path:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Provide 'yaml' and destination 'path'."})
                return
            try:
                self._send_json(
                    HTTPStatus.OK,
                    _rewrite_artifact_urls(svc.save_case_as(yaml_text, target_path, keep_as_example=keep_ex)),
                )
            except Exception as exc:  # noqa: BLE001
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Failed to save as: {exc}"})
            return

        if path == "/api/case/parse-yaml":
            yaml_text = body_dict.get("yaml", "")
            if not isinstance(yaml_text, str):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Field 'yaml' must be a string."})
                return
            self._send_json(HTTPStatus.OK, svc.parse_yaml_case(yaml_text))
            return

        if path == "/api/case/patch-form":
            base_yaml = body_dict.get("yaml", "")
            form_state = body_dict.get("form_state")
            expand_full = bool(body_dict.get("expand_full", False))
            if not isinstance(base_yaml, str) or not isinstance(form_state, dict):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Provide 'yaml' (string) and 'form_state' (object)."})
                return
            self._send_json(
                HTTPStatus.OK,
                svc.patch_yaml_case(base_yaml, form_state, expand_full=expand_full),
            )
            return

        if path in ("/api/case/validate", "/api/yaml/validate"):
            yaml_text = body_dict.get("yaml", "")
            if not isinstance(yaml_text, str):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Field 'yaml' must be a string."})
                return
            self._send_json(HTTPStatus.OK, svc.validate_yaml_text(yaml_text))
            return

        if path in ("/api/case/run", "/api/yaml/run"):
            yaml_text = body_dict.get("yaml", "")
            if not isinstance(yaml_text, str):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Field 'yaml' must be a string."})
                return
            try:
                res = svc.run_yaml_text(
                    yaml_text,
                    case_file=body_dict.get("case_file"),
                    save_results=bool(body_dict.get("save_results", True)),
                )
                self._send_json(HTTPStatus.OK, _rewrite_artifact_urls(res))
            except InputValidationError as exc:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": str(exc), "banana": True, "n_issues": len(exc.issues)},
                )
            except (ValueError, TypeError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            except Exception as exc:  # noqa: BLE001
                self._send_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {"error": f"Failed during case execution: {exc}"},
                )
            return

        if path in ("/api/case/start", "/api/yaml/start"):
            yaml_text = body_dict.get("yaml", "")
            if not isinstance(yaml_text, str):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Field 'yaml' must be a string."})
                return
            try:
                started = svc.start_yaml_simulation(
                    yaml_text,
                    case_file=body_dict.get("case_file"),
                )
                self._send_json(HTTPStatus.OK, started)
            except InputValidationError as exc:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": str(exc), "banana": True, "n_issues": len(exc.issues)},
                )
            except (ValueError, TypeError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            except Exception as exc:  # noqa: BLE001
                self._send_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {"error": f"Failed to start simulation: {exc}"},
                )
            return

        if path == "/api/results/load":
            raw_dir = str(body_dict.get("result_dir", "")).strip()
            if not raw_dir:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Provide 'result_dir' for the *_RES folder."})
                return
            try:
                self._send_json(HTTPStatus.OK, _rewrite_artifact_urls(svc.load_result_dir(raw_dir)))
            except FileNotFoundError as exc:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
            except Exception as exc:  # noqa: BLE001
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Failed to load result: {exc}"})
            return

        if path == "/api/results/check-ic":
            source = str(body_dict.get("source", "")).strip()
            yaml_text = str(body_dict.get("yaml", ""))
            if not source:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Provide 'source' (*_RES or .npz)."})
                return
            self._send_json(HTTPStatus.OK, svc.check_initial_condition(source, yaml_text))
            return

        if path == "/api/simulate/cancel" or path.startswith("/api/simulate/cancel/"):
            job_id = (
                unquote(path.removeprefix("/api/simulate/cancel/")).strip()
                if path.startswith("/api/simulate/cancel/")
                else body_dict.get("job_id")
            )
            self._send_json(HTTPStatus.OK, svc.cancel_simulation(str(job_id) if job_id else None))
            return

        if path == "/api/export-vtk":
            try:
                self._send_json(HTTPStatus.OK, _rewrite_artifact_urls(svc.export_last_vtk()))
            except (ValueError, RuntimeError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            except Exception as exc:  # noqa: BLE001
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"Failed to export VTK: {exc}"})
            return

        if path == "/api/export-transient":
            try:
                inc_pvd = bool(body_dict.get("include_pvd", True))
                self._send_json(
                    HTTPStatus.OK,
                    _rewrite_artifact_urls(svc.export_transient_artifacts(include_pvd=inc_pvd)),
                )
            except (ValueError, RuntimeError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            except Exception as exc:  # noqa: BLE001
                self._send_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {"error": f"Failed to export transient artifacts: {exc}"},
                )
            return

        if path == "/api/study/pretest":
            try:
                self._send_json(HTTPStatus.OK, svc.run_study_pretest(body_dict))
            except (ValueError, TypeError, KeyError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            except Exception as exc:  # noqa: BLE001
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"Pre-test failed: {exc}"})
            return

        if path == "/api/study/deck-preview":
            try:
                self._send_json(HTTPStatus.OK, svc.preview_dakota_deck(body_dict))
            except (ValueError, TypeError, KeyError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            except Exception as exc:  # noqa: BLE001
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"Deck preview failed: {exc}"})
            return

        if path == "/api/study/apply-design":
            try:
                self._send_json(HTTPStatus.OK, svc.apply_study_design_to_yaml(body_dict))
            except (ValueError, TypeError, KeyError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            except Exception as exc:  # noqa: BLE001
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"Failed to apply design: {exc}"})
            return

        if path == "/api/study/start":
            try:
                self._send_json(HTTPStatus.OK, svc.start_study(body_dict))
            except (ValueError, TypeError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            except Exception as exc:  # noqa: BLE001
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"Failed to start study: {exc}"})
            return

        if path.startswith("/api/study/cancel/"):
            job_id = unquote(path.removeprefix("/api/study/cancel/")).strip()
            try:
                self._send_json(HTTPStatus.OK, svc.cancel_study(job_id))
            except KeyError as exc:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
            return

        if path == "/api/study/export":
            try:
                exported = svc.export_study_artifacts(
                    job_id=body_dict.get("job_id"),
                    payload=body_dict.get("payload"),
                )
                self._send_json(HTTPStatus.OK, _rewrite_artifact_urls(exported))
            except (ValueError, KeyError, TypeError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            except Exception as exc:  # noqa: BLE001
                self._send_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {"error": f"Failed to export Dakota deck: {exc}"},
                )
            return

        if path == "/api/coupling/openmc/run":
            try:
                self._send_json(HTTPStatus.OK, svc.run_coupling_openmc_demo(body_dict))
            except (ValueError, TypeError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            except Exception as exc:  # noqa: BLE001
                self._send_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {"error": f"OpenMC coupling failed: {exc}"},
                )
            return

        if path == "/api/coupling/openmc/prepare":
            yaml_text = body_dict.get("yaml", "")
            if not isinstance(yaml_text, str):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Field 'yaml' must be a string."})
                return
            try:
                self._send_json(
                    HTTPStatus.OK,
                    _rewrite_artifact_urls(
                        svc.prepare_openmc_case_from_yaml(
                            yaml_text,
                            case_file=body_dict.get("case_file"),
                            backend_override=body_dict.get("backend"),
                        )
                    ),
                )
            except InputValidationError as exc:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": str(exc), "banana": True, "n_issues": len(exc.issues)},
                )
            except (ValueError, TypeError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            except Exception as exc:  # noqa: BLE001
                self._send_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {"error": f"OpenMC preparation failed: {exc}"},
                )
            return

        if path == "/api/coupling/openmc/start":
            yaml_text = body_dict.get("yaml", "")
            if not isinstance(yaml_text, str):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Field 'yaml' must be a string."})
                return
            try:
                run_imm_raw = body_dict.get("run_immediately")
                run_imm = bool(run_imm_raw) if isinstance(run_imm_raw, bool) else None
                self._send_json(
                    HTTPStatus.OK,
                    svc.start_openmc_coupling_job(
                        yaml_text,
                        case_file=body_dict.get("case_file"),
                        run_immediately=run_imm,
                        run_mode=body_dict.get("run_mode"),
                        backend_override=body_dict.get("backend"),
                    ),
                )
            except InputValidationError as exc:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": str(exc), "banana": True, "n_issues": len(exc.issues)},
                )
            except (ValueError, TypeError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            except Exception as exc:  # noqa: BLE001
                self._send_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {"error": f"Failed to start OpenMC job: {exc}"},
                )
            return

        if path == "/api/coupling/precice/config":
            try:
                self._send_json(
                    HTTPStatus.OK,
                    _rewrite_artifact_urls(svc.generate_coupling_precice_config(body_dict)),
                )
            except (ValueError, TypeError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            except Exception as exc:  # noqa: BLE001
                self._send_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {"error": f"Failed to generate precice-config.xml: {exc}"},
                )
            return

        if path == "/api/coupling/precice/demo":
            try:
                self._send_json(HTTPStatus.OK, svc.run_coupling_precice_demo(body_dict))
            except (ValueError, TypeError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            except Exception as exc:  # noqa: BLE001
                self._send_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {"error": f"preCICE demo failed: {exc}"},
                )
            return

        if path == "/api/coupling/fmi/export":
            try:
                self._send_json(
                    HTTPStatus.OK,
                    _rewrite_artifact_urls(svc.export_coupling_fmi_package(body_dict)),
                )
            except (ValueError, TypeError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            except Exception as exc:  # noqa: BLE001
                self._send_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {"error": f"Failed to export .fmu package: {exc}"},
                )
            return

        if path == "/api/coupling/fmi/demo":
            try:
                self._send_json(HTTPStatus.OK, svc.run_coupling_fmi_demo(body_dict))
            except (ValueError, TypeError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            except Exception as exc:  # noqa: BLE001
                self._send_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {"error": f"FMI co-simulation failed: {exc}"},
                )
            return

        if path == "/api/grid-presets/save":
            try:
                self._send_json(HTTPStatus.OK, svc.save_user_grid_preset(body_dict))
            except (ValueError, TypeError, FileExistsError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            except Exception as exc:  # noqa: BLE001
                self._send_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {"error": f"Failed to save spacer-grid preset: {exc}"},
                )
            return

        if path == "/api/grid-presets/delete":
            raw_id = str(body_dict.get("id", "")).strip()
            if not raw_id:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Provide preset 'id' to delete."})
                return
            try:
                self._send_json(HTTPStatus.OK, svc.delete_user_grid_preset(raw_id))
            except FileNotFoundError as exc:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
            except (ValueError, TypeError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            except Exception as exc:  # noqa: BLE001
                svc.gui_logger.log_exception("POST /api/grid-presets/delete", exc)
                self._send_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {"error": f"Failed to delete spacer-grid preset: {exc}"},
                )
            return

        if path == "/api/presets/load":
            try:
                cat = str(body_dict.get("category") or "")
                name = str(body_dict.get("name") or "")
                self._send_json(HTTPStatus.OK, svc.load_workflow_preset(cat, name))
            except (ValueError, FileNotFoundError) as exc:
                svc.gui_logger.log_validation_error("POST /api/presets/load", str(exc))
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            except Exception as exc:  # noqa: BLE001
                svc.gui_logger.log_exception("POST /api/presets/load", exc)
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})
            return

        if path == "/api/presets/save":
            try:
                cat = str(body_dict.get("category") or "")
                name = str(body_dict.get("name") or "")
                data = body_dict.get("data") or {}
                if not isinstance(data, dict):
                    raise ValueError("Preset `data` must be a JSON object.")
                self._send_json(HTTPStatus.OK, svc.save_workflow_preset(cat, name, data))
            except Exception as exc:  # noqa: BLE001
                svc.gui_logger.log_validation_error("POST /api/presets/save", str(exc))
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return

        if path == "/api/presets/delete":
            try:
                cat = str(body_dict.get("category") or "")
                name = str(body_dict.get("name") or "")
                self._send_json(HTTPStatus.OK, svc.delete_workflow_preset(cat, name))
            except (ValueError, FileNotFoundError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            except Exception as exc:  # noqa: BLE001
                svc.gui_logger.log_exception("POST /api/presets/delete", exc)
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})
            return

        if path == "/api/core/validate-assemblies":
            try:
                assemblies = body_dict.get("assemblies") or {}
                if not isinstance(assemblies, dict):
                    raise ValueError("`assemblies` must be a mapping of slot type -> preset name/object.")
                self._send_json(HTTPStatus.OK, svc.validate_core_assemblies(assemblies))
            except Exception as exc:  # noqa: BLE001
                svc.gui_logger.log_validation_error("POST /api/core/validate-assemblies", str(exc))
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "compatible": False, "error": str(exc)})
            return

        if path == "/api/core/preview-flow-profile":
            try:
                self._send_json(HTTPStatus.OK, svc.preview_core_flow_profile(body_dict))
            except Exception as exc:  # noqa: BLE001
                svc.gui_logger.log_validation_error("POST /api/core/preview-flow-profile", str(exc))
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
            return

        if path == "/api/gui/log":
            try:
                evt_type = str(body_dict.get("event_type") or "client")
                msg = str(body_dict.get("message") or "")
                extra = body_dict.get("extra") if isinstance(body_dict.get("extra"), dict) else None
                self._send_json(HTTPStatus.OK, svc.log_client_event(evt_type, msg, extra))
            except Exception as exc:  # noqa: BLE001
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return

        if path == "/api/parallel/job-script":
            try:
                self._send_json(HTTPStatus.OK, svc.generate_parallel_job_script(body_dict))
            except (ValueError, TypeError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            except Exception as exc:  # noqa: BLE001
                self._send_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {"error": f"Failed to generate HPC job script: {exc}"},
                )
            return

        if path == "/api/app/shutdown":
            try:
                summary = svc.shutdown_all()
                self._send_json(HTTPStatus.OK, summary)
                if not bool(body_dict.get("dry_run", False)):
                    srv = self.server
                    threading.Thread(target=srv.shutdown, daemon=True, name="pysubchannel-shutdown").start()
            except Exception as exc:  # noqa: BLE001
                svc.gui_logger.log_exception("POST /api/app/shutdown", exc)
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"ok": False, "error": str(exc)})
            return

        if path == "/api/grid-analyzer/evaluate":
            try:
                import yaml as _yaml

                from pysubchannel.grid_analyzer import (
                    build_spacer_grids_yaml_section,
                    compare_grids,
                    evaluate_grid_profile,
                    load_spacer_grid_dataset,
                    recommend_model_for_grid,
                )

                rows = load_spacer_grid_dataset()
                spec_a = body_dict.get("grid_a") or {}
                spec_b = body_dict.get("grid_b")
                k_model = str(body_dict.get("k_model", "Chun & Oh (1998) [PySubchannel]"))
                re_op = float(body_dict.get("re_op", 250000.0))
                sat_key = str(body_dict.get("sat_pressure", "15.5 MPa (PWR ~345°C)"))
                xq = float(body_dict.get("flow_quality_x", 0.15))
                slip = float(body_dict.get("slip_ratio", 1.2))
                b_ch = float(body_dict.get("chisholm_b", 1.5))

                prof_a = evaluate_grid_profile(
                    spec_a,
                    rows,
                    k_model_name=k_model,
                    re_op=re_op,
                    sat_press_key=sat_key,
                    flow_quality_x=xq,
                    slip_ratio=slip,
                    chisholm_b=b_ch,
                )
                prof_b = None
                comp_table = None
                if isinstance(spec_b, dict) and spec_b:
                    prof_b = evaluate_grid_profile(
                        spec_b,
                        rows,
                        k_model_name=k_model,
                        re_op=re_op,
                        sat_press_key=sat_key,
                        flow_quality_x=xq,
                        slip_ratio=slip,
                        chisholm_b=b_ch,
                    )
                    comp_table = compare_grids(prof_a, prof_b)

                rec = recommend_model_for_grid(spec_a, rows)
                py_loss = str(body_dict.get("pysubchannel_loss_model") or rec["loss_model"])
                py_mix = str(body_dict.get("pysubchannel_mixing_model") or rec["mixing_decay_model"])
                py_preset = str(body_dict.get("pysubchannel_preset") or "uniform_mv")
                py_ngrids = int(body_dict.get("n_grids", 5))
                py_vp = body_dict.get("vane_pattern") or rec["vane_pattern"]
                yaml_sec = build_spacer_grids_yaml_section(
                    spec_a,
                    preset=py_preset,
                    n_grids=py_ngrids,
                    loss_model=py_loss,
                    chun_oh_form_mode=str(rec["chun_oh_form_mode"]),
                    mixing_decay_model=py_mix,
                    vane_pattern=str(py_vp),
                )
                yaml_preview = _yaml.safe_dump(
                    {"spacer_grids": yaml_sec}, sort_keys=False, allow_unicode=True
                )
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "ok": True,
                        "profile_a": prof_a,
                        "profile_b": prof_b,
                        "comparison_table": comp_table,
                        "recommendation": rec,
                        "yaml_section": yaml_sec,
                        "yaml_preview": yaml_preview,
                    },
                )
            except (ValueError, TypeError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            except Exception as exc:  # noqa: BLE001
                self._send_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {"error": f"Grid Analyzer evaluation failed: {exc}"},
                )
            return

        if path == "/api/grid-analyzer/benchmark":
            try:
                from pysubchannel.grid_analyzer import (
                    benchmark_models,
                    compute_pareto_envelope,
                    filter_dataset,
                    load_spacer_grid_dataset,
                )

                rows = load_spacer_grid_dataset()
                origin = str(body_dict.get("data_origin", "Published Literature (Extracted)"))
                source = str(body_dict.get("data_source", "All"))
                gtypes = body_dict.get("grid_types") or None
                category = str(body_dict.get("category", "Pressure Loss (K_SG)"))
                models = body_dict.get("models") or None
                axial_st = body_dict.get("axial_station", 4.0)
                filt = filter_dataset(rows, data_origin=origin, data_source=source, grid_types=gtypes)
                bm = benchmark_models(filt, category=category, selected_models=models)
                pareto = compute_pareto_envelope(
                    filt, axial_station=float(axial_st) if axial_st is not None else 4.0
                )
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "ok": True,
                        "benchmark": bm,
                        "pareto": pareto,
                    },
                )
            except (ValueError, TypeError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            except Exception as exc:  # noqa: BLE001
                self._send_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {"error": f"Grid Analyzer benchmark failed: {exc}"},
                )
            return

        if path == "/api/grid-analyzer/regress":
            try:
                from pysubchannel.grid_analyzer import (
                    filter_dataset,
                    fit_grid_regression,
                    load_spacer_grid_dataset,
                )

                rows = load_spacer_grid_dataset()
                origin = str(body_dict.get("data_origin", "All"))
                source = str(body_dict.get("data_source", "All"))
                gtypes = body_dict.get("grid_types") or None
                target = str(body_dict.get("target", "loss_coefficient_K"))
                features = list(body_dict.get("features") or ["alpha_sq", "vane_tan_phi", "reynolds_number"])
                method = str(body_dict.get("method", "Physics-Guided Coupled Correlation"))
                ridge_alpha = float(body_dict.get("ridge_alpha", 1.0))

                filt = filter_dataset(rows, data_origin=origin, data_source=source, grid_types=gtypes)
                reg = fit_grid_regression(
                    filt,
                    target=target,
                    features=features,
                    method=method,
                    ridge_alpha=ridge_alpha,
                )
                if reg is None:
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"error": "Insufficient valid data points for the selected target/method/filters."},
                    )
                    return
                self._send_json(HTTPStatus.OK, {"ok": True, "regression": reg})
            except (ValueError, TypeError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            except Exception as exc:  # noqa: BLE001
                self._send_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {"error": f"Grid Analyzer regression failed: {exc}"},
                )
            return

        if path == "/api/grid-analyzer/apply-to-case":
            try:
                import yaml as _yaml

                from pysubchannel.grid_analyzer import (
                    build_spacer_grids_yaml_section,
                    recommend_model_for_grid,
                )
                from pysubchannel.gui.yaml_bridge import parse_yaml_for_gui

                yaml_in = str(body_dict.get("yaml") or "")
                spec = body_dict.get("grid_spec") or {}
                rec = recommend_model_for_grid(spec)
                loss_model = str(body_dict.get("loss_model") or rec["loss_model"])
                mixing_model = str(body_dict.get("mixing_decay_model") or rec["mixing_decay_model"])
                preset = str(body_dict.get("preset") or "uniform_mv")
                n_grids = int(body_dict.get("n_grids", 5))
                vane_pattern = str(body_dict.get("vane_pattern") or rec["vane_pattern"])
                chun_oh_mode = str(body_dict.get("chun_oh_form_mode") or rec["chun_oh_form_mode"])

                sg_sec = build_spacer_grids_yaml_section(
                    spec,
                    preset=preset,
                    n_grids=n_grids,
                    loss_model=loss_model,
                    chun_oh_form_mode=chun_oh_mode,
                    mixing_decay_model=mixing_model,
                    vane_pattern=vane_pattern,
                )

                doc = _yaml.safe_load(yaml_in) if yaml_in.strip() else {}
                if not isinstance(doc, dict):
                    doc = {}
                doc["spacer_grids"] = sg_sec
                yaml_out = _yaml.safe_dump(doc, sort_keys=False, allow_unicode=True)
                parsed_res = parse_yaml_for_gui(yaml_out, base_dir=svc.workspace.workdir)
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "ok": bool(parsed_res.get("ok")),
                        "yaml": yaml_out,
                        "spacer_grids": sg_sec,
                        "parsed": parsed_res,
                    },
                )
            except (ValueError, TypeError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            except Exception as exc:  # noqa: BLE001
                self._send_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {"error": f"Failed to apply spacer grid to case: {exc}"},
                )
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Route not found: {path}"})


def create_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    output_dir: str | Path | None = None,
    *,
    workdir: str | Path | None = None,
    state_file: Path | None = None,
    persist_state: bool | None = None,
    user_presets_dir: str | Path | None = None,
) -> _PySubchannelHTTPServer:
    """Creates the local PySubchannel HTTP server instance (also useful in tests)."""
    service = SimulationService(
        workdir=workdir if workdir is not None else output_dir,
        state_file=state_file,
        persist_state=persist_state,
        user_presets_dir=user_presets_dir,
    )
    return _PySubchannelHTTPServer((host, port), service)


def launch_gui(
    host: str = "127.0.0.1",
    port: int = 8765,
    open_browser: bool = True,
    output_dir: str | Path | None = None,
    *,
    workdir: str | Path | None = None,
) -> None:
    """Starts the local PySubchannel web interface and opens the browser."""
    httpd = create_server(host=host, port=port, workdir=workdir if workdir is not None else output_dir)
    actual_port = int(httpd.server_address[1])
    url = f"http://{host}:{actual_port}/"
    httpd.service.gui_logger.log_startup(host=host, port=actual_port)
    print(f"PySubchannel GUI v{__version__} running at {url}")
    print(f"Workspace: {httpd.service.workspace.workdir}")
    print(f"GUI Log  : {httpd.service.gui_logger.log_path}")
    print("Press Ctrl+C to stop.")

    if open_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping PySubchannel GUI...")
    finally:
        httpd.server_close()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="pysubchannel-gui",
        description="Local web graphical interface for PySubchannel thermal-hydraulic simulations.",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Listen address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Local HTTP port (default: 8765)")
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not automatically open the default browser",
    )
    parser.add_argument(
        "--workdir",
        default=None,
        help="Workspace directory where <NAME>_RES/ subfolders are created/loaded",
    )
    args = parser.parse_args(argv)
    launch_gui(
        host=args.host,
        port=args.port,
        open_browser=not args.no_browser,
        workdir=args.workdir,
    )


if __name__ == "__main__":
    main()
