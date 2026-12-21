from __future__ import annotations

import argparse
import json
import mimetypes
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
    """Garante URL encoding seguro nos links `/api/download-artifact?path=...`."""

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


class _PySubchannelHandler(BaseHTTPRequestHandler):
    server: _PySubchannelHTTPServer  # type: ignore[assignment]

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_json(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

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
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _serve_static(self, rel_path: str) -> None:
        target = (STATIC_DIR / rel_path).resolve()
        if not target.is_file() or STATIC_DIR.resolve() not in target.parents:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Arquivo estático não encontrado."})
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
                {"error": "Acesso negado: arquivo fora da pasta de trabalho ativa."},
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
                chunk = f"data: {json.dumps(ev, allow_nan=False)}\n\n".encode()
                self.wfile.write(chunk)
                self.wfile.flush()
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
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Parâmetro 'path' ausente."})
                return
            self._serve_download_file(Path(unquote(raw_p)))
            return

        if path == "/api/databases":
            self._send_json(HTTPStatus.OK, get_databases_catalog())
            return

        if path == "/api/coupling/status":
            try:
                self._send_json(HTTPStatus.OK, self.server.service.get_coupling_status())
            except Exception as exc:  # noqa: BLE001
                self._send_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {"error": f"Falha ao obter status de acoplamento: {exc}"},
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

        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Rota não encontrada: {path}"})

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path

        content_len = int(self.headers.get("Content-Length", "0") or "0")
        if content_len > 4_000_000:
            self._send_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "Payload muito grande."})
            return

        raw_body = self.rfile.read(content_len) if content_len > 0 else b"{}"
        try:
            body_dict = json.loads(raw_body.decode("utf-8")) if raw_body.strip() else {}
            if not isinstance(body_dict, dict):
                raise TypeError("O corpo JSON deve ser um objeto.")
        except (UnicodeDecodeError, json.JSONDecodeError, TypeError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"JSON inválido: {exc}"})
            return

        svc = self.server.service

        if path == "/api/workspace/workdir":
            raw_p = str(body_dict.get("path", "")).strip()
            if not raw_p:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Informe 'path' da pasta de trabalho."})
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
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Informe 'path' do arquivo YAML."})
                return
            try:
                self._send_json(HTTPStatus.OK, _rewrite_artifact_urls(svc.open_case(raw_p)))
            except FileNotFoundError as exc:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
            except Exception as exc:  # noqa: BLE001
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Falha ao abrir caso: {exc}"})
            return

        if path == "/api/case/open-content":
            yaml_text = body_dict.get("yaml", "")
            filename = str(body_dict.get("filename", "caso_importado.yaml") or "caso_importado.yaml").strip()
            if not isinstance(yaml_text, str):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Campo 'yaml' deve ser texto."})
                return
            try:
                self._send_json(HTTPStatus.OK, _rewrite_artifact_urls(svc.open_case_content(filename, yaml_text)))
            except Exception as exc:  # noqa: BLE001
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Falha ao importar caso: {exc}"})
            return

        if path == "/api/case/save":
            yaml_text = body_dict.get("yaml", "")
            if not isinstance(yaml_text, str):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Campo 'yaml' deve ser texto."})
                return
            try:
                self._send_json(HTTPStatus.OK, svc.save_case(yaml_text))
            except Exception as exc:  # noqa: BLE001
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"Falha ao salvar: {exc}"})
            return

        if path == "/api/case/save-as":
            yaml_text = body_dict.get("yaml", "")
            target_path = str(body_dict.get("path", "")).strip()
            keep_ex = bool(body_dict.get("keep_as_example", False))
            if not isinstance(yaml_text, str) or not target_path:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Informe 'yaml' e 'path' de destino."})
                return
            try:
                self._send_json(
                    HTTPStatus.OK,
                    _rewrite_artifact_urls(svc.save_case_as(yaml_text, target_path, keep_as_example=keep_ex)),
                )
            except Exception as exc:  # noqa: BLE001
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Falha ao salvar como: {exc}"})
            return

        if path == "/api/case/parse-yaml":
            yaml_text = body_dict.get("yaml", "")
            if not isinstance(yaml_text, str):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Campo 'yaml' deve ser texto."})
                return
            self._send_json(HTTPStatus.OK, svc.parse_yaml_case(yaml_text))
            return

        if path == "/api/case/patch-form":
            base_yaml = body_dict.get("yaml", "")
            form_state = body_dict.get("form_state")
            if not isinstance(base_yaml, str) or not isinstance(form_state, dict):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Informe 'yaml' (texto) e 'form_state' (objeto)."})
                return
            self._send_json(HTTPStatus.OK, svc.patch_yaml_case(base_yaml, form_state))
            return

        if path in ("/api/case/validate", "/api/yaml/validate"):
            yaml_text = body_dict.get("yaml", "")
            if not isinstance(yaml_text, str):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Campo 'yaml' deve ser texto."})
                return
            self._send_json(HTTPStatus.OK, svc.validate_yaml_text(yaml_text))
            return

        if path in ("/api/case/run", "/api/yaml/run"):
            yaml_text = body_dict.get("yaml", "")
            if not isinstance(yaml_text, str):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Campo 'yaml' deve ser texto."})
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
                    {"error": f"Falha durante a execução do caso: {exc}"},
                )
            return

        if path in ("/api/case/start", "/api/yaml/start"):
            yaml_text = body_dict.get("yaml", "")
            if not isinstance(yaml_text, str):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Campo 'yaml' deve ser texto."})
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
                    {"error": f"Falha ao iniciar simulação: {exc}"},
                )
            return

        if path == "/api/results/load":
            raw_dir = str(body_dict.get("result_dir", "")).strip()
            if not raw_dir:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Informe 'result_dir' da pasta *_RES."})
                return
            try:
                self._send_json(HTTPStatus.OK, _rewrite_artifact_urls(svc.load_result_dir(raw_dir)))
            except FileNotFoundError as exc:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
            except Exception as exc:  # noqa: BLE001
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Falha ao carregar resultado: {exc}"})
            return

        if path == "/api/results/check-ic":
            source = str(body_dict.get("source", "")).strip()
            yaml_text = str(body_dict.get("yaml", ""))
            if not source:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Informe 'source' (*_RES ou .npz)."})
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
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"Falha ao exportar VTK: {exc}"})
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
                    {"error": f"Falha ao exportar artefatos transientes: {exc}"},
                )
            return

        if path == "/api/study/start":
            try:
                self._send_json(HTTPStatus.OK, svc.start_study(body_dict))
            except (ValueError, TypeError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            except Exception as exc:  # noqa: BLE001
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"Falha ao iniciar estudo: {exc}"})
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
                    {"error": f"Falha ao exportar deck Dakota: {exc}"},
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
                    {"error": f"Falha no acoplamento OpenMC: {exc}"},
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
                    {"error": f"Falha ao gerar precice-config.xml: {exc}"},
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
                    {"error": f"Falha na demo preCICE: {exc}"},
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
                    {"error": f"Falha ao exportar pacote .fmu: {exc}"},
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
                    {"error": f"Falha na co-simulação FMI: {exc}"},
                )
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Rota não encontrada: {path}"})


def create_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    output_dir: str | Path | None = None,
    *,
    workdir: str | Path | None = None,
    state_file: Path | None = None,
    persist_state: bool | None = None,
) -> _PySubchannelHTTPServer:
    """Cria a instância do servidor HTTP local do PySubchannel (útil também em testes)."""
    service = SimulationService(
        workdir=workdir if workdir is not None else output_dir,
        state_file=state_file,
        persist_state=persist_state,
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
    """Inicia a interface web local do PySubchannel e abre o navegador."""
    httpd = create_server(host=host, port=port, workdir=workdir if workdir is not None else output_dir)
    actual_port = int(httpd.server_address[1])
    url = f"http://{host}:{actual_port}/"
    print(f"PySubchannel GUI v{__version__} rodando em {url}")
    print(f"Pasta de trabalho: {httpd.service.workspace.workdir}")
    print("Pressione Ctrl+C para encerrar.")

    if open_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nEncerrando PySubchannel GUI...")
    finally:
        httpd.server_close()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="pysubchannel-gui",
        description="Interface gráfica web local para simulações termohidráulicas do PySubchannel.",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Endereço de escuta (padrão: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Porta HTTP local (padrão: 8765)")
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Não abrir automaticamente o navegador padrão",
    )
    parser.add_argument(
        "--workdir",
        default=None,
        help="Pasta de trabalho onde serão criadas/carregadas subpastas <NOME>_RES/",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Alias legado de --workdir",
    )
    args = parser.parse_args(argv)
    launch_gui(
        host=args.host,
        port=args.port,
        open_browser=not args.no_browser,
        workdir=args.workdir or args.output_dir,
    )


if __name__ == "__main__":
    main()
