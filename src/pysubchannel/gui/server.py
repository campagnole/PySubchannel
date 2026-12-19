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
from urllib.parse import parse_qs, unquote, urlparse

from pysubchannel import __version__
from pysubchannel.gui.service import (
    DEFAULT_HETEROGENEOUS_MAP_SPEC,
    DEFAULT_HETEROGENEOUS_TYPES_YAML,
    SimulationRequest,
    SimulationService,
    get_databases_catalog,
    get_guide_tube_arrangements_catalog,
    get_optimization_variables_catalog,
    get_presets_catalog,
    get_spacer_grid_presets_catalog,
    get_transient_presets_catalog,
    get_yaml_presets_catalog,
    is_coolprop_available,
    is_pyamg_available,
    read_yaml_preset_text,
)
from pysubchannel.io.schema import InputValidationError
from pysubchannel.optimization.study_runner import is_dakota_available

STATIC_DIR = Path(__file__).resolve().parent / "static"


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
        # Mantém o terminal limpo durante uso normal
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

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path

        if path in ("/", "/index.html"):
            self._serve_static("index.html")
            return

        if path.startswith("/static/"):
            rel = path.removeprefix("/static/").lstrip("/")
            self._serve_static(rel)
            return

        if path == "/api/presets":
            self._send_json(
                HTTPStatus.OK,
                {
                    "version": __version__,
                    "coolprop_available": is_coolprop_available(),
                    "pyamg_available": is_pyamg_available(),
                    "dakota_available": is_dakota_available(),
                    "presets": get_presets_catalog(),
                    "yaml_presets": get_yaml_presets_catalog(),
                    "databases": get_databases_catalog(),
                    "default_heterogeneous_types_yaml": DEFAULT_HETEROGENEOUS_TYPES_YAML,
                    "default_heterogeneous_map_spec": DEFAULT_HETEROGENEOUS_MAP_SPEC,
                    "guide_tube_arrangements": get_guide_tube_arrangements_catalog(),
                    "spacer_grid_presets": get_spacer_grid_presets_catalog(),
                    "transient_presets": get_transient_presets_catalog(),
                    "optimization_variables": get_optimization_variables_catalog(),
                },
            )
            return

        if path == "/api/databases":
            self._send_json(HTTPStatus.OK, get_databases_catalog())
            return

        if path == "/api/transient/presets":
            self._send_json(HTTPStatus.OK, {"presets": get_transient_presets_catalog()})
            return

        if path.startswith("/api/transient/frame/"):
            raw_idx = unquote(path.removeprefix("/api/transient/frame/")).strip()
            try:
                idx = int(raw_idx)
                frame = self.server.service.get_transient_frame(idx)
                self._send_json(HTTPStatus.OK, frame)
            except (ValueError, RuntimeError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return

        if path.startswith("/api/download-transient/"):
            raw_name = unquote(path.removeprefix("/api/download-transient/"))
            allowed_ext = (".csv", ".zip", ".pvd", ".vtu")
            if (
                not raw_name
                or "/" in raw_name
                or "\\" in raw_name
                or ".." in raw_name
                or not raw_name.lower().endswith(allowed_ext)
            ):
                self._send_json(
                    HTTPStatus.BAD_REQUEST, {"error": "Nome de arquivo transiente inválido."}
                )
                return
            out_root = self.server.service.output_dir.resolve()
            fpath = (out_root / raw_name).resolve()
            if not fpath.is_file() or fpath.parent != out_root:
                self._send_json(
                    HTTPStatus.NOT_FOUND, {"error": "Arquivo transiente não encontrado."}
                )
                return
            ctype = (
                "text/csv; charset=utf-8"
                if raw_name.lower().endswith(".csv")
                else ("application/zip" if raw_name.lower().endswith(".zip") else "application/xml; charset=utf-8")
            )
            self._send_bytes(
                HTTPStatus.OK,
                fpath.read_bytes(),
                ctype,
                extra_headers={"Content-Disposition": f'attachment; filename="{raw_name}"'},
            )
            return

        if path == "/api/yaml/presets":
            self._send_json(HTTPStatus.OK, {"presets": get_yaml_presets_catalog()})
            return

        if path.startswith("/api/yaml/preset/"):
            preset_id = unquote(path.removeprefix("/api/yaml/preset/")).strip()
            try:
                data = read_yaml_preset_text(preset_id)
                self._send_json(HTTPStatus.OK, data)
            except FileNotFoundError as exc:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return

        if path == "/api/core/assembly":
            qs = parse_qs(parsed.query)
            try:
                ay = int(qs.get("ay", [""])[0])
                ax = int(qs.get("ax", [""])[0])
                drill = self.server.service.get_last_core_assembly_drilldown(ay, ax)
                self._send_json(HTTPStatus.OK, drill)
            except (ValueError, KeyError, RuntimeError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return

        if path.startswith("/api/download-vtk/"):
            raw_name = unquote(path.removeprefix("/api/download-vtk/"))
            # Apenas arquivos .vtu diretos dentro de output_dir (sem path traversal)
            if (
                not raw_name
                or "/" in raw_name
                or "\\" in raw_name
                or not raw_name.endswith(".vtu")
            ):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Nome de arquivo VTK inválido."})
                return
            out_root = self.server.service.output_dir.resolve()
            fpath = (out_root / raw_name).resolve()
            if not fpath.is_file() or fpath.parent != out_root:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Arquivo .vtu não encontrado."})
                return
            self._send_bytes(
                HTTPStatus.OK,
                fpath.read_bytes(),
                "application/xml; charset=utf-8",
                extra_headers={"Content-Disposition": f'attachment; filename="{raw_name}"'},
            )
            return

        if path.startswith("/api/download-study/"):
            raw_name = unquote(path.removeprefix("/api/download-study/"))
            allowed_ext = (".yaml", ".in", ".csv", ".jsonl")
            if (
                not raw_name
                or "/" in raw_name
                or "\\" in raw_name
                or not raw_name.endswith(allowed_ext)
            ):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Nome de arquivo inválido."})
                return
            out_root = self.server.service.output_dir.resolve()
            fpath = (out_root / raw_name).resolve()
            if not fpath.is_file() or fpath.parent != out_root:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Arquivo de estudo não encontrado."})
                return
            self._send_bytes(
                HTTPStatus.OK,
                fpath.read_bytes(),
                "text/plain; charset=utf-8",
                extra_headers={"Content-Disposition": f'attachment; filename="{raw_name}"'},
            )
            return

        if path.startswith("/api/simulate/status/"):
            job_id = unquote(path.removeprefix("/api/simulate/status/")).strip()
            try:
                snap = self.server.service.get_simulation_job_status(job_id)
                self._send_json(HTTPStatus.OK, snap)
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

            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            try:
                for ev in event_iter:
                    chunk = f"data: {json.dumps(ev, allow_nan=False)}\n\n".encode()
                    self.wfile.write(chunk)
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                return
            return

        if path.startswith("/api/study/status/"):
            job_id = unquote(path.removeprefix("/api/study/status/")).strip()
            try:
                snap = self.server.service.get_study_status(job_id)
                self._send_json(HTTPStatus.OK, snap)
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

            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            try:
                for ev in event_iter:
                    chunk = f"data: {json.dumps(ev, allow_nan=False)}\n\n".encode()
                    self.wfile.write(chunk)
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                return
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Rota não encontrada: {path}"})

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path

        content_len = int(self.headers.get("Content-Length", "0") or "0")
        if content_len > 2_000_000:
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

        if path == "/api/simulate":
            try:
                req = SimulationRequest.from_dict(body_dict)
                result = self.server.service.run_simulation(req)
                self._send_json(HTTPStatus.OK, result)
            except (InputValidationError, ValueError, TypeError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            except Exception as exc:  # noqa: BLE001
                self._send_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {"error": f"Falha durante a simulação: {exc}"},
                )
            return

        if path == "/api/simulate/start":
            try:
                req = SimulationRequest.from_dict(body_dict)
                started = self.server.service.start_simulation(req)
                self._send_json(HTTPStatus.OK, started)
            except (InputValidationError, ValueError, TypeError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            except Exception as exc:  # noqa: BLE001
                self._send_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {"error": f"Falha ao iniciar simulação: {exc}"},
                )
            return

        if path == "/api/yaml/validate":
            yaml_text = body_dict.get("yaml", "")
            if not isinstance(yaml_text, str):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Campo 'yaml' deve ser texto."})
                return
            report = self.server.service.validate_yaml_text(yaml_text)
            self._send_json(HTTPStatus.OK, report)
            return

        if path == "/api/yaml/export":
            try:
                req = SimulationRequest.from_dict(body_dict)
                exported = self.server.service.export_request_to_yaml(req)
                self._send_json(HTTPStatus.OK, exported)
            except (InputValidationError, ValueError, TypeError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            except Exception as exc:  # noqa: BLE001
                self._send_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {"error": f"Falha ao gerar YAML: {exc}"},
                )
            return

        if path == "/api/yaml/run":
            yaml_text = body_dict.get("yaml", "")
            if not isinstance(yaml_text, str):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Campo 'yaml' deve ser texto."})
                return
            try:
                result = self.server.service.run_yaml_text(yaml_text)
                self._send_json(HTTPStatus.OK, result)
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
                    {"error": f"Falha durante a execução do YAML: {exc}"},
                )
            return

        if path == "/api/yaml/start":
            yaml_text = body_dict.get("yaml", "")
            if not isinstance(yaml_text, str):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Campo 'yaml' deve ser texto."})
                return
            try:
                started = self.server.service.start_yaml_simulation(yaml_text)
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
                    {"error": f"Falha ao iniciar simulação YAML: {exc}"},
                )
            return

        if path == "/api/simulate/cancel" or path.startswith("/api/simulate/cancel/"):
            job_id = (
                unquote(path.removeprefix("/api/simulate/cancel/")).strip()
                if path.startswith("/api/simulate/cancel/")
                else body_dict.get("job_id")
            )
            res = self.server.service.cancel_simulation(str(job_id) if job_id else None)
            self._send_json(HTTPStatus.OK, res)
            return

        if path == "/api/export-vtk":
            try:
                exported = self.server.service.export_last_vtk()
                self._send_json(HTTPStatus.OK, exported)
            except (ValueError, RuntimeError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            except Exception as exc:  # noqa: BLE001
                self._send_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {"error": f"Falha ao exportar VTK: {exc}"},
                )
            return

        if path == "/api/export-transient":
            try:
                inc_pvd = bool(body_dict.get("include_pvd", True))
                exported = self.server.service.export_transient_artifacts(include_pvd=inc_pvd)
                self._send_json(HTTPStatus.OK, exported)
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
                started = self.server.service.start_study(body_dict)
                self._send_json(HTTPStatus.OK, started)
            except (ValueError, TypeError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            except Exception as exc:  # noqa: BLE001
                self._send_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {"error": f"Falha ao iniciar estudo: {exc}"},
                )
            return

        if path.startswith("/api/study/cancel/"):
            job_id = unquote(path.removeprefix("/api/study/cancel/")).strip()
            try:
                res = self.server.service.cancel_study(job_id)
                self._send_json(HTTPStatus.OK, res)
            except KeyError as exc:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
            return

        if path == "/api/study/export":
            try:
                exported = self.server.service.export_study_artifacts(
                    job_id=body_dict.get("job_id"),
                    payload=body_dict.get("payload"),
                )
                self._send_json(HTTPStatus.OK, exported)
            except (ValueError, KeyError, TypeError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            except Exception as exc:  # noqa: BLE001
                self._send_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {"error": f"Falha ao exportar deck Dakota: {exc}"},
                )
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Rota não encontrada: {path}"})


def create_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    output_dir: str | Path = "output_vtk",
) -> _PySubchannelHTTPServer:
    """Cria a instância do servidor HTTP local do PySubchannel (útil também em testes)."""
    service = SimulationService(output_dir=output_dir)
    return _PySubchannelHTTPServer((host, port), service)


def launch_gui(
    host: str = "127.0.0.1",
    port: int = 8765,
    open_browser: bool = True,
    output_dir: str | Path = "output_vtk",
) -> None:
    """Inicia a interface web local do PySubchannel e abre o navegador."""
    httpd = create_server(host=host, port=port, output_dir=output_dir)
    actual_port = int(httpd.server_address[1])
    url = f"http://{host}:{actual_port}/"
    print(f"PySubchannel GUI v{__version__} rodando em {url}")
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
        "--output-dir",
        default="output_vtk",
        help="Diretório de saída para arquivos .vtu exportados",
    )
    args = parser.parse_args(argv)
    launch_gui(
        host=args.host,
        port=args.port,
        open_browser=not args.no_browser,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
