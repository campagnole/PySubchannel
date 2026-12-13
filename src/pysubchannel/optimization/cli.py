from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from pysubchannel.optimization.case_spec import load_case_spec
from pysubchannel.optimization.dakota_io import (
    generate_dakota_deck,
    parse_dakota_params,
    write_dakota_results,
)
from pysubchannel.optimization.evaluator import DakotaEvaluator
from pysubchannel.optimization.study_runner import StudyRunner


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pysubchannel-dakota",
        description=(
            "Driver oficial Dakota (params.in -> results.out, single/batch), "
            "gerador de deck .in e runner de estudos paramétricos/otimização do PySubchannel."
        ),
    )
    parser.add_argument(
        "--case",
        type=str,
        required=True,
        help="Caminho do arquivo YAML de especificação do caso (`OptimizationCaseSpec`).",
    )
    parser.add_argument(
        "--generate-deck",
        type=str,
        default=None,
        help="Gera um arquivo `.in` do Dakota no caminho especificado e encerra.",
    )
    parser.add_argument(
        "--run-study",
        action="store_true",
        help="Executa o estudo diretamente pelo runner nativo Python (ou binário Dakota).",
    )
    parser.add_argument(
        "--method",
        type=str,
        default="lhs",
        help="Método de estudo/deck: lhs, multidim, pattern_search, moga, optpp, sweep_1d, grid_2d, scipy_opt, dakota_external.",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=20,
        help="Número de amostras / avaliações máximas.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Número de processos paralelos (ou evaluation_concurrency no deck Dakota).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Semente determinística para LHS / MOGA.",
    )
    parser.add_argument(
        "--out-csv",
        type=str,
        default=None,
        help="Sobrepõe o caminho do log CSV de avaliações.",
    )
    parser.add_argument(
        "params_file",
        nargs="?",
        default=None,
        help="Arquivo params.in fornecido pelo Dakota (modo analysis_driver).",
    )
    parser.add_argument(
        "results_file",
        nargs="?",
        default=None,
        help="Arquivo results.out esperado pelo Dakota (modo analysis_driver).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    spec = load_case_spec(args.case)
    if args.out_csv:
        spec = replace(spec, log_csv=str(args.out_csv))

    if args.generate_deck:
        deck_txt = generate_dakota_deck(
            spec,
            method=args.method,
            samples=args.samples,
            concurrency=args.workers,
            batch=(args.workers <= 1),
            case_file=str(args.case),
            seed=args.seed,
        )
        out_path = Path(args.generate_deck)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(deck_txt, encoding="utf-8")
        print(f"Deck Dakota salvo em: {out_path.resolve()}")
        return 0

    if args.run_study:
        runner = StudyRunner()
        res = runner.run(
            spec,
            method=args.method,
            n_samples=args.samples,
            n_workers=args.workers,
            seed=args.seed,
        )
        print(
            f"[PySubchannel Study] método={res.method} | total={res.n_total} | "
            f"OK={res.n_ok} | FAIL={res.n_fail} | viáveis={res.n_feasible} | "
            f"tempo={res.elapsed_s:.2f}s"
        )
        if res.best_record is not None:
            print(f"  Melhor ponto (#{res.best_record.eval_id}): vars={res.best_record.variables}")
            print(f"  Respostas: {res.best_record.responses}")
        return 0

    if not args.params_file or not args.results_file:
        parser.error(
            "No modo analysis_driver do Dakota, informe `params_file` e `results_file` "
            "(ou use `--generate-deck` / `--run-study`)."
        )

    requests = parse_dakota_params(args.params_file)
    evaluator = DakotaEvaluator(spec)
    records = evaluator.evaluate_batch(
        [req.variables for req in requests],
        eval_ids=[req.eval_id for req in requests],
        response_labels_per_eval=[req.response_labels or None for req in requests],
    )

    resp_order = list(requests[0].response_labels) if requests[0].response_labels else [
        r.name for r in spec.responses
    ]
    write_dakota_results(
        args.results_file,
        [rec.responses if rec.status == "OK" else None for rec in records],
        response_order=resp_order,
        batch_mode=(len(requests) > 1),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
