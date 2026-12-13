"""Exemplo prático da Onda 2: estudo LHS e geração de deck Dakota para otimização de grades."""

from pathlib import Path

from pysubchannel.optimization import StudyRunner, generate_dakota_deck, load_case_spec


def main() -> None:
    case_path = Path(__file__).resolve().parent / "spacer_grid_study.yaml"
    spec = load_case_spec(case_path)

    print(f"=== Estudo Paramétrico PySubchannel + Dakota: {spec.name} ===")
    runner = StudyRunner()
    result = runner.run(spec, method="lhs", n_samples=10, seed=42)

    print(
        f"Concluído em {result.elapsed_s:.2f}s | Total={result.n_total} | "
        f"OK={result.n_ok} | FAIL={result.n_fail} | Viáveis={result.n_feasible}"
    )
    if result.best_record is not None:
        b = result.best_record
        print(f"Melhor candidato (#{b.eval_id}): {b.variables}")
        print(
            f"  min_DNBR = {b.metrics['min_dnbr']:.3f} | "
            f"ΔP = {b.metrics['delta_p_core_pa'] * 1e-3:.2f} kPa | "
            f"T_clad_max = {b.metrics['max_t_clad_outer_k']:.2f} K | "
            f"PEC = {b.metrics['pec_index']:.3f}"
        )

    deck_path = case_path.with_name("dakota_generated_lhs.in")
    deck_path.write_text(
        generate_dakota_deck(spec, method="lhs", samples=25, case_file=str(case_path)),
        encoding="utf-8",
    )
    print(f"Deck Dakota LHS salvo em: {deck_path}")


if __name__ == "__main__":
    main()
