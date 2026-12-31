"""Wave 2 practical example: multi-objective optimization (NSGA-II + Dakota MOGA) with Pareto Front."""

from pathlib import Path

from pysubchannel.optimization import (
    StudyRunner,
    generate_dakota_deck,
    load_case_spec,
    write_pareto_csv,
)


def main() -> None:
    case_path = Path(__file__).resolve().parent / "spacer_grid_study.yaml"
    spec = load_case_spec(case_path)

    print(f"=== PySubchannel + Dakota Multi-Objective Optimization: {spec.name} ===")
    print(
        "Objectives:",
        ", ".join(f"{o.sense} {o.name} (w={o.weight})" for o in spec.objectives),
    )

    runner = StudyRunner()
    result = runner.run(spec, method="nsga2", n_samples=16, seed=42, pareto_selection="utopia")

    print(
        f"Completed in {result.elapsed_s:.2f}s | Total={result.n_total} | "
        f"OK={result.n_ok} | FAIL={result.n_fail} | Feasible={result.n_feasible} | "
        f"Pareto Front={result.pareto.n_front} points | HV_norm={result.pareto.hypervolume_norm:.4f}"
    )

    rec_id = result.pareto.recommended.eval_id if result.pareto.recommended else None
    print("\n--- Pareto Front ---")
    for pt in result.pareto.front:
        tag = "  <-- ★ RECOMMENDED OPTIMUM (Utopia compromise)" if pt.eval_id == rec_id else ""
        d_u = result.pareto.utopia_distances.get(pt.eval_id, 0.0)
        print(
            f"  #{pt.eval_id}: DNBR={pt.metrics['min_dnbr']:.4f} | "
            f"ΔP={pt.metrics['delta_p_core_pa'] * 1e-3:.2f} kPa | "
            f"PEC={pt.metrics['pec_index']:.3f} | d_utopia={d_u:.4f}{tag}"
        )

    if result.recommended_record is not None:
        b = result.recommended_record
        print(f"\nRecommended optimum (#{b.eval_id}): {b.variables}")
        print(
            f"  Utopia = {result.pareto.utopia_point} | Nadir = {result.pareto.nadir_point}"
        )

    pareto_csv = write_pareto_csv(
        case_path.with_name("spacer_pareto_front.csv"), spec, result.pareto
    )
    print(f"\nPareto Front saved to: {pareto_csv}")

    deck_path = case_path.with_name("dakota_generated_moga.in")
    deck_path.write_text(
        generate_dakota_deck(spec, method="moga", samples=60, case_file=str(case_path)),
        encoding="utf-8",
    )
    print(f"Dakota MOGA deck saved to: {deck_path}")


if __name__ == "__main__":
    main()
