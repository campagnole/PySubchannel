from __future__ import annotations

import ast
import json
from pathlib import Path

from pysubchannel.core.state import FluidTable2D

REPO_ROOT = Path(__file__).resolve().parent.parent
PSBT_VAL_ROOT = REPO_ROOT / "validation" / "psbt"
BASELINE_V020 = PSBT_VAL_ROOT / "results" / "v0.2.0"
BASELINE_V025 = PSBT_VAL_ROOT / "results" / "v0.2.5"
BASELINE_V030 = PSBT_VAL_ROOT / "results" / "v0.3.0"
BASELINE_V040 = PSBT_VAL_ROOT / "results" / "v0.4.0"


def test_psbt_reference_dataset_integrity() -> None:
    """Verifica presença e completude da base experimental PSBT + SUBCHANFLOW salva no repo."""
    ds_path = PSBT_VAL_ROOT / "data" / "psbt_reference_dataset.json"
    assert ds_path.is_file(), f"Base de referência ausente: {ds_path}"

    ds = json.loads(ds_path.read_text(encoding="utf-8"))
    assert ds["meta"]["schema_version"] == 1
    vol1 = ds["vol1"]

    expected_counts = {
        "S1": 43,
        "S2": 43,
        "S3": 20,
        "S4": 20,
        "A1": 59,
        "B5": 73,
        "A0": 70,
        "A2": 76,
        "A3": 57,
        "A4": 76,
        "A8": 93,
        "A13": 60,
    }
    for key, n_exp in expected_counts.items():
        assert len(vol1[key]) == n_exp, f"Série {key}: esperado {n_exp}, obtido {len(vol1[key])}"

    # A1: 59 testes x 36 subcanais (2.124 termopares)
    assert all(len(r["t_exp_36"]) == 36 and len(r["t_scf_36"]) == 36 for r in vol1["A1"])
    # A3: 47 rodadas não recortadas <= 8 MW alinhadas + 10 recortadas > 8 MW
    a3_non_clipped = [r for r in vol1["A3"] if r.get("q_crit_exp_mw") is not None]
    assert len(a3_non_clipped) == 47
    # Transientes B7 (7T) e DNB transiente (Tabela 10)
    assert set(ds["transient_b7_svg"].keys()) == {"7T_PI", "7T_FR", "7T_DP", "7T_TI"}
    assert len(ds["transient_dnb_table10"]) == 8


def test_psbt_offline_iapws_table_loads() -> None:
    """Garante que a tabela IAPWS-IF97 comprimida carrega sem CoolProp e cobre toda a faixa PSBT."""
    npz_path = PSBT_VAL_ROOT / "data" / "iapws_psbt_full.npz"
    assert npz_path.is_file(), f"Tabela IAPWS comprimida ausente: {npz_path}"

    fluid = FluidTable2D.load_npz(npz_path)
    assert fluid.p_min <= 4.5e6
    assert fluid.p_max >= 17.5e6
    assert fluid.h_min <= 0.30e6
    assert fluid.h_max >= 2.90e6
    assert fluid.rho.shape == (66, 261)


def test_psbt_v020_frozen_baseline_and_runners() -> None:
    """Garante integridade da linha de base congelada v0.2.0, gráficos, batch e scripts CLI."""
    assert (REPO_ROOT / "CHANGELOG.md").is_file()
    assert (PSBT_VAL_ROOT / "README.md").is_file()
    assert (PSBT_VAL_ROOT / "run_psbt_validation.bat").is_file()
    assert (PSBT_VAL_ROOT / "run_psbt_validation.sh").is_file()

    # Scripts Python parseiam sem erros de sintaxe
    for script in ("run_validation.py", "plot_validation.py"):
        sp = PSBT_VAL_ROOT / "scripts" / script
        assert sp.is_file(), f"Script ausente: {sp}"
        ast.parse(sp.read_text(encoding="utf-8"), filename=str(sp))

    # Linha de base v0.2.0 congelada
    assert (BASELINE_V020 / "REPORT.md").is_file()
    assert (BASELINE_V020 / "validation_results.json").is_file()
    summary = json.loads((BASELINE_V020 / "summary.json").read_text(encoding="utf-8"))
    assert summary["pysubchannel_version"] == "0.2.0"

    # Conservação de massa (< 1e-12) e energia (< 1e-11) na linha de base v0.2.0
    cons = summary["conservation"]
    assert cons["a1_beta006_max_mass_err"] < 1e-12
    assert cons["a1_beta006_max_energy_err"] < 1e-11
    assert cons["b5_max_mass_err"] < 1e-12
    assert cons["b5_max_energy_err"] < 1e-11

    # Todas as 6 figuras (PNG + SVG) presentes na linha de base v0.2.0
    fig_dir = BASELINE_V020 / "figures"
    for stem in (
        "fig1_single_subchannel_void",
        "fig2_mixing_a1_calibration",
        "fig3_bundle_b5_void",
        "fig4_transient_b7_void",
        "fig5_steady_dnb_chf",
        "fig6_transient_dnb_and_summary",
    ):
        assert (fig_dir / f"{stem}.png").is_file()
        assert (fig_dir / f"{stem}.svg").is_file()


def test_psbt_v025_frozen_baseline_and_gains_over_v020() -> None:
    """Garante integridade da linha de base congelada v0.2.5 e ganhos quantitativos sobre v0.2.0."""
    assert (BASELINE_V025 / "REPORT.md").is_file()
    assert (BASELINE_V025 / "validation_results.json").is_file()

    s020 = json.loads((BASELINE_V020 / "summary.json").read_text(encoding="utf-8"))
    s025 = json.loads((BASELINE_V025 / "summary.json").read_text(encoding="utf-8"))
    assert s025["pysubchannel_version"] == "0.2.5"

    # Conservação exata na v0.2.5
    cons = s025["conservation"]
    assert cons["a1_beta006_max_mass_err"] < 1e-12
    assert cons["a1_beta006_max_energy_err"] < 1e-11
    assert cons["b5_max_mass_err"] < 1e-12
    assert cons["b5_max_energy_err"] < 1e-11

    # Regressão: v0.2.5 melhora estritamente S1–S4, B5, DNB estacionário e DNB transiente vs. v0.2.0
    assert s025["sec_31_mean_rmse"]["py_df"] < s020["sec_31_mean_rmse"]["py_df"]
    assert s025["sec_31_mean_rmse"]["py_df"] < s025["sec_31_mean_rmse"]["scf"]
    assert s025["sec_33_mean_rmse"]["py"] < s020["sec_33_mean_rmse"]["py"]
    assert (
        s025["sec_35_steady_dnb"]["overall_all"]["py_rel_rmse_pct"]
        < s020["sec_35_steady_dnb"]["overall_all"]["py_rel_rmse_pct"]
    )
    assert (
        s025["sec_36_transient_dnb"]["py_qs_power_rel_rmse_pct"]
        < s020["sec_36_transient_dnb"]["py_qs_power_rel_rmse_pct"]
    )

    fig_dir = BASELINE_V025 / "figures"
    for stem in (
        "fig1_single_subchannel_void",
        "fig2_mixing_a1_calibration",
        "fig3_bundle_b5_void",
        "fig4_transient_b7_void",
        "fig5_steady_dnb_chf",
        "fig6_transient_dnb_and_summary",
    ):
        assert (fig_dir / f"{stem}.png").is_file()
        assert (fig_dir / f"{stem}.svg").is_file()


def test_psbt_v030_frozen_baseline_zero_regression_vs_v025() -> None:
    """Garante integridade da linha de base v0.3.0 (Onda 3) e regressão zero frente à v0.2.5."""
    assert (BASELINE_V030 / "REPORT.md").is_file()
    assert (BASELINE_V030 / "validation_results.json").is_file()

    s025 = json.loads((BASELINE_V025 / "summary.json").read_text(encoding="utf-8"))
    s030 = json.loads((BASELINE_V030 / "summary.json").read_text(encoding="utf-8"))
    assert s030["pysubchannel_version"] == "0.3.0"

    # Conservação exata mantida na v0.3.0
    cons = s030["conservation"]
    assert cons["a1_beta006_max_mass_err"] < 1e-12
    assert cons["a1_beta006_max_energy_err"] < 1e-11
    assert cons["b5_max_mass_err"] < 1e-12
    assert cons["b5_max_energy_err"] < 1e-11

    # Regressão zero nas métricas globais PSBT (v0.3.0 == v0.2.5)
    assert s030["sec_31_mean_rmse"]["py_df"] == s025["sec_31_mean_rmse"]["py_df"]
    assert s030["sec_32_mixing_a1"]["py_beta006_rmse_c"] == s025["sec_32_mixing_a1"]["py_beta006_rmse_c"]
    assert s030["sec_33_mean_rmse"]["py"] == s025["sec_33_mean_rmse"]["py"]
    assert s030["ex_i4_dp_7t_initial_kgcm2"]["py"] == s025["ex_i4_dp_7t_initial_kgcm2"]["py"]
    assert s030["sec_34_transient_b7_mean_rmse"]["py_qs"] == s025["sec_34_transient_b7_mean_rmse"]["py_qs"]
    assert (
        s030["sec_35_steady_dnb"]["overall_all"]["py_rel_rmse_pct"]
        == s025["sec_35_steady_dnb"]["overall_all"]["py_rel_rmse_pct"]
    )
    assert (
        s030["sec_36_transient_dnb"]["py_qs_power_rel_rmse_pct"]
        == s025["sec_36_transient_dnb"]["py_qs_power_rel_rmse_pct"]
    )

    fig_dir = BASELINE_V030 / "figures"
    for stem in (
        "fig1_single_subchannel_void",
        "fig2_mixing_a1_calibration",
        "fig3_bundle_b5_void",
        "fig4_transient_b7_void",
        "fig5_steady_dnb_chf",
        "fig6_transient_dnb_and_summary",
    ):
        assert (fig_dir / f"{stem}.png").is_file()
        assert (fig_dir / f"{stem}.svg").is_file()


def test_psbt_v040_frozen_baseline_and_transient_gains() -> None:
    """Garante integridade da baseline v0.4.0 (Onda 4), regressão zero no estacionário e ganho no 7T."""
    assert (BASELINE_V040 / "REPORT.md").is_file()
    assert (BASELINE_V040 / "validation_results.json").is_file()

    s030 = json.loads((BASELINE_V030 / "summary.json").read_text(encoding="utf-8"))
    s040 = json.loads((BASELINE_V040 / "summary.json").read_text(encoding="utf-8"))
    assert s040["pysubchannel_version"] == "0.4.0"

    # Conservação exata (estacionário + transiente 7T)
    cons = s040["conservation"]
    assert cons["a1_beta006_max_mass_err"] < 1e-12
    assert cons["a1_beta006_max_energy_err"] < 1e-11
    assert cons["b5_max_mass_err"] < 1e-12
    assert cons["b5_max_energy_err"] < 1e-11
    assert cons["transient_7t_max_mass_err"] < 1e-12
    assert cons["transient_7t_max_energy_err"] < 1e-11

    # Regressão zero exata nas 7 métricas estacionárias / QS frente à v0.3.0
    assert s040["sec_31_mean_rmse"]["py_df"] == s030["sec_31_mean_rmse"]["py_df"]
    assert s040["sec_32_mixing_a1"]["py_beta006_rmse_c"] == s030["sec_32_mixing_a1"]["py_beta006_rmse_c"]
    assert s040["sec_33_mean_rmse"]["py"] == s030["sec_33_mean_rmse"]["py"]
    assert s040["ex_i4_dp_7t_initial_kgcm2"]["py"] == s030["ex_i4_dp_7t_initial_kgcm2"]["py"]
    assert s040["sec_34_transient_b7_mean_rmse"]["py_qs"] == s030["sec_34_transient_b7_mean_rmse"]["py_qs"]
    assert (
        s040["sec_35_steady_dnb"]["overall_all"]["py_rel_rmse_pct"]
        == s030["sec_35_steady_dnb"]["overall_all"]["py_rel_rmse_pct"]
    )
    assert (
        s040["sec_36_transient_dnb"]["py_qs_power_rel_rmse_pct"]
        == s030["sec_36_transient_dnb"]["py_qs_power_rel_rmse_pct"]
    )

    # Ganho quantitativo no transiente dinâmico 7T (fechamentos estacionários congelados)
    s34 = s040["sec_34_transient_b7_mean_rmse"]
    assert s34["py_trans"] < s34["py_qs"]
    assert s34["py_trans"] < 0.055
    assert "py_trans_power_rel_rmse_pct" in s040["sec_36_transient_dnb"]

    fig_dir = BASELINE_V040 / "figures"
    for stem in (
        "fig1_single_subchannel_void",
        "fig2_mixing_a1_calibration",
        "fig3_bundle_b5_void",
        "fig4_transient_b7_void",
        "fig5_steady_dnb_chf",
        "fig6_transient_dnb_and_summary",
    ):
        assert (fig_dir / f"{stem}.png").is_file()
        assert (fig_dir / f"{stem}.svg").is_file()
