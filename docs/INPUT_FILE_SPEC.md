# Single-File Input Interface Specification — PySubchannel (`v0.5.3`)
> **Versão em Português:** [INPUT_FILE_SPEC_pt.md](INPUT_FILE_SPEC_pt.md)

This document defines the normative contract of the declarative single-file input layer (**Ring 3 — `src/pysubchannel/io/`**), inspired by the declarative ergonomics of **OpenMC** and the **"banana"** diagnostic feature of **OpenFOAM**.

---

## 1. Design Principles and Architectural Boundary

1. **Self-Contained Single File (YAML / JSON):** the entire configuration of an analysis — geometry (bundle, full assembly, multi-scale core, or PSBT benchmark), spacer grids, nozzles/blockages/RCCA spider, operating conditions, fluid, 1D radial rod conduction, SIMPLE solver controls, design limits, and outputs — resides in a single `.yaml` (or `.yml` / `.json`) file.
2. **Strict Isolation in Ring 3 (`io/`):** all file reading, optional conversion of human-readable units to SI, and result exports live exclusively in `src/pysubchannel/io/`. The numerical cores (Rings 0A–2) continue to receive exclusively objects/arrays in **strict SI (`float64`)**.
3. **SI Units by Default + Optional Explicit Units:**
   - Every pure number in the file is interpreted strictly in **SI** (`m`, `Pa`, `K`, `W`, `W/m`, `kg/s`, `kg/(m²·s)`, `W/(m²·K)`, `°` for vane angle).
   - Optionally, the user may specify strings with explicit units (e.g., `15.5 MPa`, `296 C`, `12.6 mm`, `24 kW/m`, `3411 MW`, `10 kW/(m^2*K)`), deterministically converted to SI in the `io/units.py` layer.
4. **"Banana" Feature (OpenFOAM-Style Interactive Diagnostics):**
   - Any invalid value, incorrect type, incompatible unit, number outside physical range, unknown key (typo), cross-field physical inconsistency, or missing required field raises `InputValidationError` in the canonical format:
     - Friendly header: `Oops! That's not right ...`
     - Short explanation (`What it is:`) reminding the physical/numerical meaning of the variable.
     - `We expected something like this:` section listing **all valid options** (for choice variables, with a description of each option), or the **numeric type + SI unit + accepted units + physical range** (for numbers), or the **valid keys of the section** (for unknown keys/sections).
     - Automatic correction suggestion (`Did you mean ...?`) for typos.
     - For missing required fields (or empty/`banana` file), always includes a copy-paste-ready **`Minimum required to run`** block.
   - Users can literally write `banana` (or `?` / `help`) in any variable, section, or at the top of the file to quickly inspect expected options and meaning via `pysubchannel validate caso.yaml` or `pysubchannel run caso.yaml`.
   - All errors in the file are collected and reported at once, displaying the YAML **line number** whenever available.

---

## 2. Canonical Single-File Structure

```yaml
preset: ./meu_caso_base.yaml  # Optional: inherits any user YAML file or example (e.g., bundles/pwr_3x3)

case:                    # Optional: identification metadata
  name: meu_caso
  description: "Brief description of the analysis"
  schema_version: 1
  is_example: false      # If true, protects the file from direct overwrite in the GUI (Save -> Save As)

initial_condition:       # Optional (v0.5.3): reuses NAME_RES folder or .npz checkpoint as IC
  enabled: true
  source: ./caso_base_RES   # or path to checkpoint.npz (accepts *_RES folder)
  allow_axial_interpolation: true  # interpolates axially if n_z/z_nodes differ (requires same n_ch, n_gap)
  reset_time: false      # true: resets t=0/t_start when continuing a transient

geometry:                # Required: type 'bundle', 'core', or 'psbt'
  type: bundle           # "bundle" | "core" | "psbt"
  ...

operating:               # Required (optional when PSBT uses official run_id)
  pressure_out: 15.5 MPa
  t_inlet: 296 C
  ...

spacer_grids:            # Optional: count-first grid distribution, YAML preset, or per-grid items
  preset: none           # Dynamic YAML preset ID from data/spacer_grid_presets/ or user presets dir
  n_grids: 0             # Number of grids chosen first (>= 0; 0 = bare bundle)
  spacing_mode: uniform  # "uniform" (equal spacing, default) | "individual"
  bottom_end_distance: null # Distance from bundle bottom (z = 0) to Grid 1 center [m]
  top_end_distance: null    # Distance from Grid N center to bundle top (z = H) [m]
  definition_mode: uniform  # "uniform" (all grids equal, default) | "individual"
  grid_type: mv          # "mv" | "nmv" | "ifm" | "simple" | "support"
  loss_model: direct     # "direct" (requires explicit k_loss) | "rehme" | "detailed_geometric" | "chun_oh_in" | "in_2002_vane" | "idelchik" | "cigarini_donne" | "ctf_paik"
  k_loss: null           # Mandatory >= 0 when loss_model == "direct" (unless supplied by preset/template)
  items: []              # Optional explicit per-grid definitions (distinct types/models/elevations)

fluid:                   # Optional: FluidTable2D thermodynamic table
  source: auto           # "auto" | "iapws" | "analytic" | "file"
  cache_path: null

fuel:                    # Optional: 1D radial conduction in the fuel rod
  enabled: true
  ...

solver:                  # Optional: all SolverConfig parameters
  two_phase: true
  void_model: chexal_lellouche
  ...

limits:                  # Optional: design limits (DesignLimits) for margins
  dnbr_min: 1.30
  ...

outputs:                 # Optional: automatic result export (default: true for ParaView + CSV/JSON)
  directory: results
  summary_json: true
  outlet_csv: true
  axial_csv: true
  timeseries_csv: true   # Time-series KPI CSV in transient mode
  vtk: true              # 3D .vtu meshes + MultiBlock .vtm dataset in vtk/ for ParaView
  vtk_pvd: false         # ParaView .pvd/.vtu collection in transient mode
  vtk_interval: null     # Optional interval between .vtu frames [s]
  checkpoint_interval: null # Optional interval between .npz checkpoints [s]
  vtk_binary: true
  vtk_fuel_rods: true
  print_summary: true

transient:               # Optional: pre-CHF implicit transient solver (v0.4.0)
  enabled: true
  t_start: 0.0 s
  t_end: 10.0 s
  dt: 0.25 s
  dt_min: 1.0e-5 s
  auto_substep: true
  interpolation: linear  # "linear" | "step"
  # Schedules: [[t, val], ...], {points|file, interpolation}, or CSV
  power_factor: null     # mutually exclusive with power, power_3d_file, and kinetics.enabled
  mass_flow_factor: null # mutually exclusive with mass_flow
  t_inlet: null          # mutually exclusive with h_inlet
  pressure_out: null
  spider_position: null  # requires geometry.type: core + nozzles.upper.spider
  kinetics:
    enabled: false       # 0D PKE (6 groups)
    preset: pwr_uo2_boc
    alpha_doppler: -3.0 pcm/K
    alpha_moderator: -10.0 pcm/K
    alpha_density: 0.0
    rho_ext: null        # accepts dk/k, pcm, $ / -$ / dollar
  decay_heat:
    enabled: false       # ANSI/ANS-5.1-1979 (23 groups + U-239/Np-239)
    preset: ans51_1979_u235_thermal
    operating_time_s: 365 d
    safety_factor: 1.0
    include_actinides: true

neutronics:              # Optional: single-file OpenMC neutronics & depletion (bundle and core modes)
  cross_sections: null   # Path to cross_sections.xml (or OPENMC_CROSS_SECTIONS env var)
  batches: 100           # Total eigenvalue batches (>= 2)
  inactive: 20           # Inactive source-convergence batches (1 <= inactive < batches)
  particles: 10000       # Particles per batch (>= 100)
  seed: null             # Optional RNG seed
  threads: null          # Optional OpenMP threads
  symmetry: full         # "full" | "quarter" (bundle: odd n_rods; core: inherits geometry.symmetry)
  axial_mesh: match_th   # "match_th" (exact 1:1 with TH z_nodes) | "uniform"
  n_axial: null          # Override axial bins when axial_mesh: uniform
  temperature_method: interpolation  # "interpolation" | "nearest"
  temperature_range: [300.0, 2500.0]
  temperature_tolerance: 1000.0
  entropy_mesh_enabled: true
  entropy_mesh_dimension: null
  boundary_conditions:
    radial: null         # Optional shorthand for x_min/x_max/y_min/y_max
    x_min: reflective    # "reflective" | "vacuum" | "periodic" | "transmission"
    x_max: reflective
    y_min: reflective
    y_max: reflective
    z_min: vacuum        # "vacuum" | "reflective"
    z_max: vacuum
  materials:
    fuel:
      enrichment_wt: 3.1
      pin_enrichment_map: null   # Optional N x N matrix of U-235 wt% (bundle mode)
      pin_types: null            # Optional named fuel types
      pin_map: null              # Optional N x N matrix of pin type names
      assembly_enrichment_map: null     # Core mode: 2D matrix (core_mask shape) OR {"ay,ax": wt%}
      assembly_type_enrichments: null   # Core mode: {type_name: wt%}
      assembly_pin_enrichment_maps: null # Core mode: {type_name: [[wt%, ...], ...]}
      density: null              # Optional override (defaults to DB * porosity)
      u234_to_u235: null
      u236_to_u235: null
      custom_composition: null   # Optional {density, elements, nuclides, s_alpha_beta}
    coolant:
      boron_ppm: 1000.0
      s_alpha_beta: c_H_in_H2O
      b10_atom_fraction: 0.199
      custom_composition: null
    cladding: null       # Defaults to fuel.clad_material
    gap: helium
    gap_density: null
    guide_tube: null     # Defaults to cladding
    instrument_tube: null
    spacer_grid_default: zircaloy_4
    spacer_grid_end: inconel_718
    nozzle: ss304
    core_plate: ss304
    overrides: null      # Optional {role_name: {density, elements, nuclides, s_alpha_beta}}
    t_fuel_init: null
    t_cool_init: null
    t_clad_init: null
    t_gap_init: null
    rho_cool_init: null
  core:                  # Optional: core-mode neutronics & outer vessel structures
    coupling_granularity: match_th  # "match_th" | "assembly" | "pin_by_pin"
    baffle_thickness: 2.22 cm       # Steel baffle thickness (>= 0)
    baffle_material: ss304
    radial_reflector_thickness: 20 cm
    core_barrel_inner_radius: null  # Optional cylindrical barrel (both IR & OR required if set)
    core_barrel_outer_radius: null
  control_rods:          # Optional: RCCA absorber rods in guide tubes (core mode)
    enabled: false
    sync_with_spider: true          # Inherit insertions from geometry.nozzles.upper.spider
    absorber_material: ag_in_cd     # "ag_in_cd" | "b4c" (from materials.yaml)
    absorber_radius: 4.33 mm
    default_insertion: 0.0          # [0, 1] fraction inserted from top
    insertions: {}                  # Optional {"ay,ax": fraction} overrides
  axial_structures:
    bottom_reflector: 0.0 m
    top_reflector: 0.0 m
    lower_core_plate_height: 0.0 m
    upper_core_plate_height: 0.0 m
    lower_nozzle_height: 0.0 m
    lower_nozzle_mass: 0.0 kg
    upper_nozzle_height: 0.0 m
    upper_nozzle_mass: 0.0 kg
    lower_gap_height: 0.0 m
    lower_end_plug_height: 0.0 m
    gas_plenum_height: 0.0 m
    upper_end_plug_height: 0.0 m
    upper_gap_height: 0.0 m
    guide_tube_inner_diameter: null
    instrument_tube_position: null
    instrument_tube_inner_diameter: null
    instrument_tube_outer_diameter: null
    include_spacer_grids: true
    spacer_grid_specs: null
  tallies:
    power_score: heating-local   # "heating-local" | "kappa-fission" | "fission"
    fuel_flux_2g: true
    energy_cutoff_ev: 0.625 eV
    axial_flux_central_pin: false
    radial_flux_midplane: false
  depletion:
    enabled: false
    chain_file: null     # Path to depletion chain XML (or OPENMC_CHAIN_FILE)
    timesteps: []        # Positive burnup/time increments
    timestep_units: MWd/kg  # "MWd/kg" | "d" | "h" | "s"
    integrator: predictor   # "predictor" | "cecm" | "epc_rk4" | "cf4" | "si_celi"
    normalization_mode: fission-q  # "fission-q" | "energy-deposition"
    th_coupling: per_step   # "per_step" | "boc_fixed"
    th_iterations_per_step: null
    boron_ppm_schedule: null
    burnup_k_degradation: true

coupling:                # Optional: multiphysics coupling (v0.5.0+)
  mode: none             # "none" | "openmc" | "serpent" | "precice" | "fmi" | "four_way"
  relaxation:
    scheme: picard       # "picard" | "robbins_monro" | "aitken"
    omega: 0.5
    omega_min: 0.05
    omega_max: 1.0
    robbins_monro_offset: 1.0
  mapping:
    mode: one_to_one     # "one_to_one" | "conservative_mesh" | "unstructured"
    power_tol: 1.0e-12
  uncertainty_gci:
    enabled: false       # GCI / Richardson (Vieira et al., 2020; Celik et al., 2008)
    mesh_levels: [6, 12, 24]
    safety_factor: 1.25
    mc_coverage_k: 2.0
  openmc:
    backend: auto        # "auto" | "docker" | "native" | "lib" | "surrogate"
    driver: surrogate    # Backward-compatible alias (e.g., "subprocess" -> auto/native)
    run_immediately: false  # If false, prepares OpenMC files only; if true, runs immediately
    run_mode: coupled    # "coupled" | "isothermal"
    docker_image: openmc/openmc:latest
    doppler_formula: arnold_dannels  # "arnold_dannels" | "rowlands" | "volume_avg"
    convergence_mode: hierarchical   # "hierarchical" | "classic"
    tol_rms_t_cool_k: 0.1
    plateau_enabled: true
    plateau_window: 3
    bypass_fraction: 0.0
    keep_statepoints: false
    max_iterations: 20
    tol_power: 1.0e-4
    tol_t_fuel_k: 0.5
    tol_rho_kg_m3: 0.5
    tol_keff_pcm: 10.0
    use_mc_sigma: false
    mc_noise_rel: 0.0
    working_dir: null    # Defaults to <NAME>_RES/openmc/
  serpent:
    ifc_file: null
    power_file: null
    res_file: null
    material_name: water
  precice:
    scenario: three_way_openfoam_subchannel_offbeat
    config_file: precice-config.xml
    participant_name: PySubchannel
    cfd_inlet_mode: mass_flow_enthalpy  # or "velocity_temperature"
    structural_mode: robin_neumann      # or "dirichlet_deformation"
    time_window_size: 0.1 s
    max_time: 1.0 s
  fmi:
    inlet_bc_type: enthalpy             # "enthalpy" | "temperature"
    model_name: PySubchannelFMU
    step_size: 0.1 s
    implicit_coupling: false
```

---

## 3. Supported Modes and Minimum Required to Run

### 3.1 `bundle` Mode (PWR Bundle / Fuel Assembly)
- **Minimum with explicit geometry:** `geometry.{type: bundle, n_rods, pitch, rod_diameter, height, n_z}` + `operating.{pressure_out, t_inlet, mass_flux|total_mass_flow, q_rod_avg|total_power}`.
- **Minimum with assembly preset:** `geometry.{type: bundle, preset: vera_17x17 | beavrs_17x17}` (+ optional overrides such as `n_z`, `boundary_condition`, `wall_distance`) + `operating.{...}`.
- Supports `guide_tube_arrangement` (`none`, `vera_17x17`, `beavrs_17x17`, `center`, `custom`), `guide_tube_positions`, `guide_tube_diameter`, `radial_profile` (`uniform`, `cosine`, `custom` + `radial_power_map`), and `axial_profile` (`sine`, `uniform`).

### 3.2 `core` Mode (Multi-Scale & Heterogeneous Full Core — Wave 3 / `v0.3.2`)
- **Minimum with preset:** `geometry.{type: core, preset: beavrs_17x17 | heterogeneous_mixed}` (or `preset: minicore` + `n_assemblies_side`) + `operating.{pressure_out, t_inlet, total_power, total_mass_flow}`.
- **Minimum with custom map:** `geometry.{type: core, core_mask, assembly}` + `operating.{...}`, where `core_mask` accepts a 2D `0/1` matrix or list of ASCII strings (`X` = active, `.` = empty).
- Supports `symmetry` (`quarter`, `full`), `default_fidelity` (`lumped_1ch`, `lumped_4ch`, `pin_by_pin`), `zoom_assemblies`, `assembly_fidelities`, `boundary_mode` (`shared`, `split`), `bypass`, `nozzles.lower`, and `nozzles.upper` (including partial/total blockages per assembly `"ay,ax"` or per subchannel `"ay,ax,iy,ix"` and RCCA `spider`).
- **Heterogeneous Cores and Anomalous Fuel (optional, `v0.3.2`):**
  - `geometry.assembly_types.<name>` defines distinct fuel assembly types within the same core (different rod/guide tube diameters, different pitch/layout within `assembly_pitch`, own `spacer_grids`, own `lower_nozzle_k` / `upper_nozzle_k` / base blockages, own `fuel` with distinct radii or `h_gap`, plus local per-pin deformations: `rod_diameter_overrides` for *swelling*/*ballooning*, `rod_bowing_offsets` `[dx, dy]` for lateral *bowing* with exact circle–rectangle intersection, and `local_blockages` for localized axial blockages at any elevation `z_center`).
  - Distribution over `core_mask` via `geometry.assembly_type_map` (2D map of space-separated names or matrix) and/or `geometry.assembly_type_overrides` (`"ay,ax": type_name`).

### 3.3 `psbt` Mode (OECD/NEA PSBT Phase I Benchmarks)
- **Minimum with official case:** `geometry.{type: psbt, benchmark: s1|s2|s3|s4|b5, run_id: "1.2223"|"5.1121"}` (official operating conditions filled automatically, overridable under `operating`).
- **Minimum free (without `run_id`):** `geometry.{type: psbt, benchmark}` + `operating.{pressure_out, mass_flux, t_inlet, total_power}`.

---

## 4. Execution Interfaces (CLI and OpenMC-Style Python API)

### 4.1 Command Line (`pysubchannel` / `python -m pysubchannel`)
- `pysubchannel run caso.yaml [--workdir DIR] [-o OUT_DIR]` (or direct shorthand `pysubchannel caso.yaml`) — by default writes the full result bundle to `<workdir>/<NAME>_RES/`, where `NAME` is the *stem* of the `.yaml` file (e.g., `caso.yaml` → `./caso_RES/`)
- `pysubchannel validate caso.yaml [--check-build]`
- `pysubchannel examples [topic_or_name]` (backward-compatible alias: `presets`) — lists all self-contained YAML examples in `examples/` organized by thematic subfolder (or prints the readable content of an example)
- `pysubchannel init [example|openmc_bundle|openmc_core|materials_db|grids_db] [-o file.yaml]` — copies an example file from `examples/` (automatically removing `is_example: true` for free editing), generates a single-file OpenMC coupled template (`openmc_bundle` / `openmc_core`), or creates an editable custom database template (`materials_db` / `grids_db`)
- `pysubchannel schema [path]` (aliases: `banana`, `help-input`)
- `pysubchannel db [materials|grids|assemblies|kinetics] [name] [--db-file file.yaml]` — inspects and audits modular YAML databases (pellet/cladding/insulator materials, Chun & Oh / In drag coefficients, spacer grid templates and databases, 0D point kinetics / ANSI/ANS-5.1 decay heat, and standard assemblies)
- `pysubchannel-openmc caso.yaml [--run | --prepare-only] [--mode coupled|isothermal] [--backend auto|docker|native|lib|surrogate] [--workdir DIR] [-o OUT_DIR] [--nuclear-data PATH] [--docker-image IMG] [--threads N] [-q]` — prepares self-contained OpenMC scripts/XMLs in `<NAME>_RES/openmc/` (or `coupling.openmc.working_dir`) and executes the coupled, isothermal, or depletion workflow when `run_immediately` is enabled (or `--run` is passed). Note: `pysubchannel run caso.yaml` remains strictly standalone thermal-hydraulics.
- `pysubchannel coupling openmc caso.yaml [...]` — identical subcommand alias for `pysubchannel-openmc`
- `pysubchannel coupling status` — shows real availability of optional dependencies (`openmc`, `precice`, `fmpy`, `pythonfmu`, `h5py`)
- `pysubchannel coupling precice-config <scenario> [-o precice-config.xml]` — generates preCICE v3 XML file for 2/3/4 participants
- `pysubchannel coupling export-fmu <caso.yaml> -o <output.fmu> [--inlet-bc enthalpy|temperature] [--pythonfmu]` — exports FMI 2.0 CS FMU package
- `pysubchannel coupling fmi-manifest [--xml] [--inlet-bc enthalpy|temperature]` — prints SI variable manifest or `modelDescription.xml`
- `pysubchannel coupling gci-demo [--n-z 6,12,24]` — runs GCI discretization uncertainty demo (Vieira et al., 2020)
- `pysubchannel --version`

### 4.2 Thematic Structure of `examples/` and `is_example` Protection (`v0.5.3`)
In version **`v0.5.3`**, the `src/pysubchannel/io/presets/` directory was removed and all presets became self-contained `.yaml` files in **`examples/`**, organized into thematic subfolders (single source for GUI and CLI):
- `examples/bundles/` — PWR bundles and assemblies (`pwr_3x3.yaml`, `vera_17x17.yaml`, `beavrs_17x17.yaml`, `pwr_custom_bundle.yaml`).
- `examples/grids_and_materials/` — mechanistic `chun_oh_in` spacer grids (Karoutas 1995 AS), ATF materials, and customizable templates (`chun_oh_grid_and_atf_materials.yaml`, `materials_custom_template.yaml`, `spacer_grids_custom_template.yaml`).
- `examples/full_core/` — multi-scale and heterogeneous cores (`core_beavrs_quarter_zooming.yaml`, `core_beavrs_quarter_lumped.yaml`, `core_beavrs_quarter_pin_by_pin.yaml`, `core_beavrs_full_lumped.yaml`, `core_minicore_3x3_zooming.yaml`, `core_heterogeneous_mixed.yaml`, `core_custom_reactor_7x7.yaml`).
- `examples/transients/` — pre-CHF transients (`transient_lofa_pwr3x3.yaml`, `transient_scram_decay.yaml`, `transient_ria_kinetics.yaml`, `transient_power_ramp.yaml`, `transient_depressurization.yaml`, `transient_psbt_7t_dp.yaml`).
- `examples/benchmarks_psbt/` — OECD/NEA PSBT benchmarks (`psbt_b5_51121.yaml`, `psbt_s1_12223.yaml`).
- `examples/optimization_dakota/` — Dakota studies (`spacer_grid_study.yaml`, `dakota_spacer_opt.in`, `run_spacer_study.py`).
- `examples/multiphysics_coupling/` — multiphysics coupling (`multiphysics_coupling_demo.yaml` and OpenMC/preCICE/FMI Python demos).
- `examples/scripts/` — educational scripts (`run_pwr_3x3.py`, `run_core_multiscale.py`, `run_gui.py`, `validate_psbt.py`).

**Example File Protection:** any YAML file located inside `examples/`, or containing `case.is_example: true` (or the comment directive `# pysubchannel-example: true` in the first 15 lines, useful for database templates without a `case:` section), is treated as a **protected example**. In the GUI, **Save** automatically redirects to **Save As**, clearing the flag in the new copy by default (the user may optionally check it to create their own protected example file in any folder).

### 4.3 Working Directory and `<workdir>/<NAME>_RES/` Result Bundle (`v0.5.3`)
When running a case (`caso1.yaml`), all results are saved in `<workdir>/caso1_RES/`:
- `manifest.json` — metadata (`manifest_version`, `input_sha256`, `mode`, `is_transient`, `n_z`, `n_ch`, `n_gap`, `converged`, `kpis_preview`, `files`).
- `input_snapshot.yaml` — exact copy of the executed YAML (used to detect *Input modified* when reopening).
- `checkpoint.npz` — complete `SessionCheckpoint` (including `geom_z_nodes`), reusable in `initial_condition.source` or `transient.init_checkpoint`.
- `gui_result.json` — serialized payload for instant reloading in the GUI (plus `transient_frames.json` in transient cases and `core_drilldowns.json` in cores).
- `summary.json`, CSVs (`outlet.csv` / `assemblies.csv`, `axial_hot.csv`, `timeseries.csv`).
- Subfolders: `vtk/` (generated by default with `*_subchannels.vtu`, `*_fuel_rods.vtu`, `*_paraview.vtm`, or `*_core.vtu` — disable with `outputs.vtk: false` or `--no-vtk`), `dakota/`, `coupling/`.

### 4.4 Python API (`pysubchannel.io`)
- `sim = SimulationInput.from_file("caso.yaml")` / `load_input("caso.yaml")`
- `sim.to_yaml("copia.yaml")` / `sim.to_dict()`
- `built = sim.build()` — builds `SubchannelSession`, `FluidTable2D`, `CoreModel`/`PWRAssembly`
- `res = sim.run()` / `run_input_file("caso.yaml", workdir="...")` — runs solver, evaluates `PerformanceReport`, saves `<workdir>/<NAME>_RES/`, and returns `SimulationRunResult`
- `list_examples()` / `resolve_example_path(name)` / `is_example_file(text, path)` / `generate_template(name)` / `describe_schema(path)`
- `resolve_result_dir(case, workdir)` / `save_result_bundle(...)` / `load_result_bundle(res_dir)` / `inspect_checkpoint_compatibility(...)`

---

## 5. Universal Dakota Optimization (`dakota:` Block & Standalone `reference_case:` — `v0.5.7`)

PySubchannel supports three Dakota study formats, all sharing the same Ring 3 universal engine:
1. **Embedded `dakota:` block** (alias `optimization:`) inside any unified `SimulationInput` YAML (`bundle`, `core`, `psbt`, transient, or coupled `openmc` / `fmi` / `precice` / `serpent` / `four_way`). Note: `pysubchannel run <case.yaml>` remains a single standalone TH run; optimization is launched explicitly via `pysubchannel dakota run`, `pysubchannel-dakota`, or the top-level **Dakota** GUI tab.
2. **Standalone study YAML** pointing to `reference_case: path/to/case.yaml`.
3. **Legacy Wave 2 `base_config:` YAML** (fully backward compatible).

```yaml
dakota:
  name: bundle_mixed_opt
  pareto_selection: utopia        # utopia | topsis | knee | weighted_sum
  variables:
    - name: mass_flux
      type: stepped               # continuous | stepped | list | dict
      target: operating.mass_flux
      lower: 2600.0
      upper: 3800.0
      step: 300.0
    - name: spacer_grid_type
      type: dict                  # linked dictionary altering multiple parameters
      options:
        standard_nmv:
          spacer_grids.items.*.grid_type: nmv
          spacer_grids.items.*.k_loss: 0.70
          spacer_grids.items.*.delta_beta_mv: 0.0
          spacer_grids.items.*.vane_angle_deg: 0.0
        high_swirl_mv:
          spacer_grids.items.*.grid_type: mv
          spacer_grids.items.*.k_loss: 1.05
          spacer_grids.items.*.delta_beta_mv: 0.025
          spacer_grids.items.*.vane_angle_deg: 30.0
    - name: clad_material
      type: dict
      db_source: materials.clad   # DB shortcut (spacer_grids.templates|banks, materials.fuel|clad|rod_presets, assemblies, kinetics)
      values: [zircaloy_4, zirlo, fecral]
    - name: rod_diameter_mm
      type: continuous
      target: geometry.rod_diameter
      unit: mm
      lower: 9.0
      upper: 10.0
      derived_targets:
        - target: fuel.r_clad_outer
          expression: "0.5 * x"
          unit: mm
  responses:
    - name: min_dnbr
      metric: min_dnbr
      kind: objective
      sense: maximize             # minimize | maximize | target
    - name: delta_p_core_pa
      metric: delta_p_core_pa
      kind: objective
      sense: minimize
    - name: k_eff_error
      kind: objective
      sense: target
      metric: neutronics.k_eff
      target_value: 1.0
    - name: dnbr_per_dp
      kind: response
      expression: "min_dnbr / max(delta_p_core_pa * 1e-3, 1e-6)"
  algorithm:
    method: nsga2                 # native: nsga2|lhs|full_factorial|sweep_1d|grid_2d|list_study|scipy_opt
    dakota_method: moga           # dakota: moga|soga|pareto_set|coliny_ea|coliny_pattern_search|efficient_global|optpp_q_newton|sampling|multidim_parameter_study|list_parameter_study
    samples: 24
    population_size: 12
    seed: 42
    raw_method_lines: []
  execution:
    engine: native                # native | dakota_external | dakota_wsl
    n_workers: 1
    warm_start: true
    artifact_policy: minimal      # minimal | pareto_only | all
    resume: false
```

CLI shortcuts:
- `pysubchannel dakota pretest <case_or_study.yaml> [--probe] [--n-probe 2]`
- `pysubchannel dakota run <case_or_study.yaml> [--method ...] [--engine ...] [--samples ...] [--workers ...] [--artifact-policy ...] [--resume]`
- `pysubchannel dakota deck <case_or_study.yaml> -o dakota.in`
- `pysubchannel dakota init [bundle_linked|core|transient|openmc] -o study.yaml`
- `pysubchannel-dakota --case <study.yaml> [params.in results.out | --pretest | --generate-deck | --run-study]`

Campaign results are stored inside `<CASE>_RES/dakota/<STUDY_NAME>/` (override via `-o / --output-dir`).
