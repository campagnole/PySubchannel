# PySubchannel Input Guide (`v0.6.0`)

Single-file declarative YAML authoring reference for users and AI assistants.

---

## 1. Fast AI / CLI Authoring Workflow

```bash
# 1. Discover registered physics closures & parameter defaults
pysubchannel list-models --json
pysubchannel list-models --category void_fraction --json

# 2. Discover saved Assembly, Full Core, Coupling, and Spacer Grid presets
pysubchannel list-presets --json

# 3. Inspect live JSON Schema (with dynamic ModelRegistry enums) or banana text
pysubchannel schema --json
pysubchannel schema --section solver --json
pysubchannel schema solver.void_model

# 4. Copy a starter template from examples/templates/, edit, and validate
pysubchannel validate my_case.yaml --json

# 5. Dry-run compile (writes RUN_NAME_full_input_XXXX.yaml & builds mesh without solving)
pysubchannel run my_case.yaml --dry-run --json

# 6. Execute non-interactively and inspect compact RUN_NAME_XXXX_summary.json
pysubchannel run my_case.yaml --json
```

---

## 2. Starter Templates (`examples/templates/`)

| Template | Use Case |
| :--- | :--- |
| `standalone_assembly.yaml` | Single PWR sub-bundle or full assembly (`geometry.type: bundle`) |
| `full_reactor.yaml` | Multi-scale core / mini-core with zooming, bypass, and nozzles (`geometry.type: core`) |
| `preset_based_run.yaml` | Minimal YAML referencing `assembly_preset:` + targeted overrides |
| `coupling_openmc.yaml` | Single-file OpenMC/surrogate coupled neutronics-TH run (`coupling:` + `neutronics:`) |

---

## 3. Required vs. Optional Top-Level Blocks

| Block | Required? | Purpose |
| :--- | :--- | :--- |
| `geometry` | **Yes** (or via preset) | `type: bundle \| core \| psbt`, dimensions, lattice, nozzles, bypass |
| `operating` | **Yes** (or via preset) | `pressure_out`, `t_inlet`, flow (`mass_flux` or `total_mass_flow`), power (`q_rod_avg` or `total_power`) |
| `case` | Optional | `name`, `description`, `schema_version: 1`, `is_example` |
| `spacer_grids` | Optional | `preset`, `n_grids`, `loss_model`, `mixing_decay_model`, `items` |
| `fluid` | Optional | `coolant` (`light_water`, `heavy_water`, `custom_npz`), `source` (`auto`, `iapws`, `analytic`, `file`) |
| `fuel` | Optional | 1D cylindrical pellet + gap + cladding conduction (`fuel_material`, `clad_material`, radii) |
| `solver` | Optional | SIMPLE tolerances, relaxation, and all pluggable closure models (see `list-models`) |
| `transient` | Optional | Backward-Euler transient schedules (`t_end`, `dt`, `power_factor`, `mass_flow_factor`, `kinetics`, `decay_heat`) |
| `coupling` / `neutronics` | Optional | Multiphysics coupling (`openmc`, `serpent`, `precice`, `fmi`) |
| `limits` / `outputs` | Optional | Design limits (DNBR, peak clad/fuel T, ΔP) and export toggles (CSV, JSON, VTK) |

---

## 4. Strict SI Units & Optional Unit Strings

All internal physics uses strict SI (`float64`): `m`, `kg`, `s`, `Pa`, `K`, `W`, `J/kg`, `kg/(m^2*s)`, `W/m`, `W/m^2`.
In YAML, you may write either bare SI floats or explicit unit strings (converted in Ring 3):
- Length: `12.6 mm`, `3.66 m`, `0.0126`
- Pressure: `15.5 MPa`, `155 bar`, `15.5e6`
- Temperature: `296.0 C`, `569.15 K`, `569.15`
- Power / Linear power: `160 MW`, `24 kW/m`, `24000`
- Mass flow: `810 kg/s`

---

## 5. Preset Syntax & Override Precedence

A YAML input may reference presets via:
- `assembly_preset: <id_or_path>`
- `full_core_preset: <id_or_path>`
- `coupling_preset: <id_or_path>`
- `assembly_presets: {slot_name: <id_or_path>, ...}` (multi-assembly heterogeneous cores)

**Override Precedence (highest → lowest):**
1. Explicit keys in the run YAML file
2. Full Core Preset overrides (including `coolant_override`)
3. Coupling Preset settings
4. Assembly Preset defaults

Every `pysubchannel run` compiles the fully expanded input to `RUN_NAME_full_input_XXXX.yaml` (never overwriting prior runs), executes **strictly** from that compiled file, logs to `RUN_NAME_XXXX.log`, and writes a compact machine-readable **`RUN_NAME_XXXX_summary.json`** (on both success and failure).

---

## 6. Interactive "Banana" Discovery

Set any field value or key to `banana` (or `?`) and run `pysubchannel validate <file.yaml>` to print exact accepted options, units, bounds, and an example block.
