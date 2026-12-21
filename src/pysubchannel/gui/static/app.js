(() => {
  "use strict";

  // ==================== METADADOS DE VARIÁVEIS ====================
  const MAP_FIELDS = [
    { key: "temperature_K", label: "Temperatura do Refrigerante", unit: "K", digits: 2 },
    { key: "void_fraction", label: "Fração de Vazio (α)", unit: "-", digits: 4 },
    { key: "quality_flow", label: "Título Real (x)", unit: "-", digits: 4 },
    { key: "quality_eq", label: "Título de Equilíbrio (x_eq)", unit: "-", digits: 4 },
    { key: "mass_flux_kg_m2s", label: "Fluxo Mássico (G)", unit: "kg/(m²·s)", digits: 1 },
    { key: "axial_velocity_m_s", label: "Velocidade Axial (u)", unit: "m/s", digits: 3 },
    { key: "pressure_MPa", label: "Pressão", unit: "MPa", digits: 4 },
    { key: "pressure_drop_kPa", label: "Perda de Carga Total (ΔP acum.)", unit: "kPa", digits: 3 },
    { key: "pressure_drop_local_kPa", label: "Queda de Pressão Local (ΔP_n)", unit: "kPa", digits: 3 },
    { key: "loss_coeff_cum", label: "Coef. Perda de Carga Acum. (K_cum)", unit: "-", digits: 3 },
    { key: "loss_coeff_local", label: "Coef. Perda de Carga Local (K_n)", unit: "-", digits: 3 },
    { key: "k_grid_eff", label: "Coef. Perda de Grade Efetivo (K_grid)", unit: "-", digits: 3 },
    { key: "enthalpy_kJ_kg", label: "Entalpia (h)", unit: "kJ/kg", digits: 2 },
    { key: "density_kg_m3", label: "Densidade (ρ)", unit: "kg/m³", digits: 2 },
    { key: "linear_power_kW_m", label: "Potência Linear", unit: "kW/m", digits: 2 },
    { key: "f_delta_h", label: "Fator de Canal Quente (F_ΔH)", unit: "-", digits: 3 },
    { key: "f_q", label: "Fator de Pico de Fluxo (F_Q)", unit: "-", digits: 3 },
    { key: "htc_grid_mult", label: "Fator HTC de Grade (YHL Nu/Nu₀)", unit: "-", digits: 3 },
    { key: "f_chf_grid", label: "Fator CHF de Grade (Tong F_s)", unit: "-", digits: 3 },
    { key: "dnbr", label: "DNBR (W-3)", unit: "-", digits: 3 },
    { key: "t_clad_outer_K", label: "T Revestimento Externo", unit: "K", digits: 2, fuelOnly: true },
    { key: "t_fuel_doppler_K", label: "T Doppler Combustível (Rowlands)", unit: "K", digits: 1, fuelOnly: true },
  ];

  const AXIAL_FIELDS = [
    { key: "temperature_K", label: "Temperatura do Refrigerante [K]", unit: "K", source: "node", digits: 2 },
    { key: "void_fraction", label: "Fração de Vazio α [-]", unit: "-", source: "node", digits: 4 },
    { key: "quality_flow", label: "Título Real x [-]", unit: "-", source: "node", digits: 4 },
    { key: "quality_eq", label: "Título de Equilíbrio x_eq [-]", unit: "-", source: "node", digits: 4 },
    { key: "pressure_MPa", label: "Pressão [MPa]", unit: "MPa", source: "node", digits: 4 },
    { key: "pressure_drop_kPa", label: "Perda de Carga Total ΔP(z) [kPa]", unit: "kPa", source: "node", digits: 3 },
    { key: "pressure_drop_friction_kPa", label: "Perda de Carga Irreversível (Atrito + Grades) [kPa]", unit: "kPa", source: "node", digits: 3 },
    { key: "pressure_drop_local_kPa", label: "Queda de Pressão Local por Volume ΔP_n [kPa]", unit: "kPa", source: "cell", digits: 3 },
    { key: "loss_coeff_cum", label: "Coef. Perda de Carga Acumulado K_cum(z) [-]", unit: "-", source: "node", digits: 3 },
    { key: "loss_coeff_local", label: "Coef. Perda de Carga Local K_n (Atrito + Grade) [-]", unit: "-", source: "cell", digits: 3 },
    { key: "k_grid_eff", label: "Coef. Perda Localizada de Grade K_grid,eff [-]", unit: "-", source: "cell", digits: 3 },
    { key: "enthalpy_kJ_kg", label: "Entalpia [kJ/kg]", unit: "kJ/kg", source: "node", digits: 1 },
    { key: "mass_flux_kg_m2s", label: "Fluxo Mássico G [kg/(m²·s)]", unit: "kg/(m²·s)", source: "node", digits: 1 },
    { key: "axial_velocity_m_s", label: "Velocidade Axial u(z) [m/s]", unit: "m/s", source: "node", digits: 3 },
    { key: "density_kg_m3", label: "Densidade ρ [kg/m³]", unit: "kg/m³", source: "node", digits: 2 },
    { key: "f_delta_h", label: "Fator de Canal Quente F_ΔH(z) [-]", unit: "-", source: "node", digits: 3 },
    { key: "f_q", label: "Fator de Pico de Fluxo F_Q(z) [-]", unit: "-", source: "cell", digits: 3 },
    { key: "htc_grid_mult", label: "Fator HTC de Grade (YHL) [-]", unit: "-", source: "cell", digits: 3 },
    { key: "f_chf_grid", label: "Fator CHF de Grade (Tong F_s) [-]", unit: "-", source: "cell", digits: 3 },
    { key: "dnbr", label: "DNBR (Westinghouse W-3) [-]", unit: "-", source: "cell", digits: 3 },
    { key: "fuel_rod_axial", label: "Vareta Quente (Centro / Doppler / Sup. / Clad) [K]", unit: "K", source: "fuel", digits: 1, fuelOnly: true },
  ];

  // ==================== PALETAS CIENTÍFICAS ====================
  const COLORMAPS = {
    turbo: [
      [48, 18, 59], [70, 107, 227], [40, 188, 235], [50, 242, 152],
      [164, 252, 60], [238, 207, 58], [251, 126, 33], [208, 47, 5], [122, 4, 3],
    ],
    viridis: [
      [68, 1, 84], [72, 40, 120], [62, 74, 137], [49, 104, 142],
      [38, 130, 142], [31, 158, 137], [53, 183, 121], [109, 205, 89],
      [180, 222, 44], [253, 231, 37],
    ],
    inferno: [
      [0, 0, 4], [40, 11, 84], [101, 21, 110], [159, 42, 99],
      [212, 72, 66], [245, 125, 21], [250, 193, 39], [252, 255, 164],
    ],
    coolwarm: [
      [59, 76, 192], [112, 146, 243], [170, 199, 253], [221, 221, 221],
      [246, 184, 155], [229, 112, 87], [180, 4, 38],
    ],
  };

  function sampleColormap(name, t) {
    const stops = COLORMAPS[name] || COLORMAPS.turbo;
    const clamped = Math.max(0, Math.min(1, Number.isFinite(t) ? t : 0));
    const pos = clamped * (stops.length - 1);
    const idx = Math.min(stops.length - 2, Math.floor(pos));
    const frac = pos - idx;
    const a = stops[idx];
    const b = stops[idx + 1];
    const r = Math.round(a[0] + frac * (b[0] - a[0]));
    const g = Math.round(a[1] + frac * (b[1] - a[1]));
    const bl = Math.round(a[2] + frac * (b[2] - a[2]));
    return { r, g, b: bl, css: `rgb(${r},${g},${bl})` };
  }

  function luminance(r, g, b) {
    return 0.299 * r + 0.587 * g + 0.114 * b;
  }

  // ==================== ESTADO DA APLICAÇÃO ====================
  const appState = {
    presets: [],
    guideTubeArrangements: [],
    spacerGridPresets: [],
    optimizationVariables: [],
    dakotaAvailable: false,
    optJobId: null,
    optEventSource: null,
    optRecords: [],
    optBest: null,
    optPareto: null,
    optMethod: "nsga2",
    optObjectives: [],
    optParetoOnly: false,
    optHitGeometry: null,
    guideTubeSet: new Set(),
    pinMapHover: null,
    coolpropAvailable: false,
    pyamgAvailable: false,
    masterMode: "subchannel", // "subchannel" | "core" | "coupling"
    lastPresetByMaster: { subchannel: null, core: null },
    resultByMaster: { subchannel: null, core: null },
    simRunning: false,
    simJobId: null,
    simEventSource: null,
    consoleLogs: [],
    consoleFilter: "all",
    consoleWarnCount: 0,
    consoleErrCount: 0,
    consoleHistory: [],
    result: null,
    activeView: "map2d",
    transientEnabled: false,
    transientPresets: [],
    transientRecords: [],
    transientFramesCache: {},
    transientPlayTimer: null,
    transientFrameIdx: 0,
    zIndex: 0,
    selectedChannel: 0,
    selectedRod: 0,
    mapField: "temperature_K",
    mapCmap: "turbo",
    mapGlobalScale: true,
    axialField: "temperature_K",
    axialShowExtrema: true,
    playTimer: null,
    mapHitGeometry: null,
    axialHitGeometry: null,
    radialHitGeometry: null,
    coreSelectedAssembly: null,
    coreDrilldown: null,
    coreHitCells: [],
    coreMapField: "t_out_max_K",
    coreDrillField: "t_out_c",
    yamlPresets: [],
    databases: null,
    activeAdvTab: "materials",
    defaultHeteroTypesYaml: "",
    defaultHeteroMapSpec: "",
    yamlCurrentFilename: "caso.yaml",
    yamlLoadedOnce: false,
    // Estado unificado v0.5.3 (Arquivo / Pasta de Trabalho / NOME_RES / IC)
    caseMode: "bundle",
    workdir: "",
    activeFile: null,
    activeFilename: null,
    activeStem: null,
    activeIsExample: false,
    activeResultDir: null,
    recentFiles: [],
    resultsInWorkdir: [],
    examplesByTheme: [],
    selectedExampleTheme: "all",
    yamlText: "",
    isDirty: false,
    resultStatus: "none", // "none" | "loaded" | "saved" | "stale"
    icEnabled: false,
    icSource: "",
    icAllowAxialInterpolation: true,
    icResetTime: false,
    unmappedBlocks: [],
    patchTimer: null,
    suppressPatch: false,
    fsModalResolve: null,
    fsModalState: { currentDir: "", parentDir: null, filter: "yaml", mode: "open_file", selectedPath: null },
  };

  const HETERO_TYPE_COLORS = [
    { r: 59, g: 130, b: 246, css: "#3b82f6" },  // 0: default (azul)
    { r: 16, g: 185, b: 129, css: "#10b981" },  // 1: esmeralda
    { r: 245, g: 158, b: 11, css: "#f59e0b" },  // 2: âmbar
    { r: 239, g: 68, b: 68, css: "#ef4444" },   // 3: vermelho (anômalo)
    { r: 139, g: 92, b: 246, css: "#8b5cf6" },  // 4: violeta
    { r: 6, g: 182, b: 212, css: "#06b6d4" },   // 5: ciano
    { r: 236, g: 72, b: 153, css: "#ec4899" },  // 6: rosa
    { r: 132, g: 204, b: 22, css: "#84cc16" },  // 7: lima
  ];

  // ==================== REFERÊNCIAS DOM ====================
  const $ = (id) => document.getElementById(id);

  const form = $("sim-form");
  const presetSelect = { value: "case" };
  const presetDesc = { textContent: "" };
  const runBtn = $("run-btn");
  const stopBtn = $("stop-btn");
  const runSpinner = $("run-spinner");
  const runBtnLabel = $("run-btn-label");
  const statusLine = $("status-line");
  const simProgressWrap = $("sim-progress-wrap");
  const simProgressFill = $("sim-progress-fill");
  const masterTabs = Array.from(document.querySelectorAll("#master-nav .master-tab"));
  const sidebarFooter = $("sidebar-footer");
  const sidebarCouplingNote = $("sidebar-coupling-note");
  const kpiStrip = $("kpi-strip");
  const vizToolbar = $("viz-toolbar");
  const consoleOutput = $("console-output");
  const consoleStatusPill = $("console-status-pill");
  const consoleIterMeta = $("console-iter-meta");
  const consoleStopBtn = $("console-stop-btn");
  const consoleLiveDot = $("console-live-dot");
  const consoleWarnBadge = $("console-warn-badge");
  const consoleAutoscrollChk = $("console-autoscroll");
  const consoleConvCanvas = $("console-conv-canvas");
  const pyamgInlineWarn = $("pyamg-inline-warn");
  const errorBanner = $("error-banner");
  const benchmarkBanner = $("benchmark-banner");
  const viewSelect = $("view-select");
  const pills = Array.from(document.querySelectorAll(".view-pills .pill"));
  const exportVtkBtn = $("export-vtk-btn");
  const vtkLinks = $("vtk-links");
  const emptyState = $("empty-state");

  const mapFieldSel = $("map-field");
  const mapCmapSel = $("map-cmap");
  const zSlider = $("z-slider");
  const zReadout = $("z-readout");
  const zPlayBtn = $("z-play-btn");
  const mapGlobalScaleChk = $("map-global-scale");
  const mapCanvas = $("map2d-canvas");
  const mapTooltip = $("map2d-tooltip");
  const inspectorBody = $("inspector-body");

  const axialFieldSel = $("axial-field");
  const axialChannelSel = $("axial-channel");
  const axialExtremaChk = $("axial-show-extrema");
  const axialCanvas = $("axial-canvas");
  const axialTooltip = $("axial-tooltip");

  const radialRodSel = $("radial-rod");
  const radialZSlider = $("radial-z-slider");
  const radialZReadout = $("radial-z-readout");
  const radialUnavailable = $("radial-unavailable");
  const radialContent = $("radial-content");
  const radialCanvas = $("radial-canvas");
  const radialTooltip = $("radial-tooltip");
  const radialMetrics = $("radial-metrics");

  const conservationSummary = $("conservation-summary");
  const performanceSummary = $("performance-summary");
  const outletTbody = $("outlet-tbody");
  const tableCount = $("table-count");

  const optMethodSel = $("opt-method");
  const optDakotaMethodSel = $("opt-dakota-method");
  const optParetoSel = $("opt-pareto-selection");
  const optSamplesInp = $("opt-samples");
  const optWorkersInp = $("opt-workers");
  const optObjsList = $("opt-objs-list");
  const optAddObjBtn = $("opt-add-obj-btn");
  const optVarsList = $("opt-vars-list");
  const optAddVarBtn = $("opt-add-var-btn");
  const optRunBtn = $("opt-run-btn");
  const optCancelBtn = $("opt-cancel-btn");
  const optExportBtn = $("opt-export-btn");
  const optExportLinks = $("opt-export-links");
  const optProgressFill = $("opt-progress-fill");
  const optStatusBadge = $("opt-status-badge");
  const optParetoBanner = $("opt-pareto-banner");
  const optParetoOnlyChk = $("opt-pareto-only");
  const optBestBadge = $("opt-best-badge");
  const optCanvas = $("opt-canvas");
  const optTooltip = $("opt-tooltip");
  const optTbody = $("opt-tbody");

  const gtArrangementSel = $("guide_tube_arrangement");
  const gtDiameterInput = $("guide_tube_diameter_mm");
  const pinMapSymmetrySel = $("pin-map-symmetry");
  const pinMapSummary = $("pin-map-summary");
  const pinMapClearBtn = $("pin-map-clear-btn");
  const pinMapCanvas = $("pin-map-canvas");
  const pinMapHoverEl = $("pin-map-hover");

  const coreHeteroEnabledChk = $("core_heterogeneous_enabled");
  const coreHeteroFields = $("core-hetero-fields");
  const coreHeteroTypesArea = $("core_assembly_types_yaml");
  const coreHeteroMapArea = $("core_assembly_type_map_spec");
  const coreHeteroSampleBtn = $("core-hetero-load-sample-btn");

  const yamlPresetSelect = null;
  const yamlLoadPresetBtn = null;
  const yamlFileInput = null;
  const yamlUploadBtn = null;
  const yamlFromGuiBtn = null;
  const yamlDownloadBtn = null;
  const yamlValidateBtn = $("yaml-validate-btn");
  const yamlRunBtn = $("yaml-run-btn");
  const yamlEditor = $("yaml-editor");
  const yamlFilenameBadge = $("yaml-filename-badge");
  const yamlMetaBadge = $("yaml-meta-badge");
  const yamlDiagPill = $("yaml-diag-pill");
  const yamlDiagOutput = $("yaml-diag-output");

  // ==================== INICIALIZAÇÃO (v0.5.3 — SEM AUTO-RUN) ====================
  async function init() {
    try {
      const resp = await fetch("/api/bootstrap");
      const data = await resp.json();
      appState.databases = data.databases || null;
      appState.defaultHeteroTypesYaml = data.default_heterogeneous_types_yaml || "";
      appState.defaultHeteroMapSpec = data.default_heterogeneous_map_spec || "";
      appState.guideTubeArrangements = data.guide_tube_arrangements || [];
      appState.spacerGridPresets = data.spacer_grid_presets || [];
      appState.examplesByTheme = data.examples_by_theme || [];
      appState.optimizationVariables = data.optimization_variables || [];
      appState.dakotaAvailable = Boolean(data.dakota_available);
      appState.coolpropAvailable = Boolean(data.coolprop_available);
      appState.pyamgAvailable = Boolean(data.pyamg_available);
      appState.resultsInWorkdir = data.results_in_workdir || [];
      applyWorkspaceState(data.workspace || {});
      $("app-version").textContent = `v${data.version || "0.5.3"}`;

      populateDatabaseControls();

      const pyamgOpt = $("core_linear_solver")
        ? $("core_linear_solver").querySelector('option[value="pcg_pyamg"]')
        : null;
      if (pyamgOpt && !appState.pyamgAvailable) {
        pyamgOpt.textContent = "PCG + AMG (pyamg não instalado)";
        pyamgOpt.disabled = true;
      }

      if (optMethodSel) {
        const dakOpt = optMethodSel.querySelector('option[value="dakota_external"]');
        if (dakOpt && !appState.dakotaAvailable) {
          dakOpt.textContent = "Dakota (binário externo — não encontrado no PATH)";
          dakOpt.disabled = true;
        }
      }
      initOptimizationObjectivesUI();
      initOptimizationVariablesUI();

      const iapwsOpt = $("fluid_source").querySelector('option[value="iapws"]');
      if (!appState.coolpropAvailable && iapwsOpt) {
        iapwsOpt.textContent = "IAPWS-IF97 (CoolProp indisponível)";
        iapwsOpt.disabled = true;
      }

      gtArrangementSel.innerHTML = "";
      for (const arr of appState.guideTubeArrangements) {
        const opt = document.createElement("option");
        opt.value = arr.id;
        opt.textContent = arr.name;
        gtArrangementSel.appendChild(opt);
      }

      const gridPresetSel = $("spacer_grid_preset");
      if (gridPresetSel) {
        gridPresetSel.innerHTML = "";
        for (const gp of appState.spacerGridPresets) {
          const opt = document.createElement("option");
          opt.value = gp.id;
          opt.textContent = gp.name;
          gridPresetSel.appendChild(opt);
        }
      }

      bindEvents();
      bindProjectEventsV053();
      initTransientUI();
      updateProjectBarUI();
      renderWelcomePanel();
      setMasterMode("subchannel");
      emptyState.classList.remove("hidden");
      statusLine.textContent = "Abra um arquivo .yaml, explore os Exemplos ou crie um Novo Caso.";
    } catch (err) {
      showError(`Erro ao inicializar a interface: ${err.message}`);
    }
  }

  function applyPreset(presetId) {
    const preset = appState.presets.find((p) => p.id === presetId);
    if (!preset) return;
    presetSelect.value = preset.id;
    presetDesc.textContent = preset.description;

    const d = preset.defaults;
    const numericIds = [
      "n_rods", "n_z", "pitch_mm", "rod_diameter_mm", "wall_distance_mm", "height_m",
      "k_grid_mid", "pressure_mpa", "mass_flux", "t_inlet_c", "q_rod_kw_m",
      "hot_rod_factor", "radial_peaking_factor", "total_power_kw", "beta_mixing", "max_outer_iter",
      "relax_axial_flow", "relax_crossflow", "relax_pressure", "h_gap",
      "n_fuel_rings", "n_clad_rings",
      "core_total_power_mw", "core_total_flow_kg_s", "core_bypass_flow_fraction",
      "lower_nozzle_k", "upper_nozzle_k", "spider_k_seated", "spider_blockage_seated",
    ];
    for (const id of numericIds) {
      const el = $(id);
      if (el && d[id] !== undefined && d[id] !== null) {
        el.value = String(d[id]);
      }
    }

    const coreTextIds = [
      "core_symmetry", "core_fidelity", "core_boundary_mode", "core_inlet_bc_mode",
      "core_linear_solver", "core_radial_profile", "core_zoom_assemblies",
      "inlet_blockage_spec", "outlet_blockage_spec", "spider_insertion_spec",
    ];
    for (const id of coreTextIds) {
      const el = $(id);
      if (el && d[id] !== undefined && d[id] !== null) {
        el.value = String(d[id]);
      }
    }
    if ($("core_bypass_enabled") && d.core_bypass_enabled !== undefined) {
      $("core_bypass_enabled").checked = Boolean(d.core_bypass_enabled);
    }
    if (coreHeteroEnabledChk) {
      coreHeteroEnabledChk.checked = Boolean(d.core_heterogeneous_enabled);
    }
    if (coreHeteroTypesArea) {
      coreHeteroTypesArea.value = d.core_assembly_types_yaml || "";
    }
    if (coreHeteroMapArea) {
      coreHeteroMapArea.value = d.core_assembly_type_map_spec || "";
    }
    updateHeterogeneousControls();

    $("axial_profile").value = d.axial_profile || "sine";
    if ($("boundary_condition")) $("boundary_condition").value = d.boundary_condition || "wall";
    if ($("radial_profile")) $("radial_profile").value = d.radial_profile || "uniform";
    if ($("spacer_grid_preset")) $("spacer_grid_preset").value = d.spacer_grid_preset || "legacy_mid";
    if ($("grid_loss_model")) $("grid_loss_model").value = d.grid_loss_model || "direct";
    if ($("vane_pattern")) $("vane_pattern").value = d.vane_pattern || "checkerboard_swirl";
    if ($("vane_crossflow_mode")) $("vane_crossflow_mode").value = d.vane_crossflow_mode || "momentum";
    if ($("decay_superposition")) $("decay_superposition").value = d.decay_superposition || "max";
    $("fluid_source").value = appState.coolpropAvailable ? (d.fluid_source || "iapws") : "analytic";
    $("two_phase").value = d.two_phase ? "true" : "false";
    $("void_model").value = d.void_model || "chexal_lellouche";
    $("subcooled_boiling").checked = Boolean(d.subcooled_boiling);
    $("solve_fuel").checked = Boolean(d.solve_fuel);

    // Opções avançadas: materiais, grade detalhada (Anexo A) e fechamentos bifásicos
    if ($("fuel_material")) $("fuel_material").value = d.fuel_material || "uo2_95td";
    if ($("clad_material")) $("clad_material").value = d.clad_material || "zircaloy_4";
    if ($("fuel_porosity")) {
      $("fuel_porosity").value =
        d.fuel_porosity !== undefined && d.fuel_porosity !== null ? String(d.fuel_porosity) : "";
    }
    if ($("materials_db_path")) $("materials_db_path").value = d.materials_db_path || "";
    if ($("grids_db_path")) $("grids_db_path").value = d.grids_db_path || "";

    const advGridSelectIds = [
      "grid_template", "grid_strap_shape", "grid_spring_shape", "grid_dimple_shape",
      "grid_vane_drag_type", "grid_chun_oh_form_mode", "grid_mixing_decay_model",
    ];
    for (const id of advGridSelectIds) {
      const el = $(id);
      if (el) el.value = d[id] ? String(d[id]) : "";
    }
    const advGridNumIds = [
      "grid_strap_thickness_mm", "grid_strap_height_mm", "grid_eps_strap", "grid_eps_spring",
      "grid_eps_dimple", "grid_eps_weld_up", "grid_eps_weld_down", "grid_eps_vane",
      "grid_vane_angle_deg", "grid_decay_length_mix_dh", "grid_decay_length_vane_dh",
      "grid_vane_decay_near_weight", "grid_decay_length_vane_near_dh",
    ];
    for (const id of advGridNumIds) {
      const el = $(id);
      if (el) {
        el.value = d[id] !== undefined && d[id] !== null ? String(d[id]) : "";
      }
    }
    if ($("subcooled_boiling_model")) {
      $("subcooled_boiling_model").value = d.subcooled_boiling_model || "bowring";
    }
    if ($("two_phase_mixing_model")) {
      $("two_phase_mixing_model").value = d.two_phase_mixing_model || "beus";
    }
    if ($("beus_theta_m")) {
      $("beus_theta_m").value = String(d.beus_theta_m !== undefined ? d.beus_theta_m : 5.0);
    }
    if ($("void_drift_model")) {
      $("void_drift_model").value = d.void_drift_model || "none";
    }
    if ($("void_drift_km")) {
      $("void_drift_km").value = String(d.void_drift_km !== undefined ? d.void_drift_km : 1.4);
    }
    if ($("chf_model")) {
      $("chf_model").value = d.chf_model || "epri";
    }
    renderMaterialAuditCard();
    renderGridAuditCard();
    updateAdvancedOverrideBadge();

    gtArrangementSel.value = d.guide_tube_arrangement || "none";
    gtDiameterInput.value =
      d.guide_tube_diameter_mm !== undefined && d.guide_tube_diameter_mm !== null
        ? String(d.guide_tube_diameter_mm)
        : "";
    setGuideTubeSetFromList(d.guide_tube_positions || [], parseInt($("n_rods").value, 10) || 3);

    updateFormVisibility(preset.mode);
    updateBoundaryConditionControls();
    updateRadialProfileControls(true);
    updatePyamgWarning();
    renderPinMapEditor();
    const mKey = preset.mode === "core" ? "core" : "subchannel";
    appState.lastPresetByMaster[mKey] = preset.id;
  }

  function updatePyamgWarning() {
    if (!pyamgInlineWarn) return;
    const sel = $("core_linear_solver");
    const isAmg = Boolean(sel && sel.value === "pcg_pyamg" && appState.masterMode === "core");
    pyamgInlineWarn.classList.toggle("hidden", !isAmg);
  }

  function updateHeterogeneousControls() {
    if (!coreHeteroFields || !coreHeteroEnabledChk) return;
    coreHeteroFields.classList.toggle("hidden", !coreHeteroEnabledChk.checked);
  }

  function loadHeterogeneousSampleIntoSidebar() {
    if (!coreHeteroEnabledChk || !coreHeteroTypesArea || !coreHeteroMapArea) return;
    coreHeteroEnabledChk.checked = true;
    coreHeteroTypesArea.value = appState.defaultHeteroTypesYaml || "";
    const curPreset = presetSelect.value || "";
    if (curPreset === "core_heterogeneous_mixed" || curPreset === "core_minicore_3x3_zooming") {
      coreHeteroMapArea.value = appState.defaultHeteroMapSpec || "";
    } else if (curPreset === "core_nuscale") {
      coreHeteroMapArea.value = "3,3: anomalo_deformado; 2,3: lta_fino_ifm; 3,2: lta_fino_ifm; 3,4: lta_fino_ifm; 4,3: lta_fino_ifm";
    } else if (curPreset === "core_custom_reactor") {
      coreHeteroMapArea.value = "2,2: anomalo_deformado; 1,2: lta_fino_ifm; 2,1: lta_fino_ifm; 2,3: lta_fino_ifm; 3,2: lta_fino_ifm";
    } else {
      coreHeteroMapArea.value = "7,8: anomalo_deformado; 7,9: lta_fino_ifm; 8,8: lta_fino_ifm";
    }
    updateHeterogeneousControls();
  }

  function populatePresetsForMaster(masterMode) {
    const filtered = appState.presets.filter((p) =>
      masterMode === "core" ? p.mode === "core" : p.mode !== "core"
    );
    presetSelect.innerHTML = "";
    for (const p of filtered) {
      const opt = document.createElement("option");
      opt.value = p.id;
      opt.textContent = p.name;
      presetSelect.appendChild(opt);
    }
    const saved = appState.lastPresetByMaster[masterMode];
    const target =
      filtered.find((p) => p.id === saved) || filtered[0] || null;
    if (target) {
      applyPreset(target.id);
    }
  }

  function setMasterMode(masterMode) {
    stopAxialPlay();
    appState.masterMode = masterMode;
    masterTabs.forEach((btn) => {
      const isAct = btn.dataset.master === masterMode;
      btn.classList.toggle("active", isAct);
      btn.setAttribute("aria-selected", isAct ? "true" : "false");
    });

    const isCoupling = masterMode === "coupling";
    if (form) form.classList.toggle("hidden", isCoupling);
    if (sidebarFooter) sidebarFooter.classList.toggle("hidden", isCoupling);
    if (sidebarCouplingNote) sidebarCouplingNote.classList.toggle("hidden", !isCoupling);
    if (kpiStrip) kpiStrip.classList.toggle("hidden", isCoupling);
    if (vizToolbar) vizToolbar.classList.toggle("hidden", isCoupling);

    if (isCoupling) {
      if (benchmarkBanner) benchmarkBanner.classList.add("hidden");
      showError("");
      emptyState.classList.add("hidden");
      ["map2d", "core", "axial", "radial", "data", "opt", "yaml", "console"].forEach((id) => {
        const el = $(`view-${id}`);
        if (el) el.classList.add("hidden");
      });
      const vCoup = $("view-coupling");
      if (vCoup) vCoup.classList.remove("hidden");
      initCouplingStudio();
      loadCouplingStatus();
      return;
    }

    const vCoup = $("view-coupling");
    if (vCoup) vCoup.classList.add("hidden");

    // Atualiza visibilidade de controles de feixe/núcleo conforme o modo do caso atual
    updateFormVisibility(masterMode === "core" ? "core" : (appState.caseMode === "core" ? "bundle" : appState.caseMode));

    pills.forEach((btn) => {
      const scope = btn.dataset.masterScope || "both";
      const visible = scope === "both" || scope === masterMode;
      btn.classList.toggle("hidden", !visible);
    });
    Array.from(viewSelect.options).forEach((opt) => {
      const scope = opt.dataset.masterScope || "both";
      const visible = scope === "both" || scope === masterMode;
      opt.hidden = !visible;
      opt.disabled = !visible;
    });

    // Restaura último resultado deste módulo (mantendo Subcanal e Reator Completo independentes)
    const savedRes = appState.resultByMaster[masterMode] || null;
    appState.result = savedRes;
    exportVtkBtn.disabled = !(savedRes && savedRes.meta && savedRes.meta.can_export_vtk);

    if (appState.simRunning) {
      setActiveView("console");
      return;
    }

    if (savedRes) {
      onSimulationComplete(savedRes, {
        keepConsoleIfActive: appState.activeView === "console",
        keepYamlIfActive: appState.activeView === "yaml",
      });
    } else {
      resetKpiDisplay();
      if (benchmarkBanner) benchmarkBanner.classList.add("hidden");
      const defaultView = masterMode === "core" ? "core" : "map2d";
      if (appState.activeView === "console" || appState.activeView === "yaml") {
        setActiveView(appState.activeView);
      } else {
        setActiveView(defaultView);
      }
    }
  }

  function resetKpiDisplay() {
    $("kpi-conv").textContent = "—";
    $("kpi-conv-sub").textContent = "Aguardando execução";
    $("kpi-tout").textContent = "—";
    $("kpi-tout-sub").textContent = "Refrigerante";
    $("kpi-void").textContent = "—";
    $("kpi-void-sub").textContent = "α ∈ [0, 1]";
    $("kpi-dnbr").textContent = "—";
    $("kpi-dnbr").className = "kpi-value";
    $("kpi-dnbr-sub").textContent = "Margem CHF";
    if ($("kpi-fdh")) {
      $("kpi-fdh").textContent = "—";
      $("kpi-fdh").className = "kpi-value";
      $("kpi-fdh-sub").textContent = "F_Q & subcanal";
    }
    $("kpi-fuel").textContent = "—";
    $("kpi-fuel-sub").textContent = "Condução 1D";
    $("kpi-cons").textContent = "—";
    $("kpi-cons").className = "kpi-value";
    $("kpi-cons-sub").textContent = "Massa & Energia";
  }

  // ==================== CONTORNO LATERAL E PERFIL RADIAL ====================
  function updateBoundaryConditionControls() {
    const bcSel = $("boundary_condition");
    const wdInp = $("wall_distance_mm");
    if (!bcSel || !wdInp) return;
    const isSym = bcSel.value === "symmetry";
    const isBundle = appState.caseMode === "bundle";
    if (isSym) {
      const p = parseFloat($("pitch_mm").value);
      if (Number.isFinite(p) && p > 0) {
        wdInp.value = (0.5 * p).toFixed(2);
      }
      wdInp.disabled = true;
    } else {
      wdInp.disabled = !isBundle;
    }
  }

  function formatPowerMatrix(mat) {
    return mat.map((row) => row.map((v) => Number(v).toFixed(3)).join(", ")).join("\n");
  }

  function generateCosineMatrix(nRods, peakTarget) {
    const c = 0.5 * (nRods - 1);
    const rMax = 0.5 * nRods;
    const evalMat = (gamma) => {
      const mat = [];
      let sum = 0;
      let count = 0;
      for (let ry = 0; ry < nRods; ry++) {
        const row = [];
        const uy = (ry - c) / rMax;
        for (let rx = 0; rx < nRods; rx++) {
          const ux = (rx - c) / rMax;
          const isGt = appState.guideTubeSet.has(gtKey(ry, rx));
          const val = isGt ? 0.0 : Math.cos(gamma * ux) * Math.cos(gamma * uy);
          row.push(val);
          if (!isGt) {
            sum += val;
            count += 1;
          }
        }
        mat.push(row);
      }
      const mean = count > 0 ? sum / count : 1.0;
      let peak = 0;
      for (let ry = 0; ry < nRods; ry++) {
        for (let rx = 0; rx < nRods; rx++) {
          if (mean > 0) mat[ry][rx] /= mean;
          if (mat[ry][rx] > peak) peak = mat[ry][rx];
        }
      }
      return { mat, peak };
    };
    if (nRods <= 1 || peakTarget <= 1.0) return evalMat(0).mat;
    const gHi = 0.99 * 0.5 * Math.PI;
    const hiRes = evalMat(gHi);
    if (peakTarget >= hiRes.peak) return hiRes.mat;
    let lo = 0;
    let hi = gHi;
    for (let it = 0; it < 40; it++) {
      const mid = 0.5 * (lo + hi);
      if (evalMat(mid).peak < peakTarget) lo = mid;
      else hi = mid;
    }
    return evalMat(0.5 * (lo + hi)).mat;
  }

  function fillCustomPowerMatrix(mode) {
    const ta = $("radial_power_matrix");
    if (!ta) return;
    const nRods = getEditorNRods();
    const shapeEl = $("custom-power-shape");
    if (shapeEl) shapeEl.textContent = `${nRods}×${nRods}`;
    let mat;
    if (mode === "cosine") {
      const pk = parseFloat($("radial_peaking_factor").value) || 1.3;
      mat = generateCosineMatrix(nRods, pk);
    } else {
      mat = Array.from({ length: nRods }, (_, ry) =>
        Array.from({ length: nRods }, (_, rx) =>
          appState.guideTubeSet.has(gtKey(ry, rx)) ? 0.0 : 1.0
        )
      );
    }
    ta.value = formatPowerMatrix(mat);
  }

  function parseCustomPowerMatrix(nRods) {
    const ta = $("radial_power_matrix");
    if (!ta) return null;
    const lines = ta.value
      .split(/\r?\n/)
      .map((ln) => ln.trim())
      .filter((ln) => ln.length > 0);
    if (lines.length !== nRods) {
      throw new Error(
        `Matriz radial personalizada deve ter ${nRods} linhas (recebido ${lines.length}).`
      );
    }
    const mat = [];
    for (let ry = 0; ry < nRods; ry++) {
      const tokens = lines[ry].split(/[\s,;]+/).filter((t) => t.length > 0);
      if (tokens.length !== nRods) {
        throw new Error(
          `Linha ${ry + 1} da matriz radial deve ter ${nRods} valores (recebido ${tokens.length}).`
        );
      }
      const row = tokens.map((tok) => {
        const v = parseFloat(tok);
        if (!Number.isFinite(v) || v < 0) {
          throw new Error(`Valor inválido na matriz radial (linha ${ry + 1}): '${tok}'.`);
        }
        return v;
      });
      mat.push(row);
    }
    return mat;
  }

  function updateRadialProfileControls(resetMatrixIfMismatch = false) {
    const rpSel = $("radial_profile");
    if (!rpSel) return;
    const isBundle = appState.caseMode === "bundle";
    const rp = rpSel.value;

    const hotField = $("hot-rod-factor-field");
    const cosField = $("radial-peaking-field");
    const custEditor = $("custom-power-editor");
    if (hotField) hotField.classList.toggle("hidden", !isBundle || rp !== "uniform");
    if (cosField) cosField.classList.toggle("hidden", !isBundle || rp !== "cosine");
    if (custEditor) custEditor.classList.toggle("hidden", !isBundle || rp !== "custom");

    const nRods = getEditorNRods();
    const shapeEl = $("custom-power-shape");
    if (shapeEl) shapeEl.textContent = `${nRods}×${nRods}`;
    if (rp === "custom" && resetMatrixIfMismatch) {
      try {
        parseCustomPowerMatrix(nRods);
      } catch (_) {
        fillCustomPowerMatrix("uniform");
      }
    }
  }

  // ==================== EDITOR INTERATIVO DE TUBOS GUIAS ====================
  function gtKey(ry, rx) {
    return `${ry},${rx}`;
  }

  function getEditorNRods() {
    const raw = parseInt($("n_rods").value, 10);
    if (!Number.isFinite(raw)) return 3;
    return Math.max(1, Math.min(20, raw));
  }

  function setGuideTubeSetFromList(positions, nRods) {
    appState.guideTubeSet.clear();
    if (!Array.isArray(positions)) return;
    for (const pair of positions) {
      if (!Array.isArray(pair) || pair.length !== 2) continue;
      const ry = parseInt(pair[0], 10);
      const rx = parseInt(pair[1], 10);
      if (ry >= 0 && ry < nRods && rx >= 0 && rx < nRods) {
        appState.guideTubeSet.add(gtKey(ry, rx));
      }
    }
  }

  function getGuideTubeListSorted() {
    const nRods = getEditorNRods();
    const out = [];
    for (const k of appState.guideTubeSet) {
      const [ryStr, rxStr] = k.split(",");
      const ry = parseInt(ryStr, 10);
      const rx = parseInt(rxStr, 10);
      if (ry >= 0 && ry < nRods && rx >= 0 && rx < nRods) {
        out.push([ry, rx]);
      }
    }
    out.sort((a, b) => (a[0] !== b[0] ? a[0] - b[0] : a[1] - b[1]));
    return out;
  }

  function computeStandardGuideTubes(arrId, nRods) {
    if (arrId === "none") return [];
    if (arrId === "center") {
      if (nRods % 2 === 1) {
        const c = Math.floor(nRods / 2);
        return [[c, c]];
      }
      const c = Math.floor(nRods / 2);
      return [
        [c - 1, c - 1],
        [c - 1, c],
        [c, c - 1],
        [c, c],
      ];
    }
    const found = appState.guideTubeArrangements.find((a) => a.id === arrId);
    if (found && Array.isArray(found.positions)) {
      return found.positions;
    }
    return [];
  }

  function applyGuideTubeArrangementChange() {
    const arrId = gtArrangementSel.value;
    if (arrId === "custom") {
      renderPinMapEditor();
      return;
    }
    const meta = appState.guideTubeArrangements.find((a) => a.id === arrId);
    if (meta && meta.n_rods) {
      $("n_rods").value = String(meta.n_rods);
    }
    if (meta && meta.default_diameter_mm) {
      gtDiameterInput.value = String(meta.default_diameter_mm);
    } else if (arrId === "none") {
      gtDiameterInput.value = "";
    }
    // Ajusta pitch/diâmetro de vareta se necessário para manter folga física ao escolher 16x16 KWU
    if (arrId === "kwu_16x16" && parseFloat($("pitch_mm").value) <= 13.7) {
      $("pitch_mm").value = "14.3";
      $("rod_diameter_mm").value = "10.75";
      $("wall_distance_mm").value = "7.15";
    } else if (arrId === "westinghouse_17x17" && parseFloat($("pitch_mm").value) <= 12.24) {
      $("pitch_mm").value = "12.6";
      $("rod_diameter_mm").value = "9.5";
      $("wall_distance_mm").value = "6.3";
    } else if (arrId === "westinghouse_16x16" && parseFloat($("pitch_mm").value) <= 12.01) {
      $("pitch_mm").value = "12.32";
      $("rod_diameter_mm").value = "9.5";
      $("wall_distance_mm").value = "6.16";
    }

    const nRods = getEditorNRods();
    const pos = computeStandardGuideTubes(arrId, nRods);
    setGuideTubeSetFromList(pos, nRods);
    renderPinMapEditor();
  }

  function handleNRodsChange() {
    const nRods = getEditorNRods();
    const arrId = gtArrangementSel.value;
    const meta = appState.guideTubeArrangements.find((a) => a.id === arrId);

    if (arrId === "center") {
      setGuideTubeSetFromList(computeStandardGuideTubes("center", nRods), nRods);
    } else if (meta && meta.n_rods && meta.n_rods !== nRods) {
      gtArrangementSel.value = "custom";
      setGuideTubeSetFromList(getGuideTubeListSorted(), nRods);
    } else {
      setGuideTubeSetFromList(getGuideTubeListSorted(), nRods);
    }
    renderPinMapEditor();
  }

  function symmetricCoords(ry, rx, nRods, mode) {
    const pts = [[ry, rx]];
    if (mode === "4x" || mode === "8x") {
      const mry = nRods - 1 - ry;
      const mrx = nRods - 1 - rx;
      pts.push([ry, mrx], [mry, rx], [mry, mrx]);
    }
    if (mode === "8x") {
      const mry = nRods - 1 - ry;
      const mrx = nRods - 1 - rx;
      pts.push([rx, ry], [rx, mry], [mrx, ry], [mrx, mry]);
    }
    const seen = new Set();
    const uniq = [];
    for (const [y, x] of pts) {
      const k = gtKey(y, x);
      if (!seen.has(k)) {
        seen.add(k);
        uniq.push([y, x]);
      }
    }
    return uniq;
  }

  function pinCellFromEvent(ev) {
    const rect = pinMapCanvas.getBoundingClientRect();
    const nRods = getEditorNRods();
    const pad = 6;
    const size = Math.max(10, Math.min(rect.width, rect.height) - 2 * pad);
    const ox = (rect.width - size) * 0.5;
    const oy = (rect.height - size) * 0.5;
    const mx = ev.clientX - rect.left;
    const my = ev.clientY - rect.top;
    if (mx < ox || mx > ox + size || my < oy || my > oy + size) return null;

    const rx = Math.min(nRods - 1, Math.max(0, Math.floor(((mx - ox) / size) * nRods)));
    // y=0 na base (mesma convenção do mapa 2D)
    const rowFromTop = Math.min(nRods - 1, Math.max(0, Math.floor(((my - oy) / size) * nRods)));
    const ry = nRods - 1 - rowFromTop;
    return { ry, rx };
  }

  function renderPinMapEditor() {
    if (!pinMapCanvas) return;
    const nRods = getEditorNRods();
    const nTot = nRods * nRods;
    const nGt = getGuideTubeListSorted().length;
    const nFuel = nTot - nGt;
    pinMapSummary.textContent = `${nFuel} varetas · ${nGt} tubos (${nRods}×${nRods})`;

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const cssSize = Math.max(160, Math.min(288, Math.floor(pinMapCanvas.clientWidth || 276)));
    if (pinMapCanvas.width !== Math.floor(cssSize * dpr) || pinMapCanvas.height !== Math.floor(cssSize * dpr)) {
      pinMapCanvas.width = Math.floor(cssSize * dpr);
      pinMapCanvas.height = Math.floor(cssSize * dpr);
    }
    const ctx = pinMapCanvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cssSize, cssSize);

    const pad = 6;
    const size = cssSize - 2 * pad;
    const cell = size / nRods;

    // Fundo da grade
    ctx.fillStyle = "#f8fafc";
    ctx.fillRect(pad, pad, size, size);
    ctx.strokeStyle = "#cbd5e1";
    ctx.lineWidth = 1;
    ctx.strokeRect(pad, pad, size, size);

    const rFuel = Math.max(2.2, cell * 0.34);
    const rGt = Math.max(2.6, cell * 0.41);

    for (let ry = 0; ry < nRods; ry++) {
      for (let rx = 0; rx < nRods; rx++) {
        const cx = pad + (rx + 0.5) * cell;
        const cy = pad + (nRods - 1 - ry + 0.5) * cell;
        const isGt = appState.guideTubeSet.has(gtKey(ry, rx));
        const isHover =
          appState.pinMapHover &&
          appState.pinMapHover.ry === ry &&
          appState.pinMapHover.rx === rx;

        if (isHover) {
          ctx.fillStyle = "rgba(29, 78, 216, 0.14)";
          ctx.fillRect(pad + rx * cell, pad + (nRods - 1 - ry) * cell, cell, cell);
        }

        if (isGt) {
          ctx.beginPath();
          ctx.arc(cx, cy, rGt, 0, Math.PI * 2);
          ctx.fillStyle = "#e0f2fe";
          ctx.fill();
          ctx.strokeStyle = "#0284c7";
          ctx.lineWidth = Math.max(1.2, cell * 0.11);
          ctx.stroke();
        } else {
          ctx.beginPath();
          ctx.arc(cx, cy, rFuel, 0, Math.PI * 2);
          ctx.fillStyle = "#475569";
          ctx.fill();
          ctx.strokeStyle = "#1e293b";
          ctx.lineWidth = 0.8;
          ctx.stroke();
        }
      }
    }
  }

  function updateFormVisibility(mode) {
    const isBundle = mode === "bundle";
    const isS1 = mode === "psbt_s1";
    const isB5 = mode === "psbt_b5";
    const isCore = mode === "core";

    document.querySelectorAll("[data-bundle-only]").forEach((el) => {
      el.classList.toggle("hidden", !isBundle);
      el.querySelectorAll("input, select").forEach((inp) => {
        inp.disabled = !isBundle;
      });
    });

    document.querySelectorAll("[data-core-only]").forEach((el) => {
      el.classList.toggle("hidden", !isCore);
      el.querySelectorAll("input, select, textarea, button").forEach((inp) => {
        inp.disabled = !isCore;
      });
    });

    document.querySelectorAll("[data-psbt-power]").forEach((el) => {
      el.classList.toggle("hidden", !(isS1 || isB5));
      el.querySelectorAll("input").forEach((inp) => {
        inp.disabled = !(isS1 || isB5);
      });
    });

    const mfEl = $("mass_flux");
    if (mfEl && mfEl.closest(".field")) {
      mfEl.closest(".field").classList.toggle("hidden", isCore);
    }

    const fuelRow = $("solve-fuel-row");
    const fuelChk = $("solve_fuel");
    fuelRow.classList.toggle("hidden", isS1);
    fuelChk.disabled = isS1;
    if (isS1) fuelChk.checked = false;

    updateTwoPhaseControls();
    updateBoundaryConditionControls();
    updateRadialProfileControls(true);
  }

  function updateTwoPhaseControls() {
    const isTwoPhase = $("two_phase").value === "true";
    $("void_model").disabled = !isTwoPhase;
    $("subcooled_boiling").disabled = !isTwoPhase;
    if ($("subcooled_boiling_model")) $("subcooled_boiling_model").disabled = !isTwoPhase;
    if ($("two_phase_mixing_model")) $("two_phase_mixing_model").disabled = !isTwoPhase;
    if ($("void_drift_model")) $("void_drift_model").disabled = !isTwoPhase;
  }

  // ==================== MENU DE OPÇÕES AVANÇADAS & BANCOS YAML ====================
  function populateDatabaseControls() {
    const db = appState.databases;
    if (!db) return;

    const fuelSel = $("fuel_material");
    const cladSel = $("clad_material");
    const tplSel = $("grid_template");
    const mats = Array.isArray(db.materials) ? db.materials : [];

    if (fuelSel) {
      fuelSel.innerHTML = "";
      const fuels = mats.filter((m) => m.category === "fuel");
      const others = mats.filter((m) => m.category !== "fuel");
      const ogFuel = document.createElement("optgroup");
      ogFuel.label = "Combustíveis Nucleares (materials.yaml)";
      for (const m of fuels) {
        const opt = document.createElement("option");
        opt.value = m.name;
        opt.textContent = `${m.display_name} — k(600K)=${m.k_600} W/(m·K)`;
        ogFuel.appendChild(opt);
      }
      fuelSel.appendChild(ogFuel);
      if (others.length > 0) {
        const ogOther = document.createElement("optgroup");
        ogOther.label = "Outros Sólidos (Experimental)";
        for (const m of others) {
          const opt = document.createElement("option");
          opt.value = m.name;
          opt.textContent = `${m.display_name} [${m.category}]`;
          ogOther.appendChild(opt);
        }
        fuelSel.appendChild(ogOther);
      }
      fuelSel.value = "uo2_95td";
    }

    if (cladSel) {
      cladSel.innerHTML = "";
      const clads = mats.filter((m) => m.category === "cladding" || m.category === "structural");
      const ogClad = document.createElement("optgroup");
      ogClad.label = "Revestimentos & Estruturais (materials.yaml)";
      for (const m of clads) {
        const opt = document.createElement("option");
        opt.value = m.name;
        opt.textContent = `${m.display_name} — k(600K)=${m.k_600} W/(m·K)`;
        ogClad.appendChild(opt);
      }
      cladSel.appendChild(ogClad);
      cladSel.value = "zircaloy_4";
    }

    if (tplSel) {
      tplSel.innerHTML = "";
      const defOpt = document.createElement("option");
      defOpt.value = "";
      defOpt.textContent = "(Padrão do banco selecionado)";
      tplSel.appendChild(defOpt);
      for (const tpl of db.grid_templates || []) {
        const opt = document.createElement("option");
        opt.value = tpl.name;
        const tsMm = tpl.fields && tpl.fields.strap_thickness_mm ? ` · t=${tpl.fields.strap_thickness_mm} mm` : "";
        opt.textContent = `${tpl.name}${tsMm}`;
        opt.title = tpl.description || "";
        tplSel.appendChild(opt);
      }
    }

    renderMaterialAuditCard();
    renderGridAuditCard();
  }

  function setAdvancedTab(tabName) {
    appState.activeAdvTab = tabName;
    document.querySelectorAll(".adv-tab").forEach((btn) => {
      const act = btn.dataset.advTab === tabName;
      btn.classList.toggle("active", act);
      btn.setAttribute("aria-selected", act ? "true" : "false");
    });
    document.querySelectorAll(".adv-pane").forEach((pane) => {
      pane.classList.toggle("hidden", pane.dataset.advPane !== tabName);
    });
  }

  function renderMaterialAuditCard() {
    const card = $("material-audit-card");
    const db = appState.databases;
    const fuelKey = $("fuel_material") ? $("fuel_material").value : "uo2_95td";
    const cladKey = $("clad_material") ? $("clad_material").value : "zircaloy_4";
    const mats = db && Array.isArray(db.materials) ? db.materials : [];
    const fm = mats.find((m) => m.name === fuelKey);
    const cm = mats.find((m) => m.name === cladKey);

    const solveLbl = $("solve-fuel-label");
    if (solveLbl) {
      const fTxt = fm ? fm.display_name : fuelKey;
      const cTxt = cm ? cm.display_name : cladKey;
      solveLbl.textContent = `Condução radial 1D (${fTxt} + ${cTxt})`;
    }

    if (!card) return;
    if (!fm && !cm) {
      card.innerHTML = "Materiais customizados serão carregados do arquivo <code>materials_db</code>.";
      return;
    }
    const parts = [];
    if (fm) {
      const porTxt = fm.porosity !== null && fm.porosity !== undefined ? ` · p=${fm.porosity}` : "";
      parts.push(
        `<div><strong>Comb.:</strong> ${escapeHtmlText(fm.display_name)} ` +
          `(<code>${escapeHtmlText(fm.law)}</code>${porTxt})<br>` +
          `k(600K)=<strong>${fm.k_600}</strong> · k(1200K)=<strong>${fm.k_1200}</strong> W/(m·K) · ` +
          `α=${Number(fm.alpha_linear).toExponential(1)} K⁻¹</div>`
      );
    }
    if (cm) {
      parts.push(
        `<div style="margin-top:4px;"><strong>Revest.:</strong> ${escapeHtmlText(cm.display_name)} ` +
          `(<code>${escapeHtmlText(cm.law)}</code>)<br>` +
          `k(600K)=<strong>${cm.k_600}</strong> · k(1200K)=<strong>${cm.k_1200}</strong> W/(m·K) · ` +
          `α=${Number(cm.alpha_linear).toExponential(1)} K⁻¹</div>`
      );
    }
    if (fm && fm.citation) {
      parts.push(`<div style="margin-top:4px;font-size:10px;opacity:0.85;">Fonte: ${escapeHtmlText(fm.citation)}</div>`);
    }
    card.innerHTML = parts.join("");
  }

  function renderGridAuditCard() {
    const card = $("grid-audit-card");
    const db = appState.databases;
    if (!card || !db) return;
    const drag = db.drag_coefficients || {};
    const tplName = $("grid_template") ? $("grid_template").value : "";
    const tpl = (db.grid_templates || []).find((t) => t.name === tplName);
    const f = tpl && tpl.fields ? tpl.fields : {};

    const strapSh = ($("grid_strap_shape") && $("grid_strap_shape").value) || f.strap_shape || "straight";
    const springSh = ($("grid_spring_shape") && $("grid_spring_shape").value) || f.spring_shape || "horizontal";
    const dimpleSh = ($("grid_dimple_shape") && $("grid_dimple_shape").value) || f.dimple_shape || "horizontal";
    const vaneKey = ($("grid_vane_drag_type") && $("grid_vane_drag_type").value) || f.vane_drag_type || "as_chun_oh_1998";

    const cdStrap = drag.strap ? drag.strap[strapSh] : "—";
    const cdSpring = drag.spring ? drag.spring[springSh] : "—";
    const cdDimple = drag.dimple ? drag.dimple[dimpleSh] : "—";
    const cdVane = drag.mixing_vane ? drag.mixing_vane[vaneKey] : "—";
    const cdWUp = drag.weld ? drag.weld.upstream : "—";
    const cdWDn = drag.weld ? drag.weld.downstream : "—";

    const tplLine = tpl
      ? `<div><strong>Template:</strong> <code>${escapeHtmlText(tpl.name)}</code> — ${escapeHtmlText(tpl.description)}</div>`
      : `<div><strong>Tabela A.1 (Santos 2012, p. 179) — Arrasto C<sub>d</sub> ativo:</strong></div>`;
    card.innerHTML =
      tplLine +
      `<div style="margin-top:3px;">Tira (<code>${escapeHtmlText(strapSh)}</code>)=<strong>${cdStrap}</strong> · ` +
      `Mola (<code>${escapeHtmlText(springSh)}</code>)=<strong>${cdSpring}</strong> · ` +
      `Apoio (<code>${escapeHtmlText(dimpleSh)}</code>)=<strong>${cdDimple}</strong></div>` +
      `<div>Soldas mont/jus=<strong>${cdWUp}/${cdWDn}</strong> · ` +
      `Aleta (<code>${escapeHtmlText(vaneKey)}</code>)=<strong>${cdVane}</strong></div>`;
  }

  function fillGridFieldsFromTemplate() {
    const db = appState.databases;
    const tplName = $("grid_template") ? $("grid_template").value : "";
    if (!db || !tplName) return;
    const tpl = (db.grid_templates || []).find((t) => t.name === tplName);
    if (!tpl || !tpl.fields) return;
    const f = tpl.fields;
    if (f.loss_model && $("grid_loss_model")) {
      $("grid_loss_model").value = f.loss_model;
    }
    const mapPairs = [
      ["grid_strap_thickness_mm", f.strap_thickness_mm],
      ["grid_strap_height_mm", f.strap_height_mm],
      ["grid_strap_shape", f.strap_shape],
      ["grid_spring_shape", f.spring_shape],
      ["grid_dimple_shape", f.dimple_shape],
      ["grid_eps_strap", f.eps_strap],
      ["grid_eps_spring", f.eps_spring],
      ["grid_eps_dimple", f.eps_dimple],
      ["grid_eps_weld_up", f.eps_weld_up],
      ["grid_eps_weld_down", f.eps_weld_down],
      ["grid_eps_vane", f.eps_vane],
      ["grid_vane_angle_deg", f.vane_angle_deg],
      ["grid_vane_drag_type", f.vane_drag_type],
      ["grid_chun_oh_form_mode", f.chun_oh_form_mode],
      ["grid_mixing_decay_model", f.mixing_decay_model],
      ["grid_decay_length_mix_dh", f.decay_length_mix_dh],
      ["grid_decay_length_vane_dh", f.decay_length_vane_dh],
      ["grid_vane_decay_near_weight", f.vane_decay_near_weight],
      ["grid_decay_length_vane_near_dh", f.decay_length_vane_near_dh],
    ];
    for (const [id, val] of mapPairs) {
      const el = $(id);
      if (el && val !== undefined && val !== null) {
        el.value = String(val);
      }
    }
    renderGridAuditCard();
    updateAdvancedOverrideBadge();
  }

  function resetAdvancedOptions() {
    if ($("fuel_material")) $("fuel_material").value = "uo2_95td";
    if ($("clad_material")) $("clad_material").value = "zircaloy_4";
    if ($("fuel_porosity")) $("fuel_porosity").value = "";
    if ($("materials_db_path")) $("materials_db_path").value = "";
    if ($("grids_db_path")) $("grids_db_path").value = "";
    if ($("h_gap")) $("h_gap").value = "10000";
    if ($("n_fuel_rings")) $("n_fuel_rings").value = "10";
    if ($("n_clad_rings")) $("n_clad_rings").value = "3";

    const clearIds = [
      "grid_template", "grid_strap_thickness_mm", "grid_strap_height_mm",
      "grid_strap_shape", "grid_spring_shape", "grid_dimple_shape",
      "grid_eps_strap", "grid_eps_spring", "grid_eps_dimple",
      "grid_eps_weld_up", "grid_eps_weld_down", "grid_eps_vane",
      "grid_vane_angle_deg", "grid_vane_drag_type", "grid_chun_oh_form_mode",
      "grid_mixing_decay_model", "grid_decay_length_mix_dh", "grid_decay_length_vane_dh",
      "grid_vane_decay_near_weight", "grid_decay_length_vane_near_dh",
    ];
    for (const id of clearIds) {
      const el = $(id);
      if (el) el.value = "";
    }
    if ($("subcooled_boiling_model")) $("subcooled_boiling_model").value = "bowring";
    if ($("two_phase_mixing_model")) $("two_phase_mixing_model").value = "beus";
    if ($("beus_theta_m")) $("beus_theta_m").value = "5.0";
    if ($("void_drift_model")) $("void_drift_model").value = "none";
    if ($("void_drift_km")) $("void_drift_km").value = "1.4";
    if ($("chf_model")) $("chf_model").value = "epri";
    if ($("beta_mixing")) $("beta_mixing").value = "0.01";
    if ($("max_outer_iter")) $("max_outer_iter").value = "250";
    if ($("relax_axial_flow")) $("relax_axial_flow").value = "0.6";
    if ($("relax_crossflow")) $("relax_crossflow").value = "0.4";
    if ($("relax_pressure")) $("relax_pressure").value = "0.4";

    renderMaterialAuditCard();
    renderGridAuditCard();
    updateAdvancedOverrideBadge();
  }

  function updateAdvancedOverrideBadge() {
    const badge = $("adv-override-badge");
    if (!badge) return;
    let count = 0;
    if ($("fuel_material") && $("fuel_material").value !== "uo2_95td") count += 1;
    if ($("clad_material") && $("clad_material").value !== "zircaloy_4") count += 1;
    if ($("fuel_porosity") && $("fuel_porosity").value.trim() !== "") count += 1;
    if ($("materials_db_path") && $("materials_db_path").value.trim() !== "") count += 1;
    if ($("grids_db_path") && $("grids_db_path").value.trim() !== "") count += 1;
    const gridWatchIds = [
      "grid_template", "grid_strap_thickness_mm", "grid_strap_height_mm",
      "grid_strap_shape", "grid_spring_shape", "grid_dimple_shape",
      "grid_eps_strap", "grid_eps_spring", "grid_eps_dimple",
      "grid_eps_weld_up", "grid_eps_weld_down", "grid_eps_vane",
      "grid_vane_angle_deg", "grid_vane_drag_type", "grid_chun_oh_form_mode",
      "grid_mixing_decay_model", "grid_decay_length_mix_dh", "grid_decay_length_vane_dh",
      "grid_vane_decay_near_weight", "grid_decay_length_vane_near_dh",
    ];
    for (const id of gridWatchIds) {
      const el = $(id);
      if (el && el.value.trim() !== "") count += 1;
    }
    if ($("subcooled_boiling_model") && $("subcooled_boiling_model").value !== "bowring") count += 1;
    if ($("two_phase_mixing_model") && $("two_phase_mixing_model").value !== "beus") count += 1;
    if ($("void_drift_model") && $("void_drift_model").value !== "none") count += 1;
    if ($("chf_model") && $("chf_model").value !== "epri") count += 1;

    if (count > 0) {
      badge.textContent = `${count} ativo${count > 1 ? "s" : ""}`;
      badge.classList.add("has-overrides");
    } else {
      badge.textContent = "padrão";
      badge.classList.remove("has-overrides");
    }
  }

  async function openTemplateInYamlStudio(presetId) {
    setActiveView("yaml");
    if (yamlPresetSelect) {
      yamlPresetSelect.value = presetId;
    }
    await loadYamlPreset(presetId);
  }

  function bindEvents() {
    // v0.5.3: sem dropdown de preset hardcoded; arquivos são carregados via Open/Examples
    $("two_phase").addEventListener("change", updateTwoPhaseControls);
    if ($("boundary_condition")) {
      $("boundary_condition").addEventListener("change", updateBoundaryConditionControls);
    }
    if ($("radial_profile")) {
      $("radial_profile").addEventListener("change", () => updateRadialProfileControls(true));
    }
    if ($("custom-power-uniform-btn")) {
      $("custom-power-uniform-btn").addEventListener("click", () => fillCustomPowerMatrix("uniform"));
    }
    if ($("custom-power-cosine-btn")) {
      $("custom-power-cosine-btn").addEventListener("click", () => fillCustomPowerMatrix("cosine"));
    }
    if ($("custom-power-norm-btn")) {
      $("custom-power-norm-btn").addEventListener("click", () => {
        try {
          const nRods = getEditorNRods();
          const mat = parseCustomPowerMatrix(nRods);
          let sum = 0;
          let count = 0;
          for (let ry = 0; ry < nRods; ry++) {
            for (let rx = 0; rx < nRods; rx++) {
              if (appState.guideTubeSet.has(gtKey(ry, rx))) {
                mat[ry][rx] = 0.0;
              } else {
                sum += mat[ry][rx];
                count += 1;
              }
            }
          }
          const mean = count > 0 ? sum / count : 1.0;
          if (mean > 0) {
            for (let ry = 0; ry < nRods; ry++) {
              for (let rx = 0; rx < nRods; rx++) mat[ry][rx] /= mean;
            }
          }
          $("radial_power_matrix").value = formatPowerMatrix(mat);
          showError("");
        } catch (err) {
          showError(err.message);
        }
      });
    }
    gtArrangementSel.addEventListener("change", applyGuideTubeArrangementChange);
    $("n_rods").addEventListener("change", () => {
      handleNRodsChange();
      updateRadialProfileControls(true);
    });
    $("n_rods").addEventListener("input", () => {
      handleNRodsChange();
      updateRadialProfileControls(true);
    });

    pinMapClearBtn.addEventListener("click", () => {
      appState.guideTubeSet.clear();
      gtArrangementSel.value = "none";
      renderPinMapEditor();
    });

    pinMapCanvas.addEventListener("mousemove", (ev) => {
      const cell = pinCellFromEvent(ev);
      appState.pinMapHover = cell;
      if (cell) {
        const isGt = appState.guideTubeSet.has(gtKey(cell.ry, cell.rx));
        pinMapHoverEl.textContent = `(${cell.ry}, ${cell.rx}) · ${isGt ? "Tubo Guia" : "Vareta"}`;
      } else {
        pinMapHoverEl.textContent = "Clique para alternar";
      }
      renderPinMapEditor();
    });

    pinMapCanvas.addEventListener("mouseleave", () => {
      appState.pinMapHover = null;
      pinMapHoverEl.textContent = "Clique para alternar";
      renderPinMapEditor();
    });

    pinMapCanvas.addEventListener("click", (ev) => {
      const cell = pinCellFromEvent(ev);
      if (!cell) return;
      const nRods = getEditorNRods();
      const sym = pinMapSymmetrySel.value || "1x";
      const currentlyGt = appState.guideTubeSet.has(gtKey(cell.ry, cell.rx));
      const targets = symmetricCoords(cell.ry, cell.rx, nRods, sym);
      for (const [ry, rx] of targets) {
        const k = gtKey(ry, rx);
        if (currentlyGt) appState.guideTubeSet.delete(k);
        else appState.guideTubeSet.add(k);
      }
      gtArrangementSel.value = appState.guideTubeSet.size > 0 ? "custom" : "none";
      renderPinMapEditor();
    });

    // Sincroniza wall_distance quando usuário altera pitch em modo livre (ou simetria P/2)
    $("pitch_mm").addEventListener("change", () => {
      const p = parseFloat($("pitch_mm").value);
      const wd = parseFloat($("wall_distance_mm").value);
      const rd = parseFloat($("rod_diameter_mm").value);
      if ($("boundary_condition") && $("boundary_condition").value === "symmetry") {
        if (Number.isFinite(p) && p > 0) $("wall_distance_mm").value = (0.5 * p).toFixed(2);
        return;
      }
      if (Number.isFinite(p) && Number.isFinite(rd) && wd <= 0.5 * rd) {
        $("wall_distance_mm").value = (0.5 * p).toFixed(2);
      }
    });

    form.addEventListener("submit", async (ev) => {
      ev.preventDefault();
      await runSimulation();
    });

    if (stopBtn) stopBtn.addEventListener("click", stopSimulation);
    if (consoleStopBtn) consoleStopBtn.addEventListener("click", stopSimulation);

    masterTabs.forEach((btn) => {
      btn.addEventListener("click", () => setMasterMode(btn.dataset.master));
    });

    const coreSolverSel = $("core_linear_solver");
    if (coreSolverSel) {
      coreSolverSel.addEventListener("change", updatePyamgWarning);
    }
    if (coreHeteroEnabledChk) {
      coreHeteroEnabledChk.addEventListener("change", updateHeterogeneousControls);
    }
    if (coreHeteroSampleBtn) {
      coreHeteroSampleBtn.addEventListener("click", loadHeterogeneousSampleIntoSidebar);
    }

    // Menu de Opções Avançadas (abas, auditoria de bancos YAML e templates)
    document.querySelectorAll(".adv-tab").forEach((btn) => {
      btn.addEventListener("click", () => setAdvancedTab(btn.dataset.advTab || "materials"));
    });
    const advPanel = $("advanced-options-panel");
    if (advPanel) {
      advPanel.addEventListener("change", () => {
        renderMaterialAuditCard();
        renderGridAuditCard();
        updateAdvancedOverrideBadge();
      });
      advPanel.addEventListener("input", updateAdvancedOverrideBadge);
    }
    if ($("grid-fill-template-btn")) {
      $("grid-fill-template-btn").addEventListener("click", fillGridFieldsFromTemplate);
    }
    if ($("adv-reset-btn")) {
      $("adv-reset-btn").addEventListener("click", resetAdvancedOptions);
    }
    if ($("open-materials-template-btn")) {
      $("open-materials-template-btn").addEventListener("click", () =>
        openTemplateInYamlStudio("db:materials_db")
      );
    }
    if ($("open-grids-template-btn")) {
      $("open-grids-template-btn").addEventListener("click", () =>
        openTemplateInYamlStudio("db:grids_db")
      );
    }
    if ($("adv-open-yaml-tpl-btn")) {
      $("adv-open-yaml-tpl-btn").addEventListener("click", () =>
        openTemplateInYamlStudio("grids_and_materials/grade_anexo_a_materiais_atf")
      );
    }

    // Controles do Studio Arquivo YAML & Validador Banana
    if (yamlLoadPresetBtn && yamlPresetSelect) {
      yamlLoadPresetBtn.addEventListener("click", () => {
        if (yamlPresetSelect.value) loadYamlPreset(yamlPresetSelect.value);
      });
    }
    if (yamlUploadBtn && yamlFileInput) {
      yamlUploadBtn.addEventListener("click", () => yamlFileInput.click());
      yamlFileInput.addEventListener("change", handleYamlFileUpload);
    }
    if (yamlDownloadBtn) yamlDownloadBtn.addEventListener("click", downloadYamlFile);
    if (yamlValidateBtn) yamlValidateBtn.addEventListener("click", validateYamlInEditor);
    if (yamlRunBtn) yamlRunBtn.addEventListener("click", runYamlSimulation);
    if (yamlEditor) yamlEditor.addEventListener("input", updateYamlMetaBadge);

    // Controles do Console / Terminal
    document.querySelectorAll("[data-log-filter]").forEach((btn) => {
      btn.addEventListener("click", () => {
        appState.consoleFilter = btn.dataset.logFilter || "all";
        document.querySelectorAll("[data-log-filter]").forEach((b) => {
          b.classList.toggle("active", b === btn);
        });
        renderConsoleLogs();
      });
    });
    const clearBtn = $("console-clear-btn");
    if (clearBtn) {
      clearBtn.addEventListener("click", () => {
        appState.consoleLogs = [];
        appState.consoleWarnCount = 0;
        appState.consoleErrCount = 0;
        updateConsoleBadge();
        renderConsoleLogs();
      });
    }
    const copyBtn = $("console-copy-btn");
    if (copyBtn) {
      copyBtn.addEventListener("click", async () => {
        const text = appState.consoleLogs
          .map((l) => `[${l.ts}] [${l.level.toUpperCase()}] ${l.message}`)
          .join("\n");
        try {
          await navigator.clipboard.writeText(text);
          copyBtn.textContent = "Copiado ✓";
          window.setTimeout(() => {
            copyBtn.textContent = "Copiar";
          }, 1200);
        } catch {
          copyBtn.textContent = "Indisponível";
        }
      });
    }

    // Menu de seleção de visualização (select + pills sincronizados)
    viewSelect.addEventListener("change", () => setActiveView(viewSelect.value));
    pills.forEach((btn) => {
      btn.addEventListener("click", () => setActiveView(btn.dataset.view));
    });

    // Controles do Mapa 2D
    mapFieldSel.addEventListener("change", () => {
      appState.mapField = mapFieldSel.value;
      renderActiveView();
    });
    mapCmapSel.addEventListener("change", () => {
      appState.mapCmap = mapCmapSel.value;
      renderActiveView();
    });
    mapGlobalScaleChk.addEventListener("change", () => {
      appState.mapGlobalScale = mapGlobalScaleChk.checked;
      renderActiveView();
    });
    zSlider.addEventListener("input", () => {
      setAxialIndex(parseInt(zSlider.value, 10));
    });
    zPlayBtn.addEventListener("click", toggleAxialPlay);

    // Controles dos Perfis Axiais
    axialFieldSel.addEventListener("change", () => {
      appState.axialField = axialFieldSel.value;
      renderActiveView();
    });
    axialChannelSel.addEventListener("change", () => {
      appState.selectedChannel = parseInt(axialChannelSel.value, 10);
      renderActiveView();
    });
    axialExtremaChk.addEventListener("change", () => {
      appState.axialShowExtrema = axialExtremaChk.checked;
      renderActiveView();
    });

    // Controles do Perfil Radial
    radialRodSel.addEventListener("change", () => {
      appState.selectedRod = parseInt(radialRodSel.value, 10);
      renderActiveView();
    });
    radialZSlider.addEventListener("input", () => {
      setAxialIndex(parseInt(radialZSlider.value, 10));
    });

    // Exportação VTK
    exportVtkBtn.addEventListener("click", exportVtk);

    // Aba Otimização & Dakota
    if (optAddObjBtn) optAddObjBtn.addEventListener("click", () => addOptimizationObjRow());
    if (optAddVarBtn) optAddVarBtn.addEventListener("click", () => addOptimizationVarRow());
    if (optRunBtn) optRunBtn.addEventListener("click", startOptimizationStudy);
    if (optCancelBtn) optCancelBtn.addEventListener("click", cancelOptimizationStudy);
    if (optExportBtn) optExportBtn.addEventListener("click", exportDakotaDeckFromGui);
    if (optParetoOnlyChk) {
      optParetoOnlyChk.addEventListener("change", () => {
        appState.optParetoOnly = optParetoOnlyChk.checked;
        renderOptTable();
      });
    }
    if (optCanvas) {
      optCanvas.addEventListener("mousemove", handleOptMouseMove);
      optCanvas.addEventListener("mouseleave", () => optTooltip && optTooltip.classList.add("hidden"));
    }

    // Interações nos canvases
    mapCanvas.addEventListener("mousemove", handleMapMouseMove);
    mapCanvas.addEventListener("mouseleave", () => mapTooltip.classList.add("hidden"));
    mapCanvas.addEventListener("click", handleMapClick);

    const coreMapSel = $("core-map-field");
    if (coreMapSel) {
      coreMapSel.addEventListener("change", () => {
        appState.coreMapField = coreMapSel.value;
        renderCoreView();
      });
    }
    const coreDrillSel = $("core-drill-field");
    if (coreDrillSel) {
      coreDrillSel.addEventListener("change", () => {
        appState.coreDrillField = coreDrillSel.value;
        renderCoreDrilldown();
      });
    }
    const coreCanvas = $("core-map-canvas");
    if (coreCanvas) {
      coreCanvas.addEventListener("click", handleCoreMapClick);
      coreCanvas.addEventListener("mousemove", handleCoreMapMouseMove);
      coreCanvas.addEventListener("mouseleave", () => {
        const tt = $("core-map-tooltip");
        if (tt) tt.classList.add("hidden");
      });
    }

    axialCanvas.addEventListener("mousemove", handleAxialMouseMove);
    axialCanvas.addEventListener("mouseleave", () => axialTooltip.classList.add("hidden"));

    radialCanvas.addEventListener("mousemove", handleRadialMouseMove);
    radialCanvas.addEventListener("mouseleave", () => radialTooltip.classList.add("hidden"));

    window.addEventListener("resize", () => {
      if (appState.activeView === "console") {
        renderConsoleConvergenceChart();
      } else if (appState.result) {
        renderActiveView();
      }
    });
  }

  function setActiveView(viewId) {
    stopAxialPlay();
    appState.activeView = viewId;
    if (viewSelect.querySelector(`option[value="${viewId}"]`)) {
      viewSelect.value = viewId;
    }
    pills.forEach((p) => p.classList.toggle("active", p.dataset.view === viewId));

    ["map2d", "core", "axial", "radial", "timeseries", "data", "opt", "yaml", "console"].forEach((id) => {
      const el = $(`view-${id}`);
      if (!el) return;
      if (id === "opt" || id === "console" || id === "yaml" || id === "timeseries") {
        el.classList.toggle("hidden", viewId !== id);
      } else {
        el.classList.toggle("hidden", !appState.result || id !== viewId);
      }
    });

    if (viewId === "timeseries") {
      emptyState.classList.add("hidden");
      renderTimeSeriesCharts();
      return;
    }

    if (viewId === "opt") {
      emptyState.classList.add("hidden");
      requestAnimationFrame(() => renderOptChart());
      return;
    }
    if (viewId === "yaml") {
      emptyState.classList.add("hidden");
      if (yamlEditor && yamlEditor.value !== appState.yamlText && !appState.isDirty) {
        yamlEditor.value = appState.yamlText || "";
      }
      updateYamlMetaBadge();
      return;
    }
    if (viewId === "console") {
      emptyState.classList.add("hidden");
      requestAnimationFrame(() => renderConsoleConvergenceChart());
      return;
    }

    if (appState.result) {
      emptyState.classList.add("hidden");
      requestAnimationFrame(() => renderActiveView());
    } else {
      emptyState.classList.remove("hidden");
    }
  }

  function setAxialIndex(idx) {
    if (!appState.result) return;
    const maxIdx = appState.result.meta.n_z - 1;
    const clamped = Math.max(0, Math.min(maxIdx, idx));
    appState.zIndex = clamped;
    zSlider.value = String(clamped);
    radialZSlider.value = String(clamped);
    const zVal = appState.result.geometry.z_mid[clamped];
    const txt = `z = ${zVal.toFixed(3)} m (#${clamped + 1}/${maxIdx + 1})`;
    zReadout.textContent = txt;
    radialZReadout.textContent = txt;
    renderActiveView();
  }

  function toggleAxialPlay() {
    if (appState.playTimer) {
      stopAxialPlay();
      return;
    }
    if (!appState.result) return;
    zPlayBtn.textContent = "⏸";
    appState.playTimer = window.setInterval(() => {
      const next = (appState.zIndex + 1) % appState.result.meta.n_z;
      setAxialIndex(next);
    }, 180);
  }

  function stopAxialPlay() {
    if (appState.playTimer) {
      window.clearInterval(appState.playTimer);
      appState.playTimer = null;
      zPlayBtn.textContent = "▶";
    }
  }

  function showError(msg) {
    if (!msg) {
      errorBanner.classList.add("hidden");
      errorBanner.textContent = "";
      return;
    }
    errorBanner.textContent = msg;
    errorBanner.classList.remove("hidden");
  }

  function _optFloat(id) {
    const el = $(id);
    if (!el) return null;
    const raw = el.value.trim();
    if (raw === "") return null;
    const v = parseFloat(raw);
    return Number.isFinite(v) ? v : null;
  }

  function _optStr(id) {
    const el = $(id);
    return el ? el.value.trim() : "";
  }

  // ==================== EXECUÇÃO DA SIMULAÇÃO ====================
  function collectFormPayload() {
    const mode = appState.caseMode || (appState.masterMode === "core" ? "core" : "bundle");
    const payload = {
      mode,
      case_name: $("case_name") ? $("case_name").value.trim() : "",
      case_description: $("case_description") ? $("case_description").value : "",
      ic_enabled: Boolean(appState.icEnabled && appState.icSource),
      ic_source: appState.icSource || "",
      ic_allow_axial_interpolation: $("ic_allow_axial_interpolation") ? $("ic_allow_axial_interpolation").checked : true,
      ic_reset_time: $("ic_reset_time") ? $("ic_reset_time").checked : false,
      n_z: parseInt($("n_z").value, 10),
      pressure_mpa: parseFloat($("pressure_mpa").value),
      mass_flux: parseFloat($("mass_flux").value),
      t_inlet_c: parseFloat($("t_inlet_c").value),
      fluid_source: $("fluid_source").value,
      two_phase: $("two_phase").value === "true",
      void_model: $("void_model").value,
      subcooled_boiling: $("subcooled_boiling").checked,
      subcooled_boiling_model: _optStr("subcooled_boiling_model") || "bowring",
      two_phase_mixing_model: _optStr("two_phase_mixing_model") || "beus",
      beus_theta_m: _optFloat("beus_theta_m") ?? 5.0,
      void_drift_model: _optStr("void_drift_model") || "none",
      void_drift_km: _optFloat("void_drift_km") ?? 1.4,
      chf_model: _optStr("chf_model") || "epri",
      solve_fuel: $("solve_fuel").checked,
      fuel_material: _optStr("fuel_material") || "uo2_95td",
      clad_material: _optStr("clad_material") || "zircaloy_4",
      fuel_porosity: _optFloat("fuel_porosity"),
      materials_db_path: _optStr("materials_db_path"),
      beta_mixing: parseFloat($("beta_mixing").value),
      max_outer_iter: parseInt($("max_outer_iter").value, 10),
      relax_axial_flow: parseFloat($("relax_axial_flow").value),
      relax_crossflow: parseFloat($("relax_crossflow").value),
      relax_pressure: parseFloat($("relax_pressure").value),
      h_gap: parseFloat($("h_gap").value),
      n_fuel_rings: parseInt($("n_fuel_rings").value, 10),
      n_clad_rings: parseInt($("n_clad_rings").value, 10),
      grid_loss_model: $("grid_loss_model") ? $("grid_loss_model").value : "direct",
      vane_pattern: $("vane_pattern") ? $("vane_pattern").value : "checkerboard_swirl",
      vane_crossflow_mode: $("vane_crossflow_mode") ? $("vane_crossflow_mode").value : "momentum",
      decay_superposition: $("decay_superposition") ? $("decay_superposition").value : "max",
      grid_template: _optStr("grid_template"),
      grid_strap_thickness_mm: _optFloat("grid_strap_thickness_mm"),
      grid_strap_height_mm: _optFloat("grid_strap_height_mm"),
      grid_strap_shape: _optStr("grid_strap_shape"),
      grid_spring_shape: _optStr("grid_spring_shape"),
      grid_dimple_shape: _optStr("grid_dimple_shape"),
      grid_eps_strap: _optFloat("grid_eps_strap"),
      grid_eps_spring: _optFloat("grid_eps_spring"),
      grid_eps_dimple: _optFloat("grid_eps_dimple"),
      grid_eps_weld_up: _optFloat("grid_eps_weld_up"),
      grid_eps_weld_down: _optFloat("grid_eps_weld_down"),
      grid_eps_vane: _optFloat("grid_eps_vane"),
      grid_vane_angle_deg: _optFloat("grid_vane_angle_deg"),
      grid_vane_drag_type: _optStr("grid_vane_drag_type"),
      grid_chun_oh_form_mode: _optStr("grid_chun_oh_form_mode"),
      grid_mixing_decay_model: _optStr("grid_mixing_decay_model"),
      grid_decay_length_mix_dh: _optFloat("grid_decay_length_mix_dh"),
      grid_decay_length_vane_dh: _optFloat("grid_decay_length_vane_dh"),
      grid_vane_decay_near_weight: _optFloat("grid_vane_decay_near_weight"),
      grid_decay_length_vane_near_dh: _optFloat("grid_decay_length_vane_near_dh"),
      grids_db_path: _optStr("grids_db_path"),
    };

    if (mode === "bundle") {
      payload.n_rods = parseInt($("n_rods").value, 10);
      payload.pitch_mm = parseFloat($("pitch_mm").value);
      payload.rod_diameter_mm = parseFloat($("rod_diameter_mm").value);
      const rawGtD = gtDiameterInput.value.trim();
      payload.guide_tube_diameter_mm = rawGtD === "" ? null : parseFloat(rawGtD);
      payload.guide_tube_arrangement = gtArrangementSel.value || "none";
      payload.guide_tube_positions = getGuideTubeListSorted();
      payload.wall_distance_mm = parseFloat($("wall_distance_mm").value);
      payload.boundary_condition = $("boundary_condition") ? $("boundary_condition").value : "wall";
      payload.height_m = parseFloat($("height_m").value);
      payload.k_grid_mid = parseFloat($("k_grid_mid").value);
      payload.spacer_grid_preset = $("spacer_grid_preset") ? $("spacer_grid_preset").value : "legacy_mid";
      payload.q_rod_kw_m = parseFloat($("q_rod_kw_m").value);
      payload.hot_rod_factor = parseFloat($("hot_rod_factor").value);
      payload.radial_profile = $("radial_profile") ? $("radial_profile").value : "uniform";
      payload.radial_peaking_factor = $("radial_peaking_factor")
        ? parseFloat($("radial_peaking_factor").value)
        : 1.3;
      if (payload.radial_profile === "custom") {
        payload.radial_power_map = parseCustomPowerMatrix(payload.n_rods);
      } else {
        payload.radial_power_map = null;
      }
      payload.axial_profile = $("axial_profile").value;
    } else if (mode === "core") {
      payload.axial_profile = $("axial_profile") ? $("axial_profile").value : "sine";
      payload.core_symmetry = $("core_symmetry").value;
      payload.core_fidelity = $("core_fidelity").value;
      payload.core_boundary_mode = $("core_boundary_mode").value;
      payload.core_inlet_bc_mode = $("core_inlet_bc_mode").value;
      payload.core_linear_solver = $("core_linear_solver").value;
      payload.core_radial_profile = $("core_radial_profile").value;
      payload.core_total_power_mw = parseFloat($("core_total_power_mw").value);
      payload.core_total_flow_kg_s = parseFloat($("core_total_flow_kg_s").value);
      payload.core_zoom_assemblies = $("core_zoom_assemblies").value;
      payload.core_bypass_enabled = $("core_bypass_enabled").checked;
      payload.core_bypass_flow_fraction = parseFloat($("core_bypass_flow_fraction").value);
      payload.lower_nozzle_k = parseFloat($("lower_nozzle_k").value);
      payload.upper_nozzle_k = parseFloat($("upper_nozzle_k").value);
      payload.inlet_blockage_spec = $("inlet_blockage_spec").value;
      payload.outlet_blockage_spec = $("outlet_blockage_spec").value;
      payload.spider_insertion_spec = $("spider_insertion_spec").value;
      payload.spider_k_seated = parseFloat($("spider_k_seated").value);
      payload.spider_blockage_seated = parseFloat($("spider_blockage_seated").value);
      payload.core_heterogeneous_enabled = coreHeteroEnabledChk ? coreHeteroEnabledChk.checked : false;
      payload.core_assembly_types_yaml = coreHeteroTypesArea ? coreHeteroTypesArea.value : "";
      payload.core_assembly_type_map_spec = coreHeteroMapArea ? coreHeteroMapArea.value : "";
    } else {
      payload.total_power_kw = parseFloat($("total_power_kw").value);
    }
    payload.transient_enabled = Boolean(appState.transientEnabled);
    if (appState.transientEnabled) {
      payload.transient = collectTransientConfig();
    }
    return payload;
  }

  // ==================== CONSOLE / TERMINAL + EXECUÇÃO SSE + PARADA ====================
  function nowTimestampStr() {
    const d = new Date();
    const p2 = (n) => String(n).padStart(2, "0");
    const p3 = (n) => String(n).padStart(3, "0");
    return `${p2(d.getHours())}:${p2(d.getMinutes())}:${p2(d.getSeconds())}.${p3(d.getMilliseconds())}`;
  }

  function escapeHtmlText(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;");
  }

  function setConsoleStatus(stateKey, label) {
    if (consoleStatusPill) {
      consoleStatusPill.className = `console-status-pill ${stateKey}`;
      consoleStatusPill.textContent = label;
    }
    if (consoleLiveDot) {
      consoleLiveDot.className = `console-dot ${stateKey}`;
    }
  }

  function updateConsoleBadge() {
    if (!consoleWarnBadge) return;
    const total = appState.consoleWarnCount + appState.consoleErrCount;
    if (total <= 0) {
      consoleWarnBadge.classList.add("hidden");
      consoleWarnBadge.textContent = "0";
      consoleWarnBadge.classList.remove("has-error");
      return;
    }
    consoleWarnBadge.classList.remove("hidden");
    consoleWarnBadge.textContent = String(total);
    consoleWarnBadge.classList.toggle("has-error", appState.consoleErrCount > 0);
  }

  function appendConsoleLog(level, message, ts) {
    const entry = { ts: ts || nowTimestampStr(), level: level || "info", message: String(message) };
    appState.consoleLogs.push(entry);
    if (appState.consoleLogs.length > 2500) {
      appState.consoleLogs.shift();
    }
    if (entry.level === "warn") appState.consoleWarnCount += 1;
    if (entry.level === "error") appState.consoleErrCount += 1;
    updateConsoleBadge();

    if (!consoleOutput) return;
    const flt = appState.consoleFilter;
    const match =
      flt === "all" ||
      (flt === "warn" && (entry.level === "warn" || entry.level === "error")) ||
      (flt === "iter" && entry.level === "iter");
    if (!match) return;

    const div = document.createElement("div");
    div.className = `log-line log-${entry.level}`;
    const tag = `[${entry.level.toUpperCase()}]`;
    div.innerHTML =
      `<span class="log-ts">${escapeHtmlText(entry.ts)}</span>` +
      `<span class="log-tag">${escapeHtmlText(tag)}</span>` +
      `<span class="log-msg">${escapeHtmlText(entry.message)}</span>`;
    consoleOutput.appendChild(div);
    if (!consoleAutoscrollChk || consoleAutoscrollChk.checked) {
      consoleOutput.scrollTop = consoleOutput.scrollHeight;
    }
  }

  function renderConsoleLogs() {
    if (!consoleOutput) return;
    const flt = appState.consoleFilter;
    const rows = appState.consoleLogs.filter((entry) => {
      if (flt === "all") return true;
      if (flt === "warn") return entry.level === "warn" || entry.level === "error";
      if (flt === "iter") return entry.level === "iter";
      return true;
    });
    if (rows.length === 0) {
      consoleOutput.innerHTML =
        `<div class="log-line log-info"><span class="log-ts">--:--:--</span>` +
        `<span class="log-tag">[INFO]</span><span class="log-msg">Nenhum registro para o filtro atual.</span></div>`;
      return;
    }
    consoleOutput.innerHTML = rows
      .map(
        (entry) =>
          `<div class="log-line log-${entry.level}">` +
          `<span class="log-ts">${escapeHtmlText(entry.ts)}</span>` +
          `<span class="log-tag">[${escapeHtmlText(entry.level.toUpperCase())}]</span>` +
          `<span class="log-msg">${escapeHtmlText(entry.message)}</span>` +
          `</div>`
      )
      .join("");
    if (!consoleAutoscrollChk || consoleAutoscrollChk.checked) {
      consoleOutput.scrollTop = consoleOutput.scrollHeight;
    }
  }

  function renderConsoleConvergenceChart() {
    if (!consoleConvCanvas) return;
    const rect = consoleConvCanvas.parentElement.getBoundingClientRect();
    const w = Math.max(240, Math.floor(rect.width));
    const h = Math.max(110, Math.floor(rect.height));
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    if (consoleConvCanvas.width !== Math.floor(w * dpr) || consoleConvCanvas.height !== Math.floor(h * dpr)) {
      consoleConvCanvas.width = Math.floor(w * dpr);
      consoleConvCanvas.height = Math.floor(h * dpr);
      consoleConvCanvas.style.width = `${w}px`;
      consoleConvCanvas.style.height = `${h}px`;
    }
    const ctx = consoleConvCanvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = "#0b1220";
    ctx.fillRect(0, 0, w, h);

    const hist = appState.consoleHistory;
    const pad = { left: 52, right: 16, top: 12, bottom: 26 };
    const pw = Math.max(80, w - pad.left - pad.right);
    const ph = Math.max(40, h - pad.top - pad.bottom);

    const logMin = -9;
    const logMax = 1;
    const y2px = (lg) => {
      const cl = Math.max(logMin, Math.min(logMax, lg));
      return pad.top + ((logMax - cl) / (logMax - logMin)) * ph;
    };

    // Grade horizontal (potências de 10)
    ctx.font = "10.5px 'Cascadia Code', monospace";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (let exp = logMin; exp <= logMax; exp += 2) {
      const py = y2px(exp);
      ctx.strokeStyle = "rgba(148,163,184,0.16)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(pad.left, py);
      ctx.lineTo(pad.left + pw, py);
      ctx.stroke();
      ctx.fillStyle = "#94a3b8";
      ctx.fillText(`1e${exp}`, pad.left - 6, py);
    }

    // Linha de tolerância de referência (~1e-6)
    const tolVal = parseFloat($("tol_pressure")?.value || "1e-6") || 1e-6;
    const yTol = y2px(Math.log10(Math.max(tolVal, 1e-12)));
    ctx.save();
    ctx.setLineDash([5, 4]);
    ctx.strokeStyle = "#10b981";
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.moveTo(pad.left, yTol);
    ctx.lineTo(pad.left + pw, yTol);
    ctx.stroke();
    ctx.restore();

    if (hist.length === 0) {
      ctx.fillStyle = "#64748b";
      ctx.font = "12px 'Segoe UI', sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("Aguardando iterações SIMPLE...", pad.left + pw * 0.5, pad.top + ph * 0.5);
      return;
    }

    const maxItSeen = Math.max(10, hist[hist.length - 1].it);
    const x2px = (it) => pad.left + ((it - 1) / Math.max(maxItSeen - 1, 1)) * pw;

    const plotSeries = (key, color) => {
      ctx.strokeStyle = color;
      ctx.lineWidth = 2;
      ctx.beginPath();
      let started = false;
      for (const pt of hist) {
        const v = pt[key];
        if (!(v > 0) || !Number.isFinite(v)) continue;
        const px = x2px(pt.it);
        const py = y2px(Math.log10(v));
        if (!started) {
          ctx.moveTo(px, py);
          started = true;
        } else {
          ctx.lineTo(px, py);
        }
      }
      ctx.stroke();
    };

    plotSeries("res_p", "#38bdf8");
    plotSeries("res_h", "#f59e0b");
    if (hist.some((pt) => pt.use_pl && pt.res_pl > 0)) {
      plotSeries("res_pl", "#a78bfa");
    }

    ctx.fillStyle = "#94a3b8";
    ctx.font = "10.5px 'Cascadia Code', monospace";
    ctx.textAlign = "center";
    ctx.fillText(`Iteração SIMPLE (1 → ${hist[hist.length - 1].it})`, pad.left + pw * 0.5, h - 9);
  }

  function setSimRunningUI(isRunning) {
    appState.simRunning = isRunning;
    runBtn.disabled = isRunning;
    if (yamlRunBtn) yamlRunBtn.disabled = isRunning;
    runSpinner.classList.toggle("hidden", !isRunning);
    runBtnLabel.textContent = isRunning ? "Executando..." : "Executar Simulação";
    if (stopBtn) {
      stopBtn.classList.toggle("hidden", !isRunning);
      stopBtn.disabled = false;
      stopBtn.textContent = "⏹ Parar";
    }
    if (consoleStopBtn) {
      consoleStopBtn.classList.toggle("hidden", !isRunning);
      consoleStopBtn.disabled = false;
      consoleStopBtn.textContent = "⏹ Parar Simulação";
    }
    if (simProgressWrap) {
      simProgressWrap.classList.toggle("hidden", !isRunning);
      if (!isRunning && simProgressFill) simProgressFill.style.width = "0%";
    }
  }

  function closeSimStream() {
    if (appState.simEventSource) {
      appState.simEventSource.close();
      appState.simEventSource = null;
    }
  }

  async function stopSimulation() {
    if (!appState.simRunning) return;
    if (stopBtn) {
      stopBtn.disabled = true;
      stopBtn.textContent = "Parando...";
    }
    if (consoleStopBtn) {
      consoleStopBtn.disabled = true;
      consoleStopBtn.textContent = "Parando...";
    }
    statusLine.textContent = "Solicitando parada segura da simulação...";
    try {
      await fetch("/api/simulate/cancel", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ job_id: appState.simJobId }),
      });
    } catch (err) {
      appendConsoleLog("error", `Falha ao enviar comando de parada: ${err.message}`);
    }
  }

  function streamSimulationJob(jobId, { autoSwitchMaster = false } = {}) {
    return new Promise((resolve) => {
      const es = new EventSource(`/api/simulate/stream/${encodeURIComponent(jobId)}`);
      appState.simEventSource = es;

      const finish = () => {
        closeSimStream();
        setSimRunningUI(false);
        appState.simJobId = null;
        resolve();
      };

      es.onmessage = (msgEv) => {
        let ev;
        try {
          ev = JSON.parse(msgEv.data);
        } catch {
          return;
        }
        if (ev.type === "heartbeat") return;

        if (ev.type === "log") {
          appendConsoleLog(ev.level, ev.message, ev.ts);
          return;
        }

        if (ev.type === "transient_step") {
          const tS = Number(ev.t_s || 0);
          const tEnd = Math.max(1e-9, Number(ev.t_end_s || 1));
          const pct = Math.min(98, Math.round((tS / tEnd) * 100));
          if (simProgressFill) simProgressFill.style.width = `${pct}%`;
          if (ev.kpis) {
            appState.transientRecords.push(ev.kpis);
          }
          const kp = ev.kpis || {};
          statusLine.textContent =
            `Transiente t=${tS.toFixed(2)}/${tEnd.toFixed(2)} s · P_rel=${Number(kp.power_rel ?? 1).toFixed(3)} · T_clad=${Number(kp.max_t_clad_k ?? 0).toFixed(1)} K`;
          if (appState.activeView === "timeseries") {
            renderTimeSeriesCharts();
          }
          return;
        }

        if (ev.type === "progress") {
          const it = Number(ev.iteration || 0);
          const maxIt = Math.max(1, Number(ev.max_outer_iter || 100));
          const rp = Number(ev.res_pressure || 0);
          const rh = Number(ev.res_enthalpy || 0);
          const rpl = Number(ev.res_plenum || 0);
          const elapsed = Number(ev.elapsed_s || 0);
          appState.consoleHistory.push({
            it,
            res_p: rp,
            res_h: rh,
            res_pl: rpl,
            use_pl: Boolean(ev.use_plenum),
          });
          const pct = Math.min(98, Math.round((it / maxIt) * 100));
          if (simProgressFill) simProgressFill.style.width = `${pct}%`;
          statusLine.textContent =
            `Iter ${it}/${maxIt} · res_P=${rp.toExponential(1)} · res_H=${rh.toExponential(1)} · ${elapsed.toFixed(1)}s`;
          if (consoleIterMeta) {
            consoleIterMeta.textContent =
              `Iter ${it}/${maxIt} · res_P=${rp.toExponential(2)} · res_H=${rh.toExponential(2)} · ${elapsed.toFixed(2)}s`;
          }
          if (appState.activeView === "console") {
            renderConsoleConvergenceChart();
          }
          return;
        }

        if (ev.type === "done") {
          const data = ev.result;
          const targetMaster = data.meta.mode === "core" ? "core" : "subchannel";
          appState.resultByMaster[targetMaster] = data;
          if (autoSwitchMaster && appState.masterMode !== targetMaster) {
            appState.simRunning = false;
            setMasterMode(targetMaster);
          }
          if (appState.masterMode === targetMaster) {
            appState.result = data;
            onSimulationComplete(data, { keepConsoleIfActive: false, keepYamlIfActive: false });
          }
          const trSummary = data.transient && data.transient.summary;
          const trFailed = Boolean(trSummary && trSummary.converged_all === false);
          const simFailed = (data.summary && data.summary.converged === false) || trFailed;
          if (simFailed) {
            const failMsg =
              (trSummary && trSummary.failure_reason) ||
              "A simulação não convergiu (veja o Console para detalhes).";
            showError(failMsg);
            setConsoleStatus("error", "Não convergido");
            statusLine.textContent = `Não convergido · ${failMsg}`;
          } else {
            const hasWarn = appState.consoleWarnCount > 0;
            setConsoleStatus(hasWarn ? "warn" : "ok", hasWarn ? "Concluído (com avisos)" : "Convergido ✓");
            const savedTag = data.meta && data.meta.result_dir ? ` · salvo em ${String(data.meta.result_dir).split(/[\\/]/).pop()}` : "";
            statusLine.textContent =
              `Concluído em ${data.meta.elapsed_s.toFixed(2)} s · ` +
              `${data.summary.iterations} iterações · ${data.meta.fluid_source.toUpperCase()}${savedTag}`;
          }
          if (data.meta && data.meta.result_dir) {
            appState.activeResultDir = data.meta.result_dir;
            appState.resultStatus = "saved";
            updateProjectBarUI();
            refreshWorkdirResults();
          }
          finish();
          return;
        }

        if (ev.type === "cancelled") {
          setConsoleStatus("warn", "Parado pelo usuário");
          statusLine.textContent = "Simulação interrompida pelo usuário.";
          setActiveView("console");
          finish();
          return;
        }

        if (ev.type === "error") {
          const errMsg = ev.error || "Erro desconhecido na simulação.";
          showError(errMsg);
          setConsoleStatus("error", "Erro");
          statusLine.textContent = "Falha na simulação (veja o Console).";
          setActiveView("console");
          finish();
        }
      };

      es.onerror = () => {
        if (appState.simRunning) {
          appendConsoleLog("error", "Conexão SSE com o servidor foi interrompida.");
          setConsoleStatus("error", "Conexão perdida");
          statusLine.textContent = "Conexão perdida com o servidor.";
        }
        finish();
      };
    });
  }

  async function runSimulation() {
    if (appState.masterMode === "coupling") return;
    if (!appState.yamlText || !appState.yamlText.trim()) {
      const created = await createNewCase("bundle");
      if (!created) return;
    } else if (appState.patchTimer) {
      clearTimeout(appState.patchTimer);
      appState.patchTimer = null;
      await patchYamlFromSidebarNow();
    }
    await runYamlSimulation();
  }

  async function exportVtk() {
    if (!appState.result) return;
    exportVtkBtn.disabled = true;
    exportVtkBtn.textContent = "Exportando...";
    showError("");
    try {
      const resp = await fetch("/api/export-vtk", { method: "POST", body: "{}" });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || "Falha ao exportar VTK.");

      vtkLinks.innerHTML = "";
      for (const f of data.files || []) {
        const a = document.createElement("a");
        a.href = f.download_url;
        a.download = f.filename;
        a.textContent = `⬇ ${f.filename}`;
        a.title = `Salvo em ${f.path}`;
        vtkLinks.appendChild(a);
      }
      vtkLinks.classList.remove("hidden");
      statusLine.textContent = `VTK exportado em ${data.output_dir}`;
    } catch (err) {
      showError(err.message);
    } finally {
      exportVtkBtn.disabled = !appState.result.meta.can_export_vtk;
      exportVtkBtn.textContent = "Exportar VTK (.vtu)";
    }
  }

  function renderVtkToolbarLinks(artifacts) {
    if (!vtkLinks) return;
    const pvFiles = (artifacts || []).filter((a) => a && a.group === "paraview" && a.download_url);
    vtkLinks.innerHTML = "";
    if (!pvFiles.length) {
      vtkLinks.classList.add("hidden");
      return;
    }
    for (const f of pvFiles.slice(0, 4)) {
      const a = document.createElement("a");
      a.href = f.download_url;
      a.download = f.filename;
      const prefix = f.kind === "vtk_multiblock" ? "ParaView" : "⬇";
      a.textContent = `${prefix} ${f.filename}`;
      a.title = `Salvo em ${f.path || f.rel_path || f.filename}`;
      vtkLinks.appendChild(a);
    }
    vtkLinks.classList.remove("hidden");
  }

  function renderLoadedCouplingInStudio(data) {
    const coup = data && data.coupling;
    if (!coup) return;
    const hist = Array.isArray(coup.history) ? coup.history : [];
    const kEffVal = Number(coup.k_eff);
    const kStdPcm = Number(coup.k_eff_std) * 1e5;
    const kpiItems = [
      { label: "Status", value: coup.converged ? "Convergido" : "Parcial" },
      { label: "Iterações", value: coup.iterations ?? hist.length },
      { label: "k_eff", value: Number.isFinite(kEffVal) ? `${kEffVal.toFixed(5)}${Number.isFinite(kStdPcm) ? ` ± ${kStdPcm.toFixed(1)} pcm` : ""}` : "—" },
      { label: "T_fuel,eff 4%", value: coup.t_fuel_eff_4pct_avg_k != null ? `${Number(coup.t_fuel_eff_4pct_avg_k).toFixed(1)} K` : "—" },
      { label: "T_out máx", value: coup.t_outlet_max_k != null ? `${Number(coup.t_outlet_max_k).toFixed(2)} K` : "—" },
      { label: "P(4%)/P(2%)", value: coup.power_ratio_4pct_to_2pct != null ? Number(coup.power_ratio_4pct_to_2pct).toFixed(3) : "—" },
      { label: "Erro massa", value: coup.mass_balance_error != null ? Number(coup.mass_balance_error).toExponential(2) : "—" },
      { label: "Erro energia", value: coup.energy_balance_error != null ? Number(coup.energy_balance_error).toExponential(2) : "—" },
    ];
    if ($("cp-omc-kpis")) {
      renderCpKpis("cp-omc-kpis", kpiItems);
    }
    const charts = $("cp-omc-charts");
    if (charts && hist.length > 0) {
      charts.classList.remove("hidden");
      const its = hist.map((r, i) => Number(r.iteration ?? i + 1));
      const resSeries = hist.map((r) => {
        const raw = r.rms_s ?? r.residual;
        const val = Number(raw);
        return Number.isFinite(val) && val > 0 ? val : 1e-12;
      });
      if ($("cp-omc-svg-res")) {
        $("cp-omc-svg-res").innerHTML = buildCpSvgLine(its, resSeries, {
          logY: true,
          color: "#2563eb",
          xLabel: "Iteração",
          yLabel: "RMS(S) / Resíduo",
        });
      }
      if ($("cp-omc-svg-ax") && data.geometry && data.fields_cell && Array.isArray(data.fields_cell.linear_power_kW_m)) {
        const zM = data.geometry.z_mid || [];
        const qAx = data.fields_cell.linear_power_kW_m.map((row) =>
          Array.isArray(row) ? row.reduce((acc, v) => acc + (Number(v) || 0), 0) : 0
        );
        if (zM.length === qAx.length && zM.length > 0) {
          $("cp-omc-svg-ax").innerHTML = buildCpSvgLine(zM, qAx, {
            color: "#dc2626",
            xLabel: "Altura z [m]",
            yLabel: "q' total [kW/m]",
          });
        }
      }
    }
  }

  function onSimulationComplete(data, opts = {}) {
    const keepConsole = Boolean(opts.keepConsoleIfActive);
    const keepYaml = Boolean(opts.keepYamlIfActive);
    emptyState.classList.add("hidden");
    exportVtkBtn.disabled = !data.meta.can_export_vtk;
    renderVtkToolbarLinks((data.meta && data.meta.artifacts) || []);
    if (data.coupling) {
      renderLoadedCouplingInStudio(data);
    }

    // Atualiza KPIs
    const s = data.summary;
    const trSum = data.transient && data.transient.summary;
    const trFailed = Boolean(trSum && trSum.converged_all === false);
    const simFailed = s.converged === false || trFailed;
    const convEl = $("kpi-conv");
    if (simFailed) {
      convEl.textContent = trFailed ? "FALHA / ROLLBACK" : "NÃO CONVERGIU";
      convEl.className = "kpi-value warn";
      $("kpi-conv-sub").textContent = trFailed
        ? `t=${Number(trSum.t_end_s || 0).toFixed(2)} s · veja erro`
        : `res_P=${s.res_pressure.toExponential(1)} · res_H=${s.res_enthalpy.toExponential(1)}`;
    } else {
      convEl.textContent = `${s.iterations} iters`;
      convEl.className = "kpi-value";
      $("kpi-conv-sub").textContent = `res_P=${s.res_pressure.toExponential(1)} · res_H=${s.res_enthalpy.toExponential(1)}`;
    }

    $("kpi-tout").textContent = `${s.t_outlet_max_K.toFixed(2)} K`;
    $("kpi-tout-sub").textContent = `${(s.t_outlet_max_K - 273.15).toFixed(1)} °C (T_sat=${(s.t_sat_K - 273.15).toFixed(1)} °C)`;

    $("kpi-void").textContent = `${(s.max_void * 100).toFixed(2)} %`;
    $("kpi-void-sub").textContent = data.meta.two_phase
      ? `α = ${s.max_void.toFixed(4)} (${data.meta.void_model})`
      : "Modo monofásico";

    const dnbrEl = $("kpi-dnbr");
    if (s.min_dnbr !== null && s.min_dnbr !== undefined) {
      dnbrEl.textContent = s.min_dnbr.toFixed(3);
      dnbrEl.className = `kpi-value ${s.min_dnbr < 1.3 ? "warn" : "ok"}`;
      $("kpi-dnbr-sub").textContent = `Canal quente #${s.hot_channel}`;
    } else {
      dnbrEl.textContent = "—";
      dnbrEl.className = "kpi-value";
      $("kpi-dnbr-sub").textContent = "Habilite modo bifásico";
    }

    const fdhEl = $("kpi-fdh");
    if (fdhEl && s.f_delta_h !== undefined && s.f_delta_h !== null) {
      fdhEl.textContent = s.f_delta_h.toFixed(3);
      fdhEl.className = `kpi-value ${s.f_delta_h > 1.65 ? "warn" : "ok"}`;
      $("kpi-fdh-sub").textContent = `Ch #${s.f_delta_h_channel} · F_Q=${s.f_q.toFixed(3)}`;
    }

    if (s.max_t_fuel_centerline_K !== null) {
      const fMatTag = (data.meta && data.meta.fuel_material_label) || "Comb.";
      const shortMat = fMatTag.split(" ")[0];
      $("kpi-fuel-label").innerHTML = `T<sub>centro</sub> ${escapeHtmlText(shortMat)} Máx.`;
      $("kpi-fuel").textContent = `${s.max_t_fuel_centerline_K.toFixed(1)} K`;
      $("kpi-fuel-sub").textContent = `T_clad=${s.max_t_clad_outer_K.toFixed(1)} K · T_Dop=${s.max_t_fuel_doppler_K.toFixed(0)} K`;
    } else {
      $("kpi-fuel-label").textContent = "Queda de Pressão ΔP";
      $("kpi-fuel").textContent = `${s.delta_p_kPa.toFixed(2)} kPa`;
      $("kpi-fuel-sub").textContent = `Potência total: ${s.total_power_kW.toFixed(1)} kW`;
    }

    const consOk = s.mass_conservation_rel_err < 1e-11 && s.energy_conservation_rel_err < 1e-10;
    const consEl = $("kpi-cons");
    consEl.textContent = consOk ? "EXATA ✓" : "ATENÇÃO";
    consEl.className = `kpi-value ${consOk ? "ok" : "warn"}`;
    $("kpi-cons-sub").textContent =
      `Δm=${s.mass_conservation_rel_err.toExponential(1)} · ΔE=${s.energy_conservation_rel_err.toExponential(1)}`;

    // Banner PSBT
    if (data.benchmark) {
      const b = data.benchmark;
      const sign = b.abs_error >= 0 ? "+" : "";
      benchmarkBanner.innerHTML =
        `<strong>Validação ${b.label}:</strong> ` +
        `<span>z<sub>meas</sub> = ${b.z_meas_m.toFixed(3)} m</span> · ` +
        `<span>α<sub>sim</sub> = <strong>${b.alpha_sim.toFixed(4)}</strong></span> · ` +
        `<span>α<sub>exp</sub> = <strong>${b.alpha_exp.toFixed(4)}</strong></span> · ` +
        `<span>Erro = <strong>${sign}${b.abs_error.toFixed(4)}</strong></span>`;
      benchmarkBanner.classList.remove("hidden");
    } else {
      benchmarkBanner.classList.add("hidden");
    }

    // Guarda cópia imutável dos metadados base de combustível para playback transiente
    data._baseFuel = data.fuel ? { ...data.fuel } : null;

    const isCore = data.meta.mode === "core" && Boolean(data.core);
    setupTransientPlayback(data);

    if (isCore) {
      appState.coreSelectedAssembly = data.core.hot_assembly || null;
      appState.coreDrilldown = data.core.drilldown || null;
      populateDataView(data);
      const nextCoreView = keepConsole ? "console" : keepYaml ? "yaml" : "core";
      setActiveView(nextCoreView);
      return;
    }

    // Popula seletores de variáveis
    populateFieldSelectors(data);

    // Seletores de canal, vareta e elevação axial
    appState.selectedChannel = s.hot_channel;
    appState.selectedRod = s.hot_rod || 0;
    zSlider.max = String(data.meta.n_z - 1);
    radialZSlider.max = String(data.meta.n_z - 1);

    // Escolhe elevação inicial interessante (topo para mapa 2D ou pico de potência)
    appState.zIndex = data.meta.n_z - 1;
    zSlider.value = String(appState.zIndex);
    radialZSlider.value = String(Math.floor(data.meta.n_z / 2));

    populateChannelAndRodSelectors(data);
    populateDataView(data);
    setAxialIndex(appState.zIndex);
    const nextView = keepConsole
      ? "console"
      : keepYaml
        ? "yaml"
        : appState.activeView === "core" || appState.activeView === "console" || appState.activeView === "yaml"
          ? "map2d"
          : appState.activeView;
    setActiveView(nextView);
  }

  function populateFieldSelectors(data) {
    const hasFuel = Boolean(data.fuel);

    const prevMap = appState.mapField;
    mapFieldSel.innerHTML = "";
    for (const f of MAP_FIELDS) {
      if (f.fuelOnly && !hasFuel) continue;
      if (!(f.key in data.fields_cell)) continue;
      const opt = document.createElement("option");
      opt.value = f.key;
      opt.textContent = `${f.label} [${f.unit}]`;
      mapFieldSel.appendChild(opt);
    }
    if ([...mapFieldSel.options].some((o) => o.value === prevMap)) {
      mapFieldSel.value = prevMap;
    } else {
      appState.mapField = mapFieldSel.options[0]?.value || "temperature_K";
      mapFieldSel.value = appState.mapField;
    }

    const prevAxial = appState.axialField;
    axialFieldSel.innerHTML = "";
    for (const f of AXIAL_FIELDS) {
      if (f.fuelOnly && !hasFuel) continue;
      const opt = document.createElement("option");
      opt.value = f.key;
      opt.textContent = f.label;
      axialFieldSel.appendChild(opt);
    }
    if ([...axialFieldSel.options].some((o) => o.value === prevAxial)) {
      axialFieldSel.value = prevAxial;
    } else {
      appState.axialField = axialFieldSel.options[0]?.value || "temperature_K";
      axialFieldSel.value = appState.axialField;
    }
  }

  function populateChannelAndRodSelectors(data) {
    axialChannelSel.innerHTML = "";
    const typesPt = { corner: "Canto", edge: "Borda", interior: "Interno", single: "Central S1" };
    for (let ch = 0; ch < data.meta.n_ch; ch++) {
      const opt = document.createElement("option");
      opt.value = String(ch);
      const tLabel = typesPt[data.geometry.channel_types[ch]] || "";
      const tag = ch === data.summary.hot_channel ? " ★ Quente" : "";
      opt.textContent = `Subcanal #${ch} (${tLabel})${tag}`;
      axialChannelSel.appendChild(opt);
    }
    axialChannelSel.value = String(appState.selectedChannel);

    radialRodSel.innerHTML = "";
    if (data.fuel) {
      const nSide = data.fuel.n_rods_side;
      const pinTypes = data.fuel.pin_types || data.geometry.pin_types || [];
      for (let r = 0; r < data.fuel.n_rods_tot; r++) {
        const ry = Math.floor(r / nSide);
        const rx = r % nSide;
        const isGt = pinTypes[r] === "guide_tube";
        const opt = document.createElement("option");
        opt.value = String(r);
        if (isGt) {
          opt.textContent = `Tubo Guia #${r} (rx=${rx}, ry=${ry})`;
        } else {
          const tag = r === data.fuel.hot_rod ? " ★ Pico" : "";
          opt.textContent = `Vareta #${r} (rx=${rx}, ry=${ry})${tag}`;
        }
        radialRodSel.appendChild(opt);
      }
      radialRodSel.value = String(appState.selectedRod);
    }
  }

  // ==================== DISPATCHER DE RENDERIZAÇÃO ====================
  function renderActiveView() {
    if (!appState.result) return;
    if (appState.activeView === "core" && appState.result.core) {
      renderCoreView();
      renderCoreDrilldown();
    } else if (appState.activeView === "map2d" && appState.result.meta.mode !== "core") {
      renderMap2D();
      renderInspector();
    } else if (appState.activeView === "axial" && appState.result.meta.mode !== "core") {
      renderAxialChart();
    } else if (appState.activeView === "radial" && appState.result.meta.mode !== "core") {
      renderRadialChart();
    } else if (appState.activeView === "data") {
      highlightSelectedTableRow();
    } else if (appState.activeView === "opt") {
      renderOptChart();
    } else if (appState.activeView === "timeseries") {
      renderTimeSeriesCharts();
    }
  }

  // ==================== MODO TRANSIENTE (v0.4.0) ====================
  const TR_TARGET_META = {
    power_factor: { hdr: "Valor [P/P₀]", unit: "" },
    mass_flow_factor: { hdr: "Valor [ṁ/ṁ₀]", unit: "" },
    pressure_out: { hdr: "Valor [MPa]", unit: "MPa" },
    t_inlet: { hdr: "Valor [°C]", unit: "C" },
    rho_ext: { hdr: "Valor [pcm]", unit: "pcm" },
  };

  function updateTransientCurveHeader(target) {
    const hdr = $("tr-curve-val-hdr");
    if (!hdr) return;
    const meta = TR_TARGET_META[target] || { hdr: "Valor" };
    hdr.textContent = meta.hdr;
  }

  function defaultCurveRowsForTarget(target) {
    const tEnd = Math.max(0.1, parseFloat($("tr_t_end") ? $("tr_t_end").value : "5") || 5);
    const pMpa = parseFloat($("pressure_mpa") ? $("pressure_mpa").value : "15.5") || 15.5;
    const tInC = parseFloat($("t_inlet_c") ? $("t_inlet_c").value : "296") || 296;
    if (target === "rho_ext") {
      return [
        [0.0, "0 pcm"],
        [Math.min(0.25, 0.25 * tEnd).toFixed(2), "200 pcm"],
        [tEnd, "200 pcm"],
      ];
    }
    if (target === "pressure_out") {
      return [
        [0.0, `${pMpa.toFixed(1)} MPa`],
        [tEnd, `${Math.max(12.2, pMpa - 1.5).toFixed(1)} MPa`],
      ];
    }
    if (target === "t_inlet") {
      return [
        [0.0, `${tInC.toFixed(1)} C`],
        [tEnd, `${(tInC + 5.0).toFixed(1)} C`],
      ];
    }
    if (target === "mass_flow_factor") {
      return [
        [0.0, 1.0],
        [tEnd, 0.6],
      ];
    }
    return [
      [0.0, 1.0],
      [tEnd, 1.2],
    ];
  }

  function replaceTransientCurveRows(rows) {
    const tbody = $("tr-curve-tbody");
    if (!tbody) return;
    tbody.innerHTML = "";
    for (const pair of rows) addTransientCurveRow(pair[0], pair[1]);
  }

  function initTransientUI() {
    const steadyBtn = $("regime-steady-btn");
    const transBtn = $("regime-transient-btn");
    const panel = $("transient-panel");
    const pkeChk = $("tr_pke_enabled");
    const dhChk = $("tr_dh_enabled");
    const addBtn = $("tr-add-row-btn");
    const targetSel = $("tr_curve_target");
    if (!steadyBtn || !transBtn || !panel) return;

    const setRegime = (enabled) => {
      appState.transientEnabled = Boolean(enabled);
      steadyBtn.classList.toggle("active", !enabled);
      transBtn.classList.toggle("active", Boolean(enabled));
      panel.classList.toggle("hidden", !enabled);
    };
    steadyBtn.addEventListener("click", () => {
      setRegime(false);
      schedulePatchFromSidebar();
    });
    transBtn.addEventListener("click", () => {
      setRegime(true);
      if ($("tr-curve-tbody") && !$("tr-curve-tbody").children.length) {
        replaceTransientCurveRows([[0.0, 1.0], [2.5, 0.7], [5.0, 0.5]]);
      }
      schedulePatchFromSidebar();
    });
    if (targetSel) {
      updateTransientCurveHeader(targetSel.value);
      targetSel.addEventListener("change", () => {
        const tgt = targetSel.value;
        updateTransientCurveHeader(tgt);
        replaceTransientCurveRows(defaultCurveRowsForTarget(tgt));
        if (pkeChk) {
          if (tgt === "rho_ext" && !pkeChk.checked) {
            pkeChk.checked = true;
            $("tr-pke-fields").classList.remove("hidden");
          } else if (tgt === "power_factor" && pkeChk.checked) {
            pkeChk.checked = false;
            $("tr-pke-fields").classList.add("hidden");
          }
        }
      });
    }
    if (pkeChk) {
      pkeChk.addEventListener("change", () => {
        $("tr-pke-fields").classList.toggle("hidden", !pkeChk.checked);
        if (!targetSel) return;
        if (pkeChk.checked && targetSel.value === "power_factor") {
          targetSel.value = "rho_ext";
          updateTransientCurveHeader("rho_ext");
          replaceTransientCurveRows(defaultCurveRowsForTarget("rho_ext"));
        } else if (!pkeChk.checked && targetSel.value === "rho_ext") {
          targetSel.value = "power_factor";
          updateTransientCurveHeader("power_factor");
          replaceTransientCurveRows(defaultCurveRowsForTarget("power_factor"));
        }
      });
    }
    if (dhChk) {
      dhChk.addEventListener("change", () => {
        $("tr-dh-fields").classList.toggle("hidden", !dhChk.checked);
      });
    }
    if (addBtn) {
      addBtn.addEventListener("click", () => {
        const tgt = targetSel ? targetSel.value : "power_factor";
        const tEnd = Math.max(0.1, parseFloat($("tr_t_end") ? $("tr_t_end").value : "5") || 5);
        const rows = defaultCurveRowsForTarget(tgt);
        const sampleVal = rows.length ? rows[rows.length - 1][1] : "1.0";
        addTransientCurveRow(String(tEnd), String(sampleVal));
      });
    }

    const playBtn = $("tr-play-btn");
    const slider = $("tr-time-slider");
    const csvBtn = $("tr-export-csv-btn");
    const pvdBtn = $("tr-export-pvd-btn");
    if (playBtn) playBtn.addEventListener("click", toggleTransientPlayback);
    if (slider) {
      slider.addEventListener("input", () => {
        loadTransientFrame(parseInt(slider.value, 10));
      });
    }
    if (csvBtn) csvBtn.addEventListener("click", () => exportTransientFiles(false));
    if (pvdBtn) pvdBtn.addEventListener("click", () => exportTransientFiles(true));
  }

  function addTransientCurveRow(tVal, vVal) {
    const tbody = $("tr-curve-tbody");
    if (!tbody) return;
    const tr = document.createElement("tr");
    const tdT = document.createElement("td");
    const tdV = document.createElement("td");
    const tdD = document.createElement("td");
    tdT.innerHTML = `<input type="text" class="tr-pt-t" value="${escapeHtmlText(String(tVal))}" />`;
    tdV.innerHTML = `<input type="text" class="tr-pt-v" value="${escapeHtmlText(String(vVal))}" />`;
    tdD.innerHTML = `<button type="button" class="btn-mini" title="Remover">×</button>`;
    tdD.querySelector("button").addEventListener("click", () => tr.remove());
    tr.append(tdT, tdV, tdD);
    tbody.appendChild(tr);
  }

  function applyTransientPreset(presetId) {
    const found = appState.transientPresets.find((p) => p.id === presetId);
    if (!found || !found.transient) return;
    const tr = found.transient;
    if ($("tr_t_end")) $("tr_t_end").value = String(tr.t_end ?? 10);
    if ($("tr_dt")) $("tr_dt").value = String(tr.dt ?? 0.5);
    if ($("tr_dt_min")) $("tr_dt_min").value = String(tr.dt_min ?? 1e-4);

    const pkeEn = Boolean(tr.kinetics && tr.kinetics.enabled);
    if ($("tr_pke_enabled")) {
      $("tr_pke_enabled").checked = pkeEn;
      $("tr-pke-fields").classList.toggle("hidden", !pkeEn);
    }
    if (pkeEn) {
      if ($("tr_pke_preset")) $("tr_pke_preset").value = tr.kinetics.preset || "pwr_uo2_boc";
      if ($("tr_alpha_d")) $("tr_alpha_d").value = String(parseFloat(String(tr.kinetics.alpha_doppler ?? -3.0)));
      if ($("tr_alpha_m")) $("tr_alpha_m").value = String(parseFloat(String(tr.kinetics.alpha_moderator ?? -10.0)));
      if ($("tr_alpha_rho")) $("tr_alpha_rho").value = String(parseFloat(String(tr.kinetics.alpha_density ?? 0.0)));
    }
    const dhEn = Boolean(tr.decay_heat && tr.decay_heat.enabled);
    if ($("tr_dh_enabled")) {
      $("tr_dh_enabled").checked = dhEn;
      $("tr-dh-fields").classList.toggle("hidden", !dhEn);
    }
    if (dhEn) {
      if ($("tr_dh_preset")) $("tr_dh_preset").value = tr.decay_heat.preset || "ans51_1979_u235_thermal";
      if ($("tr_dh_top")) $("tr_dh_top").value = String(tr.decay_heat.operating_time_s ?? 3.1536e7);
      if ($("tr_dh_sf")) $("tr_dh_sf").value = String(tr.decay_heat.safety_factor ?? 1.0);
      if ($("tr_dh_act")) $("tr_dh_act").checked = Boolean(tr.decay_heat.include_actinides ?? true);
    }

    const tbody = $("tr-curve-tbody");
    if (tbody) tbody.innerHTML = "";
    const targetSel = $("tr_curve_target");
    let chosenKey = "power_factor";
    let pts = [[0, 1], [5, 1]];
    if (pkeEn && Array.isArray(tr.kinetics.rho_ext)) {
      chosenKey = "rho_ext";
      pts = tr.kinetics.rho_ext;
    } else if (Array.isArray(tr.power_factor)) {
      chosenKey = "power_factor";
      pts = tr.power_factor;
    } else if (Array.isArray(tr.mass_flow_factor)) {
      chosenKey = "mass_flow_factor";
      pts = tr.mass_flow_factor;
    } else if (Array.isArray(tr.pressure_out)) {
      chosenKey = "pressure_out";
      pts = tr.pressure_out;
    } else if (Array.isArray(tr.t_inlet)) {
      chosenKey = "t_inlet";
      pts = tr.t_inlet;
    }
    if (targetSel) targetSel.value = chosenKey;
    updateTransientCurveHeader(chosenKey);
    for (const pair of pts) addTransientCurveRow(pair[0], pair[1]);
  }

  function collectTransientConfig() {
    const tEnd = parseFloat($("tr_t_end") ? $("tr_t_end").value : "10");
    const dt = parseFloat($("tr_dt") ? $("tr_dt").value : "0.5");
    const dtMin = parseFloat($("tr_dt_min") ? $("tr_dt_min").value : "0.0001");
    const cfg = {
      enabled: true,
      t_start: 0.0,
      t_end: tEnd,
      dt,
      dt_min: dtMin,
      interpolation: "linear",
    };
    const target = $("tr_curve_target") ? $("tr_curve_target").value : "power_factor";
    const pts = [];
    document.querySelectorAll("#tr-curve-tbody tr").forEach((tr) => {
      const t = parseFloat(tr.querySelector(".tr-pt-t").value);
      const rawV = tr.querySelector(".tr-pt-v").value.trim();
      const numV = Number(rawV);
      if (Number.isFinite(t) && rawV !== "") {
        if (Number.isFinite(numV)) {
          if (target === "rho_ext") {
            pts.push([t, `${rawV} pcm`]);
          } else if (target === "pressure_out") {
            pts.push([t, `${rawV} MPa`]);
          } else if (target === "t_inlet") {
            pts.push([t, `${rawV} ${numV < 400 ? "C" : "K"}`]);
          } else {
            pts.push([t, numV]);
          }
        } else {
          pts.push([t, rawV]);
        }
      }
    });
    const pkeEn = Boolean($("tr_pke_enabled") && $("tr_pke_enabled").checked);
    if (pkeEn) {
      cfg.kinetics = {
        enabled: true,
        preset: $("tr_pke_preset").value,
        alpha_doppler: `${parseFloat($("tr_alpha_d").value || "0")} pcm/K`,
        alpha_moderator: `${parseFloat($("tr_alpha_m").value || "0")} pcm/K`,
        alpha_density: parseFloat($("tr_alpha_rho").value || "0"),
      };
      if (target === "rho_ext" && pts.length) cfg.kinetics.rho_ext = pts;
    } else if (pts.length && target !== "rho_ext") {
      cfg[target] = pts;
    }
    if (pkeEn && pts.length && target !== "rho_ext" && target !== "power_factor") {
      cfg[target] = pts;
    }
    const dhEn = Boolean($("tr_dh_enabled") && $("tr_dh_enabled").checked);
    if (dhEn) {
      cfg.decay_heat = {
        enabled: true,
        preset: $("tr_dh_preset").value,
        operating_time_s: $("tr_dh_top").value.trim() || "31536000",
        safety_factor: parseFloat($("tr_dh_sf").value || "1.0"),
        include_actinides: Boolean($("tr_dh_act").checked),
      };
    }
    return cfg;
  }

  function setupTransientPlayback(data) {
    stopTransientPlayback();
    appState.transientFramesCache = {};
    const bar = $("tr-playback-bar");
    if (!bar) return;
    const tr = data && data.transient;
    if (!tr || !Array.isArray(tr.records) || !tr.records.length) {
      bar.classList.add("hidden");
      appState.transientRecords = [];
      return;
    }
    appState.transientRecords = tr.records;
    bar.classList.remove("hidden");
    const slider = $("tr-time-slider");
    const nFr = Number(tr.n_frames || 0);
    if (slider) {
      slider.min = "0";
      slider.max = String(Math.max(0, nFr - 1));
      slider.value = String(Math.max(0, nFr - 1));
    }
    appState.transientFrameIdx = Math.max(0, nFr - 1);
    const tLast = Array.isArray(tr.times) && tr.times.length ? tr.times[tr.times.length - 1] : 0;
    if ($("tr-time-readout")) $("tr-time-readout").textContent = `t = ${Number(tLast).toFixed(2)} s`;
    if (nFr > 0) loadTransientFrame(appState.transientFrameIdx);
    if (appState.activeView === "timeseries") renderTimeSeriesCharts();
  }

  function stopTransientPlayback() {
    if (appState.transientPlayTimer) {
      clearInterval(appState.transientPlayTimer);
      appState.transientPlayTimer = null;
    }
    const btn = $("tr-play-btn");
    if (btn) btn.textContent = "▶ Play";
  }

  function toggleTransientPlayback() {
    if (appState.transientPlayTimer) {
      stopTransientPlayback();
      return;
    }
    const slider = $("tr-time-slider");
    if (!slider) return;
    const maxIdx = parseInt(slider.max, 10);
    if (maxIdx <= 0) return;
    const speed = parseFloat($("tr-play-speed") ? $("tr-play-speed").value : "1") || 1;
    const btn = $("tr-play-btn");
    if (btn) btn.textContent = "⏸ Pause";
    if (parseInt(slider.value, 10) >= maxIdx) slider.value = "0";
    appState.transientPlayTimer = setInterval(() => {
      let idx = parseInt(slider.value, 10) + 1;
      if (idx > maxIdx) {
        stopTransientPlayback();
        return;
      }
      slider.value = String(idx);
      loadTransientFrame(idx);
    }, Math.max(80, Math.round(350 / speed)));
  }

  async function loadTransientFrame(idx) {
    appState.transientFrameIdx = idx;
    let fr = appState.transientFramesCache[idx];
    if (!fr) {
      try {
        const resp = await fetch(`/api/transient/frame/${encodeURIComponent(idx)}`);
        if (!resp.ok) return;
        fr = await resp.json();
        appState.transientFramesCache[idx] = fr;
      } catch {
        return;
      }
    }
    if (appState.transientFrameIdx !== idx) return;
    const tCur = Number(fr.t_s || 0);
    if ($("tr-time-readout")) $("tr-time-readout").textContent = `t = ${tCur.toFixed(2)} s`;
    const kp = fr.kpis || {};
    if ($("tr-frame-kpi")) {
      const d = kp.min_dnbr !== null && kp.min_dnbr !== undefined ? Number(kp.min_dnbr).toFixed(2) : "—";
      $("tr-frame-kpi").textContent =
        `T_clad=${Number(kp.max_t_clad_k || 0).toFixed(1)} K · α=${Number(kp.alpha_max || 0).toFixed(3)} · DNBR=${d}`;
    }

    const res = appState.result;
    if (!res) return;

    if (fr.fields_cell) res.fields_cell = fr.fields_cell;
    if (fr.fields_node) res.fields_node = fr.fields_node;
    if (fr.fuel && res._baseFuel) {
      res.fuel = { ...res._baseFuel, ...fr.fuel };
    }
    if (res.core && Array.isArray(fr.core_assemblies) && fr.core_assemblies.length) {
      res.core.assemblies = fr.core_assemblies;
    }

    if (kp.max_t_out_k !== undefined && kp.max_t_out_k !== null) {
      const tout = Number(kp.max_t_out_k);
      if (Number.isFinite(tout)) {
        $("kpi-tout").textContent = `${tout.toFixed(2)} K`;
        const tsat = Number(res.summary && res.summary.t_sat_K ? res.summary.t_sat_K : 617.9);
        $("kpi-tout-sub").textContent = `${(tout - 273.15).toFixed(1)} °C (t=${tCur.toFixed(2)} s · T_sat=${(tsat - 273.15).toFixed(1)} °C)`;
      }
    }
    if (kp.alpha_max !== undefined && kp.alpha_max !== null) {
      const am = Number(kp.alpha_max);
      if (Number.isFinite(am)) {
        $("kpi-void").textContent = `${(am * 100).toFixed(2)} %`;
      }
    }
    const dnbrEl = $("kpi-dnbr");
    if (dnbrEl) {
      if (kp.min_dnbr !== null && kp.min_dnbr !== undefined && Number.isFinite(Number(kp.min_dnbr)) && Number(kp.min_dnbr) < 100) {
        const dv = Number(kp.min_dnbr);
        dnbrEl.textContent = dv.toFixed(3);
        dnbrEl.className = `kpi-value ${dv < 1.3 ? "warn" : "ok"}`;
      } else if (!res.meta.two_phase) {
        dnbrEl.textContent = "—";
        dnbrEl.className = "kpi-value";
      }
    }
    if (res.fuel && kp.max_t_fuel_k !== undefined && Number.isFinite(Number(kp.max_t_fuel_k))) {
      $("kpi-fuel").textContent = `${Number(kp.max_t_fuel_k).toFixed(1)} K`;
      if (kp.max_t_clad_k !== undefined && Number.isFinite(Number(kp.max_t_clad_k))) {
        $("kpi-fuel-sub").textContent = `T_clad=${Number(kp.max_t_clad_k).toFixed(1)} K · t=${tCur.toFixed(2)} s`;
      }
    } else if (!res.fuel && kp.delta_p_pa !== undefined && Number.isFinite(Number(kp.delta_p_pa))) {
      $("kpi-fuel").textContent = `${(Number(kp.delta_p_pa) * 1e-3).toFixed(2)} kPa`;
    }

    renderActiveView();
  }

  async function exportTransientFiles(includePvd) {
    const links = $("tr-export-links");
    try {
      const resp = await fetch("/api/export-transient", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ include_pvd: Boolean(includePvd) }),
      });
      const data = await resp.json();
      if (!resp.ok) {
        showError(data.error || "Falha ao exportar transiente.");
        return;
      }
      if (links && Array.isArray(data.files)) {
        links.innerHTML = data.files
          .map((f) => `<a href="${f.download_url}" target="_blank" rel="noopener">${escapeHtmlText(f.filename)}</a>`)
          .join(" ");
        links.classList.remove("hidden");
      }
    } catch (err) {
      showError(`Erro ao exportar transiente: ${err.message}`);
    }
  }

  function _drawSvgLineSeries(svgId, times, seriesList) {
    const svg = $(svgId);
    if (!svg) return;
    const W = 420;
    const H = 170;
    const padL = 52;
    const padR = 14;
    const padT = 16;
    const padB = 26;
    const validVals = [];
    for (const s of seriesList) {
      for (const v of s.values) {
        if (v !== null && v !== undefined && Number.isFinite(v)) validVals.push(v);
      }
    }
    if (!times.length || !validVals.length) {
      svg.innerHTML = `<text x="210" y="88" text-anchor="middle" fill="#64748b" font-size="11">Sem dados</text>`;
      return;
    }
    const tMin = Math.min(...times);
    const tMax = Math.max(...times) > tMin ? Math.max(...times) : tMin + 1;
    let yMin = Math.min(...validVals);
    let yMax = Math.max(...validVals);
    if (yMax <= yMin) {
      yMin -= 0.5;
      yMax += 0.5;
    } else {
      const m = 0.06 * (yMax - yMin);
      yMin -= m;
      yMax += m;
    }
    const xOf = (t) => padL + ((t - tMin) / (tMax - tMin)) * (W - padL - padR);
    const yOf = (v) => padT + (1 - (v - yMin) / (yMax - yMin)) * (H - padT - padB);
    let out = `<rect x="${padL}" y="${padT}" width="${W - padL - padR}" height="${H - padT - padB}" fill="none" stroke="#cbd5e1" stroke-width="1"/>`;
    out += `<text x="${padL - 4}" y="${padT + 8}" text-anchor="end" font-size="9" fill="#475569">${yMax.toPrecision(4)}</text>`;
    out += `<text x="${padL - 4}" y="${H - padB}" text-anchor="end" font-size="9" fill="#475569">${yMin.toPrecision(4)}</text>`;
    out += `<text x="${padL}" y="${H - 8}" text-anchor="start" font-size="9" fill="#475569">${tMin.toFixed(1)} s</text>`;
    out += `<text x="${W - padR}" y="${H - 8}" text-anchor="end" font-size="9" fill="#475569">${tMax.toFixed(1)} s</text>`;
    let lx = padL;
    for (const s of seriesList) {
      const pts = [];
      for (let i = 0; i < times.length; i++) {
        const v = s.values[i];
        if (v !== null && v !== undefined && Number.isFinite(v)) {
          pts.push(`${xOf(times[i]).toFixed(1)},${yOf(v).toFixed(1)}`);
        }
      }
      if (pts.length) {
        out += `<polyline fill="none" stroke="${s.color}" stroke-width="2" points="${pts.join(" ")}"/>`;
      }
      out += `<text x="${lx}" y="11" font-size="9" fill="${s.color}" font-weight="600">${escapeHtmlText(s.label)}</text>`;
      lx += s.label.length * 5.6 + 14;
    }
    const curFrame = appState.transientFramesCache && appState.transientFramesCache[appState.transientFrameIdx];
    if (curFrame && Number.isFinite(Number(curFrame.t_s))) {
      const cx = xOf(Number(curFrame.t_s));
      if (cx >= padL && cx <= W - padR) {
        out += `<line x1="${cx.toFixed(1)}" y1="${padT}" x2="${cx.toFixed(1)}" y2="${H - padB}" stroke="#64748b" stroke-width="1" stroke-dasharray="3,2"/>`;
      }
    }
    svg.innerHTML = out;
  }

  function renderTimeSeriesCharts() {
    const recs = appState.transientRecords || [];
    const emptyNote = $("ts-empty-note");
    const grid = $("ts-charts-grid");
    if (!emptyNote || !grid) return;
    if (!recs.length) {
      emptyNote.classList.remove("hidden");
      grid.classList.add("hidden");
      return;
    }
    emptyNote.classList.add("hidden");
    grid.classList.remove("hidden");
    const times = recs.map((r) => Number(r.t_s || 0));
    _drawSvgLineSeries("ts-svg-dnbr", times, [
      { label: "DNBR min", color: "#dc2626", values: recs.map((r) => (r.min_dnbr !== null && r.min_dnbr < 100 ? Number(r.min_dnbr) : null)) },
    ]);
    _drawSvgLineSeries("ts-svg-temps", times, [
      { label: "T_fuel", color: "#b91c1c", values: recs.map((r) => Number(r.max_t_fuel_k)) },
      { label: "T_clad", color: "#d97706", values: recs.map((r) => Number(r.max_t_clad_k)) },
      { label: "T_out", color: "#2563eb", values: recs.map((r) => Number(r.max_t_out_k)) },
    ]);
    _drawSvgLineSeries("ts-svg-power", times, [
      { label: "P_tot", color: "#0f172a", values: recs.map((r) => Number(r.power_total_w || 0) * 1e-6) },
      { label: "P_fiss", color: "#2563eb", values: recs.map((r) => Number(r.power_imm_w || 0) * 1e-6) },
      { label: "P_decay", color: "#d97706", values: recs.map((r) => Number(r.power_decay_w || 0) * 1e-6) },
    ]);
    _drawSvgLineSeries("ts-svg-hyd", times, [
      { label: "ΔP [kPa]", color: "#0284c7", values: recs.map((r) => Number(r.delta_p_pa || 0) * 1e-3) },
      { label: "α_max [%]", color: "#7c3aed", values: recs.map((r) => Number(r.alpha_max || 0) * 100) },
    ]);
    _drawSvgLineSeries("ts-svg-rho", times, [
      { label: "ρ [pcm]", color: "#059669", values: recs.map((r) => Number(r.reactivity_pcm || 0)) },
    ]);
  }

  // Utilitário de Canvas HiDPI
  function prepCanvas(canvas) {
    const rect = canvas.parentElement.getBoundingClientRect();
    const w = Math.max(200, Math.floor(rect.width - 20));
    const h = Math.max(200, Math.floor(rect.height - 20));
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    if (canvas.width !== Math.floor(w * dpr) || canvas.height !== Math.floor(h * dpr)) {
      canvas.width = Math.floor(w * dpr);
      canvas.height = Math.floor(h * dpr);
      canvas.style.width = `${w}px`;
      canvas.style.height = `${h}px`;
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    return { ctx, w, h };
  }

  // ==================== VIEW 1: MAPA 2D TRANSVERSAL ====================
  function renderMap2D() {
    const data = appState.result;
    const { ctx, w, h } = prepCanvas(mapCanvas);

    const fieldKey = appState.mapField;
    const fieldMeta = MAP_FIELDS.find((f) => f.key === fieldKey) || MAP_FIELDS[0];
    const fieldArr = data.fields_cell[fieldKey];
    const zIdx = appState.zIndex;
    const sliceVals = fieldArr[zIdx];

    // Calcula faixa min/max
    let vmin = Infinity;
    let vmax = -Infinity;
    const scanArr = appState.mapGlobalScale ? fieldArr : [sliceVals];
    for (const row of scanArr) {
      for (const v of row) {
        if (v !== null && v !== undefined && Number.isFinite(v)) {
          if (v < vmin) vmin = v;
          if (v > vmax) vmax = v;
        }
      }
    }
    if (!Number.isFinite(vmin)) {
      vmin = 0;
      vmax = 1;
    }
    if (Math.abs(vmax - vmin) < 1e-12) {
      vmax = vmin + 1e-6;
    }

    // Geometria em tela (deixa espaço à direita para barra de cores)
    const padLeft = 48;
    const padTop = 36;
    const padBottom = 38;
    const padRight = 96;
    const plotW = Math.max(100, w - padLeft - padRight);
    const plotH = Math.max(100, h - padTop - padBottom);
    const squareSize = Math.min(plotW, plotH);
    const ox = padLeft + (plotW - squareSize) * 0.5;
    const oy = padTop + (plotH - squareSize) * 0.5;

    const edges = data.geometry.edges_m;
    const domainLen = edges[edges.length - 1];
    const scale = squareSize / domainLen;

    const toScreenX = (xm) => ox + xm * scale;
    const toScreenY = (ym) => oy + squareSize - ym * scale;

    // Título superior
    ctx.fillStyle = "#152232";
    ctx.font = "600 13px 'Segoe UI', sans-serif";
    ctx.textAlign = "left";
    ctx.fillText(
      `${fieldMeta.label} [${fieldMeta.unit}] — z = ${data.geometry.z_mid[zIdx].toFixed(3)} m`,
      ox,
      20
    );

    if (data.meta.n_guide_tubes > 0) {
      ctx.font = "600 11px 'Segoe UI', sans-serif";
      ctx.textAlign = "right";
      ctx.fillStyle = "#0369a1";
      ctx.fillText(
        `Varetas: ${data.meta.n_fuel_rods} · Tubos Guias (azul): ${data.meta.n_guide_tubes}`,
        ox + squareSize,
        20
      );
    }

    const nSide = data.meta.n_side;
    const cellsHit = [];
    const labelQueue = [];
    const baseGridLineW = nSide > 10 ? 0.55 : 1.0;

    // Desenha subcanais
    for (let iy = 0; iy < nSide; iy++) {
      for (let ix = 0; ix < nSide; ix++) {
        const ch = iy * nSide + ix;
        const x0 = toScreenX(edges[ix]);
        const x1 = toScreenX(edges[ix + 1]);
        const yBottom = toScreenY(edges[iy]);
        const yTop = toScreenY(edges[iy + 1]);
        const cw = x1 - x0;
        const chPx = yBottom - yTop;

        const val = sliceVals[ch];
        let fillCss = "#e2e8f0";
        let textColor = "#0f172a";
        if (val !== null && val !== undefined && Number.isFinite(val)) {
          const t = (val - vmin) / (vmax - vmin);
          const col = sampleColormap(appState.mapCmap, t);
          fillCss = col.css;
          textColor = luminance(col.r, col.g, col.b) < 140 ? "#ffffff" : "#0f172a";
        }

        ctx.fillStyle = fillCss;
        ctx.fillRect(x0, yTop, cw, chPx);

        ctx.strokeStyle = ch === appState.selectedChannel ? "#0f172a" : "rgba(15,23,42,0.32)";
        ctx.lineWidth = ch === appState.selectedChannel ? 2.4 : baseGridLineW;
        ctx.strokeRect(x0, yTop, cw, chPx);

        labelQueue.push({
          ch,
          ix,
          iy,
          type: data.geometry.channel_types[ch],
          x0,
          yTop,
          yBottom,
          cw,
          chPx,
          val,
          textColor,
        });

        cellsHit.push({ ch, x0, y0: yTop, x1, y1: yBottom, val });
      }
    }

    // Desenha varetas combustíveis e tubos guias (ou quartos de vareta no caso PSBT S1)
    const rPxDefault = data.geometry.rod_radius_m * scale;
    const pinTypes = data.geometry.pin_types || [];
    const pinRadii = data.geometry.pin_radii_m || [];
    const rodsHit = [];

    if (data.meta.mode === "psbt_s1") {
      // Recorte visual dos 4 quartos de vareta nos cantos do subcanal S1
      ctx.save();
      ctx.beginPath();
      ctx.rect(ox, oy, squareSize, squareSize);
      ctx.clip();
      const corners = [
        [ox, oy],
        [ox + squareSize, oy],
        [ox, oy + squareSize],
        [ox + squareSize, oy + squareSize],
      ];
      for (const [cx, cy] of corners) {
        ctx.beginPath();
        ctx.arc(cx, cy, rPxDefault, 0, Math.PI * 2);
        ctx.fillStyle = "#334155";
        ctx.fill();
        ctx.strokeStyle = "#f8fafc";
        ctx.lineWidth = 1.5;
        ctx.stroke();
      }
      ctx.restore();
    } else {
      const centers = data.geometry.rod_centers_m;
      const pinStrokeW = nSide > 10 ? 0.9 : 1.5;
      for (let r = 0; r < centers.length; r++) {
        const cx = toScreenX(centers[r][0]);
        const cy = toScreenY(centers[r][1]);
        const isGt = pinTypes[r] === "guide_tube";
        const rPx = pinRadii[r] ? pinRadii[r] * scale : rPxDefault;
        const isSelRod = data.fuel && r === appState.selectedRod;

        if (isGt) {
          // Tubo guia: anel metálico azul/ciano com núcleo de água (não aquecido)
          ctx.beginPath();
          ctx.arc(cx, cy, rPx, 0, Math.PI * 2);
          ctx.fillStyle = isSelRod ? "#0369a1" : "#0284c7";
          ctx.fill();
          ctx.strokeStyle = isSelRod ? "#fde047" : "#f8fafc";
          ctx.lineWidth = isSelRod ? 2.2 : pinStrokeW;
          ctx.stroke();

          ctx.beginPath();
          ctx.arc(cx, cy, rPx * 0.68, 0, Math.PI * 2);
          ctx.fillStyle = "#e0f2fe";
          ctx.fill();

          if (rPx >= 10) {
            ctx.fillStyle = "#0369a1";
            ctx.font = "700 8.5px 'Cascadia Code', monospace";
            ctx.textAlign = "center";
            ctx.fillText("GT", cx, cy + 3);
          }
        } else {
          ctx.beginPath();
          ctx.arc(cx, cy, rPx, 0, Math.PI * 2);
          ctx.fillStyle = isSelRod ? "#1e293b" : "#334155";
          ctx.fill();
          ctx.strokeStyle = isSelRod ? "#38bdf8" : "#f8fafc";
          ctx.lineWidth = isSelRod ? 2.2 : pinStrokeW;
          ctx.stroke();

          // Núcleo de UO2 interno
          ctx.beginPath();
          ctx.arc(cx, cy, rPx * 0.72, 0, Math.PI * 2);
          ctx.fillStyle = isSelRod ? "#fb923c" : "#64748b";
          ctx.fill();

          if (rPx >= 11) {
            ctx.fillStyle = "#ffffff";
            ctx.font = "700 9.5px 'Cascadia Code', monospace";
            ctx.textAlign = "center";
            ctx.fillText(`R${r}`, cx, cy + 3);
          }
        }

        rodsHit.push({ rod: r, cx, cy, rPx, isGt });
      }
    }

    // Desenha rótulos dos subcanais posicionados nas áreas livres (sem sobrepor varetas)
    for (const lbl of labelQueue) {
      const { ch, ix, iy, type, x0, yTop, yBottom, cw, chPx, val, textColor } = lbl;
      const valStr = val === null ? "∞" : val.toFixed(fieldMeta.digits);

      if (type === "corner") {
        // Canto: coloca apenas #ch no vértice externo livre (valores completos no tooltip/inspetor)
        if (cw >= 28 && chPx >= 28) {
          const isLeft = ix === 0;
          const isTop = iy === nSide - 1;
          ctx.fillStyle = textColor;
          ctx.font = "700 9.5px 'Cascadia Code', monospace";
          ctx.textAlign = isLeft ? "left" : "right";
          const tx = isLeft ? x0 + 4 : x0 + cw - 4;
          const ty = isTop ? yTop + 12 : yBottom - 5;
          ctx.fillText(`#${ch}`, tx, ty);
        }
      } else if (cw >= 42 && chPx >= 32) {
        let tx = x0 + cw * 0.5;
        let ty = yTop + chPx * 0.5;
        if (type === "edge") {
          if (ix === 0) tx = x0 + cw * 0.36;
          else if (ix === nSide - 1) tx = x0 + cw * 0.64;
          if (iy === 0) ty = yBottom - chPx * 0.36;
          else if (iy === nSide - 1) ty = yTop + chPx * 0.36;
        }
        ctx.fillStyle = textColor;
        ctx.textAlign = "center";
        ctx.font = "700 10.5px 'Cascadia Code', monospace";
        ctx.fillText(valStr, tx, ty + 4);
        if (cw >= 52 && chPx >= 46) {
          ctx.font = "600 9px 'Segoe UI', sans-serif";
          ctx.globalAlpha = 0.82;
          ctx.fillText(`#${ch}`, tx, ty - 8);
          ctx.globalAlpha = 1;
        }
      }
    }

    // Borda externa do duto
    ctx.strokeStyle = "#0f172a";
    ctx.lineWidth = 2;
    ctx.strokeRect(ox, oy, squareSize, squareSize);

    // Dimensões em mm nos eixos
    ctx.fillStyle = "#475569";
    ctx.font = "11px 'Cascadia Code', monospace";
    ctx.textAlign = "center";
    ctx.fillText(`x [mm] (0 → ${(domainLen * 1e3).toFixed(1)} mm)`, ox + squareSize * 0.5, oy + squareSize + 24);
    ctx.save();
    ctx.translate(ox - 24, oy + squareSize * 0.5);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText(`y [mm]`, 0, 0);
    ctx.restore();

    // Barra de cores (Colorbar)
    const cbX = ox + squareSize + 22;
    const cbW = 16;
    const cbH = squareSize;
    const steps = 80;
    for (let s = 0; s < steps; s++) {
      const t = 1 - s / (steps - 1);
      ctx.fillStyle = sampleColormap(appState.mapCmap, t).css;
      ctx.fillRect(cbX, oy + (s / steps) * cbH, cbW, cbH / steps + 1);
    }
    ctx.strokeStyle = "#64748b";
    ctx.lineWidth = 1;
    ctx.strokeRect(cbX, oy, cbW, cbH);

    ctx.fillStyle = "#334155";
    ctx.font = "11px 'Cascadia Code', monospace";
    ctx.textAlign = "left";
    const nTicks = 5;
    for (let k = 0; k < nTicks; k++) {
      const frac = k / (nTicks - 1);
      const val = vmax - frac * (vmax - vmin);
      const ty = oy + frac * cbH;
      ctx.fillText(val.toFixed(fieldMeta.digits), cbX + cbW + 6, ty + 4);
    }

    appState.mapHitGeometry = { cellsHit, rodsHit, fieldMeta };
  }

  function handleMapMouseMove(ev) {
    const hit = appState.mapHitGeometry;
    if (!hit || !appState.result) return;
    const rect = mapCanvas.getBoundingClientRect();
    const mx = ev.clientX - rect.left;
    const my = ev.clientY - rect.top;
    const zIdx = appState.zIndex;

    // Prioriza hit em vareta / tubo guia
    for (const r of hit.rodsHit) {
      const dx = mx - r.cx;
      const dy = my - r.cy;
      if (dx * dx + dy * dy <= r.rPx * r.rPx) {
        const fuel = appState.result.fuel;
        const nRodsSide = appState.result.meta.n_rods;
        const ry = Math.floor(r.rod / nRodsSide);
        const rx = r.rod % nRodsSide;
        let html;
        if (r.isGt) {
          html =
            `<strong>Tubo Guia #${r.rod}</strong> (ry=${ry}, rx=${rx})` +
            `<br>Não aquecido (q' = 0 kW/m)` +
            `<br>D<sub>ext</sub>: ${(appState.result.meta.guide_tube_diameter_m * 1e3).toFixed(2)} mm`;
          if (fuel) {
            html += `<br>T<sub>parede</sub> ≈ T<sub>bulk</sub>: ${fuel.t_bulk_K[zIdx][r.rod].toFixed(1)} K`;
          }
        } else {
          html = `<strong>Vareta R${r.rod}</strong> (ry=${ry}, rx=${rx})`;
          if (fuel) {
            html +=
              `<br>q': ${fuel.linear_power_kW_m[zIdx][r.rod].toFixed(2)} kW/m` +
              `<br>T<sub>centro</sub>: ${fuel.t_fuel_centerline_K[zIdx][r.rod].toFixed(1)} K` +
              `<br>T<sub>Doppler</sub>: ${fuel.t_fuel_doppler_K[zIdx][r.rod].toFixed(1)} K` +
              `<br>T<sub>clad,out</sub>: ${fuel.t_clad_outer_K[zIdx][r.rod].toFixed(1)} K`;
          } else {
            html += `<br>Condução 1D desabilitada`;
          }
        }
        placeTooltip(mapTooltip, mx, my, rect.width, rect.height, html);
        mapCanvas.style.cursor = "pointer";
        return;
      }
    }

    // Hit em subcanal
    for (const c of hit.cellsHit) {
      if (mx >= c.x0 && mx <= c.x1 && my >= c.y0 && my <= c.y1) {
        const fc = appState.result.fields_cell;
        const valStr = c.val === null ? "∞" : c.val.toFixed(hit.fieldMeta.digits);
        const html =
          `<strong>Subcanal #${c.ch}</strong> (${appState.result.geometry.channel_types[c.ch]})` +
          `<br>${hit.fieldMeta.label}: <strong>${valStr} ${hit.fieldMeta.unit}</strong>` +
          `<br>T: ${fc.temperature_K[zIdx][c.ch].toFixed(2)} K · α: ${fc.void_fraction[zIdx][c.ch].toFixed(4)}` +
          `<br>F<sub>ΔH</sub>: ${fc.f_delta_h[zIdx][c.ch].toFixed(3)} · F<sub>Q</sub>: ${fc.f_q[zIdx][c.ch].toFixed(3)}` +
          `<br>G: ${fc.mass_flux_kg_m2s[zIdx][c.ch].toFixed(1)} kg/(m²·s)`;
        placeTooltip(mapTooltip, mx, my, rect.width, rect.height, html);
        mapCanvas.style.cursor = "pointer";
        return;
      }
    }

    mapTooltip.classList.add("hidden");
    mapCanvas.style.cursor = "default";
  }

  function handleMapClick(ev) {
    const hit = appState.mapHitGeometry;
    if (!hit || !appState.result) return;
    const rect = mapCanvas.getBoundingClientRect();
    const mx = ev.clientX - rect.left;
    const my = ev.clientY - rect.top;

    for (const r of hit.rodsHit) {
      const dx = mx - r.cx;
      const dy = my - r.cy;
      if (dx * dx + dy * dy <= r.rPx * r.rPx) {
        appState.selectedRod = r.rod;
        radialRodSel.value = String(r.rod);
        renderMap2D();
        renderInspector();
        return;
      }
    }

    for (const c of hit.cellsHit) {
      if (mx >= c.x0 && mx <= c.x1 && my >= c.y0 && my <= c.y1) {
        appState.selectedChannel = c.ch;
        axialChannelSel.value = String(c.ch);
        renderMap2D();
        renderInspector();
        return;
      }
    }
  }

  function renderInspector() {
    const data = appState.result;
    if (!data) return;
    const zIdx = appState.zIndex;
    const ch = appState.selectedChannel;
    const fc = data.fields_cell;
    const typesPt = { corner: "Canto", edge: "Borda", interior: "Interno", single: "Central S1" };

    const dnbrVal = fc.dnbr[zIdx][ch];
    const rows = [
      ["Subcanal", `#${ch} (${typesPt[data.geometry.channel_types[ch]] || ""})`],
      ["Elevação z", `${data.geometry.z_mid[zIdx].toFixed(3)} m`],
      ["Área / D_h", `${data.geometry.area_mm2[ch].toFixed(1)} mm² / ${data.geometry.dh_mm[ch].toFixed(2)} mm`],
      ["Temperatura", `${fc.temperature_K[zIdx][ch].toFixed(2)} K (${(fc.temperature_K[zIdx][ch] - 273.15).toFixed(1)} °C)`],
      ["Pressão", `${fc.pressure_MPa[zIdx][ch].toFixed(4)} MPa`],
      ["Perda ΔP acum. / local", `${fc.pressure_drop_kPa[zIdx][ch].toFixed(3)} / ${fc.pressure_drop_local_kPa[zIdx][ch].toFixed(3)} kPa`],
      ["Coef. K acum. / local", `${fc.loss_coeff_cum[zIdx][ch].toFixed(3)} / ${fc.loss_coeff_local[zIdx][ch].toFixed(3)}`],
      ["Entalpia", `${fc.enthalpy_kJ_kg[zIdx][ch].toFixed(2)} kJ/kg`],
      ["Fluxo mássico G", `${fc.mass_flux_kg_m2s[zIdx][ch].toFixed(1)} kg/(m²·s)`],
      ["Velocidade axial u", `${fc.axial_velocity_m_s[zIdx][ch].toFixed(3)} m/s`],
      ["Densidade ρ", `${fc.density_kg_m3[zIdx][ch].toFixed(2)} kg/m³`],
      ["Fração de vazio α", `${fc.void_fraction[zIdx][ch].toFixed(4)}`],
      ["Título real x / x_eq", `${fc.quality_flow[zIdx][ch].toFixed(4)} / ${fc.quality_eq[zIdx][ch].toFixed(4)}`],
      ["Potência linear", `${fc.linear_power_kW_m[zIdx][ch].toFixed(2)} kW/m`],
      ["Fator F_ΔH(z) / F_R", `${fc.f_delta_h[zIdx][ch].toFixed(3)} / ${(data.geometry.f_radial ? data.geometry.f_radial[ch] : 0).toFixed(3)}`],
      ["Fator F_Q(z)", `${fc.f_q[zIdx][ch].toFixed(3)}`],
      ["DNBR (W-3)", dnbrVal === null ? "∞" : dnbrVal.toFixed(3)],
    ];

    if (data.fuel) {
      const r = appState.selectedRod;
      const isGt = (data.fuel.pin_types || [])[r] === "guide_tube";
      if (isGt) {
        rows.push(["Pino selecionado", `Tubo Guia #${r} (q'=0 kW/m)`]);
        rows.push(["D tubo guia", `${(data.meta.guide_tube_diameter_m * 1e3).toFixed(2)} mm`]);
        rows.push(["T parede (isotérm.)", `${data.fuel.t_bulk_K[zIdx][r].toFixed(1)} K`]);
      } else {
        const fShort = (data.fuel.fuel_material_label || "Comb.").split(" ")[0];
        rows.push(["Vareta selecionada", `R${r} (q'=${data.fuel.linear_power_kW_m[zIdx][r].toFixed(1)} kW/m)`]);
        rows.push([`T centro ${fShort}`, `${data.fuel.t_fuel_centerline_K[zIdx][r].toFixed(1)} K`]);
        rows.push(["T Doppler", `${data.fuel.t_fuel_doppler_K[zIdx][r].toFixed(1)} K`]);
        rows.push(["T clad externo", `${data.fuel.t_clad_outer_K[zIdx][r].toFixed(1)} K`]);
      }
    }

    inspectorBody.innerHTML = rows
      .map(([k, v]) => `<div class="kv-row"><span>${k}</span><strong>${v}</strong></div>`)
      .join("");
  }

  // ==================== VIEW 2: PERFIS AXIAIS 1D ====================
  function renderAxialChart() {
    const data = appState.result;
    const { ctx, w, h } = prepCanvas(axialCanvas);

    const fKey = appState.axialField;
    const fMeta = AXIAL_FIELDS.find((f) => f.key === fKey) || AXIAL_FIELDS[0];
    const ch = appState.selectedChannel;

    let zAxis = fMeta.source === "node" ? data.geometry.z_nodes : data.geometry.z_mid;
    const series = [];

    if (fMeta.source === "fuel" && data.fuel) {
      const r = appState.selectedRod;
      const fShort = (data.fuel.fuel_material_label || "Comb.").split(" ")[0];
      zAxis = data.geometry.z_mid;
      series.push({
        label: `Centro ${fShort} (R${r})`,
        color: "#dc2626",
        width: 2.4,
        y: data.fuel.t_fuel_centerline_K.map((row) => row[r]),
      });
      series.push({
        label: `Doppler Rowlands (R${r})`,
        color: "#ea580c",
        width: 2.0,
        dashed: true,
        y: data.fuel.t_fuel_doppler_K.map((row) => row[r]),
      });
      series.push({
        label: `Superfície Pastilha (R${r})`,
        color: "#d97706",
        width: 2.0,
        y: data.fuel.t_fuel_surface_K.map((row) => row[r]),
      });
      series.push({
        label: `Revestimento Ext. (R${r})`,
        color: "#0284c7",
        width: 2.0,
        y: data.fuel.t_clad_outer_K.map((row) => row[r]),
      });
    } else {
      const table = fMeta.source === "node" ? data.fields_node[fKey] : data.fields_cell[fKey];
      const getCol = (cIdx) => table.map((row) => row[cIdx]);

      series.push({
        label: `Subcanal #${ch}`,
        color: "#1d4ed8",
        width: 2.6,
        y: getCol(ch),
      });

      if (appState.axialShowExtrema && data.meta.n_ch > 1) {
        const hot = data.summary.hot_channel;
        const cold = data.summary.cold_channel;
        if (hot !== ch) {
          series.push({ label: `Canal Quente (#${hot})`, color: "#dc2626", width: 2.0, y: getCol(hot) });
        }
        if (cold !== ch) {
          series.push({ label: `Canal Frio (#${cold})`, color: "#0f766e", width: 1.8, dashed: true, y: getCol(cold) });
        }
        const meanY = table.map((row) => {
          const valid = row.filter((v) => v !== null && Number.isFinite(v));
          if (valid.length === 0) return null;
          return valid.reduce((a, b) => a + b, 0) / valid.length;
        });
        series.push({ label: "Média do Feixe", color: "#475569", width: 1.7, dashed: true, y: meanY });
      }
    }

    const pad = { left: 74, right: 26, top: 44, bottom: 48 };
    const pw = Math.max(120, w - pad.left - pad.right);
    const ph = Math.max(120, h - pad.top - pad.bottom);

    let ymin = Infinity;
    let ymax = -Infinity;
    for (const s of series) {
      for (const v of s.y) {
        if (v !== null && v !== undefined && Number.isFinite(v)) {
          if (v < ymin) ymin = v;
          if (v > ymax) ymax = v;
        }
      }
    }
    if (fKey === "void_fraction" && data.benchmark) {
      ymin = Math.min(ymin, data.benchmark.alpha_exp);
      ymax = Math.max(ymax, data.benchmark.alpha_exp);
    }
    if (!Number.isFinite(ymin)) {
      ymin = 0;
      ymax = 1;
    }
    const span = ymax - ymin;
    if (span < 1e-9) {
      ymin -= 0.5;
      ymax += 0.5;
    } else {
      ymin -= span * 0.06;
      ymax += span * 0.08;
    }
    if (fKey === "void_fraction") ymin = Math.max(0, ymin);

    const xmin = 0;
    const xmax = data.meta.height_m;
    const x2px = (x) => pad.left + ((x - xmin) / (xmax - xmin)) * pw;
    const y2px = (y) => pad.top + ph - ((y - ymin) / (ymax - ymin)) * ph;

    drawCartesianAxes(ctx, {
      pad, pw, ph, xmin, xmax, ymin, ymax,
      xLabel: "Elevação axial z [m]",
      yLabel: fMeta.label,
      yDigits: fMeta.digits,
    });

    // Linhas verticais das grades espaçadoras
    ctx.save();
    ctx.setLineDash([4, 4]);
    ctx.strokeStyle = "rgba(100, 116, 139, 0.45)";
    ctx.lineWidth = 1;
    for (const zg of data.geometry.grid_elevations_m) {
      const gx = x2px(zg);
      ctx.beginPath();
      ctx.moveTo(gx, pad.top);
      ctx.lineTo(gx, pad.top + ph);
      ctx.stroke();
    }
    ctx.restore();

    // Curvas
    for (const s of series) {
      ctx.save();
      ctx.strokeStyle = s.color;
      ctx.lineWidth = s.width;
      if (s.dashed) ctx.setLineDash([6, 4]);
      ctx.beginPath();
      let started = false;
      for (let i = 0; i < zAxis.length; i++) {
        const yv = s.y[i];
        if (yv === null || yv === undefined || !Number.isFinite(yv)) {
          started = false;
          continue;
        }
        const px = x2px(zAxis[i]);
        const py = y2px(yv);
        if (!started) {
          ctx.moveTo(px, py);
          started = true;
        } else {
          ctx.lineTo(px, py);
        }
      }
      ctx.stroke();
      ctx.restore();
    }

    // Ponto experimental PSBT quando visualizando fração de vazio
    if (fKey === "void_fraction" && data.benchmark) {
      const bx = x2px(data.benchmark.z_meas_m);
      const by = y2px(data.benchmark.alpha_exp);
      ctx.fillStyle = "#0f766e";
      ctx.beginPath();
      ctx.arc(bx, by, 6, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 2;
      ctx.stroke();
      ctx.fillStyle = "#0f766e";
      ctx.font = "700 11px 'Segoe UI', sans-serif";
      ctx.textAlign = "right";
      ctx.fillText(`Exp PSBT (${data.benchmark.alpha_exp.toFixed(3)})`, bx - 10, by - 8);
    }

    drawLegend(ctx, series, pad.left, 18);
    appState.axialHitGeometry = { pad, pw, ph, zAxis, series, fMeta, x2px };
  }

  function handleAxialMouseMove(ev) {
    const hit = appState.axialHitGeometry;
    if (!hit) return;
    const rect = axialCanvas.getBoundingClientRect();
    const mx = ev.clientX - rect.left;
    const my = ev.clientY - rect.top;
    const { pad, pw, ph, zAxis, series, fMeta } = hit;

    if (mx < pad.left || mx > pad.left + pw || my < pad.top || my > pad.top + ph) {
      axialTooltip.classList.add("hidden");
      return;
    }

    const zHover = ((mx - pad.left) / pw) * appState.result.meta.height_m;
    let bestIdx = 0;
    let bestDist = Infinity;
    for (let i = 0; i < zAxis.length; i++) {
      const d = Math.abs(zAxis[i] - zHover);
      if (d < bestDist) {
        bestDist = d;
        bestIdx = i;
      }
    }

    const lines = [`<strong>z = ${zAxis[bestIdx].toFixed(3)} m</strong>`];
    for (const s of series) {
      const v = s.y[bestIdx];
      const str = v === null || v === undefined ? "∞" : v.toFixed(fMeta.digits);
      lines.push(`<span style="color:${s.color}">●</span> ${s.label}: <strong>${str} ${fMeta.unit}</strong>`);
    }
    placeTooltip(axialTooltip, mx, my, rect.width, rect.height, lines.join("<br>"));
  }

  // ==================== VIEW 3: PERFIL RADIAL DA VARETA ====================
  function renderRadialChart() {
    const data = appState.result;
    if (!data.fuel) {
      radialUnavailable.innerHTML =
        "<p>A condução radial 1D na vareta não foi calculada para este cenário " +
        "(habilite <em>Condução radial 1D na vareta</em> no painel esquerdo para feixes com varetas).</p>";
      radialUnavailable.classList.remove("hidden");
      radialContent.classList.add("hidden");
      return;
    }
    const fuel = data.fuel;
    const rId = appState.selectedRod;
    if ((fuel.pin_types || [])[rId] === "guide_tube") {
      radialUnavailable.innerHTML =
        `<p>O pino <strong>#${rId}</strong> é um <strong>Tubo Guia</strong> não aquecido (q' = 0 kW/m, sem pastilha de UO₂). ` +
        `Selecione uma vareta combustível no seletor acima ou no Mapa 2D para visualizar o perfil radial de temperatura.</p>`;
      radialUnavailable.classList.remove("hidden");
      radialContent.classList.add("hidden");
      return;
    }
    radialUnavailable.classList.add("hidden");
    radialContent.classList.remove("hidden");

    const { ctx, w, h } = prepCanvas(radialCanvas);
    const zIdx = appState.zIndex;

    const rFuel = fuel.r_fuel_mm;
    const rCi = fuel.r_clad_inner_mm;
    const rCo = fuel.r_clad_outer_mm;
    const rBulk = rCo * 1.14;

    const tRad = fuel.t_radial_K[zIdx][rId];
    const tCenter = fuel.t_fuel_centerline_K[zIdx][rId];
    const tSurf = fuel.t_fuel_surface_K[zIdx][rId];
    const tDop = fuel.t_fuel_doppler_K[zIdx][rId];
    const tCi = fuel.t_clad_inner_K[zIdx][rId];
    const tCo = fuel.t_clad_outer_K[zIdx][rId];
    const tBulk = fuel.t_bulk_K[zIdx][rId];

    const fuelName = fuel.fuel_material_label || "Combustível";
    const cladName = fuel.clad_material_label || "Revestimento";
    const fuelShort = fuelName.split(" ")[0];
    const cladShort = cladName.split(" ")[0];

    // Pontos contínuos (r_mm, T_K) para plotar pastilha + salto no gap + revestimento + camada limite
    const pts = [{ r: 0, t: tCenter, tag: `Centro ${fuelShort} (r = 0)` }];
    for (let k = 0; k < fuel.n_fuel_rings; k++) {
      pts.push({ r: fuel.r_nodes_mm[k], t: tRad[k], tag: `Anel ${fuelShort} #${k + 1}` });
    }
    pts.push({ r: rFuel, t: tSurf, tag: `Superfície ${fuelShort}` });
    pts.push({ r: rCi, t: tCi, tag: `Face interna ${cladShort}` });
    for (let k = 0; k < fuel.n_clad_rings; k++) {
      pts.push({
        r: fuel.r_nodes_mm[fuel.n_fuel_rings + k],
        t: tRad[fuel.n_fuel_rings + k],
        tag: `Anel ${cladShort} #${k + 1}`,
      });
    }
    pts.push({ r: rCo, t: tCo, tag: `Face externa ${cladShort}` });
    pts.push({ r: rBulk, t: tBulk, tag: "Refrigerante (T_bulk)" });

    const pad = { left: 74, right: 26, top: 42, bottom: 48 };
    const pw = Math.max(120, w - pad.left - pad.right);
    const ph = Math.max(120, h - pad.top - pad.bottom);

    const ymin = Math.floor((Math.min(tBulk, tCo) - 30) / 20) * 20;
    const ymax = Math.ceil((tCenter + 40) / 50) * 50;
    const x2px = (r) => pad.left + (r / rBulk) * pw;
    const y2px = (t) => pad.top + ph - ((t - ymin) / (ymax - ymin)) * ph;

    // Zonas materiais sombreadas
    const zones = [
      { x0: 0, x1: rFuel, fill: "rgba(251, 146, 60, 0.13)", label: `Pastilha ${fuelShort}` },
      { x0: rFuel, x1: rCi, fill: "rgba(148, 163, 184, 0.25)", label: "Gap" },
      { x0: rCi, x1: rCo, fill: "rgba(56, 189, 248, 0.18)", label: cladShort },
      { x0: rCo, x1: rBulk, fill: "rgba(16, 185, 129, 0.12)", label: "H₂O" },
    ];
    for (const z of zones) {
      const px0 = x2px(z.x0);
      const px1 = x2px(z.x1);
      ctx.fillStyle = z.fill;
      ctx.fillRect(px0, pad.top, px1 - px0, ph);
      if (px1 - px0 > 26) {
        ctx.fillStyle = "#475569";
        ctx.font = "600 10.5px 'Segoe UI', sans-serif";
        ctx.textAlign = "center";
        ctx.fillText(z.label, (px0 + px1) * 0.5, pad.top + 15);
      }
    }

    drawCartesianAxes(ctx, {
      pad, pw, ph,
      xmin: 0, xmax: rBulk, ymin, ymax,
      xLabel: "Raio radial r [mm]",
      yLabel: "Temperatura T [K]",
      yDigits: 0,
    });

    // Linha horizontal T_Doppler (Rowlands)
    const yDop = y2px(tDop);
    ctx.save();
    ctx.setLineDash([5, 4]);
    ctx.strokeStyle = "#b45309";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(x2px(0), yDop);
    ctx.lineTo(x2px(rFuel), yDop);
    ctx.stroke();
    ctx.fillStyle = "#b45309";
    ctx.font = "600 11px 'Segoe UI', sans-serif";
    ctx.textAlign = "left";
    ctx.fillText(`T_Doppler = ${tDop.toFixed(1)} K`, x2px(0.15), yDop - 6);
    ctx.restore();

    // Curva T(r)
    ctx.strokeStyle = "#b91c1c";
    ctx.lineWidth = 2.6;
    ctx.beginPath();
    pts.forEach((p, idx) => {
      const px = x2px(p.r);
      const py = y2px(p.t);
      if (idx === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    });
    ctx.stroke();

    // Pontos nodais
    for (const p of pts) {
      ctx.beginPath();
      ctx.arc(x2px(p.r), y2px(p.t), 3.3, 0, Math.PI * 2);
      ctx.fillStyle = "#ffffff";
      ctx.fill();
      ctx.strokeStyle = "#b91c1c";
      ctx.lineWidth = 1.6;
      ctx.stroke();
    }

    ctx.fillStyle = "#152232";
    ctx.font = "600 13px 'Segoe UI', sans-serif";
    ctx.textAlign = "left";
    ctx.fillText(
      `Perfil Radial — Vareta R${rId} em z = ${data.geometry.z_mid[zIdx].toFixed(3)} m`,
      pad.left,
      22
    );

    // Painel lateral da fatia radial
    const metricsRows = [
      ["Vareta", `R${rId}`],
      ["Materiais", `${fuelShort} / ${cladShort}`],
      ["Elevação z", `${data.geometry.z_mid[zIdx].toFixed(3)} m`],
      ["Potência linear q'", `${fuel.linear_power_kW_m[zIdx][rId].toFixed(2)} kW/m`],
      ["HTC convectivo", `${fuel.htc_W_m2K[zIdx][rId].toFixed(0)} W/(m²·K)`],
      [`T centro ${fuelShort}`, `${tCenter.toFixed(1)} K (${(tCenter - 273.15).toFixed(0)} °C)`],
      [`T média ${fuelShort}`, `${fuel.t_fuel_avg_K[zIdx][rId].toFixed(1)} K`],
      ["T Doppler (Rowlands)", `${tDop.toFixed(1)} K`],
      ["T superfície pastilha", `${tSurf.toFixed(1)} K`],
      ["Salto no gap He", `${(tSurf - tCi).toFixed(1)} K`],
      [`T ${cladShort} interno`, `${tCi.toFixed(1)} K`],
      [`T ${cladShort} externo`, `${tCo.toFixed(1)} K`],
      ["T refrigerante bulk", `${tBulk.toFixed(2)} K`],
    ];
    radialMetrics.innerHTML = metricsRows
      .map(([k, v]) => `<div class="kv-row"><span>${k}</span><strong>${v}</strong></div>`)
      .join("");

    appState.radialHitGeometry = { pts, x2px, y2px };
  }

  function handleRadialMouseMove(ev) {
    const hit = appState.radialHitGeometry;
    if (!hit) return;
    const rect = radialCanvas.getBoundingClientRect();
    const mx = ev.clientX - rect.left;
    const my = ev.clientY - rect.top;

    let best = null;
    let bestD2 = 22 * 22;
    for (const p of hit.pts) {
      const dx = mx - hit.x2px(p.r);
      const dy = my - hit.y2px(p.t);
      const d2 = dx * dx + dy * dy;
      if (d2 < bestD2) {
        bestD2 = d2;
        best = p;
      }
    }
    if (!best) {
      radialTooltip.classList.add("hidden");
      return;
    }
    const html =
      `<strong>${best.tag}</strong><br>` +
      `r = ${best.r.toFixed(3)} mm<br>` +
      `T = <strong>${best.t.toFixed(2)} K</strong> (${(best.t - 273.15).toFixed(1)} °C)`;
    placeTooltip(radialTooltip, mx, my, rect.width, rect.height, html);
  }

  // ==================== VIEW 4: DADOS E CONSERVAÇÃO ====================
  function populateDataView(data) {
    const s = data.summary;
    const m = data.meta;
    const kvs = [
      ["Cenário", m.preset],
      [
        "Arranjo",
        m.mode === "core" && data.core
          ? `Núcleo ${data.core.symmetry} (${data.core.n_assemblies} elem. · ${m.n_fuel_rods} varetas · ${m.n_guide_tubes} GT)`
          : m.n_rods >= 1
            ? `${m.n_rods}×${m.n_rods} (${m.n_fuel_rods} varetas · ${m.n_guide_tubes} tubos guias)`
            : "Subcanal único S1",
      ],
      ["Malha", `${m.n_ch} subcanais · ${m.n_gap} gaps · ${m.n_z} planos`],
      ["Contorno / Perfil Radial", `${m.boundary_condition === "symmetry" ? "Simetria" : "Parede / Duto"} · ${m.radial_profile || "uniform"}`],
      ["Propriedades", m.fluid_source.toUpperCase()],
      ["Regime / Vazio", m.two_phase ? `Bifásico (${m.void_model})` : "Monofásico"],
      ["Iterações SIMPLE", `${s.iterations}`],
      ["Resíduo P / H / Mom", `${s.res_pressure.toExponential(2)} / ${s.res_enthalpy.toExponential(2)} / ${s.res_momentum.toExponential(2)}`],
      ["Erro Conserv. Massa", s.mass_conservation_rel_err.toExponential(3)],
      ["Erro Conserv. Energia", s.energy_conservation_rel_err.toExponential(3)],
      ["Entalpia Entrada", `${s.h_inlet_kJ_kg.toFixed(2)} kJ/kg`],
      ["Potência Total", `${s.total_power_kW.toFixed(2)} kW`],
      ["F_ΔH (Canal Quente)", `${s.f_delta_h.toFixed(4)} (subcanal #${s.f_delta_h_channel})`],
      ["F_Q (Pico Fluxo Calor)", `${s.f_q.toFixed(4)} (#${s.f_q_channel} em z=${s.f_q_z_m.toFixed(2)} m)`],
      ["F_R Máx. (Radial)", `${s.f_radial_max.toFixed(4)}`],
      ["Queda de Pressão Total ΔP", `${s.delta_p_kPa.toFixed(3)} kPa`],
      ["Perda Irreversível (Atrito+Grades)", `${s.delta_p_friction_kPa.toFixed(3)} kPa`],
      ["Coef. Perda de Carga Total K_tot", `${s.k_loss_total_avg.toFixed(3)} (quente: ${s.k_loss_total_hot.toFixed(3)})`],
      ["Velocidade Axial Máx. / Saída", `${s.max_velocity_m_s.toFixed(3)} / ${s.avg_velocity_out_m_s.toFixed(3)} m/s`],
      ["Cross-flow Máx. |w'|", `${s.max_crossflow_kg_ms.toFixed(5)} kg/(m·s)`],
    ];
    conservationSummary.innerHTML = kvs
      .map(([k, v]) => `<div class="kv-row"><span>${k}</span><strong>${v}</strong></div>`)
      .join("");

    if (performanceSummary && data.performance) {
      const p = data.performance;
      const chip = (val, unit) => {
        const cls = val >= 0 ? "badge-ok" : "badge-fail";
        const sign = val >= 0 ? "+" : "";
        return `<span class="${cls}">${sign}${val.toFixed(2)} ${unit}</span>`;
      };
      const perfRows = [
        ["Potência Bombeamento W_pump", `${(p.pumping_power_w * 1e-3).toFixed(3)} kW`],
        ["Razão Térmica Q / W_pump", `${p.thermal_to_pumping_ratio.toFixed(1)}`],
        ["Índice PEC (Webb)", `${p.pec_index.toFixed(4)}`],
        ["DNBR / ΔP", `${p.dnbr_per_delta_p_kpa.toFixed(4)} kPa⁻¹`],
        ["HTC Médio na Vareta", p.htc_mean_w_m2k > 0 ? `${p.htc_mean_w_m2k.toFixed(0)} W/(m²·K)` : "—"],
        ["Margem DNBR (≥ 1.30)", chip(p.margin_dnbr, "")],
        ["Margem T_clad (≤ 650 K)", chip(p.margin_t_clad_k, "K")],
        ["Margem T_UO₂ (≤ 2800 K)", chip(p.margin_t_fuel_k, "K")],
        ["Margem ΔP (≤ 300 kPa)", chip(p.margin_delta_p_pa * 1e-3, "kPa")],
        [
          "Restrições de Projeto",
          p.all_constraints_satisfied > 0.5
            ? '<span class="badge-ok">VIÁVEL ✓</span>'
            : '<span class="badge-fail">VIOLADA ✗</span>',
        ],
      ];
      performanceSummary.innerHTML = perfRows
        .map(([k, v]) => `<div class="kv-row"><span>${k}</span><strong>${v}</strong></div>`)
        .join("");
    }

    const typesPt = { corner: "Canto", edge: "Borda", interior: "Interno", single: "Central S1" };
    tableCount.textContent =
      m.mode === "core"
        ? `${data.outlet_table.length} elementos`
        : `${data.outlet_table.length} subcanais`;
    outletTbody.innerHTML = data.outlet_table
      .map(
        (r) => `
        <tr data-ch="${r.ch}">
          <td>${m.mode === "core" ? r.ch : `#${r.ch}${r.ch === s.hot_channel ? " ★" : ""}`}</td>
          <td>${typesPt[r.type] || r.type}</td>
          <td>${r.m_out_kg_s.toFixed(5)}</td>
          <td>${r.g_out_kg_m2s.toFixed(1)}</td>
          <td>${r.v_out_m_s.toFixed(3)}</td>
          <td>${r.delta_p_kPa.toFixed(3)}</td>
          <td>${r.k_loss_total.toFixed(3)}</td>
          <td>${r.t_out_K.toFixed(2)}</td>
          <td>${r.h_out_kJ_kg.toFixed(2)}</td>
          <td>${r.void_out.toFixed(4)}</td>
          <td>${r.x_flow_out.toFixed(4)}</td>
          <td>${r.f_delta_h.toFixed(3)}</td>
          <td>${r.f_radial.toFixed(3)}</td>
          <td>${r.f_q_max.toFixed(3)}</td>
          <td>${r.min_dnbr === null ? "∞" : r.min_dnbr.toFixed(3)}</td>
        </tr>`
      )
      .join("");

    if (m.mode !== "core") {
      outletTbody.querySelectorAll("tr").forEach((tr) => {
        tr.addEventListener("click", () => {
          appState.selectedChannel = parseInt(tr.dataset.ch, 10);
          axialChannelSel.value = String(appState.selectedChannel);
          highlightSelectedTableRow();
        });
      });
      highlightSelectedTableRow();
    }

    // Card de Arquivos ParaView & Pós-Processamento
    const artCard = $("artifacts-card");
    const artList = $("artifacts-list");
    const artDirLbl = $("artifacts-dir-label");
    const artifacts = Array.isArray(m.artifacts) ? m.artifacts : [];
    if (artCard && artList) {
      if (artifacts.length > 0) {
        artCard.classList.remove("hidden");
        if (artDirLbl) artDirLbl.textContent = m.result_dir || "";
        const grpLabel = { paraview: "ParaView", csv: "CSV", json: "JSON", npz: "NPZ", other: "Arq" };
        artList.innerHTML = artifacts
          .map((a) => {
            const grp = String(a.group || "other");
            const szKb = Math.max(1, Math.round((Number(a.size_bytes) || 0) / 1024));
            return (
              `<a class="artifact-chip" href="${escapeHtmlText(a.download_url)}" download="${escapeHtmlText(a.filename)}" title="${escapeHtmlText(a.path || a.rel_path || a.filename)}">` +
              `<span class="artifact-group-tag grp-${escapeHtmlText(grp)}">${escapeHtmlText(grpLabel[grp] || grp)}</span>` +
              `<span>⬇ ${escapeHtmlText(a.filename)}</span>` +
              `<span class="artifact-size">${szKb} KB</span>` +
              `</a>`
            );
          })
          .join("");
      } else {
        artCard.classList.add("hidden");
        artList.innerHTML = "";
      }
    }

    // Card de Acoplamento Neutrônica <-> TH (quando presente)
    const coupCard = $("coupling-data-card");
    const coupSum = $("coupling-data-summary");
    const coupTbl = $("coupling-history-table");
    const coupBadge = $("coupling-badge");
    const coup = data.coupling;
    if (coupCard && coupSum && coupTbl) {
      if (coup) {
        coupCard.classList.remove("hidden");
        if (coupBadge) {
          coupBadge.textContent = `${coup.openmc_backend || coup.source || "coupled"} · ${coup.converged ? "Convergido" : "Parcial"}`;
        }
        const kVal = Number(coup.k_eff);
        const kPcm = Number(coup.k_eff_std) * 1e5;
        const cRows = [
          ["k_eff", Number.isFinite(kVal) ? `${kVal.toFixed(5)}${Number.isFinite(kPcm) ? ` ± ${kPcm.toFixed(1)} pcm` : ""}` : "—"],
          ["Iterações Acopladas", `${coup.iterations ?? (coup.history ? coup.history.length : 0)}`],
          ["Backend / Fluido", `${coup.openmc_backend || "—"} / ${coup.fluid_source || "—"}`],
          ["Doppler", `${coup.doppler_formula || "—"}`],
          ["Razão P(4%)/P(2%)", coup.power_ratio_4pct_to_2pct != null ? Number(coup.power_ratio_4pct_to_2pct).toFixed(3) : "—"],
          ["z_pico (4%)", coup.z_peak_4pct_global_m != null ? `${Number(coup.z_peak_4pct_global_m).toFixed(3)} m` : "—"],
          ["T_fuel,eff (4% / 2%)", (coup.t_fuel_eff_4pct_avg_k != null && coup.t_fuel_eff_2pct_avg_k != null) ? `${Number(coup.t_fuel_eff_4pct_avg_k).toFixed(1)} / ${Number(coup.t_fuel_eff_2pct_avg_k).toFixed(1)} K` : "—"],
          ["T_out faixa", (coup.t_outlet_min_k != null && coup.t_outlet_max_k != null) ? `${Number(coup.t_outlet_min_k).toFixed(2)} – ${Number(coup.t_outlet_max_k).toFixed(2)} K` : "—"],
        ];
        coupSum.innerHTML = cRows
          .map(([k, v]) => `<div class="kv-row"><span>${escapeHtmlText(k)}</span><strong>${escapeHtmlText(String(v))}</strong></div>`)
          .join("");
        const hist = Array.isArray(coup.history) ? coup.history : [];
        if (hist.length > 0) {
          const fmtNum = (val, fn) => (val === null || val === undefined || !Number.isFinite(Number(val)) ? "—" : fn(Number(val)));
          const hdr = "<thead><tr><th>Iter</th><th>k_eff</th><th>Δk [pcm]</th><th>RMS(S)</th><th>RMS(U)</th><th>RMS(Tf) [K]</th><th>RMS(Tc) [K]</th><th>ω</th><th>Δm</th><th>ΔE</th></tr></thead>";
          const body = hist
            .map(
              (r) =>
                `<tr>` +
                `<td>${escapeHtmlText(String(r.iteration ?? "—"))}</td>` +
                `<td>${fmtNum(r.k_eff, (v) => v.toFixed(5))}</td>` +
                `<td>${fmtNum(r.delta_keff_pcm, (v) => v.toFixed(2))}</td>` +
                `<td>${fmtNum(r.rms_s ?? r.residual, (v) => v.toExponential(2))}</td>` +
                `<td>${fmtNum(r.rms_u, (v) => v.toExponential(2))}</td>` +
                `<td>${fmtNum(r.rms_t_fuel_k, (v) => v.toFixed(3))}</td>` +
                `<td>${fmtNum(r.rms_t_cool_k, (v) => v.toFixed(3))}</td>` +
                `<td>${fmtNum(r.omega, (v) => v.toFixed(2))}</td>` +
                `<td>${fmtNum(r.mass_balance_error, (v) => v.toExponential(1))}</td>` +
                `<td>${fmtNum(r.energy_balance_error, (v) => v.toExponential(1))}</td>` +
                `</tr>`
            )
            .join("");
          coupTbl.innerHTML = `${hdr}<tbody>${body}</tbody>`;
        } else {
          coupTbl.innerHTML = "";
        }
      } else {
        coupCard.classList.add("hidden");
        coupSum.innerHTML = "";
        coupTbl.innerHTML = "";
      }
    }
  }

  function highlightSelectedTableRow() {
    outletTbody.querySelectorAll("tr").forEach((tr) => {
      tr.classList.toggle("selected-row", parseInt(tr.dataset.ch, 10) === appState.selectedChannel);
    });
  }

  // ==================== AUXILIARES DE DESENHO ====================
  function drawCartesianAxes(ctx, opts) {
    const { pad, pw, ph, xmin, xmax, ymin, ymax, xLabel, yLabel, yDigits } = opts;

    // Grid
    ctx.strokeStyle = "#e2e8f0";
    ctx.lineWidth = 1;
    const nx = 6;
    const ny = 5;
    for (let i = 0; i <= nx; i++) {
      const gx = pad.left + (i / nx) * pw;
      ctx.beginPath();
      ctx.moveTo(gx, pad.top);
      ctx.lineTo(gx, pad.top + ph);
      ctx.stroke();
    }
    for (let j = 0; j <= ny; j++) {
      const gy = pad.top + (j / ny) * ph;
      ctx.beginPath();
      ctx.moveTo(pad.left, gy);
      ctx.lineTo(pad.left + pw, gy);
      ctx.stroke();
    }

    // Eixos
    ctx.strokeStyle = "#334155";
    ctx.lineWidth = 1.4;
    ctx.strokeRect(pad.left, pad.top, pw, ph);

    // Ticks X
    ctx.fillStyle = "#475569";
    ctx.font = "11px 'Cascadia Code', monospace";
    ctx.textAlign = "center";
    for (let i = 0; i <= nx; i++) {
      const xv = xmin + (i / nx) * (xmax - xmin);
      const gx = pad.left + (i / nx) * pw;
      ctx.fillText(xv.toFixed(2), gx, pad.top + ph + 17);
    }

    // Ticks Y
    ctx.textAlign = "right";
    for (let j = 0; j <= ny; j++) {
      const yv = ymax - (j / ny) * (ymax - ymin);
      const gy = pad.top + (j / ny) * ph;
      ctx.fillText(yv.toFixed(Math.min(yDigits, 4)), pad.left - 8, gy + 4);
    }

    // Rótulos
    ctx.fillStyle = "#152232";
    ctx.font = "600 12px 'Segoe UI', sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(xLabel, pad.left + pw * 0.5, pad.top + ph + 38);

    ctx.save();
    ctx.translate(18, pad.top + ph * 0.5);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText(yLabel, 0, 0);
    ctx.restore();
  }

  function drawLegend(ctx, series, startX, y) {
    let cx = startX;
    ctx.font = "600 11.5px 'Segoe UI', sans-serif";
    ctx.textAlign = "left";
    for (const s of series) {
      ctx.save();
      ctx.strokeStyle = s.color;
      ctx.lineWidth = 2.6;
      if (s.dashed) ctx.setLineDash([5, 3]);
      ctx.beginPath();
      ctx.moveTo(cx, y);
      ctx.lineTo(cx + 18, y);
      ctx.stroke();
      ctx.restore();

      ctx.fillStyle = "#1e293b";
      ctx.fillText(s.label, cx + 23, y + 4);
      cx += ctx.measureText(s.label).width + 40;
    }
  }

  function placeTooltip(el, mx, my, maxW, maxH, html) {
    el.innerHTML = html;
    el.classList.remove("hidden");
    const tw = el.offsetWidth || 180;
    const th = el.offsetHeight || 70;
    const left = mx + 16 + tw > maxW ? Math.max(8, mx - tw - 12) : mx + 16;
    const top = my + 16 + th > maxH ? Math.max(8, my - th - 12) : my + 16;
    el.style.left = `${left}px`;
    el.style.top = `${top}px`;
  }

  // ==================== VIEW 5: OTIMIZAÇÃO & DAKOTA (MULTI-OBJETIVO + PARETO) ====================
  const OPT_OBJECTIVE_CATALOG = [
    { metric: "delta_p_core_pa", label: "Queda de Pressão ΔP", unit: "kPa", scale: 1e-3, digits: 2, defaultSense: "minimize" },
    { metric: "min_dnbr", label: "DNBR Mínimo", unit: "-", scale: 1, digits: 3, defaultSense: "maximize" },
    { metric: "pumping_power_w", label: "Potência Bombeamento W_pump", unit: "kW", scale: 1e-3, digits: 3, defaultSense: "minimize" },
    { metric: "pec_index", label: "Índice PEC (Webb)", unit: "-", scale: 1, digits: 4, defaultSense: "maximize" },
    { metric: "max_t_clad_outer_k", label: "T_clad Máxima", unit: "K", scale: 1, digits: 1, defaultSense: "minimize" },
    { metric: "max_t_fuel_centerline_k", label: "T_centro UO₂ Máx.", unit: "K", scale: 1, digits: 1, defaultSense: "minimize" },
    { metric: "f_delta_h", label: "Fator F_ΔH", unit: "-", scale: 1, digits: 3, defaultSense: "minimize" },
    { metric: "max_void", label: "Fração de Vazio Máx. α", unit: "-", scale: 1, digits: 4, defaultSense: "minimize" },
    { metric: "thermal_to_pumping_ratio", label: "Razão Térmica Q/W_pump", unit: "-", scale: 1, digits: 1, defaultSense: "maximize" },
  ];

  function getObjectiveMeta(metric) {
    return (
      OPT_OBJECTIVE_CATALOG.find((c) => c.metric === metric) || {
        metric,
        label: metric,
        unit: "",
        scale: 1,
        digits: 4,
        defaultSense: "minimize",
      }
    );
  }

  function formatObjectiveVal(metric, rawVal) {
    if (rawVal === undefined || rawVal === null || !Number.isFinite(Number(rawVal))) return "—";
    const meta = getObjectiveMeta(metric);
    const val = Number(rawVal) * meta.scale;
    return `${val.toFixed(meta.digits)}${meta.unit && meta.unit !== "-" ? " " + meta.unit : ""}`;
  }

  function initOptimizationObjectivesUI() {
    if (!optObjsList) return;
    optObjsList.innerHTML = "";
    // Par clássico conflitante PWR: minimizar ΔP (eixo X) × maximizar DNBR (eixo Y)
    addOptimizationObjRow("delta_p_core_pa", "minimize", 1.0);
    addOptimizationObjRow("min_dnbr", "maximize", 1.0);
  }

  function addOptimizationObjRow(defaultMetric = null, defaultSense = null, defaultWeight = 1.0) {
    if (!optObjsList) return;
    if (optObjsList.children.length >= 3) return;
    const used = new Set(
      Array.from(optObjsList.querySelectorAll(".opt-obj-sel")).map((s) => s.value)
    );
    const chosen =
      OPT_OBJECTIVE_CATALOG.find((c) => c.metric === defaultMetric) ||
      OPT_OBJECTIVE_CATALOG.find((c) => !used.has(c.metric)) ||
      OPT_OBJECTIVE_CATALOG[0];
    const sense = defaultSense || chosen.defaultSense;

    const row = document.createElement("div");
    row.className = "opt-obj-row";
    const optsHtml = OPT_OBJECTIVE_CATALOG.map(
      (c) => `<option value="${c.metric}" ${c.metric === chosen.metric ? "selected" : ""}>${c.label}</option>`
    ).join("");
    row.innerHTML = `
      <select class="opt-obj-sel">${optsHtml}</select>
      <select class="opt-obj-sense">
        <option value="maximize" ${sense === "maximize" ? "selected" : ""}>Maximizar ↑</option>
        <option value="minimize" ${sense === "minimize" ? "selected" : ""}>Minimizar ↓</option>
      </select>
      <input class="opt-obj-weight" type="number" min="0.1" max="100" step="0.1" value="${defaultWeight}" title="Peso relativo" />
      <button type="button" class="btn-mini opt-obj-rm" title="Remover objetivo">×</button>
    `;
    const sel = row.querySelector(".opt-obj-sel");
    const senseSel = row.querySelector(".opt-obj-sense");
    sel.addEventListener("change", () => {
      const meta = getObjectiveMeta(sel.value);
      senseSel.value = meta.defaultSense;
    });
    row.querySelector(".opt-obj-rm").addEventListener("click", () => {
      if (optObjsList.children.length > 1) row.remove();
    });
    optObjsList.appendChild(row);
  }

  function initOptimizationVariablesUI() {
    if (!optVarsList || appState.optimizationVariables.length === 0) return;
    optVarsList.innerHTML = "";
    addOptimizationVarRow("mass_flux");
    addOptimizationVarRow("q_rod_kw_m");
  }

  function addOptimizationVarRow(defaultName = null) {
    if (!optVarsList) return;
    if (optVarsList.children.length >= 3) return;
    const cat = appState.optimizationVariables;
    if (!cat.length) return;
    const used = new Set(
      Array.from(optVarsList.querySelectorAll("select")).map((s) => s.value)
    );
    const chosen =
      cat.find((c) => c.name === defaultName) ||
      cat.find((c) => !used.has(c.name)) ||
      cat[0];

    const row = document.createElement("div");
    row.className = "opt-var-row";
    const optsHtml = cat
      .map(
        (c) =>
          `<option value="${c.name}" ${c.name === chosen.name ? "selected" : ""}>${c.label}</option>`
      )
      .join("");
    row.innerHTML = `
      <select class="opt-var-sel">${optsHtml}</select>
      <input class="opt-var-lo" type="number" step="any" value="${chosen.default_lower}" title="Limite inferior" />
      <input class="opt-var-hi" type="number" step="any" value="${chosen.default_upper}" title="Limite superior" />
      <button type="button" class="btn-mini opt-var-rm" title="Remover variável">×</button>
    `;
    const sel = row.querySelector(".opt-var-sel");
    const loInp = row.querySelector(".opt-var-lo");
    const hiInp = row.querySelector(".opt-var-hi");
    sel.addEventListener("change", () => {
      const meta = cat.find((c) => c.name === sel.value);
      if (meta) {
        loInp.value = String(meta.default_lower);
        hiInp.value = String(meta.default_upper);
      }
    });
    row.querySelector(".opt-var-rm").addEventListener("click", () => {
      if (optVarsList.children.length > 1) row.remove();
    });
    optVarsList.appendChild(row);
  }

  function collectStudyPayload() {
    const vars = Array.from(optVarsList.querySelectorAll(".opt-var-row")).map((row) => ({
      name: row.querySelector(".opt-var-sel").value,
      lower: parseFloat(row.querySelector(".opt-var-lo").value),
      upper: parseFloat(row.querySelector(".opt-var-hi").value),
    }));
    const objectives = Array.from(optObjsList.querySelectorAll(".opt-obj-row")).map((row) => ({
      metric: row.querySelector(".opt-obj-sel").value,
      sense: row.querySelector(".opt-obj-sense").value,
      weight: Math.max(0.01, parseFloat(row.querySelector(".opt-obj-weight").value) || 1.0),
    }));
    return {
      name: `gui_${appState.activeStem || ($("case_name") && $("case_name").value.trim()) || "case"}_study`,
      base_yaml: appState.yamlText || "",
      base_request: collectFormPayload(),
      method: optMethodSel.value,
      dakota_method: optDakotaMethodSel.value,
      pareto_selection: optParetoSel ? optParetoSel.value : "utopia",
      n_samples: parseInt(optSamplesInp.value, 10) || 16,
      n_workers: parseInt(optWorkersInp.value, 10) || 1,
      objectives,
      limits: {
        dnbr_min: parseFloat($("opt-lim-dnbr").value) || 1.3,
        delta_p_max_kpa: parseFloat($("opt-lim-dp").value) || 300.0,
        t_clad_outer_max_k: parseFloat($("opt-lim-tclad").value) || 650.0,
      },
      variables: vars,
    };
  }

  function closeOptStream() {
    if (appState.optEventSource) {
      appState.optEventSource.close();
      appState.optEventSource = null;
    }
  }

  async function startOptimizationStudy() {
    closeOptStream();
    showError("");
    optExportLinks.classList.add("hidden");
    optExportLinks.innerHTML = "";
    appState.optRecords = [];
    appState.optBest = null;
    appState.optPareto = null;
    renderOptParetoBanner();
    renderOptTable();
    renderOptChart();

    let payload;
    try {
      payload = collectStudyPayload();
    } catch (err) {
      showError(err.message);
      return;
    }

    appState.optMethod = payload.method;
    appState.optObjectives = payload.objectives;
    optRunBtn.disabled = true;
    optCancelBtn.classList.remove("hidden");
    optProgressFill.style.width = "0%";
    optStatusBadge.textContent = "Iniciando...";

    try {
      const resp = await fetch("/api/study/start", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || "Falha ao iniciar estudo.");

      appState.optJobId = data.job_id;
      if (data.objectives) appState.optObjectives = data.objectives;
      const es = new EventSource(`/api/study/stream/${encodeURIComponent(data.job_id)}`);
      appState.optEventSource = es;

      es.onmessage = (ev) => {
        const msg = JSON.parse(ev.data);
        if (msg.type === "heartbeat") return;
        if (msg.type === "evaluation") {
          appState.optRecords.push(msg.record);
          if (msg.best) appState.optBest = msg.best;
          if (msg.pareto) appState.optPareto = msg.pareto;
          const pct = Math.min(100, Math.round((100 * msg.completed) / Math.max(msg.total, 1)));
          const nFront = msg.pareto ? msg.pareto.n_front : 0;
          optProgressFill.style.width = `${pct}%`;
          optStatusBadge.textContent =
            `${msg.completed}/${msg.total} · OK:${msg.n_ok} FAIL:${msg.n_fail} Viáveis:${msg.n_feasible} · Pareto:${nFront}`;
          renderOptParetoBanner();
          renderOptTable();
          renderOptChart();
        } else if (msg.type === "done") {
          if (msg.best) appState.optBest = msg.best;
          if (msg.pareto) appState.optPareto = msg.pareto;
          const nFront = msg.pareto ? msg.pareto.n_front : 0;
          optProgressFill.style.width = "100%";
          optStatusBadge.textContent =
            `Concluído (${msg.status}) · OK:${msg.n_ok} FAIL:${msg.n_fail} Viáveis:${msg.n_feasible} · Pareto:${nFront} · ${msg.elapsed_s}s`;
          optRunBtn.disabled = false;
          optCancelBtn.classList.add("hidden");
          closeOptStream();
          renderOptParetoBanner();
          renderOptTable();
          renderOptChart();
        } else if (msg.type === "error") {
          showError(msg.error || "Erro durante o estudo.");
          optRunBtn.disabled = false;
          optCancelBtn.classList.add("hidden");
          closeOptStream();
        }
      };

      es.onerror = () => {
        closeOptStream();
        optRunBtn.disabled = false;
        optCancelBtn.classList.add("hidden");
      };
    } catch (err) {
      showError(err.message);
      optRunBtn.disabled = false;
      optCancelBtn.classList.add("hidden");
    }
  }

  async function cancelOptimizationStudy() {
    if (!appState.optJobId) return;
    try {
      await fetch(`/api/study/cancel/${encodeURIComponent(appState.optJobId)}`, { method: "POST" });
      optStatusBadge.textContent = "Cancelando...";
    } catch (_) {
      // ignora erro de rede ao cancelar
    }
  }

  async function exportDakotaDeckFromGui() {
    showError("");
    try {
      const body = appState.optJobId
        ? { job_id: appState.optJobId }
        : { payload: collectStudyPayload() };
      const resp = await fetch("/api/study/export", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || "Falha ao exportar deck Dakota.");

      optExportLinks.innerHTML = "";
      for (const f of data.files || []) {
        const a = document.createElement("a");
        a.href = f.download_url;
        a.download = f.filename;
        a.textContent = `⬇ ${f.filename}`;
        a.title = f.path;
        optExportLinks.appendChild(a);
      }
      optExportLinks.classList.remove("hidden");
    } catch (err) {
      showError(err.message);
    }
  }

  function renderOptParetoBanner() {
    if (!optParetoBanner) return;
    const p = appState.optPareto;
    const b = appState.optBest;
    if (!p || !b || !b.metrics) {
      optParetoBanner.classList.add("hidden");
      optParetoBanner.innerHTML = "";
      return;
    }
    const selLabels = {
      utopia: "Utopia (L₂)",
      topsis: "TOPSIS",
      knee: "Joelho",
      weighted_sum: "Soma Ponderada",
    };
    const crit = selLabels[p.selection_method] || p.selection_method;
    const dist = p.utopia_distances ? p.utopia_distances[b.eval_id] : null;
    const varsStr = Object.entries(b.variables || {})
      .map(([k, v]) => `<code>${k}=${Number(v).toPrecision(4)}</code>`)
      .join(" · ");
    const objsStr = (p.objectives || [])
      .map((o) => `<strong>${getObjectiveMeta(o.metric).label}</strong>=${formatObjectiveVal(o.metric, b.metrics[o.metric])}`)
      .join(" · ");
    const hvStr =
      (p.objectives || []).length >= 2
        ? ` · HV<sub>norm</sub>=<strong>${Number(p.hypervolume_norm || 0).toFixed(3)}</strong>`
        : "";
    const fbWarn = p.uses_infeasible_fallback
      ? ' <span class="badge-warn">(sem ponto 100% viável)</span>'
      : "";
    optParetoBanner.innerHTML =
      `<span class="badge-optimum">★ Ótimo Indicado (#${b.eval_id})</span>` +
      `<span>Critério: <strong>${crit}</strong>${dist !== null && dist !== undefined ? ` (d<sub>utopia</sub>=${Number(dist).toFixed(3)})` : ""}</span>` +
      `<span>Frente de Pareto: <strong>${p.n_front} pts</strong>${hvStr}${fbWarn}</span>` +
      `<span>${objsStr}</span>` +
      `<span>Vars: ${varsStr}</span>`;
    optParetoBanner.classList.remove("hidden");
  }

  function renderOptTable() {
    if (!optTbody) return;
    const pareto = appState.optPareto;
    const frontIds = new Set(pareto ? pareto.front_eval_ids || [] : []);
    const bestId = pareto && pareto.recommended_eval_id
      ? pareto.recommended_eval_id
      : appState.optBest
        ? appState.optBest.eval_id
        : null;

    if (optBestBadge) {
      if (appState.optBest && appState.optBest.metrics) {
        const bm = appState.optBest.metrics;
        const pTxt = pareto ? `Pareto=${pareto.n_front} · ` : "";
        optBestBadge.textContent =
          `${pTxt}★ #${bestId}: DNBR=${(bm.min_dnbr || 0).toFixed(3)} · ΔP=${((bm.delta_p_core_pa || 0) * 1e-3).toFixed(1)} kPa`;
      } else {
        optBestBadge.textContent = "—";
      }
    }

    const rows = appState.optParetoOnly && frontIds.size > 0
      ? appState.optRecords.filter((r) => frontIds.has(r.eval_id))
      : appState.optRecords;

    optTbody.innerHTML = rows
      .map((r) => {
        const m = r.metrics || {};
        const vStr = Object.entries(r.variables || {})
          .map(([k, v]) => `${k}=${Number(v).toPrecision(4)}`)
          .join(", ");
        const stCls = r.status === "OK" ? "badge-ok" : "badge-fail";
        const feas =
          r.status !== "OK"
            ? '<span class="badge-fail">FAIL</span>'
            : r.all_constraints_satisfied
              ? '<span class="badge-ok">✓</span>'
              : '<span class="badge-warn">✗</span>';
        const isOpt = r.eval_id === bestId;
        const isPareto = frontIds.has(r.eval_id);
        const paretoCell = isOpt
          ? '<span class="badge-optimum">★ Ótimo</span>'
          : isPareto
            ? '<span class="badge-pareto">Pareto</span>'
            : "—";
        const rowCls = isOpt ? "optimum-row" : isPareto ? "pareto-row" : "";
        return `
          <tr class="${rowCls}" title="${r.failure_reason || ""}">
            <td>#${r.eval_id}</td>
            <td>${paretoCell}</td>
            <td class="${stCls}">${r.status}</td>
            <td>${feas}</td>
            <td style="text-align:left;font-size:11px">${vStr}</td>
            <td>${m.min_dnbr !== undefined ? Number(m.min_dnbr).toFixed(3) : "—"}</td>
            <td>${m.delta_p_core_pa !== undefined ? (Number(m.delta_p_core_pa) * 1e-3).toFixed(2) : "—"}</td>
            <td>${m.max_t_clad_outer_k !== undefined ? Number(m.max_t_clad_outer_k).toFixed(1) : "—"}</td>
            <td>${m.pec_index !== undefined ? Number(m.pec_index).toFixed(3) : "—"}</td>
            <td>${m.pumping_power_w !== undefined ? (Number(m.pumping_power_w) * 1e-3).toFixed(3) : "—"}</td>
          </tr>`;
      })
      .join("");
  }

  function drawStarMarker(ctx, cx, cy, spikes, outerR, innerR) {
    let rot = (Math.PI / 2) * 3;
    const step = Math.PI / spikes;
    ctx.beginPath();
    ctx.moveTo(cx, cy - outerR);
    for (let i = 0; i < spikes; i++) {
      ctx.lineTo(cx + Math.cos(rot) * outerR, cy + Math.sin(rot) * outerR);
      rot += step;
      ctx.lineTo(cx + Math.cos(rot) * innerR, cy + Math.sin(rot) * innerR);
      rot += step;
    }
    ctx.closePath();
  }

  function renderOptChart() {
    if (!optCanvas || optCanvas.offsetParent === null) return;
    const { ctx, w, h } = prepCanvas(optCanvas);
    ctx.clearRect(0, 0, w, h);

    const okRecs = appState.optRecords.filter((r) => r.status === "OK" && r.metrics);
    if (okRecs.length === 0) {
      ctx.fillStyle = "#64748b";
      ctx.font = "13px 'Segoe UI', sans-serif";
      ctx.textAlign = "center";
      ctx.fillText(
        "Configure objetivos e variáveis acima e clique em 'Executar Estudo' para visualizar a Frente de Pareto em tempo real.",
        w * 0.5,
        h * 0.5
      );
      appState.optHitGeometry = null;
      return;
    }

    const pad = { left: 72, right: 28, top: 44, bottom: 48 };
    const pw = Math.max(80, w - pad.left - pad.right);
    const ph = Math.max(80, h - pad.top - pad.bottom);

    const pareto = appState.optPareto;
    const objs = (pareto && pareto.objectives && pareto.objectives.length)
      ? pareto.objectives
      : appState.optObjectives;
    const varNames = Object.keys(okRecs[0].variables || {});
    const isMultiObj = objs.length >= 2 && appState.optMethod !== "sweep_1d";
    const is1D = !isMultiObj && (appState.optMethod === "sweep_1d" || varNames.length === 1);

    let objX = null;
    let objY = null;
    let xLabel = "";
    let yLabel = "";

    if (isMultiObj) {
      objX = objs[0];
      objY = objs[1];
      const mx = getObjectiveMeta(objX.metric);
      const my = getObjectiveMeta(objY.metric);
      const ax = objX.sense === "maximize" ? "↑ max" : "↓ min";
      const ay = objY.sense === "maximize" ? "↑ max" : "↓ min";
      xLabel = `${mx.label}${mx.unit && mx.unit !== "-" ? " [" + mx.unit + "]" : ""} (${ax})`;
      yLabel = `${my.label}${my.unit && my.unit !== "-" ? " [" + my.unit + "]" : ""} (${ay})`;
    } else {
      objY = objs[0] || { metric: "min_dnbr", sense: "maximize" };
      const my = getObjectiveMeta(objY.metric);
      xLabel = is1D ? varNames[0] : "Queda de Pressão ΔP [kPa]";
      yLabel = `${my.label}${my.unit && my.unit !== "-" ? " [" + my.unit + "]" : ""}`;
    }

    const metaX = objX ? getObjectiveMeta(objX.metric) : null;
    const metaY = getObjectiveMeta(objY.metric);

    const pts = okRecs.map((r) => {
      const m = r.metrics;
      const x = isMultiObj
        ? Number(m[objX.metric] ?? 0) * metaX.scale
        : is1D
          ? Number(r.variables[varNames[0]])
          : Number(m.delta_p_core_pa || 0) * 1e-3;
      const y = Number(m[objY.metric] ?? m.min_dnbr ?? 0) * metaY.scale;
      return { x, y, rec: r };
    });
    if (is1D) pts.sort((a, b) => a.x - b.x);

    const frontIds = new Set(pareto ? pareto.front_eval_ids || [] : []);
    const bestId = pareto && pareto.recommended_eval_id
      ? pareto.recommended_eval_id
      : appState.optBest
        ? appState.optBest.eval_id
        : null;

    // Inclui ponto Utopia na escala do gráfico multi-objetivo
    let utopiaPt = null;
    if (isMultiObj && pareto && pareto.utopia_point && pareto.n_front >= 2) {
      const uxRaw = pareto.utopia_point[objX.name || objX.metric];
      const uyRaw = pareto.utopia_point[objY.name || objY.metric];
      if (Number.isFinite(uxRaw) && Number.isFinite(uyRaw)) {
        utopiaPt = { x: uxRaw * metaX.scale, y: uyRaw * metaY.scale };
      }
    }

    const xs = pts.map((p) => p.x);
    const ys = pts.map((p) => p.y);
    if (utopiaPt) {
      xs.push(utopiaPt.x);
      ys.push(utopiaPt.y);
    }
    let xmin = Math.min(...xs);
    let xmax = Math.max(...xs);
    let ymin = Math.min(...ys);
    let ymax = Math.max(...ys);
    if (xmax - xmin < 1e-9) { xmin -= 0.5; xmax += 0.5; }
    if (ymax - ymin < 1e-9) { ymin -= 0.5; ymax += 0.5; }
    const xPad = 0.09 * (xmax - xmin);
    const yPad = 0.11 * (ymax - ymin);
    xmin -= xPad; xmax += xPad; ymin -= yPad; ymax += yPad;

    const x2px = (v) => pad.left + ((v - xmin) / (xmax - xmin)) * pw;
    const y2px = (v) => pad.top + ph - ((v - ymin) / (ymax - ymin)) * ph;

    drawCartesianAxes(ctx, { pad, pw, ph, xmin, xmax, ymin, ymax, xLabel, yLabel, yDigits: metaY.digits });

    // 1. Linha de curva 1D ou Polilinha da Frente de Pareto (2D+)
    if (is1D && pts.length > 1) {
      ctx.strokeStyle = "#1d4ed8";
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      pts.forEach((p, idx) => {
        if (idx === 0) ctx.moveTo(x2px(p.x), y2px(p.y));
        else ctx.lineTo(x2px(p.x), y2px(p.y));
      });
      ctx.stroke();
    } else if (isMultiObj && frontIds.size >= 2) {
      const paretoPts = pts.filter((p) => frontIds.has(p.rec.eval_id));
      paretoPts.sort((a, b) => a.x - b.x || a.y - b.y);
      ctx.save();
      ctx.strokeStyle = "#2563eb";
      ctx.lineWidth = 2.6;
      ctx.beginPath();
      paretoPts.forEach((p, idx) => {
        if (idx === 0) ctx.moveTo(x2px(p.x), y2px(p.y));
        else ctx.lineTo(x2px(p.x), y2px(p.y));
      });
      ctx.stroke();
      ctx.restore();
    }

    // 2. Pontos dominados (fundo)
    for (const p of pts) {
      if (frontIds.has(p.rec.eval_id) || p.rec.eval_id === bestId) continue;
      ctx.fillStyle = p.rec.all_constraints_satisfied
        ? "rgba(16, 185, 129, 0.52)"
        : "rgba(217, 119, 6, 0.55)";
      ctx.beginPath();
      ctx.arc(x2px(p.x), y2px(p.y), 4.2, 0, Math.PI * 2);
      ctx.fill();
    }

    // 3. Pontos da Frente de Pareto (exceto ótimo indicado que ganha estrela)
    for (const p of pts) {
      if (!frontIds.has(p.rec.eval_id) || p.rec.eval_id === bestId) continue;
      const px = x2px(p.x);
      const py = y2px(p.y);
      ctx.fillStyle = "#2563eb";
      ctx.beginPath();
      ctx.arc(px, py, 5.6, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 1.6;
      ctx.stroke();
    }

    // 4. Ponto Utopia + linha tracejada até o Ótimo Indicado
    const bestPt = pts.find((p) => p.rec.eval_id === bestId) || null;
    if (utopiaPt) {
      const ux = x2px(utopiaPt.x);
      const uy = y2px(utopiaPt.y);
      if (bestPt) {
        ctx.save();
        ctx.strokeStyle = "rgba(124, 58, 237, 0.65)";
        ctx.lineWidth = 1.5;
        ctx.setLineDash([5, 4]);
        ctx.beginPath();
        ctx.moveTo(ux, uy);
        ctx.lineTo(x2px(bestPt.x), y2px(bestPt.y));
        ctx.stroke();
        ctx.restore();
      }
      // Losango roxo (Utopia)
      ctx.save();
      ctx.fillStyle = "#7c3aed";
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(ux, uy - 7);
      ctx.lineTo(ux + 7, uy);
      ctx.lineTo(ux, uy + 7);
      ctx.lineTo(ux - 7, uy);
      ctx.closePath();
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = "#5b21b6";
      ctx.font = "700 10.5px 'Segoe UI', sans-serif";
      ctx.textAlign = ux > pad.left + pw * 0.7 ? "right" : "left";
      ctx.fillText("Utopia", ux + (ux > pad.left + pw * 0.7 ? -10 : 10), uy + 4);
      ctx.restore();
    }

    // 5. Estrela do Ótimo Indicado
    if (bestPt) {
      const bx = x2px(bestPt.x);
      const by = y2px(bestPt.y);
      ctx.save();
      drawStarMarker(ctx, bx, by, 5, 10.5, 4.8);
      ctx.fillStyle = "#e11d48";
      ctx.fill();
      ctx.strokeStyle = "#facc15";
      ctx.lineWidth = 2.0;
      ctx.stroke();
      ctx.fillStyle = "#9f1239";
      ctx.font = "700 11px 'Segoe UI', sans-serif";
      ctx.textAlign = bx > pad.left + pw * 0.72 ? "right" : "left";
      ctx.fillText(
        `★ #${bestPt.rec.eval_id}`,
        bx + (bx > pad.left + pw * 0.72 ? -13 : 13),
        by - 4
      );
      ctx.restore();
    }

    // Título e legenda compacta
    ctx.fillStyle = "#1e293b";
    ctx.font = "600 12px 'Segoe UI', sans-serif";
    ctx.textAlign = "left";
    const title = isMultiObj
      ? `Frente de Pareto (${frontIds.size} pts${pareto ? " · HV=" + Number(pareto.hypervolume_norm || 0).toFixed(3) : ""}) — Azul=Pareto · ★=Ótimo Indicado · ◆=Utopia`
      : is1D
        ? `Varredura 1D: ${yLabel} × ${xLabel}`
        : `Trade-off: ${yLabel} × ΔP [kPa] (★ = melhor candidato)`;
    ctx.fillText(title, pad.left, 22);

    appState.optHitGeometry = { pts, x2px, y2px, xLabel, yLabel, frontIds, bestId };
  }

  function handleOptMouseMove(ev) {
    const hit = appState.optHitGeometry;
    if (!hit || !optTooltip) return;
    const rect = optCanvas.getBoundingClientRect();
    const mx = ev.clientX - rect.left;
    const my = ev.clientY - rect.top;
    let best = null;
    let bestD2 = 18 * 18;
    for (const p of hit.pts) {
      const dx = mx - hit.x2px(p.x);
      const dy = my - hit.y2px(p.y);
      const d2 = dx * dx + dy * dy;
      if (d2 < bestD2) {
        bestD2 = d2;
        best = p;
      }
    }
    if (!best) {
      optTooltip.classList.add("hidden");
      return;
    }
    const r = best.rec;
    const p = appState.optPareto;
    const isOpt = r.eval_id === hit.bestId;
    const isPar = hit.frontIds && hit.frontIds.has(r.eval_id);
    const pTag = isOpt
      ? " · <strong>★ ÓTIMO INDICADO</strong>"
      : isPar
        ? " · <strong>Frente de Pareto</strong>"
        : "";
    const dU = p && p.utopia_distances && p.utopia_distances[r.eval_id] !== undefined
      ? `<br>d<sub>utopia</sub> = <strong>${Number(p.utopia_distances[r.eval_id]).toFixed(4)}</strong>`
      : "";
    const varsHtml = Object.entries(r.variables)
      .map(([k, v]) => `${k} = ${Number(v).toPrecision(4)}`)
      .join("<br>");
    const html =
      `<strong>Avaliação #${r.eval_id}</strong> (${r.all_constraints_satisfied ? "Viável ✓" : "Restrição violada"})${pTag}<br>` +
      `${varsHtml}<br>` +
      `${hit.xLabel}: <strong>${best.x.toFixed(3)}</strong><br>` +
      `${hit.yLabel}: <strong>${best.y.toFixed(4)}</strong>${dU}`;
    placeTooltip(optTooltip, mx, my, rect.width, rect.height, html);
  }

  // ==================== STUDIO ARQUIVO YAML & VALIDADOR "BANANA" (v0.3.1 / v0.3.2) ====================
  function populateYamlPresetSelect() {
    if (!yamlPresetSelect) return;
    yamlPresetSelect.innerHTML = "";
    const official = appState.yamlPresets.filter((p) => p.category === "official");
    const dbTpls = appState.yamlPresets.filter((p) => p.category === "database");
    const examples = appState.yamlPresets.filter((p) => p.category === "example");

    if (official.length > 0) {
      const og = document.createElement("optgroup");
      og.label = "Presets Oficiais (io/presets/)";
      for (const p of official) {
        const opt = document.createElement("option");
        opt.value = p.id;
        opt.textContent = `${p.name} [${p.mode}]`;
        opt.title = p.description || "";
        og.appendChild(opt);
      }
      yamlPresetSelect.appendChild(og);
    }
    if (dbTpls.length > 0) {
      const og = document.createElement("optgroup");
      og.label = "Templates de Bancos YAML (Materiais & Grades)";
      for (const p of dbTpls) {
        const opt = document.createElement("option");
        opt.value = p.id;
        opt.textContent = `${p.name} [banco YAML]`;
        opt.title = p.description || "";
        og.appendChild(opt);
      }
      yamlPresetSelect.appendChild(og);
    }
    if (examples.length > 0) {
      const og = document.createElement("optgroup");
      og.label = "Exemplos Didáticos (examples/inputs/)";
      for (const p of examples) {
        const opt = document.createElement("option");
        opt.value = p.id;
        opt.textContent = p.filename.replace("examples/inputs/", "");
        opt.title = p.description || "";
        og.appendChild(opt);
      }
      yamlPresetSelect.appendChild(og);
    }
  }

  function updateYamlMetaBadge() {
    if (!yamlEditor || !yamlMetaBadge) return;
    const text = yamlEditor.value || "";
    const nLines = text ? text.split(/\r?\n/).length : 0;
    const kb = (new Blob([text]).size / 1024).toFixed(1);
    yamlMetaBadge.textContent = `${nLines} linhas · ${kb} KB`;
  }

  function setYamlDiagState(pillClass, pillText, outputClass, text) {
    if (yamlDiagPill) {
      yamlDiagPill.className = `console-status-pill ${pillClass}`;
      yamlDiagPill.textContent = pillText;
    }
    if (yamlDiagOutput) {
      yamlDiagOutput.className = `yaml-diag-output ${outputClass || ""}`.trim();
      yamlDiagOutput.textContent = text;
    }
  }

  async function loadYamlPreset(presetId) {
    if (!presetId) return;
    try {
      const resp = await fetch(`/api/examples/read?id=${encodeURIComponent(presetId)}`);
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || `Erro HTTP ${resp.status}`);
      if (yamlEditor) yamlEditor.value = data.yaml || "";
      appState.yamlLoadedOnce = true;
      const baseName = (data.filename || `${presetId}.yaml`).split("/").pop();
      appState.yamlCurrentFilename = baseName;
      if (yamlFilenameBadge) yamlFilenameBadge.textContent = data.filename || baseName;
      updateYamlMetaBadge();
      const loadHint =
        data.kind === "database"
          ? `Template de banco modular carregado: ${data.filename}\n\n` +
            `Edite as propriedades/grades desejadas, clique em "Validar (Banana)" para conferir as leis em SI e ` +
            `em "Baixar .yaml" para salvar e referenciar via fuel.materials_db ou spacer_grids.grids_db.`
          : `Arquivo carregado: ${data.filename}\n\nClique em "Validar (Banana)" para verificar parâmetros em SI ou em "▶ Executar YAML" para rodar e visualizar na GUI.`;
      setYamlDiagState("idle", "Carregado", "", loadHint);
    } catch (err) {
      setYamlDiagState("error", "Erro ao carregar", "diag-err", err.message);
    }
  }

  function downloadYamlFile() {
    if (!yamlEditor) return;
    const content = yamlEditor.value || "";
    const blob = new Blob([content], { type: "text/yaml;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = appState.yamlCurrentFilename || "pysubchannel_case.yaml";
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
  }

  function handleYamlFileUpload(ev) {
    const file = ev.target && ev.target.files ? ev.target.files[0] : null;
    if (!file) return;
    const reader = new FileReader();
    reader.onload = async () => {
      if (yamlEditor) yamlEditor.value = String(reader.result || "");
      appState.yamlLoadedOnce = true;
      appState.yamlCurrentFilename = file.name;
      if (yamlFilenameBadge) yamlFilenameBadge.textContent = file.name;
      updateYamlMetaBadge();
      await validateYamlInEditor();
    };
    reader.readAsText(file, "utf-8");
    ev.target.value = "";
  }

  async function validateYamlInEditor() {
    if (!yamlEditor) return null;
    const yamlText = (yamlEditor && yamlEditor.value) || appState.yamlText || "";
    setYamlDiagState("running", "Validando...", "", "Executando validador declarativo (modo Banana)...");
    try {
      const resp = await fetch("/api/case/validate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ yaml: yamlText }),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || `Erro HTTP ${resp.status}`);
      if (data.ok) {
        const lines = [
          "[OK] Arquivo YAML válido e pronto para execução!",
          "────────────────────────────────────────────────",
          ...(data.summary_lines || []).map((l) => `  • ${l}`),
        ];
        setYamlDiagState("ok", `Válido (${data.mode}) ✓`, "diag-ok", lines.join("\n"));
      } else {
        const pillTxt = data.has_banana
          ? `Ajuda Banana (${data.n_issues})`
          : `${data.n_issues || 1} problema(s)`;
        setYamlDiagState(
          data.has_banana ? "warn" : "error",
          pillTxt,
          data.has_banana ? "diag-banana" : "diag-err",
          data.error || "Erro de validação YAML."
        );
      }
      return data;
    } catch (err) {
      setYamlDiagState("error", "Erro HTTP", "diag-err", err.message);
      return null;
    }
  }

  async function runYamlSimulation() {
    if (!yamlEditor || appState.simRunning) return;
    const yamlText = yamlEditor.value || "";
    if (!yamlText.trim()) {
      setYamlDiagState("warn", "Editor vazio", "diag-banana", "Carregue um preset ou escreva um YAML antes de executar.");
      return;
    }
    stopAxialPlay();
    closeSimStream();
    showError("");
    vtkLinks.classList.add("hidden");
    vtkLinks.innerHTML = "";

    appState.consoleHistory = [];
    appState.transientRecords = [];
    appState.transientFramesCache = {};
    appState.consoleWarnCount = 0;
    appState.consoleErrCount = 0;
    updateConsoleBadge();
    if (consoleOutput && appState.consoleLogs.length === 0) {
      consoleOutput.innerHTML = "";
    }
    setSimRunningUI(true);
    setConsoleStatus("running", "Executando YAML...");
    if (consoleIterMeta) consoleIterMeta.textContent = "Iterações: iniciando...";
    statusLine.textContent = "Validando e compilando arquivo YAML...";

    try {
      const resp = await fetch("/api/case/start", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ yaml: yamlText, case_file: appState.activeFile }),
      });
      const started = await resp.json();
      if (!resp.ok) {
        setSimRunningUI(false);
        setConsoleStatus("error", "YAML inválido");
        statusLine.textContent = "Corrija o YAML indicado pelo validador Banana.";
        setYamlDiagState(
          started.banana ? "warn" : "error",
          started.banana ? "Modo Banana" : "YAML inválido",
          started.banana ? "diag-banana" : "diag-err",
          started.error || `Erro HTTP ${resp.status}`
        );
        return;
      }

      appendConsoleLog(
        "info",
        `━━━━━━━━ Nova execução via Arquivo YAML (${started.preset} · modo=${started.mode}) ━━━━━━━━`
      );
      setActiveView("console");
      appState.simJobId = started.job_id;
      await streamSimulationJob(started.job_id, { autoSwitchMaster: true });
    } catch (err) {
      appendConsoleLog("error", err.message);
      showError(err.message);
      setConsoleStatus("error", "Erro");
      statusLine.textContent = "Falha ao executar YAML.";
      setSimRunningUI(false);
    }
  }

  // ==================== VIEW 1B: NÚCLEO MULTI-ESCALA + DRILL-DOWN (ONDA 3 + v0.3.2) ====================
  function renderCoreView() {
    const data = appState.result;
    const canvas = $("core-map-canvas");
    if (!data || !data.core || !canvas) return;
    const core = data.core;
    const bypBadge = $("core-bypass-badge");
    if (bypBadge) {
      if (core.bypass) {
        bypBadge.textContent =
          `Bypass: ${core.bypass.flow_fraction_pct.toFixed(2)}% ` +
          `(${core.bypass.mass_flow_kg_s.toFixed(1)} kg/s · K_in=${core.bypass.inlet_k_loss.toFixed(1)})`;
      } else {
        bypBadge.textContent = "Bypass: desativado";
      }
    }
    const typesBadge = $("core-types-badge");
    if (typesBadge) {
      if (core.is_heterogeneous && core.assembly_type_counts) {
        const parts = Object.entries(core.assembly_type_counts).map(([k, v]) => `${k}(${v})`);
        typesBadge.textContent = `Heterogêneo: ${parts.join(" · ")}`;
        typesBadge.classList.remove("hidden");
      } else {
        typesBadge.classList.add("hidden");
      }
    }

    const { ctx, w, h } = prepCanvas(canvas);
    const assemblies = core.assemblies || [];
    if (assemblies.length === 0) return;

    const field = appState.coreMapField || "t_out_max_K";
    const isCategorical = field === "assembly_type_id";
    const typeNames = Array.isArray(core.assembly_type_names) ? core.assembly_type_names : ["default"];

    const ys = assemblies.map((a) => a.ay);
    const xs = assemblies.map((a) => a.ax);
    const minY = Math.min(...ys);
    const maxY = Math.max(...ys);
    const minX = Math.min(...xs);
    const maxX = Math.max(...xs);
    const ny = maxY - minY + 1;
    const nx = maxX - minX + 1;

    let vmin = Infinity;
    let vmax = -Infinity;
    if (!isCategorical) {
      for (const a of assemblies) {
        const v = a[field];
        if (v !== null && v !== undefined && Number.isFinite(v)) {
          if (v < vmin) vmin = v;
          if (v > vmax) vmax = v;
        }
      }
      if (!Number.isFinite(vmin)) {
        vmin = 0;
        vmax = 1;
      }
      if (Math.abs(vmax - vmin) < 1e-12) vmax = vmin + 1e-6;
    }

    const padL = 32;
    const padT = 32;
    const padB = 28;
    const padR = isCategorical ? 132 : 76;
    const cellSize = Math.max(12, Math.min((w - padL - padR) / nx, (h - padT - padB) / ny));
    const gridW = cellSize * nx;
    const gridH = cellSize * ny;
    const ox = padL + (w - padL - padR - gridW) * 0.5;
    const oy = padT + (h - padT - padB - gridH) * 0.5;

    ctx.fillStyle = "#152232";
    ctx.font = "600 12.5px 'Segoe UI', sans-serif";
    ctx.textAlign = "left";
    const hetTag = core.is_heterogeneous ? " · heterogêneo" : "";
    ctx.fillText(
      `Mapa 2D do Núcleo (${core.symmetry}, ${core.n_assemblies} elem., ${data.meta.n_ch} canais${hetTag}) — clique para Drill-Down`,
      Math.max(12, ox - 10),
      19
    );

    const hits = [];
    const sel = appState.coreSelectedAssembly || core.hot_assembly || [];
    for (const a of assemblies) {
      const gx = a.ax - minX;
      const gy = maxY - a.ay;
      const x0 = ox + gx * cellSize;
      const y0 = oy + gy * cellSize;
      const val = a[field];
      const tid = Number(a.assembly_type_id || 0);
      const col = isCategorical
        ? HETERO_TYPE_COLORS[tid % HETERO_TYPE_COLORS.length]
        : sampleColormap(
            appState.mapCmap || "turbo",
            val !== null && Number.isFinite(val) ? (val - vmin) / (vmax - vmin) : 0
          );

      ctx.fillStyle = col.css;
      ctx.fillRect(x0 + 1, y0 + 1, cellSize - 2, cellSize - 2);

      const isSel = sel.length === 2 && sel[0] === a.ay && sel[1] === a.ax;
      ctx.strokeStyle = isSel ? "#0f172a" : "rgba(15,23,42,0.28)";
      ctx.lineWidth = isSel ? 2.6 : 1.0;
      ctx.strokeRect(x0 + 1, y0 + 1, cellSize - 2, cellSize - 2);

      // Marcador de fidelidade / valor / tipo
      const txtCol = luminance(col.r, col.g, col.b) > 145 ? "#0f172a" : "#ffffff";
      ctx.fillStyle = txtCol;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      if (cellSize >= 26) {
        const tag = a.fidelity === "pin_by_pin" ? "PIN" : a.fidelity === "lumped_4ch" ? "4C" : "1C";
        ctx.font = `700 ${Math.min(11, Math.floor(cellSize * 0.25))}px monospace`;
        ctx.fillText(tag, x0 + cellSize * 0.5, y0 + cellSize * 0.34);
        if (isCategorical) {
          const shortType = String(a.assembly_type || "default").slice(0, Math.max(4, Math.floor(cellSize / 7)));
          ctx.font = `600 ${Math.min(10, Math.floor(cellSize * 0.20))}px monospace`;
          ctx.fillText(shortType, x0 + cellSize * 0.5, y0 + cellSize * 0.68);
        } else if (val !== null && Number.isFinite(val)) {
          ctx.font = `600 ${Math.min(10, Math.floor(cellSize * 0.22))}px monospace`;
          ctx.fillText(Number(val).toFixed(field === "max_void" ? 3 : 1), x0 + cellSize * 0.5, y0 + cellSize * 0.68);
        }
      }
      if (a.spider_insertion > 0) {
        ctx.fillStyle = "#111827";
        ctx.beginPath();
        ctx.arc(x0 + cellSize - 5, y0 + 5, 3.5, 0, Math.PI * 2);
        ctx.fill();
      }
      if (a.has_inlet_blockage || a.has_outlet_blockage) {
        ctx.strokeStyle = "#dc2626";
        ctx.lineWidth = 2;
        ctx.strokeRect(x0 + 3, y0 + 3, cellSize - 6, cellSize - 6);
      }
      if (a.has_axial_blockage) {
        ctx.save();
        ctx.strokeStyle = "#f59e0b";
        ctx.lineWidth = 2.2;
        ctx.setLineDash([4, 2]);
        ctx.strokeRect(x0 + 4, y0 + 4, cellSize - 8, cellSize - 8);
        ctx.restore();
        if (cellSize >= 24) {
          ctx.fillStyle = "#f59e0b";
          ctx.beginPath();
          ctx.moveTo(x0 + 4, y0 + 4);
          ctx.lineTo(x0 + 13, y0 + 4);
          ctx.lineTo(x0 + 4, y0 + 13);
          ctx.closePath();
          ctx.fill();
        }
      }
      if (core.is_heterogeneous && !isCategorical && tid > 0 && cellSize >= 20) {
        const dotCol = HETERO_TYPE_COLORS[tid % HETERO_TYPE_COLORS.length].css;
        ctx.fillStyle = dotCol;
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.arc(x0 + 7, y0 + cellSize - 7, 3.8, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
      }

      hits.push({ x0, y0, x1: x0 + cellSize, y1: y0 + cellSize, assembly: a });
    }
    appState.coreHitCells = hits;

    // Legenda categórica (heterogêneo) ou Barra de cores contínua
    const cbX = ox + gridW + 14;
    if (isCategorical) {
      ctx.font = "700 11px 'Segoe UI', sans-serif";
      ctx.fillStyle = "#152232";
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      ctx.fillText("Tipos no Núcleo:", cbX, oy + 8);
      typeNames.forEach((tName, idx) => {
        const ly = oy + 28 + idx * 22;
        const c = HETERO_TYPE_COLORS[idx % HETERO_TYPE_COLORS.length].css;
        const cnt = core.assembly_type_counts ? core.assembly_type_counts[tName] || 0 : 0;
        ctx.fillStyle = c;
        ctx.fillRect(cbX, ly - 6, 12, 12);
        ctx.strokeStyle = "#1e293b";
        ctx.lineWidth = 0.8;
        ctx.strokeRect(cbX, ly - 6, 12, 12);
        ctx.fillStyle = "#334155";
        ctx.font = "11px monospace";
        ctx.fillText(`${tName} (${cnt})`, cbX + 17, ly);
      });
    } else {
      const cbW = 14;
      for (let py = 0; py < Math.floor(gridH); py++) {
        const frac = 1.0 - py / Math.max(gridH - 1, 1);
        ctx.fillStyle = sampleColormap(appState.mapCmap || "turbo", frac).css;
        ctx.fillRect(cbX, oy + py, cbW, 1.5);
      }
      ctx.strokeStyle = "#64748b";
      ctx.lineWidth = 1;
      ctx.strokeRect(cbX, oy, cbW, gridH);
      ctx.fillStyle = "#334155";
      ctx.font = "11px monospace";
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      ctx.fillText(vmax.toFixed(2), cbX + cbW + 5, oy + 6);
      ctx.fillText(((vmin + vmax) * 0.5).toFixed(2), cbX + cbW + 5, oy + gridH * 0.5);
      ctx.fillText(vmin.toFixed(2), cbX + cbW + 5, oy + gridH - 6);
    }
  }

  function renderCoreDrilldown() {
    const dd = appState.coreDrilldown;
    const canvas = $("core-drill-canvas");
    const titleEl = $("core-drill-title");
    const metaEl = $("core-drill-meta");
    const inspEl = $("core-inspector");
    if (!dd || !canvas) return;

    const aType = dd.assembly_type || "default";
    if (titleEl) titleEl.textContent = `Drill-Down: Elemento (${dd.ay}, ${dd.ax})`;
    if (metaEl) {
      const blkTag = dd.has_axial_blockage ? " · Bloq. axial" : "";
      metaEl.textContent = `${aType} · ${dd.fidelity} · ${dd.ny}×${dd.nx} canais${blkTag}`;
    }

    const field = appState.coreDrillField || "t_out_c";
    const mat = dd[field];
    if (!Array.isArray(mat) || mat.length === 0) return;

    const { ctx, w, h } = prepCanvas(canvas);
    const ny = dd.ny;
    const nx = dd.nx;
    let vmin = Infinity;
    let vmax = -Infinity;
    for (let iy = 0; iy < ny; iy++) {
      for (let ix = 0; ix < nx; ix++) {
        const v = mat[iy][ix];
        if (v !== null && Number.isFinite(v)) {
          if (v < vmin) vmin = v;
          if (v > vmax) vmax = v;
        }
      }
    }
    if (!Number.isFinite(vmin)) {
      vmin = 0;
      vmax = 1;
    }
    if (Math.abs(vmax - vmin) < 1e-12) vmax = vmin + 1e-6;

    const pad = 20;
    const padR = 64;
    const cw = Math.max(4, Math.min((w - pad - padR) / nx, (h - 2 * pad) / ny));
    const ox = pad + (w - pad - padR - cw * nx) * 0.5;
    const oy = pad + (h - 2 * pad - cw * ny) * 0.5;

    for (let iy = 0; iy < ny; iy++) {
      for (let ix = 0; ix < nx; ix++) {
        const v = mat[iy][ix];
        const t = v !== null && Number.isFinite(v) ? (v - vmin) / (vmax - vmin) : 0;
        const col = sampleColormap(appState.mapCmap || "turbo", t);
        const x0 = ox + ix * cw;
        const y0 = oy + (ny - 1 - iy) * cw;
        ctx.fillStyle = col.css;
        ctx.fillRect(x0, y0, cw, cw);
        ctx.strokeStyle = "rgba(15,23,42,0.22)";
        ctx.lineWidth = nx > 10 ? 0.5 : 1.0;
        ctx.strokeRect(x0, y0, cw, cw);

        // Marca visual de bloqueio total na entrada/saída
        const inB = dd.inlet_blocked && dd.inlet_blocked[iy][ix];
        const outB = dd.outlet_blocked && dd.outlet_blocked[iy][ix];
        if (inB || outB) {
          ctx.strokeStyle = "#ffffff";
          ctx.lineWidth = 1.6;
          ctx.beginPath();
          ctx.moveTo(x0 + 1, y0 + 1);
          ctx.lineTo(x0 + cw - 1, y0 + cw - 1);
          ctx.moveTo(x0 + cw - 1, y0 + 1);
          ctx.lineTo(x0 + 1, y0 + cw - 1);
          ctx.stroke();
        }
      }
    }

    // Barra de cores do drill-down
    const cbX = ox + cw * nx + 10;
    const cbH = cw * ny;
    for (let py = 0; py < Math.floor(cbH); py++) {
      ctx.fillStyle = sampleColormap(appState.mapCmap || "turbo", 1 - py / Math.max(cbH - 1, 1)).css;
      ctx.fillRect(cbX, oy + py, 10, 1.5);
    }
    ctx.fillStyle = "#334155";
    ctx.font = "10.5px monospace";
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    ctx.fillText(vmax.toFixed(2), cbX + 14, oy + 5);
    ctx.fillText(vmin.toFixed(2), cbX + 14, oy + cbH - 5);

    if (inspEl && appState.result && appState.result.core) {
      const info = appState.result.core.assemblies.find((a) => a.ay === dd.ay && a.ax === dd.ax);
      if (info) {
        const blkFlags = [];
        if (info.has_inlet_blockage) blkFlags.push("bocal entrada");
        if (info.has_outlet_blockage) blkFlags.push("bocal saída");
        if (info.has_axial_blockage) blkFlags.push("bloqueio axial localizado");
        const blkStr = blkFlags.length > 0 ? blkFlags.join(", ") : "nenhum";
        inspEl.innerHTML =
          `<div><strong>Elemento (${info.ay}, ${info.ax})</strong> · Tipo: <code>${escapeHtmlText(info.assembly_type || "default")}</code> · <code>${info.fidelity}</code></div>` +
          `<div>Potência: <strong>${info.power_MW.toFixed(2)} MW</strong> · Vazão: <strong>${info.mass_flow_in_kg_s.toFixed(1)} → ${info.mass_flow_out_kg_s.toFixed(1)} kg/s</strong></div>` +
          `<div>T saída máx/méd: <strong>${info.t_out_max_K.toFixed(2)} / ${info.t_out_avg_K.toFixed(2)} K</strong> · α máx: <strong>${info.max_void.toFixed(4)}</strong></div>` +
          `<div>DNBR mín: <strong>${info.min_dnbr ?? "—"}</strong> · F_ΔH: <strong>${info.f_delta_h_max.toFixed(3)}</strong> · ΔP: <strong>${info.delta_p_kPa.toFixed(2)} kPa</strong></div>` +
          `<div>T_centro Comb.: <strong>${info.max_t_fuel_centerline_K.toFixed(1)} K</strong> · Aranha: <strong>${(info.spider_insertion * 100).toFixed(0)}%</strong> · Bloq.: <strong>${blkStr}</strong></div>`;
      }
    }
  }

  function handleCoreMapMouseMove(ev) {
    const canvas = $("core-map-canvas");
    const tt = $("core-map-tooltip");
    if (!canvas || !tt) return;
    const rect = canvas.getBoundingClientRect();
    const mx = ev.clientX - rect.left;
    const my = ev.clientY - rect.top;
    const hit = appState.coreHitCells.find(
      (c) => mx >= c.x0 && mx <= c.x1 && my >= c.y0 && my <= c.y1
    );
    if (!hit) {
      tt.classList.add("hidden");
      return;
    }
    const a = hit.assembly;
    const flags = [];
    if (a.has_axial_blockage) flags.push("Bloq. axial");
    if (a.has_inlet_blockage) flags.push("Bloq. entrada");
    if (a.has_outlet_blockage) flags.push("Bloq. saída");
    const flagLine = flags.length > 0 ? `<br>⚠ <strong>${flags.join(" · ")}</strong>` : "";
    const html =
      `<strong>Elemento (${a.ay}, ${a.ax})</strong> [${a.fidelity}]<br>` +
      `Tipo: <strong>${escapeHtmlText(a.assembly_type || "default")}</strong><br>` +
      `Potência: <strong>${a.power_MW.toFixed(2)} MW</strong> · Vazão: <strong>${a.mass_flow_out_kg_s.toFixed(1)} kg/s</strong><br>` +
      `T<sub>out,max</sub>: <strong>${a.t_out_max_K.toFixed(2)} K</strong> · DNBR: <strong>${a.min_dnbr ?? "—"}</strong><br>` +
      `ΔP: <strong>${a.delta_p_kPa.toFixed(2)} kPa</strong> · Aranha: <strong>${(a.spider_insertion * 100).toFixed(0)}%</strong>${flagLine}`;
    placeTooltip(tt, mx, my, rect.width, rect.height, html);
  }

  async function handleCoreMapClick(ev) {
    const canvas = $("core-map-canvas");
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const mx = ev.clientX - rect.left;
    const my = ev.clientY - rect.top;
    const hit = appState.coreHitCells.find(
      (c) => mx >= c.x0 && mx <= c.x1 && my >= c.y0 && my <= c.y1
    );
    if (!hit) return;
    const { ay, ax } = hit.assembly;
    appState.coreSelectedAssembly = [ay, ax];
    renderCoreView();
    try {
      const resp = await fetch(`/api/core/assembly?ay=${ay}&ax=${ax}`);
      const dd = await resp.json();
      if (resp.ok) {
        appState.coreDrilldown = dd;
        renderCoreDrilldown();
      }
    } catch (err) {
      showError(`Erro ao carregar drill-down (${ay},${ax}): ${err.message}`);
    }
  }

  // ------------------------------------------------------------------
  // Estúdio de Acoplamento Multifísico (v0.5.0)
  // ------------------------------------------------------------------
  let couplingStudioReady = false;
  let couplingStatusLoaded = false;

  function showCpError(msg) {
    const el = $("cp-error");
    if (!el) return;
    if (!msg) {
      el.classList.add("hidden");
      el.textContent = "";
    } else {
      el.classList.remove("hidden");
      el.textContent = msg;
    }
  }

  function setCpTab(tabName) {
    document.querySelectorAll("[data-cp-tab]").forEach((btn) => {
      if (btn.classList.contains("seg-btn")) {
        btn.classList.toggle("active", btn.dataset.cpTab === tabName);
      }
    });
    ["openmc", "precice", "fmi"].forEach((id) => {
      const pane = $(`cp-pane-${id}`);
      if (pane) pane.classList.toggle("hidden", id !== tabName);
    });
  }

  function renderCpKpis(containerId, items) {
    const el = $(containerId);
    if (!el) return;
    el.innerHTML = items
      .map(
        (it) =>
          `<div class="cp-kpi-card"><span>${it.label}</span><strong>${escapeHtmlText(String(it.value))}</strong></div>`
      )
      .join("");
    el.classList.remove("hidden");
  }

  function buildCpSvgLine(xs, ys, opts) {
    const w = 420;
    const h = 190;
    const padL = 52;
    const padR = 16;
    const padT = 16;
    const padB = 30;
    if (!xs || xs.length < 2) {
      return `<svg class="ts-svg" viewBox="0 0 ${w} ${h}"><text x="${w / 2}" y="${h / 2}" text-anchor="middle" font-size="12" fill="#64748b">Sem dados suficientes</text></svg>`;
    }
    const useLog = Boolean(opts && opts.logY);
    const procY = ys.map((v) => (useLog ? Math.log10(Math.max(Number(v) || 1e-16, 1e-16)) : Number(v) || 0));
    const xMin = Math.min(...xs);
    const xMax = Math.max(...xs);
    let yMin = Math.min(...procY);
    let yMax = Math.max(...procY);
    if (Math.abs(yMax - yMin) < 1e-12) {
      yMin -= 0.5;
      yMax += 0.5;
    }
    const dx = Math.max(xMax - xMin, 1e-12);
    const dy = Math.max(yMax - yMin, 1e-12);
    const sx = (x) => padL + ((x - xMin) / dx) * (w - padL - padR);
    const sy = (y) => padT + (1 - (y - yMin) / dy) * (h - padT - padB);
    const pts = xs.map((x, idx) => `${sx(x).toFixed(1)},${sy(procY[idx]).toFixed(1)}`).join(" ");
    const color = (opts && opts.color) || "#2563eb";
    const xLbl = (opts && opts.xLabel) || "x";
    const yLbl = (opts && opts.yLabel) || "y";
    const fmtY = (v) => (useLog ? `1e${v.toFixed(1)}` : v.toPrecision(4));
    return `<svg class="ts-svg" viewBox="0 0 ${w} ${h}">
      <rect x="${padL}" y="${padT}" width="${w - padL - padR}" height="${h - padT - padB}" fill="none" stroke="#cbd5e1" stroke-width="1"/>
      <polyline fill="none" stroke="${color}" stroke-width="2" points="${pts}"/>
      <text x="${padL - 6}" y="${padT + 9}" text-anchor="end" font-size="10" fill="#475569">${fmtY(yMax)}</text>
      <text x="${padL - 6}" y="${h - padB}" text-anchor="end" font-size="10" fill="#475569">${fmtY(yMin)}</text>
      <text x="${padL}" y="${h - 10}" font-size="10" fill="#475569">${xMin.toFixed(2)}</text>
      <text x="${w - padR}" y="${h - 10}" text-anchor="end" font-size="10" fill="#475569">${xMax.toFixed(2)}</text>
      <text x="${(padL + w - padR) / 2}" y="${h - 6}" text-anchor="middle" font-size="10" fill="#334155">${xLbl}</text>
      <text x="12" y="${(padT + h - padB) / 2}" transform="rotate(-90, 12, ${(padT + h - padB) / 2})" text-anchor="middle" font-size="10" fill="#334155">${yLbl}</text>
    </svg>`;
  }

  async function loadCouplingStatus() {
    if (couplingStatusLoaded) return;
    try {
      const resp = await fetch("/api/coupling/status");
      if (!resp.ok) return;
      const data = await resp.json();
      const depEl = $("cp-dep-list");
      if (depEl && data.dependencies) {
        depEl.innerHTML = Object.entries(data.dependencies)
          .map(([k, ok]) => {
            const cls = ok ? "ok" : "missing";
            const mark = ok ? "✓" : "○";
            return `<span class="cp-dep-pill ${cls}">${mark} ${escapeHtmlText(k)}</span>`;
          })
          .join("");
      }
      couplingStatusLoaded = true;
    } catch (_err) {
      // Silencioso caso offline
    }
  }

  async function runCpOpenmc() {
    showCpError("");
    const btn = $("cp-omc-run-btn");
    if (btn) btn.disabled = true;
    try {
      const body = {
        relaxation_scheme: $("cp-omc-scheme").value,
        omega: parseFloat($("cp-omc-omega").value) || 0.5,
        n_z: parseInt($("cp-omc-nz").value, 10) || 12,
        mc_noise_rel: parseFloat($("cp-omc-noise").value) || 0.0,
        q_rod_kw_m: parseFloat($("cp-omc-qrod").value) || 20.0,
        run_gci: Boolean($("cp-omc-gci").checked),
        gci_levels: [6, 12, 24],
      };
      const resp = await fetch("/api/coupling/openmc/run", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      const data = await resp.json();
      if (!resp.ok) {
        showCpError(data.error || "Falha no acoplamento OpenMC.");
        return;
      }
      renderCpKpis("cp-omc-kpis", [
        { label: "Status", value: data.converged ? "Convergido" : "Parcial" },
        { label: "Iterações", value: data.iterations },
        { label: "k_eff", value: Number(data.k_eff).toFixed(5) },
        { label: "T_fuel máx [K]", value: Number(data.max_t_fuel_k).toFixed(1) },
        { label: "Vazio máx", value: Number(data.max_void).toFixed(4) },
        { label: "Erro potência", value: Number(data.power_conservation_err).toExponential(2) },
        { label: "Erro massa", value: Number(data.mass_conservation_err).toExponential(2) },
        { label: "Erro energia", value: Number(data.energy_conservation_err).toExponential(2) },
      ]);
      const charts = $("cp-omc-charts");
      if (charts) charts.classList.remove("hidden");
      const its = (data.history || []).map((r) => r.iteration);
      const ress = (data.history || []).map((r) => Math.max(Number(r.residual) || 1e-12, 1e-12));
      $("cp-omc-svg-res").innerHTML = buildCpSvgLine(its, ress, {
        logY: true,
        color: "#2563eb",
        xLabel: "Iteração",
        yLabel: "Resíduo rel.",
      });
      $("cp-omc-svg-ax").innerHTML = buildCpSvgLine(
        data.profiles.z_m,
        data.profiles.q_axial_kw_m,
        { color: "#dc2626", xLabel: "Altura z [m]", yLabel: "q' [kW/m]" }
      );
      const gciWrap = $("cp-omc-gci-wrap");
      const gciTbl = $("cp-omc-gci-table");
      if (gciWrap && gciTbl && Array.isArray(data.gci) && data.gci.length > 0) {
        const hdr = "<thead><tr><th>QoI</th><th>Grossa</th><th>Média</th><th>Fina</th><th>p</th><th>GCI<sub>fina</sub> [%]</th><th>U<sub>total</sub></th><th>Tipo</th></tr></thead>";
        const rows = data.gci
          .map(
            (g) =>
              `<tr><td>${escapeHtmlText(g.name)}</td><td>${Number(g.phi_coarse).toPrecision(5)}</td><td>${Number(g.phi_mid).toPrecision(5)}</td><td>${Number(g.phi_fine).toPrecision(5)}</td><td>${Number(g.p_order).toFixed(2)}</td><td>${Number(g.gci_fine_pct).toFixed(3)}%</td><td>${Number(g.u_total).toExponential(2)}</td><td>${escapeHtmlText(g.convergence_type)}</td></tr>`
          )
          .join("");
        gciTbl.innerHTML = `${hdr}<tbody>${rows}</tbody>`;
        gciWrap.classList.remove("hidden");
      } else if (gciWrap) {
        gciWrap.classList.add("hidden");
      }
    } catch (err) {
      showCpError(`Erro de rede: ${err.message}`);
    } finally {
      if (btn) btn.disabled = false;
    }
  }

  async function generateCpPreciceCfg() {
    showCpError("");
    try {
      const body = {
        scenario: $("cp-prc-scenario").value,
        time_window_size: parseFloat($("cp-prc-tw").value) || 0.1,
        max_time: (parseFloat($("cp-prc-tw").value) || 0.1) * 10,
      };
      const resp = await fetch("/api/coupling/precice/config", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      const data = await resp.json();
      if (!resp.ok) {
        showCpError(data.error || "Falha ao gerar precice-config.xml.");
        return;
      }
      $("cp-prc-xml").textContent = data.xml;
      const dl = $("cp-prc-dl");
      dl.href = data.download_url;
      dl.setAttribute("download", data.filename);
      $("cp-prc-xml-wrap").classList.remove("hidden");
    } catch (err) {
      showCpError(`Erro de rede: ${err.message}`);
    }
  }

  async function runCpPreciceDemo() {
    showCpError("");
    const btn = $("cp-prc-run-btn");
    if (btn) btn.disabled = true;
    try {
      const body = {
        scenario: $("cp-prc-scenario").value,
        cfd_inlet_mode: $("cp-prc-inlet").value,
        structural_mode: $("cp-prc-struct").value,
        time_window_size: parseFloat($("cp-prc-tw").value) || 0.1,
        clad_creep_um: parseFloat($("cp-prc-creep").value) || 35.0,
      };
      const resp = await fetch("/api/coupling/precice/demo", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      const data = await resp.json();
      if (!resp.ok) {
        showCpError(data.error || "Falha na demo preCICE.");
        return;
      }
      renderCpKpis("cp-prc-kpis", [
        { label: "Status", value: data.converged ? "Convergido" : "Parcial" },
        { label: "Passos / Iters", value: data.iterations },
        { label: "ΔR_clad máx [μm]", value: Number(data.max_delta_r_um).toFixed(1) },
        { label: "ΔP mín–máx [kPa]", value: `${(data.delta_p_min_pa * 1e-3).toFixed(1)}–${(data.delta_p_max_pa * 1e-3).toFixed(1)}` },
        { label: "Erro massa", value: Number(data.mass_conservation_err).toExponential(2) },
        { label: "Erro energia", value: Number(data.energy_conservation_err).toExponential(2) },
      ]);
      const fl = $("cp-prc-fields");
      if (fl) {
        const items = (data.exchanged_fields || []).map((f) => `<li>${escapeHtmlText(f)}</li>`).join("");
        fl.innerHTML = `<h3>Campos trocados no cenário</h3><ul>${items}</ul>`;
        fl.classList.remove("hidden");
      }
    } catch (err) {
      showCpError(`Erro de rede: ${err.message}`);
    } finally {
      if (btn) btn.disabled = false;
    }
  }

  async function exportCpFmi() {
    showCpError("");
    try {
      const body = {
        inlet_bc_type: $("cp-fmi-bc").value,
        model_name: $("cp-fmi-name").value || "PySubchannelFMU",
      };
      const resp = await fetch("/api/coupling/fmi/export", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      const data = await resp.json();
      if (!resp.ok) {
        showCpError(data.error || "Falha ao exportar .fmu.");
        return;
      }
      $("cp-fmi-xml").textContent = data.model_description_xml;
      const dl = $("cp-fmi-dl");
      dl.href = data.download_url;
      dl.setAttribute("download", data.filename);
      $("cp-fmi-xml-wrap").classList.remove("hidden");
    } catch (err) {
      showCpError(`Erro de rede: ${err.message}`);
    }
  }

  async function runCpFmiDemo() {
    showCpError("");
    const btn = $("cp-fmi-run-btn");
    if (btn) btn.disabled = true;
    try {
      const body = {
        inlet_bc_type: $("cp-fmi-bc").value,
        t_end: parseFloat($("cp-fmi-tend").value) || 4.0,
        dt: parseFloat($("cp-fmi-dt").value) || 0.5,
        implicit: Boolean($("cp-fmi-implicit").checked),
      };
      const resp = await fetch("/api/coupling/fmi/demo", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      const data = await resp.json();
      if (!resp.ok) {
        showCpError(data.error || "Falha na co-simulação FMI.");
        return;
      }
      renderCpKpis("cp-fmi-kpis", [
        { label: "Status", value: data.converged ? "Convergido" : "Parcial" },
        { label: "Modo", value: data.implicit ? `Implícito (${data.implicit_rollbacks} rb)` : "Explícito" },
        { label: "Entrada", value: data.inlet_bc_type },
        { label: "Erro massa máx", value: Number(data.max_mass_err).toExponential(2) },
        { label: "Erro energia máx", value: Number(data.max_energy_err).toExponential(2) },
        { label: "Tempo [s]", value: Number(data.elapsed_s).toFixed(2) },
      ]);
      const charts = $("cp-fmi-charts");
      if (charts) charts.classList.remove("hidden");
      $("cp-fmi-svg-t").innerHTML = buildCpSvgLine(data.times_s, data.series.t_out_k, {
        color: "#dc2626",
        xLabel: "t [s]",
        yLabel: "T_out [K]",
      });
      $("cp-fmi-svg-dp").innerHTML = buildCpSvgLine(data.times_s, data.series.delta_p_kpa, {
        color: "#0284c7",
        xLabel: "t [s]",
        yLabel: "ΔP [kPa]",
      });
    } catch (err) {
      showCpError(`Erro de rede: ${err.message}`);
    } finally {
      if (btn) btn.disabled = false;
    }
  }

  function initCouplingStudio() {
    if (couplingStudioReady) return;
    couplingStudioReady = true;
    document.querySelectorAll("[data-cp-tab]").forEach((btn) => {
      btn.addEventListener("click", () => setCpTab(btn.dataset.cpTab));
    });
    const omcBtn = $("cp-omc-run-btn");
    if (omcBtn) omcBtn.addEventListener("click", runCpOpenmc);
    const prcCfgBtn = $("cp-prc-cfg-btn");
    if (prcCfgBtn) prcCfgBtn.addEventListener("click", generateCpPreciceCfg);
    const prcRunBtn = $("cp-prc-run-btn");
    if (prcRunBtn) prcRunBtn.addEventListener("click", runCpPreciceDemo);
    const fmiExpBtn = $("cp-fmi-exp-btn");
    if (fmiExpBtn) fmiExpBtn.addEventListener("click", exportCpFmi);
    const fmiRunBtn = $("cp-fmi-run-btn");
    if (fmiRunBtn) fmiRunBtn.addEventListener("click", runCpFmiDemo);
  }

  // Inicia o aplicativo

  // ==================== CONTROLADOR DE PROJETO, ARQUIVOS, EXEMPLOS & IC (v0.5.3) ====================
  function showToast(message, kind = "") {
    const bar = $("toast-bar");
    if (!bar) return;
    bar.textContent = message;
    bar.className = `toast-bar ${kind ? "toast-" + kind : ""}`.trim();
    bar.classList.remove("hidden");
    window.clearTimeout(bar._hideTimer);
    bar._hideTimer = window.setTimeout(() => bar.classList.add("hidden"), 3800);
  }

  function applyWorkspaceState(ws) {
    if (!ws) return;
    appState.workdir = ws.workdir || appState.workdir;
    appState.activeFile = ws.active_file || null;
    appState.activeFilename = ws.active_filename || null;
    appState.activeStem = ws.active_stem || null;
    appState.activeIsExample = Boolean(ws.active_is_example);
    appState.activeResultDir = ws.active_result_dir || null;
    appState.recentFiles = ws.recent_files || [];
    updateProjectBarUI();
  }

  function updateProjectBarUI() {
    const wdLbl = $("workdir-label");
    const wdBtn = $("workdir-btn");
    if (wdLbl) {
      const parts = String(appState.workdir || "—").split(/[\\/]/).filter(Boolean);
      wdLbl.textContent = parts.slice(-2).join("/") || appState.workdir || "—";
    }
    if (wdBtn) wdBtn.title = `Pasta de trabalho: ${appState.workdir}`;
    const welWd = $("welcome-workdir-path");
    if (welWd) welWd.textContent = appState.workdir || "—";

    const nameLbl = $("case-filename-label");
    if (nameLbl) {
      nameLbl.textContent = appState.activeFilename || ($("case_name") && $("case_name").value.trim()) || "Novo caso (não salvo)";
      nameLbl.title = appState.activeFile || "Ainda não salvo no disco";
    }
    if (yamlFilenameBadge) {
      yamlFilenameBadge.textContent = appState.activeFile || appState.activeFilename || "novo_caso.yaml";
    }
    const dirtyDot = $("case-dirty-dot");
    if (dirtyDot) dirtyDot.classList.toggle("hidden", !appState.isDirty);

    const exBadge = $("case-example-badge");
    if (exBadge) exBadge.classList.toggle("hidden", !appState.activeIsExample);

    const modeBadge = $("case-mode-badge");
    if (modeBadge) {
      if (appState.yamlText && appState.yamlText.trim()) {
        const modeMap = { bundle: "Feixe", core: "Núcleo", psbt: "PSBT" };
        modeBadge.textContent = (modeMap[appState.caseMode] || appState.caseMode) + (appState.transientEnabled ? " · Transiente" : "");
        modeBadge.classList.remove("hidden");
      } else {
        modeBadge.classList.add("hidden");
      }
    }

    const resBadge = $("result-status-badge");
    if (resBadge) {
      const rName = appState.activeResultDir ? String(appState.activeResultDir).split(/[\\/]/).pop() : "NOME_RES";
      resBadge.className = "pb-badge";
      if (appState.resultStatus === "loaded") {
        resBadge.classList.add("pb-badge-res-loaded");
        resBadge.textContent = `Carregado de ${rName}`;
      } else if (appState.resultStatus === "saved") {
        resBadge.classList.add("pb-badge-res-saved");
        resBadge.textContent = `Salvo em ${rName}`;
      } else if (appState.resultStatus === "stale") {
        resBadge.classList.add("pb-badge-res-stale");
        resBadge.textContent = "Input modificado";
      } else {
        resBadge.classList.add("pb-badge-res-none");
        resBadge.textContent = "Sem resultado";
      }
    }
  }

  function updateICPanelUI(compatInfo = null) {
    const lbl = $("ic-source-label");
    const badge = $("ic-compat-badge");
    const clearBtn = $("btn-ic-clear");
    if (lbl) {
      lbl.textContent = appState.icEnabled && appState.icSource ? appState.icSource : "Partida fria (padrão)";
    }
    if (clearBtn) clearBtn.disabled = !(appState.icEnabled && appState.icSource);
    if (badge) {
      badge.className = "mono-badge";
      if (!appState.icEnabled || !appState.icSource) {
        badge.classList.add("ic-badge-none");
        badge.textContent = "Nenhuma";
      } else if (compatInfo) {
        if (compatInfo.status === "exact") {
          badge.classList.add("ic-badge-exact");
          badge.textContent = "Exato";
        } else if (compatInfo.status === "axial_interpolation") {
          badge.classList.add("ic-badge-interp");
          badge.textContent = `Interp. ${compatInfo.src_n_z}→${$("n_z") ? $("n_z").value : "?"}`;
        } else {
          badge.classList.add("ic-badge-err");
          badge.textContent = "Incompatível";
        }
        badge.title = compatInfo.message || "";
      } else {
        badge.classList.add("ic-badge-interp");
        badge.textContent = "Ativa";
      }
    }
  }

  function applyFormStateFromParsed(parsed) {
    if (!parsed || !parsed.ok || !parsed.form_state) {
      appState.unmappedBlocks = [];
      const ub = $("unmapped-blocks-banner");
      if (ub) ub.classList.add("hidden");
      return;
    }
    appState.suppressPatch = true;
    try {
      const d = parsed.form_state;
      appState.caseMode = d.mode || "bundle";
      appState.unmappedBlocks = parsed.unmapped_blocks || [];
      const ub = $("unmapped-blocks-banner");
      const ut = $("unmapped-blocks-text");
      if (ub && ut) {
        if (appState.unmappedBlocks.length) {
          ut.textContent = `Blocos avançados preservados: ${appState.unmappedBlocks.join(", ")}`;
          ub.classList.remove("hidden");
        } else {
          ub.classList.add("hidden");
        }
      }

      const textIds = [
        "case_name", "case_description",
        "core_symmetry", "core_fidelity", "core_boundary_mode", "core_inlet_bc_mode",
        "core_linear_solver", "core_radial_profile", "core_zoom_assemblies",
        "inlet_blockage_spec", "outlet_blockage_spec", "spider_insertion_spec",
        "materials_db_path", "grids_db_path",
      ];
      for (const id of textIds) {
        const el = $(id);
        if (el && d[id] !== undefined && d[id] !== null) el.value = String(d[id]);
      }

      const numIds = [
        "n_rods", "n_z", "pitch_mm", "rod_diameter_mm", "wall_distance_mm", "height_m",
        "k_grid_mid", "pressure_mpa", "mass_flux", "t_inlet_c", "q_rod_kw_m",
        "hot_rod_factor", "radial_peaking_factor", "total_power_kw", "beta_mixing", "max_outer_iter",
        "relax_axial_flow", "relax_crossflow", "relax_pressure", "h_gap",
        "n_fuel_rings", "n_clad_rings", "beus_theta_m", "void_drift_km",
        "core_total_power_mw", "core_total_flow_kg_s", "core_bypass_flow_fraction",
        "lower_nozzle_k", "upper_nozzle_k", "spider_k_seated", "spider_blockage_seated",
      ];
      for (const id of numIds) {
        const el = $(id);
        if (el && d[id] !== undefined && d[id] !== null) el.value = String(d[id]);
      }

      if ($("fuel_porosity")) $("fuel_porosity").value = d.fuel_porosity != null ? String(d.fuel_porosity) : "";
      if ($("guide_tube_diameter_mm")) gtDiameterInput.value = d.guide_tube_diameter_mm != null ? String(d.guide_tube_diameter_mm) : "";

      const selectIds = [
        "boundary_condition", "radial_profile", "axial_profile", "spacer_grid_preset",
        "grid_loss_model", "vane_pattern", "vane_crossflow_mode", "decay_superposition",
        "fluid_source", "void_model", "subcooled_boiling_model", "two_phase_mixing_model",
        "void_drift_model", "chf_model", "fuel_material", "clad_material", "guide_tube_arrangement",
      ];
      for (const id of selectIds) {
        const el = $(id);
        if (el && d[id] !== undefined && d[id] !== null) el.value = String(d[id]);
      }
      if ($("fluid_source") && !appState.coolpropAvailable) $("fluid_source").value = "analytic";
      if ($("two_phase")) $("two_phase").value = d.two_phase ? "true" : "false";
      if ($("subcooled_boiling")) $("subcooled_boiling").checked = Boolean(d.subcooled_boiling);
      if ($("solve_fuel")) $("solve_fuel").checked = Boolean(d.solve_fuel);
      if ($("core_bypass_enabled")) $("core_bypass_enabled").checked = Boolean(d.core_bypass_enabled);
      if (coreHeteroEnabledChk) coreHeteroEnabledChk.checked = Boolean(d.core_heterogeneous_enabled);
      if (coreHeteroTypesArea) coreHeteroTypesArea.value = d.core_assembly_types_yaml || "";
      if (coreHeteroMapArea) coreHeteroMapArea.value = d.core_assembly_type_map_spec || "";

      setGuideTubeSetFromList(d.guide_tube_positions || [], parseInt($("n_rods").value, 10) || 3);

      // Condição Inicial (IC)
      appState.icEnabled = Boolean(d.ic_enabled && d.ic_source);
      appState.icSource = d.ic_source || "";
      appState.icAllowAxialInterpolation = d.ic_allow_axial_interpolation !== false;
      appState.icResetTime = Boolean(d.ic_reset_time);
      if ($("ic_allow_axial_interpolation")) $("ic_allow_axial_interpolation").checked = appState.icAllowAxialInterpolation;
      if ($("ic_reset_time")) $("ic_reset_time").checked = appState.icResetTime;
      updateICPanelUI(null);

      // Transiente
      appState.transientEnabled = Boolean(d.transient_enabled);
      if ($("regime-steady-btn")) $("regime-steady-btn").classList.toggle("active", !appState.transientEnabled);
      if ($("regime-transient-btn")) $("regime-transient-btn").classList.toggle("active", appState.transientEnabled);
      if ($("transient-panel")) $("transient-panel").classList.toggle("hidden", !appState.transientEnabled);

      updateFormVisibility(d.mode === "core" ? "core" : (d.mode === "psbt" ? "psbt_b5" : "bundle"));
      updateHeterogeneousControls();
      updateBoundaryConditionControls();
      updateRadialProfileControls(true);
      updatePyamgWarning();
      renderMaterialAuditCard();
      renderGridAuditCard();
      renderPinMapEditor();
      updateProjectBarUI();
    } finally {
      appState.suppressPatch = false;
    }
  }

  function schedulePatchFromSidebar() {
    if (appState.suppressPatch || !appState.yamlText || !appState.yamlText.trim()) return;
    appState.isDirty = true;
    if (appState.resultStatus === "loaded" || appState.resultStatus === "saved") {
      appState.resultStatus = "stale";
    }
    updateProjectBarUI();
    if (appState.patchTimer) clearTimeout(appState.patchTimer);
    appState.patchTimer = window.setTimeout(patchYamlFromSidebarNow, 260);
  }

  async function patchYamlFromSidebarNow() {
    if (!appState.yamlText || !appState.yamlText.trim()) return;
    let fs;
    try {
      fs = collectFormPayload();
    } catch {
      return;
    }
    try {
      const resp = await fetch("/api/case/patch-form", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ yaml: appState.yamlText, form_state: fs }),
      });
      const data = await resp.json();
      if (data.yaml) {
        appState.yamlText = data.yaml;
        if (yamlEditor && document.activeElement !== yamlEditor) {
          yamlEditor.value = data.yaml;
          updateYamlMetaBadge();
        }
      }
      if (!data.ok && data.error) {
        setYamlDiagState(data.has_banana ? "warn" : "error", "Revisar YAML", data.has_banana ? "diag-banana" : "diag-err", data.error);
      }
    } catch {
      // ignora erro transitório de rede durante digitação
    }
  }

  async function syncSidebarFromYamlEditor() {
    const ytxt = yamlEditor ? yamlEditor.value : appState.yamlText;
    appState.yamlText = ytxt;
    const resp = await fetch("/api/case/parse-yaml", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ yaml: ytxt }),
    });
    const parsed = await resp.json();
    if (parsed.ok) {
      applyFormStateFromParsed(parsed);
      showToast("Sidebar sincronizada com o editor YAML.", "ok");
      setYamlDiagState("ok", `Sincronizado (${parsed.mode}) ✓`, "diag-ok", `[OK] Campos da sidebar atualizados a partir do YAML.`);
    } else {
      setYamlDiagState(parsed.has_banana ? "warn" : "error", "YAML inválido", parsed.has_banana ? "diag-banana" : "diag-err", parsed.error || "Erro ao interpretar YAML.");
    }
    return parsed;
  }

  async function refreshWorkdirResults() {
    try {
      const resp = await fetch("/api/results/list");
      const data = await resp.json();
      appState.resultsInWorkdir = data.results || [];
      renderWelcomePanel();
      if (!$("results-modal").classList.contains("hidden")) {
        renderResultsModalList();
      }
    } catch {
      // silencia
    }
  }

  function renderWelcomePanel() {
    const rList = $("welcome-results-list");
    if (rList) {
      rList.innerHTML = "";
      if (!appState.resultsInWorkdir.length) {
        rList.innerHTML = '<div class="hint-text">Nenhum resultado <code>*_RES</code> encontrado nesta pasta de trabalho ainda.</div>';
      } else {
        for (const r of appState.resultsInWorkdir.slice(0, 12)) {
          const row = document.createElement("div");
          row.className = "welcome-item";
          const kp = r.kpis_preview || {};
          row.innerHTML = `
            <div class="welcome-item-main">
              <div class="welcome-item-title">${escapeHtmlText(r.rel_dir || r.dir_name || r.case_stem)}</div>
              <div class="welcome-item-sub">${escapeHtmlText(r.mode)} · ${r.n_z}×${r.n_ch} · T<sub>out</sub>=${kp.t_out_max_k ?? "—"} K</div>
            </div>
            <div class="welcome-item-btns">
              <button type="button" class="btn-mini" data-act="load">Abrir</button>
              <button type="button" class="btn-mini" data-act="ic">Usar IC</button>
            </div>`;
          row.querySelector('[data-act="load"]').addEventListener("click", () => loadResultFolderIntoGui(r.result_dir));
          row.querySelector('[data-act="ic"]').addEventListener("click", () => applyResultAsIC(r.result_dir));
          rList.appendChild(row);
        }
      }
    }
    const fList = $("welcome-recent-list");
    if (fList) {
      fList.innerHTML = "";
      if (!appState.recentFiles.length) {
        fList.innerHTML = '<div class="hint-text">Nenhum arquivo aberto recentemente.</div>';
      } else {
        for (const fp of appState.recentFiles.slice(0, 12)) {
          const row = document.createElement("div");
          row.className = "welcome-item";
          const fname = String(fp).split(/[\\/]/).pop();
          row.innerHTML = `
            <div class="welcome-item-main">
              <div class="welcome-item-title" title="${escapeHtmlText(fp)}">${escapeHtmlText(fname)}</div>
              <div class="welcome-item-sub">${escapeHtmlText(fp)}</div>
            </div>
            <div class="welcome-item-btns">
              <button type="button" class="btn-mini">Abrir</button>
            </div>`;
          row.querySelector("button").addEventListener("click", () => openCaseFile(fp));
          fList.appendChild(row);
        }
      }
    }
  }

  async function createNewCase(kind = "bundle") {
    if (appState.isDirty && !window.confirm("Há alterações não salvas no caso atual. Deseja descartá-las e criar um novo caso?")) {
      return false;
    }
    const resp = await fetch("/api/case/new", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ kind }),
    });
    const data = await resp.json();
    if (!resp.ok || !data.ok) {
      showError(data.error || "Falha ao criar novo caso.");
      return false;
    }
    appState.yamlText = data.yaml;
    if (yamlEditor) yamlEditor.value = data.yaml;
    updateYamlMetaBadge();
    appState.isDirty = false;
    appState.resultStatus = "none";
    appState.result = null;
    applyWorkspaceState(data.workspace);
    applyFormStateFromParsed(data.parsed);
    setMasterMode(data.parsed && data.parsed.mode === "core" ? "core" : "subchannel");
    resetKpiDisplay();
    emptyState.classList.remove("hidden");
    showToast(`Novo caso criado (${kind}). Salve antes ou clique em Executar.`, "ok");
    return true;
  }

  function applyOpenedCasePayload(data) {
    appState.yamlText = data.yaml || "";
    if (yamlEditor) yamlEditor.value = appState.yamlText;
    updateYamlMetaBadge();
    appState.isDirty = false;
    appState.resultStatus = data.result_status || "none";
    appState.resultsInWorkdir = data.results_in_workdir || appState.resultsInWorkdir;
    applyWorkspaceState(data.workspace);
    if (data.imported_from_browser) {
      appState.activeFilename = data.filename || "caso_importado.yaml";
      appState.activeStem = data.stem || null;
      appState.activeIsExample = Boolean(data.is_example);
    }
    appState.activeResultDir = data.result_dir || appState.activeResultDir;

    if (data.parsed && data.parsed.ok && data.parsed.kind === "simulation") {
      applyFormStateFromParsed(data.parsed);
      const targetMaster = data.parsed.mode === "core" ? "core" : "subchannel";
      setMasterMode(targetMaster);
      if (data.result) {
        appState.result = data.result;
        appState.resultByMaster[targetMaster] = data.result;
        appState.transientFramesCache = {};
        appState.transientRecords = (data.result.transient && data.result.transient.records) || [];
        onSimulationComplete(data.result, { keepConsoleIfActive: false, keepYamlIfActive: false });
        showToast(
          data.result_status === "stale"
            ? `Resultado carregado de ${data.stem}_RES (atenção: input modificado!).`
            : `Resultado carregado automaticamente de ${data.stem}_RES.`,
          data.result_status === "stale" ? "warn" : "ok"
        );
      } else {
        appState.result = null;
        resetKpiDisplay();
        emptyState.classList.remove("hidden");
        const suffix = data.imported_from_browser ? " (importado do navegador — use 'Salvar Como' para gravar no disco)" : "";
        showToast(`Caso aberto: ${data.filename}${data.is_example ? " (EXEMPLO PROTEGIDO)" : ""}${suffix}`, "ok");
      }
      if (appState.icEnabled && appState.icSource) {
        checkInitialConditionNow(appState.icSource);
      }
    } else if (data.parsed && data.parsed.kind !== "simulation") {
      setActiveView("yaml");
      setYamlDiagState("ok", `Banco (${data.parsed.kind})`, "diag-ok", `Arquivo de banco YAML carregado: ${data.filename}.`);
    } else {
      setActiveView("yaml");
      setYamlDiagState("warn", "Revisar YAML", "diag-banana", (data.parsed && data.parsed.error) || "YAML com avisos.");
    }
    updateProjectBarUI();
    renderWelcomePanel();
  }

  async function openCaseFile(filePath) {
    if (!filePath) return;
    const resp = await fetch("/api/case/open", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ path: filePath }),
    });
    const data = await resp.json();
    if (!resp.ok || !data.ok) {
      showError(data.error || "Falha ao abrir arquivo.");
      return;
    }
    applyOpenedCasePayload(data);
  }

  async function openCaseFromBrowserFile(file) {
    if (!file) return;
    const text = await file.text();
    const resp = await fetch("/api/case/open-content", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ filename: file.name, yaml: text }),
    });
    const data = await resp.json();
    if (!resp.ok || !data.ok) {
      showError(data.error || "Falha ao importar arquivo pelo navegador.");
      return;
    }
    applyOpenedCasePayload(data);
  }

  async function saveActiveCase() {
    if (appState.patchTimer) {
      clearTimeout(appState.patchTimer);
      appState.patchTimer = null;
      await patchYamlFromSidebarNow();
    }
    const ytxt = yamlEditor && appState.activeView === "yaml" ? yamlEditor.value : appState.yamlText;
    appState.yamlText = ytxt;
    if (!ytxt.trim()) {
      showToast("Nenhum caso aberto para salvar.", "warn");
      return;
    }
    const resp = await fetch("/api/case/save", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ yaml: ytxt }),
    });
    const data = await resp.json();
    if (data.ok) {
      appState.isDirty = false;
      appState.resultStatus = data.result_status || appState.resultStatus;
      applyWorkspaceState(data.workspace);
      showToast(`Salvo em ${data.filename}.`, "ok");
      return;
    }
    if (data.requires_save_as) {
      showToast(data.reason || "Use 'Salvar Como' para gravar uma cópia editável.", "warn");
      await saveActiveCaseAs();
    } else {
      showError(data.error || data.reason || "Falha ao salvar.");
    }
  }

  async function saveActiveCaseAs() {
    if (appState.patchTimer) {
      clearTimeout(appState.patchTimer);
      appState.patchTimer = null;
      await patchYamlFromSidebarNow();
    }
    const ytxt = yamlEditor && appState.activeView === "yaml" ? yamlEditor.value : appState.yamlText;
    appState.yamlText = ytxt;
    const defName = appState.activeStem
      ? `${appState.activeStem}_copia.yaml`
      : `${($("case_name") && $("case_name").value.trim()) || "novo_caso"}.yaml`;
    const picked = await pickPathWithDialogOrFallback({
      kind: "save_file",
      filter: "yaml",
      initial_dir: appState.workdir,
      initial_file: defName,
      title: "Salvar Caso PySubchannel Como...",
      allowKeepExample: true,
    });
    if (!picked || !picked.path) return;
    const resp = await fetch("/api/case/save-as", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        yaml: ytxt,
        path: picked.path,
        keep_as_example: Boolean(picked.keep_as_example),
      }),
    });
    const data = await resp.json();
    if (!data.ok) {
      showToast(data.reason || data.error || "Não foi possível salvar neste destino.", "err");
      return;
    }
    appState.yamlText = data.yaml;
    if (yamlEditor) yamlEditor.value = data.yaml;
    updateYamlMetaBadge();
    appState.isDirty = false;
    appState.resultStatus = data.result_status || "none";
    appState.resultsInWorkdir = data.results_in_workdir || appState.resultsInWorkdir;
    applyWorkspaceState(data.workspace);
    if (data.result) {
      appState.result = data.result;
      onSimulationComplete(data.result, { keepConsoleIfActive: false, keepYamlIfActive: true });
    }
    showToast(`Nova versão salva: ${data.filename}.`, "ok");
    renderWelcomePanel();
  }

  async function chooseWorkdir() {
    const picked = await pickPathWithDialogOrFallback({
      kind: "select_dir",
      filter: "dirs",
      initial_dir: appState.workdir,
      title: "Escolher Pasta de Trabalho (NOME_RES)",
    });
    if (!picked || !picked.path) return;
    const resp = await fetch("/api/workspace/workdir", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ path: picked.path }),
    });
    const data = await resp.json();
    if (!resp.ok) {
      showError(data.error || "Falha ao alterar pasta de trabalho.");
      return;
    }
    applyWorkspaceState(data.workspace);
    appState.resultsInWorkdir = data.results_in_workdir || [];
    renderWelcomePanel();
    showToast(`Pasta de trabalho ativa: ${appState.workdir}`, "ok");
  }

  async function loadResultFolderIntoGui(resDir) {
    const resp = await fetch("/api/results/load", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ result_dir: resDir }),
    });
    const data = await resp.json();
    if (!resp.ok || !data.ok) {
      showError(data.error || "Falha ao carregar resultado.");
      return;
    }
    if (!data.result) {
      showError("A pasta selecionada não contém dados de visualização carregáveis.");
      return;
    }
    if (data.yaml) {
      appState.yamlText = data.yaml;
      if (yamlEditor) yamlEditor.value = data.yaml;
      updateYamlMetaBadge();
    }
    const targetMaster =
      (data.parsed && data.parsed.mode === "core") || (data.result.meta && data.result.meta.mode === "core")
        ? "core"
        : "subchannel";
    if (data.parsed && data.parsed.ok) {
      applyFormStateFromParsed(data.parsed);
    }
    appState.activeResultDir = data.result_dir;
    appState.resultStatus = "loaded";
    appState.isDirty = false;
    appState.result = data.result;
    appState.resultByMaster[targetMaster] = data.result;
    appState.transientFramesCache = {};
    appState.transientRecords = (data.result.transient && data.result.transient.records) || [];
    setMasterMode(targetMaster);
    onSimulationComplete(data.result, { keepConsoleIfActive: false, keepYamlIfActive: false });
    $("results-modal").classList.add("hidden");
    updateProjectBarUI();
    showToast(`Resultado carregado de ${String(data.result_dir || resDir).split(/[\\/]/).pop()}.`, "ok");
  }

  async function pickAndLoadExternalResult() {
    const picked = await pickPathWithDialogOrFallback({
      kind: "select_dir",
      filter: "dirs",
      initial_dir: appState.workdir,
      title: "Abrir Pasta de Resultado (*_RES)",
    });
    if (picked && picked.path) {
      await loadResultFolderIntoGui(picked.path);
    }
  }

  async function applyResultAsIC(sourcePath) {
    appState.icEnabled = true;
    appState.icSource = sourcePath;
    $("results-modal").classList.add("hidden");
    updateICPanelUI(null);
    schedulePatchFromSidebar();
    await patchYamlFromSidebarNow();
    await checkInitialConditionNow(sourcePath);
    showToast(`Condição inicial definida: ${String(sourcePath).split(/[\\/]/).pop()}`, "ok");
  }

  async function checkInitialConditionNow(sourcePath) {
    if (!sourcePath || !appState.yamlText) return;
    try {
      const resp = await fetch("/api/results/check-ic", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ source: sourcePath, yaml: appState.yamlText }),
      });
      const info = await resp.json();
      updateICPanelUI(info);
    } catch {
      updateICPanelUI(null);
    }
  }

  // ---- Modal de Exemplos por Tema ----
  function openExamplesModal() {
    renderExamplesModal();
    $("examples-modal").classList.remove("hidden");
  }

  function renderExamplesModal() {
    const tabs = $("examples-theme-tabs");
    const list = $("examples-cards-list");
    const q = ($("examples-search-input") ? $("examples-search-input").value : "").trim().toLowerCase();
    if (!tabs || !list) return;

    tabs.innerHTML = "";
    const mkTab = (key, label) => {
      const b = document.createElement("button");
      b.type = "button";
      b.className = `ex-theme-btn ${appState.selectedExampleTheme === key ? "active" : ""}`.trim();
      b.textContent = label;
      b.addEventListener("click", () => {
        appState.selectedExampleTheme = key;
        renderExamplesModal();
      });
      tabs.appendChild(b);
    };
    mkTab("all", "Todos os temas");
    for (const grp of appState.examplesByTheme) {
      mkTab(grp.theme, `${grp.label} (${grp.items.length})`);
    }

    list.innerHTML = "";
    for (const grp of appState.examplesByTheme) {
      if (appState.selectedExampleTheme !== "all" && grp.theme !== appState.selectedExampleTheme) continue;
      for (const item of grp.items) {
        const hay = `${item.name} ${item.id} ${item.description} ${grp.label}`.toLowerCase();
        if (q && !hay.includes(q)) continue;
        const card = document.createElement("div");
        card.className = "ex-card";
        card.innerHTML = `
          <div>
            <div class="ex-card-title">${escapeHtmlText(item.name)}</div>
            <div class="ex-card-path">${escapeHtmlText(item.rel_path)}</div>
          </div>
          <div class="ex-card-desc">${escapeHtmlText(item.description)}</div>
          <div class="ex-card-foot">
            <span class="mono-badge">${escapeHtmlText(item.mode)}${item.is_transient ? " · transiente" : ""}</span>
            <button type="button" class="btn-mini">Abrir</button>
          </div>`;
        card.querySelector("button").addEventListener("click", async () => {
          $("examples-modal").classList.add("hidden");
          await openCaseFile(item.path);
        });
        list.appendChild(card);
      }
    }
    if (!list.children.length) {
      list.innerHTML = '<div class="hint-text">Nenhum exemplo encontrado para o filtro atual.</div>';
    }
  }

  // ---- Modal de Resultados & IC ----
  function openResultsModal() {
    if ($("results-modal-workdir")) $("results-modal-workdir").textContent = appState.workdir;
    renderResultsModalList();
    $("results-modal").classList.remove("hidden");
  }

  function renderResultsModalList() {
    const list = $("results-modal-list");
    if (!list) return;
    list.innerHTML = "";
    if (!appState.resultsInWorkdir.length) {
      list.innerHTML = '<div class="hint-text">Nenhuma pasta <code>*_RES</code> encontrada na pasta de trabalho ativa.</div>';
      return;
    }
    for (const r of appState.resultsInWorkdir) {
      const kp = r.kpis_preview || {};
      const fMap = r.files || {};
      const fKeys = Object.keys(fMap);
      const hasVtk = fKeys.some((k) => k.startsWith("vtk_") || String(fMap[k]).endsWith(".vtm") || String(fMap[k]).endsWith(".vtu"));
      const hasCoup = fKeys.some((k) => k.includes("coupling"));
      const badges = [
        hasVtk ? '<span class="mono-badge">VTK</span>' : "",
        hasCoup ? '<span class="mono-badge">Coupling</span>' : "",
      ].filter(Boolean).join(" ");
      const row = document.createElement("div");
      row.className = "res-row-card";
      row.innerHTML = `
        <div>
          <div class="res-row-title">${escapeHtmlText(r.rel_dir || r.dir_name)} ${badges}</div>
          <div class="res-row-meta">
            Modo: <strong>${escapeHtmlText(r.mode)}</strong>${r.is_transient ? " (transiente)" : ""} ·
            Malha: ${r.n_z}×${r.n_ch} (gaps=${r.n_gap}) ·
            T<sub>out</sub>=${kp.t_out_max_k ?? "—"} K · α=${kp.alpha_max ?? "—"} ·
            DNBR=${kp.min_dnbr ?? "—"} · ${r.converged ? "Convergido" : "Não convergido"}
          </div>
        </div>
        <div class="res-row-actions">
          <button type="button" class="btn-secondary" data-act="load">Carregar Resultado</button>
          <button type="button" class="btn-mini" data-act="ic">Usar como IC</button>
        </div>`;
      row.querySelector('[data-act="load"]').addEventListener("click", () => loadResultFolderIntoGui(r.result_dir));
      row.querySelector('[data-act="ic"]').addEventListener("click", () => applyResultAsIC(r.result_dir));
      list.appendChild(row);
    }
  }

  // ---- Navegador Web Leve (/api/fs/list) + Upload Nativo do Navegador ----
  async function pickPathWithDialogOrFallback(opts) {
    return openWebFsModal(opts);
  }

  function openWebFsModal({ kind, filter = "yaml", initial_dir = null, initial_file = null, title = null, allowKeepExample = false }) {
    const modal = $("fs-browser-modal");
    $("fs-modal-title").textContent = title || "Selecionar";
    $("fs-save-row").classList.toggle("hidden", kind !== "save_file");
    $("fs-keep-example-wrap").classList.toggle("hidden", !allowKeepExample);
    $("fs-keep-example-chk").checked = false;
    $("fs-filename-input").value = initial_file || "novo_caso.yaml";
    if ($("fs-browser-upload-btn")) $("fs-browser-upload-btn").classList.toggle("hidden", kind !== "open_file");
    if ($("fs-mkdir-btn")) $("fs-mkdir-btn").classList.toggle("hidden", !(kind === "select_dir" || kind === "save_file"));
    if ($("fs-filter-input")) $("fs-filter-input").value = "";

    appState.fsModalState = {
      currentDir: initial_dir || appState.workdir,
      parentDir: null,
      filter: kind === "select_dir" ? "dirs" : filter,
      mode: kind,
      selectedPath: null,
      dirs: [],
      files: [],
      error: null,
    };
    modal.classList.remove("hidden");
    loadWebFsDirectory(appState.fsModalState.currentDir);
    if (kind === "save_file" && $("fs-filename-input")) {
      $("fs-filename-input").focus();
    } else if ($("fs-filter-input")) {
      $("fs-filter-input").focus();
    }

    return new Promise((resolve) => {
      appState.fsModalResolve = resolve;
    });
  }

  function renderWebFsItems() {
    const st = appState.fsModalState;
    const box = $("fs-list");
    if (!box) return;
    box.innerHTML = "";
    const term = ($("fs-filter-input") ? $("fs-filter-input").value : "").trim().toLowerCase();

    if (st.error) {
      const errEl = document.createElement("div");
      errEl.className = "fs-empty-msg";
      errEl.textContent = st.error;
      box.appendChild(errEl);
      return;
    }

    const dirs = (st.dirs || []).filter((d) => !term || d.name.toLowerCase().includes(term));
    const files = (st.files || []).filter((f) => !term || f.name.toLowerCase().includes(term));

    if (!dirs.length && !files.length) {
      const emptyEl = document.createElement("div");
      emptyEl.className = "fs-empty-msg";
      emptyEl.textContent = term ? "Nenhum item corresponde ao filtro." : "Pasta vazia.";
      box.appendChild(emptyEl);
      return;
    }

    for (const d of dirs) {
      const el = document.createElement("div");
      el.className = "fs-item";
      if (st.selectedPath === d.path) el.classList.add("selected");
      el.innerHTML = `<span>${d.is_result_dir ? "📊" : "📁"} ${escapeHtmlText(d.name)}</span>${d.is_result_dir ? '<span class="mono-badge">RES</span>' : ""}`;
      el.addEventListener("click", () => {
        box.querySelectorAll(".fs-item.selected").forEach((x) => x.classList.remove("selected"));
        el.classList.add("selected");
        st.selectedPath = d.path;
      });
      el.addEventListener("dblclick", () => loadWebFsDirectory(d.path));
      box.appendChild(el);
    }
    for (const f of files) {
      const el = document.createElement("div");
      el.className = "fs-item";
      if (st.selectedPath === f.path) el.classList.add("selected");
      el.innerHTML = `<span>📄 ${escapeHtmlText(f.name)}</span><span class="hint-text">${Math.max(1, Math.round(f.size_bytes / 1024))} KB</span>`;
      el.addEventListener("click", () => {
        box.querySelectorAll(".fs-item.selected").forEach((x) => x.classList.remove("selected"));
        el.classList.add("selected");
        st.selectedPath = f.path;
        if (st.mode === "save_file") $("fs-filename-input").value = f.name;
      });
      el.addEventListener("dblclick", () => {
        if (st.mode === "open_file") {
          finishWebFsModal({ path: f.path, keep_as_example: false });
        }
      });
      box.appendChild(el);
    }
  }

  async function loadWebFsDirectory(dirPath) {
    const st = appState.fsModalState;
    const resp = await fetch(`/api/fs/list?path=${encodeURIComponent(dirPath || "")}&filter=${encodeURIComponent(st.filter)}`);
    const data = await resp.json();
    st.currentDir = data.current_dir || dirPath;
    st.parentDir = data.parent_dir || null;
    st.selectedPath = null;
    st.dirs = data.dirs || [];
    st.files = data.files || [];
    st.error = data.error || null;
    $("fs-path-input").value = st.currentDir;

    const scBox = $("fs-shortcuts");
    if (scBox) {
      scBox.innerHTML = "";
      for (const sc of data.shortcuts || []) {
        const b = document.createElement("button");
        b.type = "button";
        b.className = "fs-shortcut-btn";
        b.textContent = sc.label;
        b.title = sc.path;
        b.addEventListener("click", () => loadWebFsDirectory(sc.path));
        scBox.appendChild(b);
      }
    }

    const drvSel = $("fs-drives-sel");
    if (data.drives && data.drives.length) {
      drvSel.classList.remove("hidden");
      drvSel.innerHTML = "";
      for (const drv of data.drives) {
        const opt = document.createElement("option");
        opt.value = drv;
        opt.textContent = drv;
        if (st.currentDir && st.currentDir.toUpperCase().startsWith(drv.toUpperCase())) opt.selected = true;
        drvSel.appendChild(opt);
      }
    } else {
      drvSel.classList.add("hidden");
    }

    renderWebFsItems();
  }

  function finishWebFsModal(result) {
    $("fs-browser-modal").classList.add("hidden");
    const fn = appState.fsModalResolve;
    appState.fsModalResolve = null;
    if (fn) fn(result);
  }

  function bindProjectEventsV053() {
    // Fechar modais
    document.querySelectorAll("[data-close-modal]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const id = btn.dataset.closeModal;
        if (id && $(id)) $(id).classList.add("hidden");
      });
    });

    // Menu Novo ▾
    const newBtn = $("btn-new-case");
    const newMenu = $("new-case-menu");
    if (newBtn && newMenu) {
      newBtn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        newMenu.classList.toggle("hidden");
      });
      newMenu.querySelectorAll("[data-new-kind]").forEach((item) => {
        item.addEventListener("click", () => {
          newMenu.classList.add("hidden");
          createNewCase(item.dataset.newKind);
        });
      });
      document.addEventListener("click", () => newMenu.classList.add("hidden"));
    }

    // Botões barra superior & tela inicial
    if ($("workdir-btn")) $("workdir-btn").addEventListener("click", chooseWorkdir);
    if ($("welcome-workdir-btn")) $("welcome-workdir-btn").addEventListener("click", chooseWorkdir);
    const doOpen = async () => {
      const picked = await pickPathWithDialogOrFallback({ kind: "open_file", filter: "yaml", initial_dir: appState.workdir, title: "Abrir Caso YAML" });
      if (picked && picked.path) await openCaseFile(picked.path);
    };
    if ($("btn-open-case")) $("btn-open-case").addEventListener("click", doOpen);
    if ($("welcome-open-btn")) $("welcome-open-btn").addEventListener("click", doOpen);
    if ($("welcome-open-result-btn")) $("welcome-open-result-btn").addEventListener("click", pickAndLoadExternalResult);
    if ($("yaml-open-btn")) $("yaml-open-btn").addEventListener("click", doOpen);
    if ($("btn-browse-examples")) $("btn-browse-examples").addEventListener("click", openExamplesModal);
    if ($("welcome-examples-btn")) $("welcome-examples-btn").addEventListener("click", openExamplesModal);
    if ($("yaml-examples-btn")) $("yaml-examples-btn").addEventListener("click", openExamplesModal);
    if ($("welcome-new-btn")) $("welcome-new-btn").addEventListener("click", () => createNewCase("bundle"));
    if ($("btn-save-case")) $("btn-save-case").addEventListener("click", saveActiveCase);
    if ($("yaml-save-btn")) $("yaml-save-btn").addEventListener("click", saveActiveCase);
    if ($("btn-save-as-case")) $("btn-save-as-case").addEventListener("click", saveActiveCaseAs);
    if ($("yaml-save-as-btn")) $("yaml-save-as-btn").addEventListener("click", saveActiveCaseAs);
    if ($("yaml-sync-btn")) $("yaml-sync-btn").addEventListener("click", syncSidebarFromYamlEditor);
    if ($("btn-results-drawer")) $("btn-results-drawer").addEventListener("click", openResultsModal);
    if ($("results-refresh-btn")) $("results-refresh-btn").addEventListener("click", refreshWorkdirResults);
    if ($("results-open-external-btn")) {
      $("results-open-external-btn").addEventListener("click", pickAndLoadExternalResult);
    }
    if ($("results-pick-external-btn")) {
      $("results-pick-external-btn").addEventListener("click", async () => {
        const picked = await pickPathWithDialogOrFallback({ kind: "select_dir", filter: "dirs", initial_dir: appState.workdir, title: "Selecionar Pasta *_RES" });
        if (picked && picked.path) await applyResultAsIC(picked.path);
      });
    }
    if ($("btn-ic-pick")) {
      $("btn-ic-pick").addEventListener("click", openResultsModal);
    }
    if ($("btn-ic-clear")) {
      $("btn-ic-clear").addEventListener("click", () => {
        appState.icEnabled = false;
        appState.icSource = "";
        updateICPanelUI(null);
        schedulePatchFromSidebar();
      });
    }
    if ($("ic_allow_axial_interpolation")) {
      $("ic_allow_axial_interpolation").addEventListener("change", () => {
        appState.icAllowAxialInterpolation = $("ic_allow_axial_interpolation").checked;
        schedulePatchFromSidebar();
      });
    }
    if ($("ic_reset_time")) {
      $("ic_reset_time").addEventListener("change", () => {
        appState.icResetTime = $("ic_reset_time").checked;
        schedulePatchFromSidebar();
      });
    }
    if ($("unmapped-open-yaml-btn")) {
      $("unmapped-open-yaml-btn").addEventListener("click", () => setActiveView("yaml"));
    }
    if ($("examples-search-input")) {
      $("examples-search-input").addEventListener("input", renderExamplesModal);
    }

    // Navegador de arquivos web leve (/api/fs/list, /api/fs/mkdir) + Upload nativo do navegador
    if ($("fs-cancel-x")) $("fs-cancel-x").addEventListener("click", () => finishWebFsModal(null));
    if ($("fs-cancel-btn")) $("fs-cancel-btn").addEventListener("click", () => finishWebFsModal(null));
    if ($("fs-up-btn")) $("fs-up-btn").addEventListener("click", () => {
      if (appState.fsModalState.parentDir) loadWebFsDirectory(appState.fsModalState.parentDir);
    });
    if ($("fs-go-btn")) $("fs-go-btn").addEventListener("click", () => loadWebFsDirectory($("fs-path-input").value));
    if ($("fs-path-input")) {
      $("fs-path-input").addEventListener("keydown", (ev) => {
        if (ev.key === "Enter") {
          ev.preventDefault();
          loadWebFsDirectory($("fs-path-input").value);
        }
      });
    }
    if ($("fs-filename-input")) {
      $("fs-filename-input").addEventListener("keydown", (ev) => {
        if (ev.key === "Enter") {
          ev.preventDefault();
          if ($("fs-confirm-btn")) $("fs-confirm-btn").click();
        }
      });
    }
    if ($("fs-filter-input")) {
      $("fs-filter-input").addEventListener("input", renderWebFsItems);
    }
    if ($("fs-mkdir-btn")) {
      $("fs-mkdir-btn").addEventListener("click", async () => {
        const st = appState.fsModalState;
        const name = window.prompt("Nome da nova pasta:");
        if (!name || !name.trim()) return;
        const resp = await fetch("/api/fs/mkdir", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ parent: st.currentDir, name: name.trim(), filter: st.filter }),
        });
        const data = await resp.json();
        if (!resp.ok || !data.ok) {
          showToast(data.error || "Não foi possível criar a pasta.", "err");
          return;
        }
        await loadWebFsDirectory(data.path);
        showToast(`Pasta criada: ${name.trim()}`, "ok");
      });
    }
    if ($("fs-browser-upload-btn") && $("browser-case-file-input")) {
      $("fs-browser-upload-btn").addEventListener("click", () => {
        $("browser-case-file-input").value = "";
        $("browser-case-file-input").click();
      });
      $("browser-case-file-input").addEventListener("change", async (ev) => {
        const file = ev.target.files && ev.target.files[0];
        if (!file) return;
        finishWebFsModal(null);
        await openCaseFromBrowserFile(file);
      });
    }
    document.addEventListener("keydown", (ev) => {
      if (ev.key === "Escape" && $("fs-browser-modal") && !$("fs-browser-modal").classList.contains("hidden")) {
        finishWebFsModal(null);
      }
    });
    if ($("fs-drives-sel")) $("fs-drives-sel").addEventListener("change", () => loadWebFsDirectory($("fs-drives-sel").value));
    if ($("fs-confirm-btn")) $("fs-confirm-btn").addEventListener("click", () => {
      const st = appState.fsModalState;
      if (st.mode === "save_file") {
        const fname = ($("fs-filename-input").value || "novo_caso.yaml").trim();
        const sep = st.currentDir.includes("\\") ? "\\" : "/";
        const full = st.currentDir.endsWith(sep) ? `${st.currentDir}${fname}` : `${st.currentDir}${sep}${fname}`;
        finishWebFsModal({ path: full, keep_as_example: Boolean($("fs-keep-example-chk").checked) });
      } else if (st.mode === "select_dir") {
        finishWebFsModal({ path: st.selectedPath || st.currentDir, keep_as_example: false });
      } else {
        finishWebFsModal(st.selectedPath ? { path: st.selectedPath, keep_as_example: false } : null);
      }
    });

    // Drag-and-drop global de arquivos .yaml/.yml/.json
    let dragDepth = 0;
    const dropOverlay = $("drop-overlay");
    const isFileDrag = (ev) => Boolean(ev.dataTransfer && Array.from(ev.dataTransfer.types || []).includes("Files"));
    window.addEventListener("dragenter", (ev) => {
      if (!isFileDrag(ev)) return;
      ev.preventDefault();
      dragDepth += 1;
      if (dropOverlay) dropOverlay.classList.remove("hidden");
    });
    window.addEventListener("dragover", (ev) => {
      if (!isFileDrag(ev)) return;
      ev.preventDefault();
    });
    window.addEventListener("dragleave", (ev) => {
      if (!isFileDrag(ev)) return;
      dragDepth = Math.max(0, dragDepth - 1);
      if (dragDepth === 0 && dropOverlay) dropOverlay.classList.add("hidden");
    });
    window.addEventListener("drop", async (ev) => {
      if (!isFileDrag(ev)) return;
      ev.preventDefault();
      dragDepth = 0;
      if (dropOverlay) dropOverlay.classList.add("hidden");
      const file = ev.dataTransfer && ev.dataTransfer.files && ev.dataTransfer.files[0];
      if (!file) return;
      const lower = file.name.toLowerCase();
      if (!lower.endsWith(".yaml") && !lower.endsWith(".yml") && !lower.endsWith(".json")) {
        showToast("Solte um arquivo .yaml, .yml ou .json.", "warn");
        return;
      }
      await openCaseFromBrowserFile(file);
    });

    // Sincronização automática sidebar -> YAML
    if (form) {
      form.addEventListener("change", (ev) => {
        if (ev.target && ev.target.closest("#ic-panel")) return;
        schedulePatchFromSidebar();
      });
    }
    if (yamlEditor) {
      yamlEditor.addEventListener("input", () => {
        appState.yamlText = yamlEditor.value;
        appState.isDirty = true;
        if (appState.resultStatus === "loaded" || appState.resultStatus === "saved") {
          appState.resultStatus = "stale";
        }
        updateProjectBarUI();
      });
    }

    // Atalhos clássicos de teclado (Ctrl+O, Ctrl+S, Ctrl+Shift+S)
    window.addEventListener("keydown", (ev) => {
      if (!(ev.ctrlKey || ev.metaKey)) return;
      const k = ev.key.toLowerCase();
      if (k === "o") {
        ev.preventDefault();
        doOpen();
      } else if (k === "s" && ev.shiftKey) {
        ev.preventDefault();
        saveActiveCaseAs();
      } else if (k === "s") {
        ev.preventDefault();
        saveActiveCase();
      }
    });

    // Alerta antes de fechar com alterações não salvas
    window.addEventListener("beforeunload", (ev) => {
      if (appState.isDirty) {
        ev.preventDefault();
        ev.returnValue = "";
      }
    });
  }

  init();
})();
