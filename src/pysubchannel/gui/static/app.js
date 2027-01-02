(() => {
  "use strict";

  // ==================== VARIABLE METADATA ====================
  const MAP_FIELDS = [
    { key: "temperature_K", label: "Coolant Temperature", unit: "K", digits: 2 },
    { key: "void_fraction", label: "Void Fraction (α)", unit: "-", digits: 4 },
    { key: "quality_flow", label: "Flow Quality (x)", unit: "-", digits: 4 },
    { key: "quality_eq", label: "Equilibrium Quality (x_eq)", unit: "-", digits: 4 },
    { key: "mass_flux_kg_m2s", label: "Mass Flux (G)", unit: "kg/(m²·s)", digits: 1 },
    { key: "axial_velocity_m_s", label: "Axial Velocity (u)", unit: "m/s", digits: 3 },
    { key: "pressure_MPa", label: "Pressure", unit: "MPa", digits: 4 },
    { key: "pressure_drop_kPa", label: "Total Pressure Drop (cum. ΔP)", unit: "kPa", digits: 3 },
    { key: "pressure_drop_local_kPa", label: "Local Pressure Drop (ΔP_n)", unit: "kPa", digits: 3 },
    { key: "loss_coeff_cum", label: "Cum. Loss Coeff. (K_cum)", unit: "-", digits: 3 },
    { key: "loss_coeff_local", label: "Local Loss Coeff. (K_n)", unit: "-", digits: 3 },
    { key: "k_grid_eff", label: "Effective Grid Loss Coeff. (K_grid)", unit: "-", digits: 3 },
    { key: "enthalpy_kJ_kg", label: "Enthalpy (h)", unit: "kJ/kg", digits: 2 },
    { key: "density_kg_m3", label: "Density (ρ)", unit: "kg/m³", digits: 2 },
    { key: "linear_power_kW_m", label: "Linear Power", unit: "kW/m", digits: 2 },
    { key: "f_delta_h", label: "Hot Channel Factor (F_ΔH)", unit: "-", digits: 3 },
    { key: "f_q", label: "Heat Flux Peaking Factor (F_Q)", unit: "-", digits: 3 },
    { key: "htc_grid_mult", label: "Grid HTC Factor (YHL Nu/Nu₀)", unit: "-", digits: 3 },
    { key: "f_chf_grid", label: "Grid CHF Factor (Tong F_s)", unit: "-", digits: 3 },
    { key: "dnbr", label: "DNBR (W-3)", unit: "-", digits: 3 },
    { key: "t_clad_outer_K", label: "Cladding Outer T", unit: "K", digits: 2, fuelOnly: true },
    { key: "t_fuel_doppler_K", label: "Fuel Doppler T (Rowlands)", unit: "K", digits: 1, fuelOnly: true },
  ];

  const AXIAL_FIELDS = [
    { key: "temperature_K", label: "Coolant Temperature [K]", unit: "K", source: "node", digits: 2 },
    { key: "void_fraction", label: "Void Fraction α [-]", unit: "-", source: "node", digits: 4 },
    { key: "quality_flow", label: "Flow Quality x [-]", unit: "-", source: "node", digits: 4 },
    { key: "quality_eq", label: "Equilibrium Quality x_eq [-]", unit: "-", source: "node", digits: 4 },
    { key: "pressure_MPa", label: "Pressure [MPa]", unit: "MPa", source: "node", digits: 4 },
    { key: "pressure_drop_kPa", label: "Total Pressure Drop ΔP(z) [kPa]", unit: "kPa", source: "node", digits: 3 },
    { key: "pressure_drop_friction_kPa", label: "Irreversible Pressure Loss (Friction + Grids) [kPa]", unit: "kPa", source: "node", digits: 3 },
    { key: "pressure_drop_local_kPa", label: "Local Volume Pressure Drop ΔP_n [kPa]", unit: "kPa", source: "cell", digits: 3 },
    { key: "loss_coeff_cum", label: "Cumulative Loss Coeff. K_cum(z) [-]", unit: "-", source: "node", digits: 3 },
    { key: "loss_coeff_local", label: "Local Loss Coeff. K_n (Friction + Grid) [-]", unit: "-", source: "cell", digits: 3 },
    { key: "k_grid_eff", label: "Effective Local Grid Loss Coeff. K_grid,eff [-]", unit: "-", source: "cell", digits: 3 },
    { key: "enthalpy_kJ_kg", label: "Enthalpy [kJ/kg]", unit: "kJ/kg", source: "node", digits: 1 },
    { key: "mass_flux_kg_m2s", label: "Mass Flux G [kg/(m²·s)]", unit: "kg/(m²·s)", source: "node", digits: 1 },
    { key: "axial_velocity_m_s", label: "Axial Velocity u(z) [m/s]", unit: "m/s", source: "node", digits: 3 },
    { key: "density_kg_m3", label: "Density ρ [kg/m³]", unit: "kg/m³", source: "node", digits: 2 },
    { key: "f_delta_h", label: "Hot Channel Factor F_ΔH(z) [-]", unit: "-", source: "node", digits: 3 },
    { key: "f_q", label: "Heat Flux Peaking Factor F_Q(z) [-]", unit: "-", source: "cell", digits: 3 },
    { key: "htc_grid_mult", label: "Grid HTC Factor (YHL) [-]", unit: "-", source: "cell", digits: 3 },
    { key: "f_chf_grid", label: "Grid CHF Factor (Tong F_s) [-]", unit: "-", source: "cell", digits: 3 },
    { key: "dnbr", label: "DNBR (Westinghouse W-3) [-]", unit: "-", source: "cell", digits: 3 },
    { key: "fuel_rod_axial", label: "Hot Rod (Centerline / Doppler / Surf. / Clad) [K]", unit: "K", source: "fuel", digits: 1, fuelOnly: true },
  ];

  // ==================== SCIENTIFIC COLORMAPS ====================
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

  // ==================== APPLICATION STATE ====================
  const appState = {
    presets: [],
    guideTubeArrangements: [],
    spacerGridPresets: [],
    gridPresetsDirs: { builtin: "", user: "" },
    sg: {
      nGrids: 0,
      spacingMode: "uniform",
      bottomEndDist: null,
      topEndDist: null,
      definitionMode: "uniform",
      selectedIdx: 0,
      items: [],
    },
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
    controlRodSet: new Set(),
    pinMapHover: null,
    coolpropAvailable: false,
    pyamgAvailable: false,
    featureFlags: {
      enable_extended_coupling: false,
      enable_experimental_coolants: false,
    },
    availableCoolants: [],
    workflowPresets: {
      assemblies: [],
      full_cores: [],
      couplings: [],
    },
    guiLogPath: "",
    workflow: {
      workedTabs: { subchannel: false, core: false, coupling: false },
      lastWorkedTab: null,
      activeAssemblyName: null,
      activeAssemblyPreset: null,
      activeAssemblyCoolant: "light_water",
      activeCoreName: null,
      activeCorePreset: null,
      activeCouplingName: null,
      activeCouplingPreset: null,
      coreMultiAssemblies: [],
      coreCompatValid: true,
      coreCompatError: "",
      cpFuelZones: [
        {
          name: "UO2_Standard",
          enrichment_wt: 3.1,
          components: [{ material: "UO2", fraction_pct: 100.0 }],
        },
      ],
      cpFuelValid: true,
      cpFuelError: "",
    },
    masterMode: "subchannel", // "subchannel" | "core" | "coupling" | "dakota" | "grids"
    lastPresetByMaster: { subchannel: null, core: null },
    resultByMaster: { subchannel: null, core: null },
    hasOpenmcConfig: false,
    omcPinEnrichmentMatrix: null,
    omcCoreMaskGrid: null,
    omcCoreEnrichmentMatrix: null,
    omcJobId: null,
    omcEventSource: null,
    omcLiveHistory: [],
    omcPreparedPreviews: {},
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
    coreDataTableScope: "core", // "core" | "assembly"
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
    // Unified state v0.5.3 (File / Working Directory / NAME_RES / IC)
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
    { r: 59, g: 130, b: 246, css: "#3b82f6" },  // 0: default (blue)
    { r: 16, g: 185, b: 129, css: "#10b981" },  // 1: emerald
    { r: 245, g: 158, b: 11, css: "#f59e0b" },  // 2: amber
    { r: 239, g: 68, b: 68, css: "#ef4444" },   // 3: red (anomalous)
    { r: 139, g: 92, b: 246, css: "#8b5cf6" },  // 4: violet
    { r: 6, g: 182, b: 212, css: "#06b6d4" },   // 5: cyan
    { r: 236, g: 72, b: 153, css: "#ec4899" },  // 6: pink
    { r: 132, g: 204, b: 22, css: "#84cc16" },  // 7: lime
  ];

  // ==================== DOM REFERENCES ====================
  const $ = (id) => document.getElementById(id);

  const appShell = document.querySelector(".app-shell");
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
  const sidebarDakotaPanel = $("sidebar-dakota-panel");
  const sidebarGridsPanel = $("sidebar-grids-panel");
  const sidebarHeaderTitle = $("sidebar-header-title");
  const sidebarHeaderSubtitle = $("sidebar-header-subtitle");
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

  // ==================== INITIALIZATION (v0.5.3 — NO AUTO-RUN) ====================
  async function init() {
    try {
      const resp = await fetch("/api/bootstrap");
      const data = await resp.json();
      appState.databases = data.databases || null;
      appState.defaultHeteroTypesYaml = data.default_heterogeneous_types_yaml || "";
      appState.defaultHeteroMapSpec = data.default_heterogeneous_map_spec || "";
      appState.guideTubeArrangements = data.guide_tube_arrangements || [];
      appState.spacerGridPresets = data.spacer_grid_presets || [];
      appState.gridPresetsDirs = data.grid_presets_dirs || { builtin: "", user: "" };
      appState.examplesByTheme = data.examples_by_theme || [];
      appState.optimizationVariables = data.optimization_variables || [];
      appState.dakotaAvailable = Boolean(data.dakota_available);
      appState.dakotaWslAvailable = Boolean(data.dakota_wsl_available);
      appState.dakotaAlgorithms = data.dakota_algorithms || [];
      appState.dakotaMetricsCatalog = data.dakota_metrics_catalog || [];
      appState.dakotaLinkedPresets = data.dakota_linked_presets || {};
      appState.dakotaVariablePaths = data.dakota_variable_paths || [];
      appState.coolpropAvailable = Boolean(data.coolprop_available);
      appState.pyamgAvailable = Boolean(data.pyamg_available);
      appState.parallelInfo = data.parallel_info || null;
      appState.lastJobScript = null;
      renderParallelEnvCard(appState.parallelInfo);
      appState.featureFlags = data.feature_flags || {
        enable_extended_coupling: false,
        enable_experimental_coolants: false,
      };
      appState.availableCoolants = Array.isArray(data.available_coolants) ? data.available_coolants : [];
      appState.modelsCatalog = data.models || {};
      appState.workflowPresets = data.presets || { assemblies: [], full_cores: [], couplings: [] };
      appState.guiLogPath = data.gui_log_path || "";
      appState.resultsInWorkdir = data.results_in_workdir || [];
      applyWorkspaceState(data.workspace || {});
      const verStr = `v${data.version || "0.6.1"}`;
      document.querySelectorAll(".version-badge").forEach((el) => {
        el.textContent = verStr;
      });
      updateDakotaEnvBadges();
      applyFeatureFlagsUI();
      populateCoolantSelects();
      populateModelSelects();
      populateWorkflowPresetDropdowns();

      populateDatabaseControls();

      const pyamgOpt = $("core_linear_solver")
        ? $("core_linear_solver").querySelector('option[value="pcg_pyamg"]')
        : null;
      if (pyamgOpt && !appState.pyamgAvailable) {
        pyamgOpt.textContent = "PCG + AMG (pyamg not installed)";
        pyamgOpt.disabled = true;
      }

      if (optMethodSel) {
        const dakOpt = optMethodSel.querySelector('option[value="dakota_external"]');
        if (dakOpt && !appState.dakotaAvailable) {
          dakOpt.textContent = "Dakota (external binary — not found on PATH)";
          dakOpt.disabled = true;
        }
      }
      initOptimizationObjectivesUI();
      initOptimizationVariablesUI();

      const iapwsOpt = $("fluid_source").querySelector('option[value="iapws"]');
      if (!appState.coolpropAvailable && iapwsOpt) {
        iapwsOpt.textContent = "IAPWS-IF97 (CoolProp unavailable)";
        iapwsOpt.disabled = true;
      }

      gtArrangementSel.innerHTML = "";
      for (const arr of appState.guideTubeArrangements) {
        const opt = document.createElement("option");
        opt.value = arr.id;
        opt.textContent = arr.name;
        gtArrangementSel.appendChild(opt);
      }

      populateSpacerGridPresetsDropdown("");
      sgRenderAll();

      bindEvents();
      bindProjectEventsV053();
      initWorkflowRefactorUI();
      initTransientUI();
      initDakotaStudioListeners();
      setupVizResizeObserver();
      updateProjectBarUI();
      renderWelcomePanel();
      setMasterMode("subchannel");
      emptyState.classList.remove("hidden");
      statusLine.textContent = "Open a .yaml file, load an Assembly Preset, or create a New Case.";
      logGuiClientEvent("startup", "Frontend initialized", { workdir: appState.workdir });
    } catch (err) {
      logGuiClientEvent("error", `Error initializing interface: ${err.message}`);
      showError(`Error initializing interface: ${err.message}`);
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
      "pressure_mpa", "mass_flux", "t_inlet_c", "q_rod_kw_m",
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
    if ($("spacer_grid_preset")) $("spacer_grid_preset").value = (d.spacer_grid_preset && d.spacer_grid_preset !== "none") ? d.spacer_grid_preset : "";
    if ($("grid_loss_model")) $("grid_loss_model").value = d.grid_loss_model || "direct";
    if ($("vane_pattern")) $("vane_pattern").value = d.vane_pattern || "checkerboard_swirl";
    if ($("vane_crossflow_mode")) $("vane_crossflow_mode").value = d.vane_crossflow_mode || "momentum";
    if ($("decay_superposition")) $("decay_superposition").value = d.decay_superposition || "max";
    $("fluid_source").value = appState.coolpropAvailable ? (d.fluid_source || "iapws") : "analytic";
    $("two_phase").value = d.two_phase ? "true" : "false";
    $("void_model").value = d.void_model || "chexal_lellouche";
    $("subcooled_boiling").checked = Boolean(d.subcooled_boiling);
    $("solve_fuel").checked = Boolean(d.solve_fuel);

    // Advanced options: materials, detailed grid (Appendix A), and two-phase closures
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
    if ($("friction_model")) {
      $("friction_model").value = d.friction_model || "mcadams";
    }
    if ($("heat_transfer_model")) {
      $("heat_transfer_model").value = d.heat_transfer_model || "dittus_boelter";
    }
    if ($("boiling_htc_model")) {
      $("boiling_htc_model").value = d.boiling_htc_model || "thom";
    }
    if ($("two_phase_friction_model")) {
      $("two_phase_friction_model").value = d.two_phase_friction_model || "muller_steinhagen_heck";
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

  function renderCurrentVisibleCanvas() {
    if (appState.masterMode === "dakota") {
      renderOptChart();
    } else if (appState.activeView === "console") {
      renderConsoleConvergenceChart();
    } else if (appState.result) {
      renderActiveView();
    }
  }

  let _vizResizeObserver = null;
  let _vizResizeRaf = null;
  function setupVizResizeObserver() {
    if (_vizResizeObserver || typeof ResizeObserver === "undefined") return;
    const stage = document.querySelector(".viz-stage");
    if (!stage) return;
    _vizResizeObserver = new ResizeObserver(() => {
      if (_vizResizeRaf) cancelAnimationFrame(_vizResizeRaf);
      _vizResizeRaf = requestAnimationFrame(() => {
        _vizResizeRaf = null;
        renderCurrentVisibleCanvas();
      });
    });
    _vizResizeObserver.observe(stage);
  }

  function setMasterMode(masterMode) {
    const normalizedMode = masterMode === "assembly" ? "subchannel" : masterMode;
    const prevMode = appState.masterMode;
    stopAxialPlay();
    appState.masterMode = normalizedMode;
    // Grid Analyzer is an embedded Advanced Option of Assembly — keep Assembly highlighted
    const highlightedTab = normalizedMode === "grids" ? "subchannel" : normalizedMode;
    masterTabs.forEach((btn) => {
      const isAct = btn.dataset.master === highlightedTab;
      btn.classList.toggle("active", isAct);
      btn.setAttribute("aria-selected", isAct ? "true" : "false");
    });

    if (prevMode !== normalizedMode) {
      logGuiClientEvent("navigation", `Switched tab: ${prevMode} -> ${normalizedMode}`, {
        from: prevMode,
        to: normalizedMode,
      });
    }

    const isCoupling = normalizedMode === "coupling";
    const isDakota = normalizedMode === "dakota";
    const isGrids = normalizedMode === "grids";
    const hideSideWorkspace = isCoupling || isDakota || isGrids;
    if (appShell) appShell.classList.toggle("mode-dakota", isDakota || isGrids);
    if (form) form.classList.toggle("hidden", hideSideWorkspace);
    if (sidebarFooter) sidebarFooter.classList.toggle("hidden", hideSideWorkspace);
    if (sidebarCouplingNote) sidebarCouplingNote.classList.toggle("hidden", !isCoupling);
    if (sidebarDakotaPanel) sidebarDakotaPanel.classList.toggle("hidden", !isDakota);
    if (sidebarGridsPanel) sidebarGridsPanel.classList.toggle("hidden", !isGrids);
    if (kpiStrip) kpiStrip.classList.toggle("hidden", hideSideWorkspace);
    if (vizToolbar) vizToolbar.classList.toggle("hidden", hideSideWorkspace);

    if (sidebarHeaderTitle && sidebarHeaderSubtitle) {
      if (isGrids) {
        sidebarHeaderTitle.textContent = "Spacer Grid Analyzer";
        sidebarHeaderSubtitle.textContent = "Assembly Advanced Tool · Exp. DB · Models · Export";
      } else if (isDakota) {
        sidebarHeaderTitle.textContent = "Dakota Study Setup";
        sidebarHeaderSubtitle.textContent = "Variables · Objectives · Pre-Test · Run";
      } else if (isCoupling) {
        sidebarHeaderTitle.textContent = "Coupling Setup";
        sidebarHeaderSubtitle.textContent = appState.featureFlags.enable_extended_coupling
          ? "OpenMC / Serpent 2 · preCICE · FMI 2.0"
          : "OpenMC / Serpent 2 · Multi-Material · Burnup";
      } else if (normalizedMode === "core") {
        sidebarHeaderTitle.textContent = "Full Reactor Setup";
        sidebarHeaderSubtitle.textContent = "Multi-Assembly Core · Coolant Override · Inlet Flow";
      } else {
        sidebarHeaderTitle.textContent = "Assembly Setup";
        sidebarHeaderSubtitle.textContent = "Fuel Assembly · Nozzles · Grids · Standalone Bundle";
      }
    }

    const trBar = $("tr-playback-bar");
    if (hideSideWorkspace && trBar) {
      trBar.classList.add("hidden");
    }
    if (hideSideWorkspace && $("core-drill-context-bar")) {
      $("core-drill-context-bar").classList.add("hidden");
    }

    showError("");

    const allViews = ["map2d", "core", "axial", "radial", "timeseries", "data", "opt", "yaml", "console", "coupling", "grids"];

    if (isGrids) {
      if (benchmarkBanner) benchmarkBanner.classList.add("hidden");
      emptyState.classList.add("hidden");
      allViews.forEach((id) => {
        const el = $(`view-${id}`);
        if (el) el.classList.toggle("hidden", id !== "grids");
      });
      updateWorkflowHandoffBanner("grids");
      initGridAnalyzer();
      return;
    }

    if (isCoupling) {
      if (benchmarkBanner) benchmarkBanner.classList.add("hidden");
      emptyState.classList.add("hidden");
      allViews.forEach((id) => {
        const el = $(`view-${id}`);
        if (el) el.classList.toggle("hidden", id !== "coupling");
      });
      updateWorkflowHandoffBanner("coupling");
      initCouplingStudio();
      loadCouplingStatus();
      updateOpenmcGeomBanner(null);
      updateCouplingEngineUI();
      updateOmcActiveBatchesBadge();
      renderCpFuelZones();
      return;
    }

    if (isDakota) {
      if (benchmarkBanner) benchmarkBanner.classList.add("hidden");
      emptyState.classList.add("hidden");
      allViews.forEach((id) => {
        const el = $(`view-${id}`);
        if (el) el.classList.toggle("hidden", id !== "opt");
      });
      updateWorkflowHandoffBanner("dakota");
      syncDakotaReferenceBanner();
      initDakotaStudioListeners();
      renderOptParetoBanner();
      renderOptTable();
      requestAnimationFrame(() => renderOptChart());
      return;
    }

    const vCoup = $("view-coupling");
    if (vCoup) vCoup.classList.add("hidden");
    const vGrids = $("view-grids");
    if (vGrids) vGrids.classList.add("hidden");

    // Update bundle/core control visibility according to the current case mode
    updateFormVisibility(normalizedMode === "core" ? "core" : (appState.caseMode === "core" ? "bundle" : appState.caseMode));
    if (normalizedMode === "core") {
      updateCoreCoolantOverrideUI();
      updateCoreThermalBcUI();
      updateCoreInletFlowUI();
      renderCoreMultiAssemblyList();
    } else {
      updateBundleEnvelopeSummary();
    }
    updateWorkflowHandoffBanner(normalizedMode);

    pills.forEach((btn) => {
      const scope = btn.dataset.masterScope || "both";
      const visible = scope === "both" || scope === normalizedMode;
      btn.classList.toggle("hidden", !visible);
    });
    Array.from(viewSelect.options).forEach((opt) => {
      const scope = opt.dataset.masterScope || "both";
      const visible = scope === "both" || scope === normalizedMode;
      opt.hidden = !visible;
      opt.disabled = !visible;
    });

    // Restore last result for this module (keeping Assembly and Full Reactor independent)
    const savedRes = appState.resultByMaster[normalizedMode] || null;
    appState.result = savedRes;
    exportVtkBtn.disabled = !(savedRes && savedRes.meta && savedRes.meta.can_export_vtk);
    if (trBar) {
      const hasTr = Boolean(savedRes && savedRes.transient && Array.isArray(savedRes.transient.records) && savedRes.transient.records.length);
      trBar.classList.toggle("hidden", !hasTr);
    }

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
      const defaultView = normalizedMode === "core" ? "core" : "map2d";
      if (appState.activeView === "console" || appState.activeView === "yaml") {
        setActiveView(appState.activeView);
      } else {
        setActiveView(defaultView);
      }
    }
  }

  function resetKpiDisplay() {
    $("kpi-conv").textContent = "—";
    $("kpi-conv-sub").textContent = "Waiting for run";
    $("kpi-tout").textContent = "—";
    $("kpi-tout-sub").textContent = "Coolant";
    $("kpi-void").textContent = "—";
    $("kpi-void-sub").textContent = "α ∈ [0, 1]";
    $("kpi-dnbr").textContent = "—";
    $("kpi-dnbr").className = "kpi-value";
    $("kpi-dnbr-sub").textContent = "CHF margin";
    if ($("kpi-fdh")) {
      $("kpi-fdh").textContent = "—";
      $("kpi-fdh").className = "kpi-value";
      $("kpi-fdh-sub").textContent = "F_Q & subchannel";
    }
    $("kpi-fuel").textContent = "—";
    $("kpi-fuel-sub").textContent = "1D conduction";
    $("kpi-cons").textContent = "—";
    $("kpi-cons").className = "kpi-value";
    $("kpi-cons-sub").textContent = "Mass & Energy";
  }

  // ==================== LATERAL BOUNDARY AND RADIAL PROFILE ====================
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
        `Custom radial matrix must have ${nRods} rows (received ${lines.length}).`
      );
    }
    const mat = [];
    for (let ry = 0; ry < nRods; ry++) {
      const tokens = lines[ry].split(/[\s,;]+/).filter((t) => t.length > 0);
      if (tokens.length !== nRods) {
        throw new Error(
          `Row ${ry + 1} of the radial matrix must have ${nRods} values (received ${tokens.length}).`
        );
      }
      const row = tokens.map((tok) => {
        const v = parseFloat(tok);
        if (!Number.isFinite(v) || v < 0) {
          throw new Error(`Invalid value in radial matrix (row ${ry + 1}): '${tok}'.`);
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
    const isBundle = appState.masterMode !== "core" && appState.caseMode === "bundle";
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

  // ==================== INTERACTIVE GUIDE TUBE EDITOR ====================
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
    // Keep control rods a subset of guide tubes
    for (const ck of Array.from(appState.controlRodSet)) {
      if (!appState.guideTubeSet.has(ck)) appState.controlRodSet.delete(ck);
    }
  }

  function setControlRodSetFromList(positions, nRods) {
    appState.controlRodSet.clear();
    if (!Array.isArray(positions)) return;
    for (const pair of positions) {
      if (!Array.isArray(pair) || pair.length !== 2) continue;
      const ry = parseInt(pair[0], 10);
      const rx = parseInt(pair[1], 10);
      if (ry >= 0 && ry < nRods && rx >= 0 && rx < nRods) {
        const k = gtKey(ry, rx);
        appState.guideTubeSet.add(k);
        appState.controlRodSet.add(k);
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

  function getControlRodListSorted() {
    const nRods = getEditorNRods();
    const out = [];
    for (const k of appState.controlRodSet) {
      if (!appState.guideTubeSet.has(k)) continue;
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
    // Adjust pitch/rod diameter if needed to preserve physical clearance when selecting 17x17
    if (arrId === "vera_17x17" && parseFloat($("pitch_mm").value) <= 12.04) {
      $("pitch_mm").value = "12.6";
      $("rod_diameter_mm").value = "9.5";
      $("wall_distance_mm").value = "6.7";
    } else if (arrId === "beavrs_17x17" && parseFloat($("pitch_mm").value) <= 12.04) {
      $("pitch_mm").value = "12.5984";
      $("rod_diameter_mm").value = "9.144";
      $("wall_distance_mm").value = "6.731";
    }

    const nRods = getEditorNRods();
    const pos = computeStandardGuideTubes(arrId, nRods);
    setGuideTubeSetFromList(pos, nRods);
    renderPinMapEditor();
    syncBundleSizeSelect();
    updateBundleEnvelopeSummary();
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
    syncBundleSizeSelect();
    updateBundleEnvelopeSummary();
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
    // y=0 at bottom (same convention as 2D map)
    const rowFromTop = Math.min(nRods - 1, Math.max(0, Math.floor(((my - oy) / size) * nRods)));
    const ry = nRods - 1 - rowFromTop;
    return { ry, rx };
  }

  function renderPinMapEditor() {
    if (!pinMapCanvas) return;
    const nRods = getEditorNRods();
    const nTot = nRods * nRods;
    const nGt = getGuideTubeListSorted().length;
    const nCr = getControlRodListSorted().length;
    const nFuel = nTot - nGt;
    pinMapSummary.textContent = `${nFuel} rods · ${nGt} GT · ${nCr} CR (${nRods}×${nRods})`;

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

    // Grid background
    ctx.fillStyle = "#f8fafc";
    ctx.fillRect(pad, pad, size, size);
    ctx.strokeStyle = "#cbd5e1";
    ctx.lineWidth = 1;
    ctx.strokeRect(pad, pad, size, size);

    const rFuel = Math.max(2.2, cell * 0.34);
    const rGt = Math.max(2.6, cell * 0.41);
    const rCr = Math.max(1.6, cell * 0.24);

    for (let ry = 0; ry < nRods; ry++) {
      for (let rx = 0; rx < nRods; rx++) {
        const cx = pad + (rx + 0.5) * cell;
        const cy = pad + (nRods - 1 - ry + 0.5) * cell;
        const k = gtKey(ry, rx);
        const isGt = appState.guideTubeSet.has(k);
        const isCr = isGt && appState.controlRodSet.has(k);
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
          ctx.fillStyle = isCr ? "#f3e8ff" : "#e0f2fe";
          ctx.fill();
          ctx.strokeStyle = isCr ? "#7e22ce" : "#0284c7";
          ctx.lineWidth = Math.max(1.2, cell * 0.11);
          ctx.stroke();
          if (isCr) {
            ctx.beginPath();
            ctx.arc(cx, cy, rCr, 0, Math.PI * 2);
            ctx.fillStyle = "#9333ea";
            ctx.fill();
            ctx.strokeStyle = "#581c87";
            ctx.lineWidth = 0.8;
            ctx.stroke();
          }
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

    const isPsbt = isS1 || isB5;
    document.querySelectorAll("[data-non-psbt]").forEach((el) => {
      el.classList.toggle("hidden", isPsbt);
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

  // ==================== ADVANCED OPTIONS MENU & YAML DATABASES ====================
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
      ogFuel.label = "Nuclear Fuels (materials.yaml)";
      for (const m of fuels) {
        const opt = document.createElement("option");
        opt.value = m.name;
        opt.textContent = `${m.display_name} — k(600K)=${m.k_600} W/(m·K)`;
        ogFuel.appendChild(opt);
      }
      fuelSel.appendChild(ogFuel);
      if (others.length > 0) {
        const ogOther = document.createElement("optgroup");
        ogOther.label = "Other Solids (Experimental)";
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
      ogClad.label = "Claddings & Structural (materials.yaml)";
      for (const m of clads) {
        const opt = document.createElement("option");
        opt.value = m.name;
        opt.textContent = `${m.display_name} — k(600K)=${m.k_600} W/(m·K)`;
        ogClad.appendChild(opt);
      }
      cladSel.appendChild(ogClad);
      cladSel.value = "zircaloy_4";
    }

    for (const selId of ["grid_template", "sgi_template"]) {
      const tSel = $(selId);
      if (tSel) {
        tSel.innerHTML = "";
        const defOpt = document.createElement("option");
        defOpt.value = "";
        defOpt.textContent = selId === "sgi_template" ? "(Keep current / select to fill)" : "(Default from selected database)";
        tSel.appendChild(defOpt);
        for (const tpl of db.grid_templates || []) {
          const opt = document.createElement("option");
          opt.value = tpl.name;
          const tsMm = tpl.fields && tpl.fields.strap_thickness_mm ? ` · t=${tpl.fields.strap_thickness_mm} mm` : "";
          opt.textContent = `${tpl.name}${tsMm}`;
          opt.title = tpl.description || "";
          tSel.appendChild(opt);
        }
      }
    }

    renderMaterialAuditCard();
    renderGridAuditCard();
  }

  // ==================== INTERACTIVE SPACER GRIDS BUILDER & YAML PRESETS ====================
  const SG_NO_VANE_TYPES = new Set(["nmv", "simple", "support"]);

  function sgGetActiveHeight() {
    const h = parseFloat($("height_m") ? $("height_m").value : "3.66");
    return Number.isFinite(h) && h > 0 ? h : 3.66;
  }

  function sgComputeUniformPositions(height, n, dBot, dTop) {
    const H = Number.isFinite(height) && height > 0 ? height : 3.66;
    const N = Math.max(0, Math.floor(n || 0));
    if (N === 0) return [];
    const hasBot = dBot !== null && dBot !== undefined && Number.isFinite(dBot) && dBot >= 0;
    const hasTop = dTop !== null && dTop !== undefined && Number.isFinite(dTop) && dTop >= 0;
    if (N === 1) {
      if (!hasBot && !hasTop) return [0.5 * H];
      if (hasBot && !hasTop) return [Math.min(H, dBot)];
      if (!hasBot && hasTop) return [Math.max(0, H - dTop)];
      return [Math.min(H, Math.max(0, 0.5 * (dBot + (H - dTop))))];
    }
    let b = hasBot ? dBot : (hasTop ? dTop : H / (N + 1));
    let t = hasTop ? dTop : (hasBot ? dBot : H / (N + 1));
    if (b + t >= H - 1e-4) {
      b = H / (N + 1);
      t = b;
    }
    const step = (H - t - b) / (N - 1);
    const out = [];
    for (let k = 0; k < N; k++) out.push(Number((b + k * step).toFixed(5)));
    return out;
  }

  function sgBuildUniformTemplateItem(zCenter) {
    const gType = $("sg_grid_type") ? $("sg_grid_type").value : "mv";
    const lm = $("grid_loss_model") ? $("grid_loss_model").value : "direct";
    const isNV = SG_NO_VANE_TYPES.has(gType);
    const vPat = isNV ? "none" : ($("vane_pattern") ? $("vane_pattern").value : "checkerboard_swirl");
    const noVane = isNV || vPat === "none";
    const optNum = (id, defVal) => {
      const el = $(id);
      if (!el || el.value.trim() === "") return defVal;
      const v = parseFloat(el.value);
      return Number.isFinite(v) ? v : defVal;
    };
    const optStr = (id, defVal) => {
      const el = $(id);
      return (el && el.value) ? el.value : defVal;
    };
    return {
      z_center: Number((zCenter || 0).toFixed(5)),
      grid_type: gType,
      loss_model: lm,
      k_loss: lm === "direct" ? optNum("sg_k_loss", null) : null,
      strap_height_mm: optNum("grid_strap_height_mm", gType === "ifm" ? 25.0 : 40.0),
      strap_thickness_mm: optNum("grid_strap_thickness_mm", gType === "ifm" ? 0.35 : 0.45),
      blockage_ratio: optNum("grid_blockage_ratio", gType === "ifm" ? 0.16 : (noVane ? 0.20 : 0.24)),
      eps_strap: optNum("grid_eps_strap", gType === "ifm" ? 0.09 : 0.14),
      eps_spring: optNum("grid_eps_spring", gType === "ifm" ? 0.0 : 0.05),
      eps_dimple: optNum("grid_eps_dimple", gType === "ifm" ? 0.0 : 0.01),
      eps_weld_up: optNum("grid_eps_weld_up", 0.0),
      eps_weld_down: optNum("grid_eps_weld_down", 0.0),
      eps_vane: noVane ? 0.0 : optNum("grid_eps_vane", 0.06),
      strap_shape: optStr("grid_strap_shape", "straight"),
      spring_shape: optStr("grid_spring_shape", "horizontal"),
      dimple_shape: optStr("grid_dimple_shape", "horizontal"),
      vane_pattern: vPat,
      vane_angle_deg: noVane ? 0.0 : optNum("grid_vane_angle_deg", 28.0),
      vane_drag_type: noVane ? "none" : optStr("grid_vane_drag_type", "as_chun_oh_1998"),
      chun_oh_form_mode: optStr("grid_chun_oh_form_mode", "component_sum"),
      mixing_decay_model: optStr("grid_mixing_decay_model", "exponential"),
      delta_beta_mv: noVane ? 0.0 : optNum("grid_delta_beta_mv", 0.018),
      decay_length_mix_dh: optNum("grid_decay_length_mix_dh", 12.0),
      decay_length_vane_dh: optNum("grid_decay_length_vane_dh", 8.0),
      vane_decay_near_weight: optNum("grid_vane_decay_near_weight", 0.0),
      decay_length_vane_near_dh: optNum("grid_decay_length_vane_near_dh", 2.0),
      tdc: noVane ? 0.019 : 0.038,
      template: optStr("grid_template", ""),
    };
  }

  function populateSpacerGridPresetsDropdown(selectedId) {
    const sel = $("spacer_grid_preset");
    const gaSel = $("ga-py-preset");
    const presets = Array.isArray(appState.spacerGridPresets) ? appState.spacerGridPresets : [];
    const builtins = presets.filter((p) => p.source === "builtin");
    const users = presets.filter((p) => p.source === "user");
    const others = presets.filter((p) => p.source !== "builtin" && p.source !== "user");

    if (sel) {
      sel.innerHTML = "";
      const manualOpt = document.createElement("option");
      manualOpt.value = "";
      manualOpt.textContent = "— Custom / Manual —";
      sel.appendChild(manualOpt);

      if (builtins.length) {
        const ogB = document.createElement("optgroup");
        ogB.label = "Built-in Presets (YAML)";
        for (const gp of builtins) {
          const opt = document.createElement("option");
          opt.value = gp.id;
          opt.textContent = gp.name || gp.id;
          opt.title = gp.description || "";
          ogB.appendChild(opt);
        }
        sel.appendChild(ogB);
      }
      if (users.length) {
        const ogU = document.createElement("optgroup");
        ogU.label = "User Presets (YAML)";
        for (const gp of users) {
          const opt = document.createElement("option");
          opt.value = gp.id;
          opt.textContent = `${gp.name || gp.id} (${gp.n_grids}g)`;
          opt.title = gp.description || "";
          ogU.appendChild(opt);
        }
        sel.appendChild(ogU);
      }
      if (others.length) {
        const ogO = document.createElement("optgroup");
        ogO.label = "Custom DB Presets";
        for (const gp of others) {
          const opt = document.createElement("option");
          opt.value = gp.id;
          opt.textContent = gp.name || gp.id;
          ogO.appendChild(opt);
        }
        sel.appendChild(ogO);
      }
      sel.value = selectedId && selectedId !== "none" ? selectedId : "";
      sgUpdateDeletePresetButton();
    }

    if (gaSel) {
      const prevGa = gaSel.value || "uniform_mv";
      gaSel.innerHTML = "";
      for (const gp of presets) {
        const opt = document.createElement("option");
        opt.value = gp.id;
        opt.textContent = gp.name || gp.id;
        gaSel.appendChild(opt);
      }
      if (Array.from(gaSel.options).some((o) => o.value === prevGa)) {
        gaSel.value = prevGa;
      }
    }

    const hintEl = $("sg-user-preset-dir-hint");
    if (hintEl && appState.gridPresetsDirs && appState.gridPresetsDirs.user) {
      hintEl.textContent = `User presets folder: ${appState.gridPresetsDirs.user}`;
    }
  }

  function sgUpdateDeletePresetButton() {
    const delBtn = $("btn-sg-delete-preset");
    const sel = $("spacer_grid_preset");
    if (!delBtn || !sel) return;
    const pid = sel.value;
    const found = (appState.spacerGridPresets || []).find((p) => p.id === pid);
    delBtn.disabled = !(found && found.source === "user");
  }

  function sgUpdateDirectKAndVaneUI() {
    // 1. Uniform panel
    const lm = $("grid_loss_model") ? $("grid_loss_model").value : "direct";
    const isDirect = lm === "direct";
    const kWrap = $("sg-k-loss-field");
    const kInp = $("sg_k_loss");
    const kErr = $("sg-k-loss-err");
    if (kWrap) kWrap.classList.toggle("hidden", !isDirect);
    if (kInp) {
      kInp.required = isDirect && appState.sg.nGrids > 0 && appState.sg.definitionMode === "uniform";
      kInp.disabled = !isDirect;
      const v = parseFloat(kInp.value);
      const invalid = isDirect && appState.sg.nGrids > 0 && appState.sg.definitionMode === "uniform" && (!Number.isFinite(v) || v < 0);
      kInp.classList.toggle("sg-input-error", invalid);
      if (kErr) kErr.classList.toggle("hidden", !invalid);
    }

    const gType = $("sg_grid_type") ? $("sg_grid_type").value : "mv";
    const isNoVane = SG_NO_VANE_TYPES.has(gType);
    const vpSel = $("vane_pattern");
    if (vpSel) {
      if (isNoVane) vpSel.value = "none";
      vpSel.disabled = isNoVane;
    }

    // 2. Individual item editor card
    if (appState.sg.definitionMode === "individual" && appState.sg.items.length > 0) {
      const sgiLm = $("sgi_loss_model") ? $("sgi_loss_model").value : "direct";
      const sgiDirect = sgiLm === "direct";
      const sgiKWrap = $("sgi-k-loss-field");
      const sgiKInp = $("sgi_k_loss");
      const sgiKErr = $("sgi-k-loss-err");
      if (sgiKWrap) sgiKWrap.classList.toggle("hidden", !sgiDirect);
      if (sgiKInp) {
        sgiKInp.disabled = !sgiDirect;
        const sv = parseFloat(sgiKInp.value);
        const sInvalid = sgiDirect && (!Number.isFinite(sv) || sv < 0);
        sgiKInp.classList.toggle("sg-input-error", sInvalid);
        if (sgiKErr) sgiKErr.classList.toggle("hidden", !sInvalid);
      }

      const sgiType = $("sgi_grid_type") ? $("sgi_grid_type").value : "mv";
      const sgiVp = $("sgi_vane_pattern");
      const sgiNV = SG_NO_VANE_TYPES.has(sgiType);
      if (sgiVp) {
        if (sgiNV) sgiVp.value = "none";
        sgiVp.disabled = sgiNV;
      }
      const effNV = sgiNV || (sgiVp && sgiVp.value === "none");
      for (const vid of ["sgi_vane_angle_deg", "sgi_eps_vane", "sgi_delta_beta_mv", "sgi_vane_drag_type"]) {
        const el = $(vid);
        if (el) el.disabled = effNV;
      }
    }
  }

  function sgSyncUniformPositionsIntoItems() {
    const H = sgGetActiveHeight();
    const N = appState.sg.nGrids;
    if (N <= 0) {
      appState.sg.items = [];
      return;
    }
    const zs = sgComputeUniformPositions(H, N, appState.sg.bottomEndDist, appState.sg.topEndDist);
    while (appState.sg.items.length < N) {
      const seed = appState.sg.items.length
        ? { ...appState.sg.items[appState.sg.items.length - 1] }
        : sgBuildUniformTemplateItem(zs[appState.sg.items.length]);
      appState.sg.items.push(seed);
    }
    appState.sg.items.length = N;
    for (let k = 0; k < N; k++) {
      appState.sg.items[k].z_center = zs[k];
    }
    appState.sg.bottomEndDist = zs[0];
    appState.sg.topEndDist = Number(Math.max(0, H - zs[N - 1]).toFixed(5));
  }

  function sgRenderAxialBarAndPositions() {
    const H = sgGetActiveHeight();
    const N = appState.sg.nGrids;
    const bar = $("sg-axial-bar");
    const prev = $("sg-positions-preview");
    const indWrap = $("sg-individual-positions-wrap");
    const indList = $("sg-individual-positions-list");
    const botEl = $("sg_bottom_end_distance");
    const topEl = $("sg_top_end_distance");
    const autoBtn = $("btn-sg-auto-margins");

    if (autoBtn) autoBtn.classList.toggle("hidden", appState.sg.spacingMode !== "uniform");
    if (indWrap) indWrap.classList.toggle("hidden", appState.sg.spacingMode !== "individual");

    if (botEl && document.activeElement !== botEl) {
      botEl.value = appState.sg.bottomEndDist != null ? String(Number(appState.sg.bottomEndDist.toFixed(4))) : "";
    }
    if (topEl && document.activeElement !== topEl) {
      topEl.value = appState.sg.topEndDist != null ? String(Number(appState.sg.topEndDist.toFixed(4))) : "";
    }

    const zs = appState.sg.items.map((it) => Number(it.z_center || 0));
    if (bar) {
      bar.innerHTML = "";
      for (let k = 0; k < N; k++) {
        const it = appState.sg.items[k] || {};
        const pct = Math.min(98, Math.max(2, (zs[k] / H) * 100));
        const gType = appState.sg.definitionMode === "uniform"
          ? ($("sg_grid_type") ? $("sg_grid_type").value : "mv")
          : (it.grid_type || "mv");
        const tick = document.createElement("div");
        tick.className = `sg-axial-tick type-${gType}${appState.sg.definitionMode === "individual" && k === appState.sg.selectedIdx ? " selected" : ""}`;
        tick.style.left = `${pct.toFixed(2)}%`;
        tick.title = `G${k + 1}: z = ${zs[k].toFixed(3)} m (${gType.toUpperCase()})`;
        tick.addEventListener("click", () => {
          if (appState.sg.definitionMode === "individual") {
            appState.sg.selectedIdx = k;
            sgRenderIndividualPanel();
            sgRenderAxialBarAndPositions();
          }
        });
        bar.appendChild(tick);
      }
    }

    if (prev) {
      if (N === 0) {
        prev.textContent = "";
      } else if (N === 1) {
        prev.textContent = `z₁ = ${zs[0].toFixed(3)} m (H = ${H.toFixed(3)} m)`;
      } else {
        const dz0 = zs[1] - zs[0];
        const zTxt = zs.length <= 7
          ? `[${zs.map((z) => z.toFixed(2)).join(", ")}] m`
          : `[${zs[0].toFixed(2)}, ${zs[1].toFixed(2)}, …, ${zs[N - 1].toFixed(2)}] m`;
        const spanLbl = appState.sg.spacingMode === "uniform" ? `Δz = ${dz0.toFixed(3)} m · ` : "Custom spacing · ";
        prev.textContent = `${spanLbl}z = ${zTxt}`;
      }
    }

    if (indList && appState.sg.spacingMode === "individual") {
      indList.innerHTML = "";
      for (let k = 0; k < N; k++) {
        const zVal = zs[k];
        const dzPrev = k === 0 ? zVal : (zVal - zs[k - 1]);
        const row = document.createElement("div");
        row.className = "sg-ind-pos-row";
        row.innerHTML = `<strong>G${k + 1}</strong><input type="number" min="0" max="${H.toFixed(4)}" step="any" value="${zVal.toFixed(4)}" data-sg-pos-idx="${k}" /><span class="sg-ind-pos-dz">${k === 0 ? "0→" : "Δ="}${dzPrev.toFixed(3)}m</span>`;
        const inp = row.querySelector("input");
        inp.addEventListener("change", () => {
          const nv = parseFloat(inp.value);
          if (!Number.isFinite(nv) || nv < 0 || nv > H) return;
          appState.sg.items[k].z_center = Number(nv.toFixed(5));
          appState.sg.bottomEndDist = appState.sg.items[0].z_center;
          appState.sg.topEndDist = Number(Math.max(0, H - appState.sg.items[N - 1].z_center).toFixed(5));
          if ($("spacer_grid_preset")) $("spacer_grid_preset").value = "";
          sgUpdateDeletePresetButton();
          sgRenderAxialBarAndPositions();
          if (appState.sg.definitionMode === "individual") sgRenderIndividualPanel();
          schedulePatchFromSidebar();
        });
        indList.appendChild(row);
      }
    }
  }

  function sgRenderIndividualPanel() {
    const chipsEl = $("sg-grid-selector-list");
    const items = appState.sg.items;
    if (!items.length) return;
    if (appState.sg.selectedIdx >= items.length) appState.sg.selectedIdx = items.length - 1;
    if (appState.sg.selectedIdx < 0) appState.sg.selectedIdx = 0;

    if (chipsEl) {
      chipsEl.innerHTML = "";
      items.forEach((it, idx) => {
        const btn = document.createElement("button");
        btn.type = "button";
        const lm = it.loss_model || "direct";
        const kBad = lm === "direct" && (it.k_loss === null || it.k_loss === undefined || !Number.isFinite(Number(it.k_loss)) || Number(it.k_loss) < 0);
        btn.className = `sg-chip${idx === appState.sg.selectedIdx ? " active" : ""}${kBad ? " invalid" : ""}`;
        const gType = (it.grid_type || "mv").toUpperCase();
        const mShort = lm === "direct" ? `K=${it.k_loss != null ? Number(it.k_loss).toFixed(2) : "?"}` : lm.replace("detailed_geometric", "geom").replace("cigarini_donne", "cig").replace("chun_oh_in", "chun");
        btn.innerHTML = `<span>G${idx + 1}</span><span class="sg-chip-badge">${escapeHtmlText(gType)}</span><span>${escapeHtmlText(mShort)}</span>`;
        btn.title = `Grid #${idx + 1} at z=${Number(it.z_center || 0).toFixed(3)} m · ${gType} · ${lm}`;
        btn.addEventListener("click", () => {
          appState.sg.selectedIdx = idx;
          sgRenderIndividualPanel();
          sgRenderAxialBarAndPositions();
        });
        chipsEl.appendChild(btn);
      });
    }

    const cur = items[appState.sg.selectedIdx];
    const titleEl = $("sgi-title");
    if (titleEl) {
      titleEl.textContent = `Grid #${appState.sg.selectedIdx + 1} · z = ${Number(cur.z_center || 0).toFixed(3)} m`;
    }
    const setEl = (id, val) => {
      const el = $(id);
      if (el) el.value = val !== undefined && val !== null ? String(val) : "";
    };
    setEl("sgi_template", cur.template || "");
    setEl("sgi_grid_type", cur.grid_type || "mv");
    setEl("sgi_loss_model", cur.loss_model || "direct");
    setEl("sgi_k_loss", cur.k_loss != null ? cur.k_loss : "");
    setEl("sgi_strap_height_mm", cur.strap_height_mm != null ? cur.strap_height_mm : 40);
    setEl("sgi_strap_thickness_mm", cur.strap_thickness_mm != null ? cur.strap_thickness_mm : "");
    setEl("sgi_blockage_ratio", cur.blockage_ratio != null ? cur.blockage_ratio : 0.22);
    setEl("sgi_vane_pattern", cur.vane_pattern || "none");
    setEl("sgi_vane_angle_deg", cur.vane_angle_deg != null ? cur.vane_angle_deg : 0);
    setEl("sgi_eps_vane", cur.eps_vane != null ? cur.eps_vane : 0);
    setEl("sgi_delta_beta_mv", cur.delta_beta_mv != null ? cur.delta_beta_mv : 0);
    setEl("sgi_tdc", cur.tdc != null ? cur.tdc : 0);
    setEl("sgi_mixing_decay_model", cur.mixing_decay_model || "exponential");
    setEl("sgi_strap_shape", cur.strap_shape || "straight");
    setEl("sgi_spring_shape", cur.spring_shape || "horizontal");
    setEl("sgi_dimple_shape", cur.dimple_shape || "horizontal");
    setEl("sgi_vane_drag_type", cur.vane_drag_type || "as_chun_oh_1998");
    setEl("sgi_chun_oh_form_mode", cur.chun_oh_form_mode || "component_sum");
    setEl("sgi_eps_strap", cur.eps_strap != null ? cur.eps_strap : 0.14);
    setEl("sgi_eps_spring", cur.eps_spring != null ? cur.eps_spring : 0.05);
    setEl("sgi_eps_dimple", cur.eps_dimple != null ? cur.eps_dimple : 0.0);
    setEl("sgi_eps_weld_up", cur.eps_weld_up != null ? cur.eps_weld_up : 0.0);
    setEl("sgi_eps_weld_down", cur.eps_weld_down != null ? cur.eps_weld_down : 0.0);
    setEl("sgi_decay_length_mix_dh", cur.decay_length_mix_dh != null ? cur.decay_length_mix_dh : 12.0);
    setEl("sgi_decay_length_vane_dh", cur.decay_length_vane_dh != null ? cur.decay_length_vane_dh : 8.0);

    sgUpdateDirectKAndVaneUI();
  }

  function sgReadSelectedItemFromEditor() {
    if (appState.sg.definitionMode !== "individual" || !appState.sg.items.length) return;
    const cur = appState.sg.items[appState.sg.selectedIdx];
    if (!cur) return;
    const readNum = (id) => {
      const el = $(id);
      if (!el || el.value.trim() === "") return null;
      const v = parseFloat(el.value);
      return Number.isFinite(v) ? v : null;
    };
    const gType = $("sgi_grid_type") ? $("sgi_grid_type").value : "mv";
    const lm = $("sgi_loss_model") ? $("sgi_loss_model").value : "direct";
    const isNV = SG_NO_VANE_TYPES.has(gType);
    let vp = $("sgi_vane_pattern") ? $("sgi_vane_pattern").value : "none";
    if (isNV) vp = "none";
    const noVane = isNV || vp === "none";

    cur.grid_type = gType;
    cur.loss_model = lm;
    cur.k_loss = lm === "direct" ? readNum("sgi_k_loss") : null;
    cur.strap_height_mm = readNum("sgi_strap_height_mm") ?? 40.0;
    cur.strap_thickness_mm = readNum("sgi_strap_thickness_mm");
    cur.blockage_ratio = readNum("sgi_blockage_ratio") ?? 0.22;
    cur.vane_pattern = vp;
    cur.vane_angle_deg = noVane ? 0.0 : (readNum("sgi_vane_angle_deg") ?? 28.0);
    cur.eps_vane = noVane ? 0.0 : (readNum("sgi_eps_vane") ?? 0.06);
    cur.delta_beta_mv = noVane ? 0.0 : (readNum("sgi_delta_beta_mv") ?? 0.018);
    cur.vane_drag_type = noVane ? "none" : ($("sgi_vane_drag_type") ? $("sgi_vane_drag_type").value : "as_chun_oh_1998");
    cur.tdc = readNum("sgi_tdc") ?? (noVane ? 0.019 : 0.038);
    cur.mixing_decay_model = $("sgi_mixing_decay_model") ? $("sgi_mixing_decay_model").value : "exponential";
    cur.strap_shape = $("sgi_strap_shape") ? $("sgi_strap_shape").value : "straight";
    cur.spring_shape = $("sgi_spring_shape") ? $("sgi_spring_shape").value : "horizontal";
    cur.dimple_shape = $("sgi_dimple_shape") ? $("sgi_dimple_shape").value : "horizontal";
    cur.chun_oh_form_mode = $("sgi_chun_oh_form_mode") ? $("sgi_chun_oh_form_mode").value : "component_sum";
    cur.eps_strap = readNum("sgi_eps_strap") ?? 0.14;
    cur.eps_spring = readNum("sgi_eps_spring") ?? 0.05;
    cur.eps_dimple = readNum("sgi_eps_dimple") ?? 0.0;
    cur.eps_weld_up = readNum("sgi_eps_weld_up") ?? 0.0;
    cur.eps_weld_down = readNum("sgi_eps_weld_down") ?? 0.0;
    cur.decay_length_mix_dh = readNum("sgi_decay_length_mix_dh") ?? 12.0;
    cur.decay_length_vane_dh = readNum("sgi_decay_length_vane_dh") ?? 8.0;
  }

  function sgRenderAll() {
    const N = appState.sg.nGrids;
    const badge = $("sg-summary-badge");
    const nInp = $("sg_n_grids");
    const bareNotice = $("sg-bare-notice");
    const activeCfg = $("sg-active-config");

    if (nInp && document.activeElement !== nInp) nInp.value = String(N);
    if (badge) {
      if (N === 0) {
        badge.textContent = "0 grids (bare)";
      } else {
        const modeTag = appState.sg.definitionMode === "individual" ? "individual" : "uniform";
        badge.textContent = `${N} grid${N > 1 ? "s" : ""} · ${modeTag}`;
      }
    }
    if (bareNotice) bareNotice.classList.toggle("hidden", N > 0);
    if (activeCfg) activeCfg.classList.toggle("hidden", N === 0);

    document.querySelectorAll("[data-sg-spacing]").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.sgSpacing === appState.sg.spacingMode);
    });
    document.querySelectorAll("[data-sg-defmode]").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.sgDefmode === appState.sg.definitionMode);
    });

    const uniPanel = $("sg-uniform-panel");
    const indPanel = $("sg-individual-panel");
    if (uniPanel) uniPanel.classList.toggle("hidden", appState.sg.definitionMode !== "uniform");
    if (indPanel) indPanel.classList.toggle("hidden", appState.sg.definitionMode !== "individual");

    if (N > 0) {
      if (appState.sg.spacingMode === "uniform") {
        sgSyncUniformPositionsIntoItems();
      }
      sgRenderAxialBarAndPositions();
      if (appState.sg.definitionMode === "individual") {
        sgRenderIndividualPanel();
      }
    }
    sgUpdateDirectKAndVaneUI();
    sgUpdateDeletePresetButton();
  }

  function sgSetNGrids(newN, { patch = true } = {}) {
    const N = Math.max(0, Math.min(50, parseInt(newN, 10) || 0));
    const prevN = appState.sg.nGrids;
    const H = sgGetActiveHeight();
    appState.sg.nGrids = N;
    if (N === 0) {
      appState.sg.items = [];
      appState.sg.bottomEndDist = null;
      appState.sg.topEndDist = null;
      if ($("spacer_grid_preset")) $("spacer_grid_preset").value = "";
    } else {
      if (prevN === 0 || (appState.sg.spacingMode === "uniform" && appState.sg.bottomEndDist == null)) {
        const defMargin = Number((H / (N + 1)).toFixed(5));
        appState.sg.bottomEndDist = defMargin;
        appState.sg.topEndDist = defMargin;
      }
      if (appState.sg.spacingMode === "uniform") {
        sgSyncUniformPositionsIntoItems();
      } else {
        const zs = sgComputeUniformPositions(H, N, appState.sg.bottomEndDist, appState.sg.topEndDist);
        while (appState.sg.items.length < N) {
          const idx = appState.sg.items.length;
          const seed = appState.sg.items.length
            ? { ...appState.sg.items[appState.sg.items.length - 1], z_center: zs[idx] }
            : sgBuildUniformTemplateItem(zs[idx]);
          appState.sg.items.push(seed);
        }
        appState.sg.items.length = N;
        appState.sg.bottomEndDist = appState.sg.items[0].z_center;
        appState.sg.topEndDist = Number(Math.max(0, H - appState.sg.items[N - 1].z_center).toFixed(5));
      }
      if ($("spacer_grid_preset")) $("spacer_grid_preset").value = "";
    }
    sgRenderAll();
    if (patch) schedulePatchFromSidebar();
  }

  function sgApplyPresetSelection(presetId) {
    sgUpdateDeletePresetButton();
    if (!presetId) return;
    const preset = (appState.spacerGridPresets || []).find((p) => p.id === presetId);
    if (!preset) return;
    const H = sgGetActiveHeight();
    const refH = Number(preset.reference_height || 3.66);
    const scale = preset.scale_with_height && refH > 0 ? (H / refH) : 1.0;

    appState.suppressPatch = true;
    try {
      const N = Number(preset.n_grids || 0);
      appState.sg.nGrids = N;
      appState.sg.spacingMode = preset.spacing_mode === "individual" ? "individual" : "uniform";
      appState.sg.definitionMode = preset.definition_mode === "individual" ? "individual" : "uniform";
      appState.sg.selectedIdx = 0;

      if ($("decay_superposition") && preset.decay_superposition) {
        $("decay_superposition").value = preset.decay_superposition;
      }

      if (N === 0) {
        appState.sg.items = [];
        appState.sg.bottomEndDist = null;
        appState.sg.topEndDist = null;
      } else if (Array.isArray(preset.items) && preset.items.length > 0) {
        appState.sg.items = preset.items.map((it) => {
          const lm = it.loss_model || "direct";
          return {
            z_center: Number((Number(it.z_center || 0) * scale).toFixed(5)),
            grid_type: it.grid_type || "mv",
            loss_model: lm,
            k_loss: lm === "direct" ? (it.k_loss != null ? Number(it.k_loss) : 0.9) : null,
            strap_height_mm: it.strap_height_mm != null ? Number(it.strap_height_mm) : (it.strap_height != null ? Number(it.strap_height) * 1e3 : 40.0),
            strap_thickness_mm: it.strap_thickness_mm != null ? Number(it.strap_thickness_mm) : (it.strap_thickness != null ? Number(it.strap_thickness) * 1e3 : null),
            blockage_ratio: it.blockage_ratio != null ? Number(it.blockage_ratio) : 0.22,
            eps_strap: it.eps_strap != null ? Number(it.eps_strap) : 0.14,
            eps_spring: it.eps_spring != null ? Number(it.eps_spring) : 0.05,
            eps_dimple: it.eps_dimple != null ? Number(it.eps_dimple) : 0.0,
            eps_weld_up: it.eps_weld_up != null ? Number(it.eps_weld_up) : 0.0,
            eps_weld_down: it.eps_weld_down != null ? Number(it.eps_weld_down) : 0.0,
            eps_vane: it.eps_vane != null ? Number(it.eps_vane) : 0.0,
            strap_shape: it.strap_shape || "straight",
            spring_shape: it.spring_shape || "horizontal",
            dimple_shape: it.dimple_shape || "horizontal",
            vane_pattern: it.vane_pattern || "none",
            vane_angle_deg: it.vane_angle_deg != null ? Number(it.vane_angle_deg) : 0.0,
            vane_drag_type: it.vane_drag_type || "none",
            chun_oh_form_mode: it.chun_oh_form_mode || "component_sum",
            mixing_decay_model: it.mixing_decay_model || "exponential",
            delta_beta_mv: it.delta_beta_mv != null ? Number(it.delta_beta_mv) : 0.0,
            decay_length_mix_dh: it.decay_length_mix_dh != null ? Number(it.decay_length_mix_dh) : 12.0,
            decay_length_vane_dh: it.decay_length_vane_dh != null ? Number(it.decay_length_vane_dh) : 8.0,
            vane_decay_near_weight: it.vane_decay_near_weight != null ? Number(it.vane_decay_near_weight) : 0.0,
            decay_length_vane_near_dh: it.decay_length_vane_near_dh != null ? Number(it.decay_length_vane_near_dh) : 2.0,
            tdc: it.tdc != null ? Number(it.tdc) : 0.0,
            template: it.template || "",
          };
        });
        appState.sg.bottomEndDist = appState.sg.items[0].z_center;
        appState.sg.topEndDist = Number(Math.max(0, H - appState.sg.items[appState.sg.items.length - 1].z_center).toFixed(5));
        const first = appState.sg.items[0];
        if ($("sg_grid_type")) $("sg_grid_type").value = first.grid_type || "mv";
        if ($("grid_loss_model")) $("grid_loss_model").value = first.loss_model || "direct";
        if ($("sg_k_loss")) $("sg_k_loss").value = first.k_loss != null ? String(first.k_loss) : "";
        if ($("vane_pattern")) $("vane_pattern").value = first.vane_pattern || "checkerboard_swirl";
      } else {
        const ug = preset.uniform_grid || {};
        const lm = ug.loss_model || "direct";
        if ($("sg_grid_type")) $("sg_grid_type").value = ug.grid_type || "mv";
        if ($("grid_loss_model")) $("grid_loss_model").value = lm;
        if ($("sg_k_loss")) $("sg_k_loss").value = lm === "direct" && ug.k_loss != null ? String(ug.k_loss) : "";
        if ($("vane_pattern")) $("vane_pattern").value = ug.vane_pattern || "checkerboard_swirl";
        if ($("grid_strap_height_mm") && ug.strap_height_mm != null) $("grid_strap_height_mm").value = String(ug.strap_height_mm);
        if ($("grid_strap_thickness_mm") && ug.strap_thickness_mm != null) $("grid_strap_thickness_mm").value = String(ug.strap_thickness_mm);
        if ($("grid_blockage_ratio") && ug.blockage_ratio != null) $("grid_blockage_ratio").value = String(ug.blockage_ratio);
        if ($("grid_eps_strap") && ug.eps_strap != null) $("grid_eps_strap").value = String(ug.eps_strap);
        if ($("grid_eps_spring") && ug.eps_spring != null) $("grid_eps_spring").value = String(ug.eps_spring);
        if ($("grid_eps_dimple") && ug.eps_dimple != null) $("grid_eps_dimple").value = String(ug.eps_dimple);
        if ($("grid_eps_vane") && ug.eps_vane != null) $("grid_eps_vane").value = String(ug.eps_vane);
        if ($("grid_vane_angle_deg") && ug.vane_angle_deg != null) $("grid_vane_angle_deg").value = String(ug.vane_angle_deg);
        if ($("grid_delta_beta_mv") && ug.delta_beta_mv != null) $("grid_delta_beta_mv").value = String(ug.delta_beta_mv);
        if ($("grid_template")) $("grid_template").value = preset.uniform_template || ug.template || "";

        appState.sg.bottomEndDist = preset.bottom_end_distance != null ? Number((Number(preset.bottom_end_distance) * scale).toFixed(5)) : Number((H / (N + 1)).toFixed(5));
        appState.sg.topEndDist = preset.top_end_distance != null ? Number((Number(preset.top_end_distance) * scale).toFixed(5)) : Number((H / (N + 1)).toFixed(5));
        appState.sg.items = [];
        sgSyncUniformPositionsIntoItems();
      }
      sgRenderAll();
    } finally {
      appState.suppressPatch = false;
    }
    schedulePatchFromSidebar();
    showToast(`Loaded spacer-grid preset "${preset.name || preset.id}".`, "ok");
  }

  function sgValidateDirectKBeforeRun() {
    if (appState.caseMode === "psbt" || appState.sg.nGrids <= 0) return null;
    if (appState.sg.definitionMode === "uniform") {
      const lm = $("grid_loss_model") ? $("grid_loss_model").value : "direct";
      if (lm === "direct") {
        const kv = parseFloat($("sg_k_loss") ? $("sg_k_loss").value : "");
        if (!Number.isFinite(kv) || kv < 0) {
          sgUpdateDirectKAndVaneUI();
          return "Grid loss model is Direct (K_loss): please enter a valid K_loss >= 0 before running.";
        }
      }
    } else {
      for (let i = 0; i < appState.sg.items.length; i++) {
        const it = appState.sg.items[i];
        if ((it.loss_model || "direct") === "direct") {
          const kv = Number(it.k_loss);
          if (it.k_loss === null || it.k_loss === undefined || it.k_loss === "" || !Number.isFinite(kv) || kv < 0) {
            appState.sg.selectedIdx = i;
            sgRenderIndividualPanel();
            return `Grid #${i + 1} uses Direct (K_loss): please enter a valid K_loss >= 0 before running.`;
          }
        }
      }
    }
    return null;
  }

  async function sgSaveUserPreset() {
    const rawName = ($("sg-save-preset-name") ? $("sg-save-preset-name").value : "").trim();
    if (!rawName) {
      showToast("Enter a preset name / ID to save.", "warn");
      return;
    }
    const errMsg = sgValidateDirectKBeforeRun();
    if (errMsg) {
      showToast(errMsg, "err");
      return;
    }
    const H = sgGetActiveHeight();
    const N = appState.sg.nGrids;
    const payload = {
      id: rawName,
      name: rawName,
      description: ($("sg-save-preset-desc") ? $("sg-save-preset-desc").value : "").trim() || `${N} spacer grids (${appState.sg.definitionMode})`,
      reference_height: H,
      scale_with_height: $("sg-save-preset-scale") ? $("sg-save-preset-scale").checked : true,
      n_grids: N,
      spacing_mode: appState.sg.spacingMode,
      bottom_end_distance: appState.sg.bottomEndDist,
      top_end_distance: appState.sg.topEndDist,
      definition_mode: appState.sg.definitionMode,
      decay_superposition: $("decay_superposition") ? $("decay_superposition").value : "max",
      overwrite: true,
    };
    if (N > 0) {
      if (appState.sg.definitionMode === "uniform" && appState.sg.spacingMode === "uniform") {
        payload.uniform_grid = sgBuildUniformTemplateItem(0);
        delete payload.uniform_grid.z_center;
      } else {
        payload.items = appState.sg.items.map((it) => ({ ...it }));
      }
    }
    try {
      const resp = await fetch("/api/grid-presets/save", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await resp.json();
      if (!resp.ok || !data.ok) {
        showToast(data.error || "Failed to save spacer-grid preset.", "err");
        return;
      }
      appState.spacerGridPresets = data.presets || [];
      if (data.user_dir) appState.gridPresetsDirs.user = data.user_dir;
      const savedId = data.preset ? data.preset.id : rawName;
      populateSpacerGridPresetsDropdown(savedId);
      if ($("sg-save-preset-box")) $("sg-save-preset-box").classList.add("hidden");
      showToast(`Saved user preset "${savedId}.yaml" in ${data.user_dir}.`, "ok");
    } catch (err) {
      showToast(`Save failed: ${err.message}`, "err");
    }
  }

  async function sgDeleteSelectedUserPreset() {
    const sel = $("spacer_grid_preset");
    if (!sel || !sel.value) return;
    const pid = sel.value;
    try {
      const resp = await fetch("/api/grid-presets/delete", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ id: pid }),
      });
      const data = await resp.json();
      if (!resp.ok || !data.ok) {
        showToast(data.error || "Failed to delete preset.", "err");
        return;
      }
      appState.spacerGridPresets = data.presets || [];
      populateSpacerGridPresetsDropdown("");
      showToast(`Deleted user preset "${pid}".`, "ok");
    } catch (err) {
      showToast(`Delete failed: ${err.message}`, "err");
    }
  }

  function bindSpacerGridEvents() {
    if ($("spacer_grid_preset")) {
      $("spacer_grid_preset").addEventListener("change", () => {
        sgApplyPresetSelection($("spacer_grid_preset").value);
      });
    }
    if ($("btn-sg-save-preset-toggle")) {
      $("btn-sg-save-preset-toggle").addEventListener("click", () => {
        const box = $("sg-save-preset-box");
        if (box) box.classList.toggle("hidden");
      });
    }
    if ($("btn-sg-save-preset-cancel")) {
      $("btn-sg-save-preset-cancel").addEventListener("click", () => {
        if ($("sg-save-preset-box")) $("sg-save-preset-box").classList.add("hidden");
      });
    }
    if ($("btn-sg-save-preset-confirm")) {
      $("btn-sg-save-preset-confirm").addEventListener("click", sgSaveUserPreset);
    }
    if ($("btn-sg-delete-preset")) {
      $("btn-sg-delete-preset").addEventListener("click", sgDeleteSelectedUserPreset);
    }
    if ($("sg_n_grids")) {
      $("sg_n_grids").addEventListener("change", () => sgSetNGrids($("sg_n_grids").value));
      $("sg_n_grids").addEventListener("input", () => sgSetNGrids($("sg_n_grids").value));
    }
    if ($("height_m")) {
      $("height_m").addEventListener("change", () => {
        if (appState.sg.nGrids > 0 && appState.sg.spacingMode === "uniform") {
          sgSyncUniformPositionsIntoItems();
          sgRenderAxialBarAndPositions();
        }
      });
    }
    document.querySelectorAll("[data-sg-spacing]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const mode = btn.dataset.sgSpacing || "uniform";
        if (mode === appState.sg.spacingMode) return;
        appState.sg.spacingMode = mode;
        if (mode === "uniform") {
          sgSyncUniformPositionsIntoItems();
        }
        if ($("spacer_grid_preset")) $("spacer_grid_preset").value = "";
        sgRenderAll();
        schedulePatchFromSidebar();
      });
    });
    if ($("btn-sg-auto-margins")) {
      $("btn-sg-auto-margins").addEventListener("click", () => {
        const H = sgGetActiveHeight();
        const N = appState.sg.nGrids;
        if (N <= 0) return;
        const m = Number((H / (N + 1)).toFixed(5));
        appState.sg.bottomEndDist = m;
        appState.sg.topEndDist = m;
        if ($("spacer_grid_preset")) $("spacer_grid_preset").value = "";
        sgRenderAll();
        schedulePatchFromSidebar();
      });
    }
    if ($("sg_bottom_end_distance")) {
      $("sg_bottom_end_distance").addEventListener("change", () => {
        const H = sgGetActiveHeight();
        const v = parseFloat($("sg_bottom_end_distance").value);
        if (!Number.isFinite(v) || v < 0 || v > H) return;
        appState.sg.bottomEndDist = Number(v.toFixed(5));
        if (appState.sg.nGrids === 1) {
          appState.sg.topEndDist = Number(Math.max(0, H - v).toFixed(5));
        }
        if (appState.sg.spacingMode === "individual" && appState.sg.items.length > 0) {
          appState.sg.items[0].z_center = appState.sg.bottomEndDist;
        }
        if ($("spacer_grid_preset")) $("spacer_grid_preset").value = "";
        sgRenderAll();
        schedulePatchFromSidebar();
      });
    }
    if ($("sg_top_end_distance")) {
      $("sg_top_end_distance").addEventListener("change", () => {
        const H = sgGetActiveHeight();
        const v = parseFloat($("sg_top_end_distance").value);
        if (!Number.isFinite(v) || v < 0 || v > H) return;
        appState.sg.topEndDist = Number(v.toFixed(5));
        if (appState.sg.nGrids === 1) {
          appState.sg.bottomEndDist = Number(Math.max(0, H - v).toFixed(5));
        }
        if (appState.sg.spacingMode === "individual" && appState.sg.items.length > 0) {
          appState.sg.items[appState.sg.items.length - 1].z_center = Number(Math.max(0, H - v).toFixed(5));
        }
        if ($("spacer_grid_preset")) $("spacer_grid_preset").value = "";
        sgRenderAll();
        schedulePatchFromSidebar();
      });
    }
    document.querySelectorAll("[data-sg-defmode]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const mode = btn.dataset.sgDefmode || "uniform";
        if (mode === appState.sg.definitionMode) return;
        const H = sgGetActiveHeight();
        const N = appState.sg.nGrids;
        appState.sg.definitionMode = mode;
        if (mode === "individual") {
          const zs = appState.sg.items.length === N
            ? appState.sg.items.map((it) => it.z_center)
            : sgComputeUniformPositions(H, N, appState.sg.bottomEndDist, appState.sg.topEndDist);
          appState.sg.items = zs.map((z) => sgBuildUniformTemplateItem(z));
          appState.sg.selectedIdx = 0;
        } else if (appState.sg.items.length > 0) {
          const first = appState.sg.items[0];
          if ($("sg_grid_type")) $("sg_grid_type").value = first.grid_type || "mv";
          if ($("grid_loss_model")) $("grid_loss_model").value = first.loss_model || "direct";
          if ($("sg_k_loss")) $("sg_k_loss").value = first.k_loss != null ? String(first.k_loss) : "";
          if ($("vane_pattern")) $("vane_pattern").value = first.vane_pattern || "checkerboard_swirl";
        }
        if ($("spacer_grid_preset")) $("spacer_grid_preset").value = "";
        sgRenderAll();
        schedulePatchFromSidebar();
      });
    });

    // Uniform panel dynamic controls
    if ($("grid_loss_model")) {
      $("grid_loss_model").addEventListener("change", () => {
        if ($("spacer_grid_preset")) $("spacer_grid_preset").value = "";
        sgUpdateDirectKAndVaneUI();
      });
    }
    if ($("sg_k_loss")) {
      $("sg_k_loss").addEventListener("input", sgUpdateDirectKAndVaneUI);
    }
    if ($("sg_grid_type")) {
      $("sg_grid_type").addEventListener("change", () => {
        const gType = $("sg_grid_type").value;
        if (gType === "ifm") {
          if ($("grid_strap_height_mm")) $("grid_strap_height_mm").value = "25";
          if ($("grid_eps_spring")) $("grid_eps_spring").value = "0";
          if ($("grid_eps_dimple")) $("grid_eps_dimple").value = "0";
        } else if (SG_NO_VANE_TYPES.has(gType)) {
          if ($("vane_pattern")) $("vane_pattern").value = "none";
          if ($("grid_eps_vane")) $("grid_eps_vane").value = "0";
          if ($("grid_vane_angle_deg")) $("grid_vane_angle_deg").value = "0";
          if ($("grid_delta_beta_mv")) $("grid_delta_beta_mv").value = "0";
        } else if (gType === "mv" && $("vane_pattern") && $("vane_pattern").value === "none") {
          $("vane_pattern").value = "checkerboard_swirl";
        }
        if ($("spacer_grid_preset")) $("spacer_grid_preset").value = "";
        sgUpdateDirectKAndVaneUI();
        sgRenderAxialBarAndPositions();
      });
    }

    // Individual item editor controls
    if ($("sgi_template")) {
      $("sgi_template").addEventListener("change", () => {
        const tplName = $("sgi_template").value;
        if (!tplName || !appState.databases) return;
        const tpl = (appState.databases.grid_templates || []).find((t) => t.name === tplName);
        if (!tpl || !tpl.fields || !appState.sg.items.length) return;
        const cur = appState.sg.items[appState.sg.selectedIdx];
        const f = tpl.fields;
        cur.template = tplName;
        if (f.grid_type) cur.grid_type = f.grid_type;
        if (f.loss_model) cur.loss_model = f.loss_model;
        if (f.k_loss != null) cur.k_loss = cur.loss_model === "direct" ? Number(f.k_loss) : null;
        if (f.strap_height_mm != null) cur.strap_height_mm = Number(f.strap_height_mm);
        if (f.strap_thickness_mm != null) cur.strap_thickness_mm = Number(f.strap_thickness_mm);
        if (f.blockage_ratio != null) cur.blockage_ratio = Number(f.blockage_ratio);
        if (f.eps_strap != null) cur.eps_strap = Number(f.eps_strap);
        if (f.eps_spring != null) cur.eps_spring = Number(f.eps_spring);
        if (f.eps_dimple != null) cur.eps_dimple = Number(f.eps_dimple);
        if (f.eps_weld_up != null) cur.eps_weld_up = Number(f.eps_weld_up);
        if (f.eps_weld_down != null) cur.eps_weld_down = Number(f.eps_weld_down);
        if (f.eps_vane != null) cur.eps_vane = Number(f.eps_vane);
        if (f.strap_shape) cur.strap_shape = f.strap_shape;
        if (f.spring_shape) cur.spring_shape = f.spring_shape;
        if (f.dimple_shape) cur.dimple_shape = f.dimple_shape;
        if (f.vane_pattern) cur.vane_pattern = f.vane_pattern;
        if (f.vane_angle_deg != null) cur.vane_angle_deg = Number(f.vane_angle_deg);
        if (f.vane_drag_type) cur.vane_drag_type = f.vane_drag_type;
        if (f.chun_oh_form_mode) cur.chun_oh_form_mode = f.chun_oh_form_mode;
        if (f.mixing_decay_model) cur.mixing_decay_model = f.mixing_decay_model;
        if (f.delta_beta_mv != null) cur.delta_beta_mv = Number(f.delta_beta_mv);
        if (f.decay_length_mix_dh != null) cur.decay_length_mix_dh = Number(f.decay_length_mix_dh);
        if (f.decay_length_vane_dh != null) cur.decay_length_vane_dh = Number(f.decay_length_vane_dh);
        if (f.tdc != null) cur.tdc = Number(f.tdc);
        if ($("spacer_grid_preset")) $("spacer_grid_preset").value = "";
        sgRenderIndividualPanel();
        sgRenderAxialBarAndPositions();
        schedulePatchFromSidebar();
      });
    }

    const sgiFieldIds = [
      "sgi_grid_type", "sgi_loss_model", "sgi_k_loss",
      "sgi_strap_height_mm", "sgi_strap_thickness_mm", "sgi_blockage_ratio",
      "sgi_vane_pattern", "sgi_vane_angle_deg", "sgi_eps_vane", "sgi_delta_beta_mv",
      "sgi_tdc", "sgi_mixing_decay_model", "sgi_strap_shape", "sgi_spring_shape",
      "sgi_dimple_shape", "sgi_vane_drag_type", "sgi_chun_oh_form_mode",
      "sgi_eps_strap", "sgi_eps_spring", "sgi_eps_dimple", "sgi_eps_weld_up",
      "sgi_eps_weld_down", "sgi_decay_length_mix_dh", "sgi_decay_length_vane_dh",
    ];
    for (const sid of sgiFieldIds) {
      const el = $(sid);
      if (!el) continue;
      const handler = () => {
        if (sid === "sgi_grid_type") {
          const gt = el.value;
          if (gt === "ifm") {
            if ($("sgi_strap_height_mm")) $("sgi_strap_height_mm").value = "25";
            if ($("sgi_eps_spring")) $("sgi_eps_spring").value = "0";
            if ($("sgi_eps_dimple")) $("sgi_eps_dimple").value = "0";
            if ($("sgi_vane_pattern") && $("sgi_vane_pattern").value === "none") $("sgi_vane_pattern").value = "checkerboard_swirl";
            if ($("sgi_vane_angle_deg") && parseFloat($("sgi_vane_angle_deg").value) === 0) $("sgi_vane_angle_deg").value = "28";
            if ($("sgi_eps_vane") && parseFloat($("sgi_eps_vane").value) === 0) $("sgi_eps_vane").value = "0.07";
          } else if (SG_NO_VANE_TYPES.has(gt)) {
            if ($("sgi_vane_pattern")) $("sgi_vane_pattern").value = "none";
            if ($("sgi_vane_angle_deg")) $("sgi_vane_angle_deg").value = "0";
            if ($("sgi_eps_vane")) $("sgi_eps_vane").value = "0";
            if ($("sgi_delta_beta_mv")) $("sgi_delta_beta_mv").value = "0";
          } else if (gt === "mv" && $("sgi_vane_pattern") && $("sgi_vane_pattern").value === "none") {
            $("sgi_vane_pattern").value = "checkerboard_swirl";
            if ($("sgi_vane_angle_deg") && parseFloat($("sgi_vane_angle_deg").value) === 0) $("sgi_vane_angle_deg").value = "28";
            if ($("sgi_eps_vane") && parseFloat($("sgi_eps_vane").value) === 0) $("sgi_eps_vane").value = "0.06";
            if ($("sgi_delta_beta_mv") && parseFloat($("sgi_delta_beta_mv").value) === 0) $("sgi_delta_beta_mv").value = "0.018";
          }
        }
        sgReadSelectedItemFromEditor();
        sgUpdateDirectKAndVaneUI();
        if ($("spacer_grid_preset")) $("spacer_grid_preset").value = "";
        sgRenderIndividualPanel();
        sgRenderAxialBarAndPositions();
        schedulePatchFromSidebar();
      };
      el.addEventListener("change", handler);
      if (sid === "sgi_k_loss") el.addEventListener("input", () => {
        sgReadSelectedItemFromEditor();
        sgUpdateDirectKAndVaneUI();
      });
    }

    if ($("btn-sg-apply-model-all")) {
      $("btn-sg-apply-model-all").addEventListener("click", () => {
        if (!appState.sg.items.length) return;
        sgReadSelectedItemFromEditor();
        const cur = appState.sg.items[appState.sg.selectedIdx];
        for (const it of appState.sg.items) {
          it.loss_model = cur.loss_model;
          if (cur.loss_model === "direct") {
            it.k_loss = cur.k_loss != null ? cur.k_loss : (it.k_loss != null ? it.k_loss : 0.9);
          } else {
            it.k_loss = null;
          }
        }
        sgRenderIndividualPanel();
        schedulePatchFromSidebar();
        showToast(`Applied loss model "${cur.loss_model}" to all ${appState.sg.items.length} grids.`, "ok");
      });
    }
    if ($("btn-sg-copy-to-all")) {
      $("btn-sg-copy-to-all").addEventListener("click", () => {
        if (!appState.sg.items.length) return;
        sgReadSelectedItemFromEditor();
        const cur = appState.sg.items[appState.sg.selectedIdx];
        appState.sg.items = appState.sg.items.map((it) => ({ ...cur, z_center: it.z_center }));
        sgRenderIndividualPanel();
        sgRenderAxialBarAndPositions();
        schedulePatchFromSidebar();
        showToast(`Copied Grid #${appState.sg.selectedIdx + 1} settings to all ${appState.sg.items.length} grids.`, "ok");
      });
    }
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
      solveLbl.textContent = `1D radial conduction (${fTxt} + ${cTxt})`;
    }

    if (!card) return;
    if (!fm && !cm) {
      card.innerHTML = "Custom materials will be loaded from <code>materials_db</code>.";
      return;
    }
    const parts = [];
    if (fm) {
      const porTxt = fm.porosity !== null && fm.porosity !== undefined ? ` · p=${fm.porosity}` : "";
      parts.push(
        `<div><strong>Fuel:</strong> ${escapeHtmlText(fm.display_name)} ` +
          `(<code>${escapeHtmlText(fm.law)}</code>${porTxt})<br>` +
          `k(600K)=<strong>${fm.k_600}</strong> · k(1200K)=<strong>${fm.k_1200}</strong> W/(m·K) · ` +
          `α=${Number(fm.alpha_linear).toExponential(1)} K⁻¹</div>`
      );
    }
    if (cm) {
      parts.push(
        `<div style="margin-top:4px;"><strong>Clad:</strong> ${escapeHtmlText(cm.display_name)} ` +
          `(<code>${escapeHtmlText(cm.law)}</code>)<br>` +
          `k(600K)=<strong>${cm.k_600}</strong> · k(1200K)=<strong>${cm.k_1200}</strong> W/(m·K) · ` +
          `α=${Number(cm.alpha_linear).toExponential(1)} K⁻¹</div>`
      );
    }
    if (fm && fm.citation) {
      parts.push(`<div style="margin-top:4px;font-size:10px;opacity:0.85;">Source: ${escapeHtmlText(fm.citation)}</div>`);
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
      : `<div><strong>Chun &amp; Oh (1998) / In et al. (2002) — Active drag C<sub>d</sub>:</strong></div>`;
    card.innerHTML =
      tplLine +
      `<div style="margin-top:3px;">Strap (<code>${escapeHtmlText(strapSh)}</code>)=<strong>${cdStrap}</strong> · ` +
      `Spring (<code>${escapeHtmlText(springSh)}</code>)=<strong>${cdSpring}</strong> · ` +
      `Dimple (<code>${escapeHtmlText(dimpleSh)}</code>)=<strong>${cdDimple}</strong></div>` +
      `<div>Welds up/down=<strong>${cdWUp}/${cdWDn}</strong> · ` +
      `Vane (<code>${escapeHtmlText(vaneKey)}</code>)=<strong>${cdVane}</strong></div>`;
  }

  function fillGridFieldsFromTemplate() {
    const db = appState.databases;
    const tplName = $("grid_template") ? $("grid_template").value : "";
    if (!db || !tplName) return;
    const tpl = (db.grid_templates || []).find((t) => t.name === tplName);
    if (!tpl || !tpl.fields) return;
    const f = tpl.fields;
    if (f.grid_type && $("sg_grid_type")) {
      $("sg_grid_type").value = f.grid_type;
    }
    if (f.loss_model && $("grid_loss_model")) {
      $("grid_loss_model").value = f.loss_model;
    }
    if (f.k_loss !== undefined && f.k_loss !== null && $("sg_k_loss")) {
      $("sg_k_loss").value = String(f.k_loss);
    }
    if (f.vane_pattern && $("vane_pattern")) {
      $("vane_pattern").value = f.vane_pattern;
    }
    const mapPairs = [
      ["grid_strap_thickness_mm", f.strap_thickness_mm],
      ["grid_strap_height_mm", f.strap_height_mm],
      ["grid_strap_shape", f.strap_shape],
      ["grid_spring_shape", f.spring_shape],
      ["grid_dimple_shape", f.dimple_shape],
      ["grid_blockage_ratio", f.blockage_ratio],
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
      ["grid_delta_beta_mv", f.delta_beta_mv],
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
    sgUpdateDirectKAndVaneUI();
    sgRenderAxialBarAndPositions();
    updateAdvancedOverrideBadge();
    schedulePatchFromSidebar();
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
      "grid_blockage_ratio", "grid_eps_strap", "grid_eps_spring", "grid_eps_dimple",
      "grid_eps_weld_up", "grid_eps_weld_down", "grid_eps_vane",
      "grid_vane_angle_deg", "grid_vane_drag_type", "grid_chun_oh_form_mode",
      "grid_mixing_decay_model", "grid_delta_beta_mv", "grid_decay_length_mix_dh",
      "grid_decay_length_vane_dh", "grid_vane_decay_near_weight",
      "grid_decay_length_vane_near_dh",
    ];
    for (const id of clearIds) {
      const el = $(id);
      if (el) el.value = "";
    }
    if ($("friction_model")) $("friction_model").value = "mcadams";
    if ($("heat_transfer_model")) $("heat_transfer_model").value = "dittus_boelter";
    if ($("boiling_htc_model")) $("boiling_htc_model").value = "thom";
    if ($("two_phase_friction_model")) $("two_phase_friction_model").value = "muller_steinhagen_heck";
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
    if ($("parallel_mode")) $("parallel_mode").value = "auto";
    if ($("parallel_threads")) $("parallel_threads").value = "";
    if ($("parallel_threading_layer")) $("parallel_threading_layer").value = "default";
    if ($("parallel_min_channels")) $("parallel_min_channels").value = "64";
    if ($("parallel_min_rods")) $("parallel_min_rods").value = "64";
    if ($("parallel_guard_blas")) $("parallel_guard_blas").checked = true;
    if ($("mpi_enabled")) $("mpi_enabled").checked = false;
    if ($("mpi_ranks")) $("mpi_ranks").value = "1";
    if ($("mpi_partitioner")) $("mpi_partitioner").value = "auto";
    if ($("mpi_launcher")) $("mpi_launcher").value = "auto";
    if ($("mpi_hostfile")) $("mpi_hostfile").value = "";
    if ($("mpi_map_by")) $("mpi_map_by").value = "";
    if ($("mpi_bind_to")) $("mpi_bind_to").value = "";
    if ($("mpi_wsl_distro")) $("mpi_wsl_distro").value = "";
    if ($("mpi_oversubscribe")) $("mpi_oversubscribe").checked = false;
    if ($("mpi_vtk_distributed")) $("mpi_vtk_distributed").checked = false;
    if ($("mpi_auto_launch")) $("mpi_auto_launch").checked = false;

    renderMaterialAuditCard();
    renderGridAuditCard();
    updateAdvancedOverrideBadge();
  }

  function renderParallelEnvCard(info) {
    const card = $("parallel-env-card");
    if (!card) return;
    if (!info) {
      card.textContent = "Parallel environment info unavailable.";
      return;
    }
    const rt = info.runtime || info;
    const launchers = info.launchers || {};
    const cpus = rt.cpu_count ?? "?";
    const nbThreads = rt.numba_threads_current ?? rt.numba_threads_max ?? "?";
    const nbLayer = rt.numba_threading_layer || "default";
    const mpi4py = rt.mpi4py_available
      ? (rt.mpi_runtime_library_available === false ? "installed (missing MPI DLL!)" : "installed")
      : "not installed";
    const pymetis = rt.pymetis_available ? "installed" : "native BFS/coarse";
    const availLaunchers = ["mpirun", "mpiexec", "srun"].filter((k) => Boolean(launchers[k]));
    const wslStatus = launchers.wsl_openmpi_available
      ? `ready (${launchers.wsl_flavor || "openmpi"})`
      : (launchers.wsl_available ? "WSL found (no mpirun)" : "unavailable");
    const hintHtml = info.install_hint
      ? `<br/><span style="color:var(--warn-fg, #b45309);">${info.install_hint}</span>`
      : "";
    card.innerHTML =
      `<strong>CPU:</strong> ${cpus} cores · <strong>Numba:</strong> ${nbThreads} threads (${nbLayer})<br/>` +
      `<strong>mpi4py:</strong> ${mpi4py} · <strong>Partitioner:</strong> ${pymetis}<br/>` +
      `<strong>Launchers:</strong> ${availLaunchers.length ? availLaunchers.join(", ") : "none"} · <strong>WSL OpenMPI:</strong> ${wslStatus}` +
      hintHtml;
  }

  async function refreshParallelEnvInfo() {
    try {
      const resp = await fetch("/api/parallel/info");
      const data = await resp.json();
      if (resp.ok) {
        appState.parallelInfo = data;
        renderParallelEnvCard(data);
      }
    } catch (err) {
      const card = $("parallel-env-card");
      if (card) card.textContent = `Error refreshing parallel info: ${err.message}`;
    }
  }

  async function generateParallelJobScript() {
    const prev = $("parallel-jobscript-preview");
    const copyBtn = $("parallel-copy-jobscript-btn");
    const dlBtn = $("parallel-download-jobscript-btn");
    try {
      const ranksVal = Math.max(1, parseInt(($("mpi_ranks") && $("mpi_ranks").value) || "4", 10) || 4);
      const thrRaw = $("parallel_threads") ? $("parallel_threads").value.trim() : "";
      const body = {
        scheduler: ($("hpc_scheduler") && $("hpc_scheduler").value) || "slurm",
        ranks: ranksVal,
        threads_per_rank: thrRaw ? parseInt(thrRaw, 10) : 1,
        nodes: Math.max(1, parseInt(($("hpc_nodes") && $("hpc_nodes").value) || "1", 10) || 1),
        job_name: ($("case_name") && $("case_name").value.trim()) || "pysubchannel",
        input_file: appState.activeFilename || "case.yaml",
        partitioner: ($("mpi_partitioner") && $("mpi_partitioner").value) || "auto",
        launcher: ($("mpi_launcher") && $("mpi_launcher").value) || "auto",
        hostfile: ($("mpi_hostfile") && $("mpi_hostfile").value.trim()) || "",
        map_by: ($("mpi_map_by") && $("mpi_map_by").value.trim()) || "",
        bind_to: ($("mpi_bind_to") && $("mpi_bind_to").value.trim()) || "",
        oversubscribe: Boolean($("mpi_oversubscribe") && $("mpi_oversubscribe").checked),
        wsl_distro: ($("mpi_wsl_distro") && $("mpi_wsl_distro").value.trim()) || "",
        vtk_distributed: Boolean($("mpi_vtk_distributed") && $("mpi_vtk_distributed").checked),
      };
      const resp = await fetch("/api/parallel/job-script", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || "Failed to generate job script.");
      appState.lastJobScript = data;
      if (prev) {
        prev.textContent = data.script || "";
        prev.classList.remove("hidden");
      }
      if (copyBtn) copyBtn.classList.remove("hidden");
      if (dlBtn) dlBtn.classList.remove("hidden");
    } catch (err) {
      showError(`Job script generation failed: ${err.message}`);
    }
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
    if ($("friction_model") && $("friction_model").value !== "mcadams") count += 1;
    if ($("heat_transfer_model") && $("heat_transfer_model").value !== "dittus_boelter") count += 1;
    if ($("boiling_htc_model") && $("boiling_htc_model").value !== "thom") count += 1;
    if ($("two_phase_friction_model") && $("two_phase_friction_model").value !== "muller_steinhagen_heck") count += 1;
    if ($("subcooled_boiling_model") && $("subcooled_boiling_model").value !== "bowring") count += 1;
    if ($("two_phase_mixing_model") && $("two_phase_mixing_model").value !== "beus") count += 1;
    if ($("void_drift_model") && $("void_drift_model").value !== "none") count += 1;
    if ($("chf_model") && $("chf_model").value !== "epri") count += 1;
    if ($("parallel_mode") && $("parallel_mode").value !== "auto") count += 1;
    if ($("parallel_threads") && $("parallel_threads").value.trim() !== "") count += 1;
    if ($("mpi_enabled") && $("mpi_enabled").checked) count += 1;
    if ($("mpi_ranks") && parseInt($("mpi_ranks").value, 10) > 1) count += 1;

    if (count > 0) {
      badge.textContent = `${count} active`;
      badge.classList.add("has-overrides");
    } else {
      badge.textContent = "default";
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
    // v0.5.3: no hardcoded preset dropdown; files are loaded via Open/Examples
    bindSpacerGridEvents();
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
      appState.controlRodSet.clear();
      gtArrangementSel.value = "none";
      renderPinMapEditor();
      schedulePatchFromSidebar();
    });

    pinMapCanvas.addEventListener("mousemove", (ev) => {
      const cell = pinCellFromEvent(ev);
      appState.pinMapHover = cell;
      if (cell) {
        const k = gtKey(cell.ry, cell.rx);
        const isGt = appState.guideTubeSet.has(k);
        const isCr = isGt && appState.controlRodSet.has(k);
        const lbl = isCr ? "Control Rod (Guide Tube)" : (isGt ? "Guide Tube (Empty)" : "Fuel Rod");
        pinMapHoverEl.textContent = `(${cell.ry}, ${cell.rx}) · ${lbl}`;
      } else {
        pinMapHoverEl.textContent = "Click to toggle";
      }
      renderPinMapEditor();
    });

    pinMapCanvas.addEventListener("mouseleave", () => {
      appState.pinMapHover = null;
      pinMapHoverEl.textContent = "Click to toggle";
      renderPinMapEditor();
    });

    pinMapCanvas.addEventListener("click", (ev) => {
      const cell = pinCellFromEvent(ev);
      if (!cell) return;
      const nRods = getEditorNRods();
      const sym = pinMapSymmetrySel.value || "1x";
      const brush = $("pin-map-brush") ? $("pin-map-brush").value : "cycle";
      const k0 = gtKey(cell.ry, cell.rx);
      const curGt = appState.guideTubeSet.has(k0);
      const curCr = curGt && appState.controlRodSet.has(k0);
      let nextState = "gt";
      if (brush === "fuel" || brush === "gt" || brush === "cr") {
        nextState = brush;
      } else {
        // Cycle: Fuel -> Guide Tube -> Control Rod -> Fuel
        if (!curGt) nextState = "gt";
        else if (!curCr) nextState = "cr";
        else nextState = "fuel";
      }
      const targets = symmetricCoords(cell.ry, cell.rx, nRods, sym);
      for (const [ry, rx] of targets) {
        const k = gtKey(ry, rx);
        if (nextState === "fuel") {
          appState.guideTubeSet.delete(k);
          appState.controlRodSet.delete(k);
        } else if (nextState === "gt") {
          appState.guideTubeSet.add(k);
          appState.controlRodSet.delete(k);
        } else {
          appState.guideTubeSet.add(k);
          appState.controlRodSet.add(k);
        }
      }
      gtArrangementSel.value = appState.guideTubeSet.size > 0 ? "custom" : "none";
      renderPinMapEditor();
      schedulePatchFromSidebar();
    });

    // Sync wall_distance when user changes pitch in free mode (or P/2 symmetry)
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

    // Advanced Options Menu (tabs, YAML database audit, and templates)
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
    if ($("open-grid-analyzer-btn")) {
      $("open-grid-analyzer-btn").addEventListener("click", () => setMasterMode("grids"));
    }
    if ($("adv-open-yaml-tpl-btn")) {
      $("adv-open-yaml-tpl-btn").addEventListener("click", () =>
        openTemplateInYamlStudio("grids_and_materials/grade_anexo_a_materiais_atf")
      );
    }
    if ($("parallel-refresh-env-btn")) {
      $("parallel-refresh-env-btn").addEventListener("click", refreshParallelEnvInfo);
    }
    if ($("parallel-gen-jobscript-btn")) {
      $("parallel-gen-jobscript-btn").addEventListener("click", generateParallelJobScript);
    }
    if ($("parallel-copy-jobscript-btn")) {
      $("parallel-copy-jobscript-btn").addEventListener("click", async () => {
        if (!appState.lastJobScript || !appState.lastJobScript.script) return;
        try {
          await navigator.clipboard.writeText(appState.lastJobScript.script);
          statusLine.textContent = `Copied ${appState.lastJobScript.filename} to clipboard.`;
        } catch {
          statusLine.textContent = "Clipboard copy unavailable in this browser context.";
        }
      });
    }
    if ($("parallel-download-jobscript-btn")) {
      $("parallel-download-jobscript-btn").addEventListener("click", () => {
        if (!appState.lastJobScript || !appState.lastJobScript.script) return;
        const blob = new Blob([appState.lastJobScript.script], { type: "text/plain;charset=utf-8" });
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = appState.lastJobScript.filename || "pysubchannel_job.sh";
        a.click();
        URL.revokeObjectURL(url);
      });
    }
    if ($("parallel_mode")) {
      $("parallel_mode").addEventListener("change", () => {
        const pm = $("parallel_mode").value;
        if (pm === "mpi" || pm === "hybrid") {
          if ($("mpi_enabled")) $("mpi_enabled").checked = true;
          if ($("mpi_ranks") && (parseInt($("mpi_ranks").value, 10) || 1) <= 1) {
            $("mpi_ranks").value = "2";
          }
        } else if (pm === "serial" || pm === "local") {
          if ($("mpi_enabled")) $("mpi_enabled").checked = false;
        }
      });
    }

    // YAML File Studio & Banana Validator controls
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

    // Console / Terminal controls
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
          copyBtn.textContent = "Copied ✓";
          window.setTimeout(() => {
            copyBtn.textContent = "Copy";
          }, 1200);
        } catch {
          copyBtn.textContent = "Unavailable";
        }
      });
    }

    // View selection menu (synchronized select + pills)
    viewSelect.addEventListener("change", () => setActiveView(viewSelect.value));
    pills.forEach((btn) => {
      btn.addEventListener("click", () => setActiveView(btn.dataset.view));
    });

    // 2D Map controls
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

    // Axial Profile controls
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

    // Radial Profile controls
    radialRodSel.addEventListener("change", () => {
      appState.selectedRod = parseInt(radialRodSel.value, 10);
      renderActiveView();
    });
    radialZSlider.addEventListener("input", () => {
      setAxialIndex(parseInt(radialZSlider.value, 10));
    });

    // VTK Export
    exportVtkBtn.addEventListener("click", exportVtk);

    // Optimization & Dakota tab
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

    // Canvas interactions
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
      renderCurrentVisibleCanvas();
    });
  }

  function setActiveView(viewId) {
    if (viewId === "opt" && appState.masterMode !== "dakota") {
      setMasterMode("dakota");
      return;
    }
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
      const desiredMode = appState.masterMode === "core" ? "core" : (appState.caseMode === "psbt" ? "psbt" : "bundle");
      if (appState.patchTimer || !appState.yamlText || !appState.yamlText.trim() || appState.caseMode !== desiredMode) {
        if (appState.patchTimer) {
          clearTimeout(appState.patchTimer);
          appState.patchTimer = null;
        }
        patchYamlFromSidebarNow({ forceUpdateEditor: true });
      } else if (yamlEditor && yamlEditor.value !== appState.yamlText && document.activeElement !== yamlEditor) {
        yamlEditor.value = appState.yamlText;
      }
      updateYamlMetaBadge();
      return;
    }
    if (viewId === "console") {
      emptyState.classList.add("hidden");
      updateCoreDrillContextBarVisibility();
      requestAnimationFrame(() => renderConsoleConvergenceChart());
      return;
    }

    updateCoreDrillContextBarVisibility();
    if (appState.result) {
      emptyState.classList.add("hidden");
      requestAnimationFrame(() => renderActiveView());
    } else {
      emptyState.classList.remove("hidden");
    }
  }

  function getActivePlotData() {
    const res = appState.result;
    if (!res) return null;
    if (res.meta && res.meta.mode === "core") {
      return (appState.coreDrilldown && appState.coreDrilldown.bundle_view) || null;
    }
    return res;
  }

  function setAxialIndex(idx) {
    const pData = getActivePlotData() || appState.result;
    if (!pData || !pData.geometry || !Array.isArray(pData.geometry.z_mid)) return;
    const maxIdx = pData.meta.n_z - 1;
    const clamped = Math.max(0, Math.min(maxIdx, idx));
    appState.zIndex = clamped;
    zSlider.value = String(clamped);
    radialZSlider.value = String(clamped);
    const zVal = pData.geometry.z_mid[clamped];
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
    const pData = getActivePlotData() || appState.result;
    if (!pData) return;
    zPlayBtn.textContent = "⏸";
    appState.playTimer = window.setInterval(() => {
      const next = (appState.zIndex + 1) % pData.meta.n_z;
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

  // ==================== SIMULATION EXECUTION ====================
  function collectFormPayload() {
    const mode = appState.masterMode === "core"
      ? "core"
      : (appState.caseMode === "psbt" ? "psbt" : "bundle");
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
      fluid_coolant: mode === "core"
        ? ($("core_fluid_coolant") && $("core_fluid_coolant").value) || ($("fluid_coolant") && $("fluid_coolant").value) || "light_water"
        : ($("fluid_coolant") && $("fluid_coolant").value) || "light_water",
      friction_model: _optStr("friction_model") || "mcadams",
      heat_transfer_model: _optStr("heat_transfer_model") || "dittus_boelter",
      boiling_htc_model: _optStr("boiling_htc_model") || "thom",
      two_phase: $("two_phase").value === "true",
      void_model: $("void_model").value,
      subcooled_boiling: $("subcooled_boiling").checked,
      subcooled_boiling_model: _optStr("subcooled_boiling_model") || "bowring",
      two_phase_friction_model: _optStr("two_phase_friction_model") || "muller_steinhagen_heck",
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
      parallel_mode: _optStr("parallel_mode") || "auto",
      parallel_threads: _optFloat("parallel_threads") != null ? parseInt($("parallel_threads").value, 10) : null,
      parallel_threading_layer: _optStr("parallel_threading_layer") || "default",
      parallel_min_channels: $("parallel_min_channels") ? (parseInt($("parallel_min_channels").value, 10) || 64) : 64,
      parallel_min_rods: $("parallel_min_rods") ? (parseInt($("parallel_min_rods").value, 10) || 64) : 64,
      parallel_guard_blas: $("parallel_guard_blas") ? $("parallel_guard_blas").checked : true,
      mpi_enabled: Boolean($("mpi_enabled") && $("mpi_enabled").checked),
      mpi_ranks: $("mpi_ranks") ? (parseInt($("mpi_ranks").value, 10) || 1) : 1,
      mpi_partitioner: _optStr("mpi_partitioner") || "auto",
      mpi_launcher: _optStr("mpi_launcher") || "auto",
      mpi_hostfile: _optStr("mpi_hostfile"),
      mpi_map_by: _optStr("mpi_map_by"),
      mpi_bind_to: _optStr("mpi_bind_to"),
      mpi_wsl_distro: _optStr("mpi_wsl_distro"),
      mpi_oversubscribe: Boolean($("mpi_oversubscribe") && $("mpi_oversubscribe").checked),
      mpi_vtk_distributed: Boolean($("mpi_vtk_distributed") && $("mpi_vtk_distributed").checked),
      mpi_auto_launch: Boolean($("mpi_auto_launch") && $("mpi_auto_launch").checked),
      h_gap: parseFloat($("h_gap").value),
      n_fuel_rings: parseInt($("n_fuel_rings").value, 10),
      n_clad_rings: parseInt($("n_clad_rings").value, 10),
      sg_n_grids: appState.sg.nGrids,
      sg_spacing_mode: appState.sg.spacingMode,
      sg_bottom_end_distance: appState.sg.bottomEndDist,
      sg_top_end_distance: appState.sg.topEndDist,
      sg_definition_mode: appState.sg.definitionMode,
      sg_grid_type: $("sg_grid_type") ? $("sg_grid_type").value : "mv",
      sg_k_loss: ($("grid_loss_model") && $("grid_loss_model").value === "direct") ? _optFloat("sg_k_loss") : null,
      sg_items: appState.sg.items.map((it) => ({ ...it })),
      spacer_grid_preset: $("spacer_grid_preset") ? ($("spacer_grid_preset").value || "none") : "none",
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
      grid_blockage_ratio: _optFloat("grid_blockage_ratio"),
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
      grid_delta_beta_mv: _optFloat("grid_delta_beta_mv"),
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
      payload.control_rod_positions = getControlRodListSorted();
      payload.bundle_lower_nozzle_k = _optFloat("bundle_lower_nozzle_k") ?? 0.0;
      payload.bundle_lower_nozzle_length_mm = _optFloat("bundle_lower_nozzle_length_mm") ?? 0.0;
      payload.bundle_lower_nozzle_blockage = _optFloat("bundle_lower_nozzle_blockage") ?? 0.0;
      payload.bundle_lower_nozzle_geometry_type = _optStr("bundle_lower_nozzle_geometry_type") || "standard";
      payload.bundle_upper_nozzle_k = _optFloat("bundle_upper_nozzle_k") ?? 0.0;
      payload.bundle_upper_nozzle_length_mm = _optFloat("bundle_upper_nozzle_length_mm") ?? 0.0;
      payload.bundle_upper_nozzle_blockage = _optFloat("bundle_upper_nozzle_blockage") ?? 0.0;
      payload.bundle_upper_nozzle_geometry_type = _optStr("bundle_upper_nozzle_geometry_type") || "standard";
      payload.wall_distance_mm = parseFloat($("wall_distance_mm").value);
      payload.boundary_condition = $("boundary_condition") ? $("boundary_condition").value : "wall";
      payload.height_m = parseFloat($("height_m").value);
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
      payload.axial_sine_shift = _optFloat("axial_sine_shift") ?? 0.0;
      payload.axial_poly_coord = $("axial_poly_coord") ? $("axial_poly_coord").value : "normalized";
      payload.axial_poly_coeffs = [0, 1, 2, 3, 4].map((k) => _optFloat(`axial_poly_c${k}`) ?? 0.0);
    } else if (mode === "core") {
      payload.axial_profile = $("axial_profile") ? $("axial_profile").value : "sine";
      payload.axial_sine_shift = _optFloat("axial_sine_shift") ?? 0.0;
      payload.axial_poly_coord = $("axial_poly_coord") ? $("axial_poly_coord").value : "normalized";
      payload.axial_poly_coeffs = [0, 1, 2, 3, 4].map((k) => _optFloat(`axial_poly_c${k}`) ?? 0.0);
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
      payload.core_thermal_bc_mode = $("core_thermal_bc_mode") ? $("core_thermal_bc_mode").value : "adiabatic";
      payload.core_heat_loss_model = $("core_heat_loss_model") ? $("core_heat_loss_model").value : "convective";
      payload.core_u_ext = _optFloat("core_u_ext") ?? 250.0;
      payload.core_t_amb_c = _optFloat("core_t_amb_c") ?? 50.0;
      payload.core_q_flux = _optFloat("core_q_flux") ?? 5000.0;
      payload.core_loss_fraction = _optFloat("core_loss_fraction") ?? 0.02;
      payload.core_inlet_flow_mode = $("core_inlet_flow_mode") ? $("core_inlet_flow_mode").value : "uniform";
      payload.core_flow_dev_pct = _optFloat("core_flow_dev_pct") ?? 0.0;
      payload.core_flow_dev_shape = $("core_flow_dev_shape") ? $("core_flow_dev_shape").value : "linear";
      payload.core_flow_imported_text = $("core_flow_imported_text") ? $("core_flow_imported_text").value : "";
      payload.core_multi_assemblies = (appState.workflow.coreMultiAssemblies || []).map((x) => ({
        slot: x.slot,
        preset: x.preset,
      }));
      payload.active_assembly = {
        n_rods: parseInt($("n_rods") ? $("n_rods").value : 3, 10) || 3,
        pitch_mm: parseFloat($("pitch_mm") ? $("pitch_mm").value : 12.6) || 12.6,
        rod_diameter_mm: parseFloat($("rod_diameter_mm") ? $("rod_diameter_mm").value : 9.5) || 9.5,
        wall_distance_mm: parseFloat($("wall_distance_mm") ? $("wall_distance_mm").value : 6.3) || 6.3,
        height_m: parseFloat($("height_m") ? $("height_m").value : 3.66) || 3.66,
        boundary_condition: $("boundary_condition") ? $("boundary_condition").value : "wall",
      };
    } else {
      payload.total_power_kw = parseFloat($("total_power_kw").value);
    }
    payload.transient_enabled = Boolean(appState.transientEnabled);
    if (appState.transientEnabled) {
      payload.transient = collectTransientConfig();
    }
    if (appState.hasOpenmcConfig) {
      const omcPayload = collectOpenmcFormPayload();
      if (omcPayload.neutronics) payload.neutronics = omcPayload.neutronics;
      if (omcPayload.coupling_openmc) payload.coupling_openmc = omcPayload.coupling_openmc;
    }
    return payload;
  }

  // ==================== CONSOLE / TERMINAL + SSE EXECUTION + STOP ====================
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
        `<span class="log-tag">[INFO]</span><span class="log-msg">No log entries for the current filter.</span></div>`;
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

    // Horizontal grid (powers of 10)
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

    // Reference tolerance line (~1e-6)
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
      ctx.fillText("Waiting for SIMPLE iterations...", pad.left + pw * 0.5, pad.top + ph * 0.5);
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
    ctx.fillText(`SIMPLE Iteration (1 → ${hist[hist.length - 1].it})`, pad.left + pw * 0.5, h - 9);
  }

  function setSimRunningUI(isRunning) {
    appState.simRunning = isRunning;
    runBtn.disabled = isRunning;
    if (yamlRunBtn) yamlRunBtn.disabled = isRunning;
    runSpinner.classList.toggle("hidden", !isRunning);
    runBtnLabel.textContent = isRunning ? "Running..." : "Run Simulation";
    if (stopBtn) {
      stopBtn.classList.toggle("hidden", !isRunning);
      stopBtn.disabled = false;
      stopBtn.textContent = "⏹ Stop";
    }
    if (consoleStopBtn) {
      consoleStopBtn.classList.toggle("hidden", !isRunning);
      consoleStopBtn.disabled = false;
      consoleStopBtn.textContent = "⏹ Stop Simulation";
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
      stopBtn.textContent = "Stopping...";
    }
    if (consoleStopBtn) {
      consoleStopBtn.disabled = true;
      consoleStopBtn.textContent = "Stopping...";
    }
    statusLine.textContent = "Requesting graceful simulation stop...";
    try {
      await fetch("/api/simulate/cancel", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ job_id: appState.simJobId }),
      });
    } catch (err) {
      appendConsoleLog("error", `Failed to send stop command: ${err.message}`);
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
            `Transient t=${tS.toFixed(2)}/${tEnd.toFixed(2)} s · P_rel=${Number(kp.power_rel ?? 1).toFixed(3)} · T_clad=${Number(kp.max_t_clad_k ?? 0).toFixed(1)} K`;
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
              "The simulation did not converge (see Console for details).";
            showError(failMsg);
            setConsoleStatus("error", "Did not converge");
            statusLine.textContent = `Did not converge · ${failMsg}`;
          } else {
            const hasWarn = appState.consoleWarnCount > 0;
            setConsoleStatus(hasWarn ? "warn" : "ok", hasWarn ? "Completed (with warnings)" : "Converged ✓");
            const savedTag = data.meta && data.meta.result_dir ? ` · saved to ${String(data.meta.result_dir).split(/[\\/]/).pop()}` : "";
            statusLine.textContent =
              `Completed in ${data.meta.elapsed_s.toFixed(2)} s · ` +
              `${data.summary.iterations} iterations · ${data.meta.fluid_source.toUpperCase()}${savedTag}`;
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
          setConsoleStatus("warn", "Stopped by user");
          statusLine.textContent = "Simulation stopped by user.";
          setActiveView("console");
          finish();
          return;
        }

        if (ev.type === "error") {
          const errMsg = ev.error || "Unknown simulation error.";
          showError(errMsg);
          setConsoleStatus("error", "Error");
          statusLine.textContent = "Simulation failed (see Console).";
          setActiveView("console");
          finish();
        }
      };

      es.onerror = () => {
        if (appState.simRunning) {
          appendConsoleLog("error", "SSE connection to the server was interrupted.");
          setConsoleStatus("error", "Connection lost");
          statusLine.textContent = "Connection lost to server.";
        }
        finish();
      };
    });
  }

  async function runSimulation() {
    if (appState.masterMode === "coupling") return;
    if (appState.masterMode === "core" && !appState.workflow.coreCompatValid) {
      const msg = appState.workflow.coreCompatError || "Multi-assembly dimension mismatch detected. Resolve incompatible Assembly Presets before running.";
      showError(msg);
      showToast(msg, "err");
      logGuiClientEvent("validation_error", `Blocked Full Reactor run: ${msg}`);
      return;
    }
    const sgErr = sgValidateDirectKBeforeRun();
    if (sgErr) {
      showError(sgErr);
      showToast(sgErr, "err");
      logGuiClientEvent("validation_error", `Blocked run (spacer grid): ${sgErr}`);
      return;
    }
    // Always compile the live interface setup into full_input YAML before executing
    if (appState.patchTimer) {
      clearTimeout(appState.patchTimer);
      appState.patchTimer = null;
    }
    const synced = await patchYamlFromSidebarNow({ forceUpdateEditor: true });
    if (!synced || !synced.ok || !synced.yaml || !synced.yaml.trim()) {
      const errMsg = (synced && synced.error) || "Failed to build valid YAML from the current interface setup.";
      showError(errMsg);
      showToast(errMsg, "err");
      logGuiClientEvent("validation_error", `Run blocked during YAML sync: ${errMsg}`);
      return;
    }
    appState.caseMode = synced.mode || (appState.masterMode === "core" ? "core" : appState.caseMode);
    logGuiClientEvent("run_launch", `Launching simulation from ${appState.masterMode}`, {
      mode: appState.caseMode,
      case_name: $("case_name") ? $("case_name").value.trim() : "",
    });
    await runYamlSimulation(synced.yaml);
  }

  async function exportVtk() {
    if (!appState.result) return;
    exportVtkBtn.disabled = true;
    exportVtkBtn.textContent = "Exporting...";
    showError("");
    try {
      const resp = await fetch("/api/export-vtk", { method: "POST", body: "{}" });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || "Failed to export VTK.");

      vtkLinks.innerHTML = "";
      for (const f of data.files || []) {
        const a = document.createElement("a");
        a.href = f.download_url;
        a.download = f.filename;
        a.textContent = `⬇ ${f.filename}`;
        a.title = `Saved to ${f.path}`;
        vtkLinks.appendChild(a);
      }
      vtkLinks.classList.remove("hidden");
      statusLine.textContent = `VTK exported to ${data.output_dir}`;
    } catch (err) {
      showError(err.message);
    } finally {
      exportVtkBtn.disabled = !appState.result.meta.can_export_vtk;
      exportVtkBtn.textContent = "Export VTK (.vtu)";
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
      a.title = `Saved to ${f.path || f.rel_path || f.filename}`;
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
      { label: "Status", value: coup.converged ? "Converged" : "Partial" },
      { label: "Iterations", value: coup.iterations ?? hist.length },
      { label: "k_eff", value: Number.isFinite(kEffVal) ? `${kEffVal.toFixed(5)}${Number.isFinite(kStdPcm) ? ` ± ${kStdPcm.toFixed(1)} pcm` : ""}` : "—" },
      { label: "T_fuel,eff 4%", value: coup.t_fuel_eff_4pct_avg_k != null ? `${Number(coup.t_fuel_eff_4pct_avg_k).toFixed(1)} K` : "—" },
      { label: "Max T_out", value: coup.t_outlet_max_k != null ? `${Number(coup.t_outlet_max_k).toFixed(2)} K` : "—" },
      { label: "P(4%)/P(2%)", value: coup.power_ratio_4pct_to_2pct != null ? Number(coup.power_ratio_4pct_to_2pct).toFixed(3) : "—" },
      { label: "Mass error", value: coup.mass_balance_error != null ? Number(coup.mass_balance_error).toExponential(2) : "—" },
      { label: "Energy error", value: coup.energy_balance_error != null ? Number(coup.energy_balance_error).toExponential(2) : "—" },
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
          xLabel: "Iteration",
          yLabel: "RMS(S) / Residual",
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
            xLabel: "Height z [m]",
            yLabel: "q' total [kW/m]",
          });
        }
      }
    }
    renderOmcBurnupSection(Array.isArray(coup.burnup_history) ? coup.burnup_history : []);
  }

  function onSimulationComplete(data, opts = {}) {
    const keepConsole = Boolean(opts.keepConsoleIfActive);
    const keepYaml = Boolean(opts.keepYamlIfActive);
    emptyState.classList.add("hidden");
    exportVtkBtn.disabled = !data.meta.can_export_vtk;
    renderVtkToolbarLinks((data.meta && data.meta.artifacts) || []);
    if (data.meta && (data.meta.resolved_input_file || data.meta.run_log_file)) {
      const parts = [];
      if (data.meta.resolved_input_file) parts.push(`Resolved YAML: ${data.meta.resolved_input_file}`);
      if (data.meta.run_log_file) parts.push(`Run Log: ${data.meta.run_log_file}`);
      appendConsoleLog("info", `[One-Input-File] ${parts.join(" · ")}`);
      if (data.meta.resolved_yaml) {
        appState.yamlText = data.meta.resolved_yaml;
        if (yamlEditor && document.activeElement !== yamlEditor) {
          yamlEditor.value = data.meta.resolved_yaml;
          updateYamlMetaBadge();
        }
      }
      if (yamlFilenameBadge && data.meta.resolved_input_file) {
        yamlFilenameBadge.textContent = data.meta.resolved_input_file;
        yamlFilenameBadge.title = data.meta.resolved_input_file;
      }
    }
    if (data.coupling) {
      renderLoadedCouplingInStudio(data);
    }

    // Update KPIs
    const s = data.summary;
    const trSum = data.transient && data.transient.summary;
    const trFailed = Boolean(trSum && trSum.converged_all === false);
    const simFailed = s.converged === false || trFailed;
    const convEl = $("kpi-conv");
    if (simFailed) {
      convEl.textContent = trFailed ? "FAILED / ROLLBACK" : "NOT CONVERGED";
      convEl.className = "kpi-value warn";
      $("kpi-conv-sub").textContent = trFailed
        ? `t=${Number(trSum.t_end_s || 0).toFixed(2)} s · see error`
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
      : "Single-phase mode";

    const dnbrEl = $("kpi-dnbr");
    if (s.min_dnbr !== null && s.min_dnbr !== undefined) {
      dnbrEl.textContent = s.min_dnbr.toFixed(3);
      dnbrEl.className = `kpi-value ${s.min_dnbr < 1.3 ? "warn" : "ok"}`;
      $("kpi-dnbr-sub").textContent = `Hot channel #${s.hot_channel}`;
    } else {
      dnbrEl.textContent = "—";
      dnbrEl.className = "kpi-value";
      $("kpi-dnbr-sub").textContent = "Enable two-phase mode";
    }

    const fdhEl = $("kpi-fdh");
    if (fdhEl && s.f_delta_h !== undefined && s.f_delta_h !== null) {
      fdhEl.textContent = s.f_delta_h.toFixed(3);
      fdhEl.className = `kpi-value ${s.f_delta_h > 1.65 ? "warn" : "ok"}`;
      $("kpi-fdh-sub").textContent = `Ch #${s.f_delta_h_channel} · F_Q=${s.f_q.toFixed(3)}`;
    }

    if (s.max_t_fuel_centerline_K !== null) {
      const fMatTag = (data.meta && data.meta.fuel_material_label) || "Fuel";
      const shortMat = fMatTag.split(" ")[0];
      $("kpi-fuel-label").innerHTML = `Max T<sub>center</sub> ${escapeHtmlText(shortMat)}`;
      $("kpi-fuel").textContent = `${s.max_t_fuel_centerline_K.toFixed(1)} K`;
      $("kpi-fuel-sub").textContent = `T_clad=${s.max_t_clad_outer_K.toFixed(1)} K · T_Dop=${s.max_t_fuel_doppler_K.toFixed(0)} K`;
    } else {
      $("kpi-fuel-label").textContent = "Pressure Drop ΔP";
      $("kpi-fuel").textContent = `${s.delta_p_kPa.toFixed(2)} kPa`;
      $("kpi-fuel-sub").textContent = `Total power: ${s.total_power_kW.toFixed(1)} kW`;
    }

    const consOk = s.mass_conservation_rel_err < 1e-11 && s.energy_conservation_rel_err < 1e-10;
    const consEl = $("kpi-cons");
    consEl.textContent = consOk ? "EXACT ✓" : "WARNING";
    consEl.className = `kpi-value ${consOk ? "ok" : "warn"}`;
    $("kpi-cons-sub").textContent =
      `Δm=${s.mass_conservation_rel_err.toExponential(1)} · ΔE=${s.energy_conservation_rel_err.toExponential(1)}`;

    // Expose full text via tooltip on truncated KPI sub-labels
    ["kpi-conv-sub", "kpi-tout-sub", "kpi-void-sub", "kpi-dnbr-sub", "kpi-fdh-sub", "kpi-fuel-sub", "kpi-cons-sub"].forEach((id) => {
      const el = $(id);
      if (el) el.title = el.textContent || "";
    });

    // Banner PSBT
    if (data.benchmark) {
      const b = data.benchmark;
      const sign = b.abs_error >= 0 ? "+" : "";
      benchmarkBanner.innerHTML =
        `<strong>Validation ${b.label}:</strong> ` +
        `<span>z<sub>meas</sub> = ${b.z_meas_m.toFixed(3)} m</span> · ` +
        `<span>α<sub>sim</sub> = <strong>${b.alpha_sim.toFixed(4)}</strong></span> · ` +
        `<span>α<sub>exp</sub> = <strong>${b.alpha_exp.toFixed(4)}</strong></span> · ` +
        `<span>Error = <strong>${sign}${b.abs_error.toFixed(4)}</strong></span>`;
      benchmarkBanner.classList.remove("hidden");
    } else {
      benchmarkBanner.classList.add("hidden");
    }

    // Keep an immutable copy of base fuel metadata for transient playback
    data._baseFuel = data.fuel ? { ...data.fuel } : null;

    const isCore = data.meta.mode === "core" && Boolean(data.core);
    setupTransientPlayback(data);

    if (isCore) {
      appState.coreSelectedAssembly = data.core.hot_assembly || null;
      appState.coreDrilldown = data.core.drilldown || null;
      appState.coreDataTableScope = "core";
      syncCoreDrilldownPlotContext({ resetIndices: true });
      populateDataView(data);
      const nextCoreView = keepConsole ? "console" : keepYaml ? "yaml" : "core";
      setActiveView(nextCoreView);
      return;
    }

    // Populate variable selectors
    populateFieldSelectors(data);

    // Channel, rod, and axial elevation selectors
    appState.selectedChannel = s.hot_channel;
    appState.selectedRod = s.hot_rod || 0;
    zSlider.max = String(data.meta.n_z - 1);
    radialZSlider.max = String(data.meta.n_z - 1);

    // Pick an informative initial elevation (top for 2D map or power peak)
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
    const typesPt = { corner: "Corner", edge: "Edge", interior: "Interior", single: "Center S1" };
    for (let ch = 0; ch < data.meta.n_ch; ch++) {
      const opt = document.createElement("option");
      opt.value = String(ch);
      const tLabel = typesPt[data.geometry.channel_types[ch]] || "";
      const tag = ch === data.summary.hot_channel ? " ★ Hot" : "";
      opt.textContent = `Subchannel #${ch} (${tLabel})${tag}`;
      axialChannelSel.appendChild(opt);
    }
    axialChannelSel.value = String(appState.selectedChannel);

    radialRodSel.innerHTML = "";
    if (data.fuel) {
      const nSide = Math.max(1, data.fuel.n_rods_side || 1);
      const pinTypes = data.fuel.pin_types || data.geometry.pin_types || [];
      const customLabels = Array.isArray(data.fuel.rod_labels) ? data.fuel.rod_labels : null;
      for (let r = 0; r < data.fuel.n_rods_tot; r++) {
        const ry = Math.floor(r / nSide);
        const rx = r % nSide;
        const isGt = pinTypes[r] === "guide_tube";
        const opt = document.createElement("option");
        opt.value = String(r);
        if (customLabels && customLabels[r]) {
          const tag = !isGt && r === data.fuel.hot_rod ? " ★ Peak" : "";
          opt.textContent = `${customLabels[r]}${tag}`;
        } else if (isGt) {
          opt.textContent = `Guide Tube #${r} (rx=${rx}, ry=${ry})`;
        } else {
          const tag = r === data.fuel.hot_rod ? " ★ Peak" : "";
          opt.textContent = `Rod #${r} (rx=${rx}, ry=${ry})${tag}`;
        }
        radialRodSel.appendChild(opt);
      }
      radialRodSel.value = String(appState.selectedRod);
    }
  }

  // ==================== RENDER DISPATCHER ====================
  function renderActiveView() {
    if (!appState.result) return;
    if (appState.activeView === "core" && appState.result.core) {
      renderCoreView();
      renderCoreDrilldown();
    } else if (appState.activeView === "map2d") {
      if (getActivePlotData()) {
        renderMap2D();
        renderInspector();
      }
    } else if (appState.activeView === "axial") {
      if (getActivePlotData()) renderAxialChart();
    } else if (appState.activeView === "radial") {
      if (getActivePlotData()) renderRadialChart();
    } else if (appState.activeView === "data") {
      highlightSelectedTableRow();
    } else if (appState.activeView === "opt") {
      renderOptChart();
    } else if (appState.activeView === "timeseries") {
      renderTimeSeriesCharts();
    }
  }

  // ==================== TRANSIENT MODE (v0.4.0) ====================
  const TR_TARGET_META = {
    power_factor: { hdr: "Value [P/P₀]", unit: "" },
    mass_flow_factor: { hdr: "Value [ṁ/ṁ₀]", unit: "" },
    pressure_out: { hdr: "Value [MPa]", unit: "MPa" },
    t_inlet: { hdr: "Value [°C]", unit: "C" },
    rho_ext: { hdr: "Value [pcm]", unit: "pcm" },
  };

  function updateTransientCurveHeader(target) {
    const hdr = $("tr-curve-val-hdr");
    if (!hdr) return;
    const meta = TR_TARGET_META[target] || { hdr: "Value" };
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
    tdD.innerHTML = `<button type="button" class="btn-mini" title="Remove">×</button>`;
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
        showError(data.error || "Failed to export transient.");
        return;
      }
      if (links && Array.isArray(data.files)) {
        links.innerHTML = data.files
          .map((f) => `<a href="${f.download_url}" target="_blank" rel="noopener">${escapeHtmlText(f.filename)}</a>`)
          .join(" ");
        links.classList.remove("hidden");
      }
    } catch (err) {
      showError(`Error exporting transient: ${err.message}`);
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
      svg.innerHTML = `<text x="210" y="88" text-anchor="middle" fill="#64748b" font-size="11">No data</text>`;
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

  // HiDPI Canvas utility
  function prepCanvas(canvas) {
    const parent = canvas.parentElement;
    const rect = parent.getBoundingClientRect();
    const cs = window.getComputedStyle(parent);
    const padX = (parseFloat(cs.paddingLeft) || 0) + (parseFloat(cs.paddingRight) || 0);
    const padY = (parseFloat(cs.paddingTop) || 0) + (parseFloat(cs.paddingBottom) || 0);
    const w = Math.max(120, Math.floor(rect.width - padX));
    const h = Math.max(120, Math.floor(rect.height - padY));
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

  // ==================== VIEW 1: 2D CROSS-SECTION MAP ====================
  function renderMap2D() {
    const data = getActivePlotData();
    if (!data || !data.fields_cell) return;
    const { ctx, w, h } = prepCanvas(mapCanvas);

    const fieldKey = appState.mapField;
    const fieldMeta = MAP_FIELDS.find((f) => f.key === fieldKey) || MAP_FIELDS[0];
    const fieldArr = data.fields_cell[fieldKey];
    if (!fieldArr) return;
    const zIdx = Math.min(Math.max(0, appState.zIndex), fieldArr.length - 1);
    const sliceVals = fieldArr[zIdx];

    // Compute min/max range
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

    // On-screen geometry (leave space on the right for the colorbar; supports square & rectangular grids)
    const padLeft = 48;
    const padTop = 36;
    const padBottom = 38;
    const padRight = 96;
    const plotW = Math.max(100, w - padLeft - padRight);
    const plotH = Math.max(100, h - padTop - padBottom);

    const edgesX = data.geometry.edges_x_m || data.geometry.edges_m;
    const edgesY = data.geometry.edges_y_m || data.geometry.edges_m;
    const domainX = Math.max(edgesX[edgesX.length - 1], 1e-6);
    const domainY = Math.max(edgesY[edgesY.length - 1], 1e-6);
    const scale = Math.min(plotW / domainX, plotH / domainY);
    const drawW = domainX * scale;
    const drawH = domainY * scale;
    const ox = padLeft + (plotW - drawW) * 0.5;
    const oy = padTop + (plotH - drawH) * 0.5;

    const toScreenX = (xm) => ox + xm * scale;
    const toScreenY = (ym) => oy + drawH - ym * scale;

    // Top title
    ctx.fillStyle = "#152232";
    ctx.font = "600 13px 'Segoe UI', sans-serif";
    ctx.textAlign = "left";
    const ctxPrefix = data.meta.is_core_drilldown
      ? `Assembly (${data.meta.core_ay}, ${data.meta.core_ax}) · `
      : "";
    ctx.fillText(
      `${ctxPrefix}${fieldMeta.label} [${fieldMeta.unit}] — z = ${data.geometry.z_mid[zIdx].toFixed(3)} m`,
      ox,
      20
    );

    if (data.meta.n_guide_tubes > 0) {
      ctx.font = "600 11px 'Segoe UI', sans-serif";
      ctx.textAlign = "right";
      ctx.fillStyle = "#0369a1";
      ctx.fillText(
        `Fuel Rods: ${data.meta.n_fuel_rods} · Guide Tubes (blue): ${data.meta.n_guide_tubes}`,
        ox + drawW,
        20
      );
    }

    const nSideY = data.meta.n_side;
    const nSideX = data.meta.n_side_x || data.meta.n_side;
    const nSide = Math.max(nSideX, nSideY);
    const cellsHit = [];
    const labelQueue = [];
    const baseGridLineW = nSide > 10 ? 0.55 : 1.0;

    // Draw subchannels
    for (let iy = 0; iy < nSideY; iy++) {
      for (let ix = 0; ix < nSideX; ix++) {
        const ch = iy * nSideX + ix;
        const x0 = toScreenX(edgesX[ix]);
        const x1 = toScreenX(edgesX[ix + 1]);
        const yBottom = toScreenY(edgesY[iy]);
        const yTop = toScreenY(edgesY[iy + 1]);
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

    // Draw fuel rods and guide tubes (or quarter-rods for PSBT S1)
    const rPxDefault = data.geometry.rod_radius_m * scale;
    const pinTypes = data.geometry.pin_types || [];
    const pinRadii = data.geometry.pin_radii_m || [];
    const rodsHit = [];

    if (data.meta.mode === "psbt_s1") {
      // Clip visual of the 4 quarter-rods at the corners of subchannel S1
      ctx.save();
      ctx.beginPath();
      ctx.rect(ox, oy, drawW, drawH);
      ctx.clip();
      const corners = [
        [ox, oy],
        [ox + drawW, oy],
        [ox, oy + drawH],
        [ox + drawW, oy + drawH],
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
          // Guide tube: blue/cyan metal ring with water core (unheated)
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

          // Inner UO2 pellet core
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

    // Draw subchannel labels positioned in open areas (without overlapping rods)
    for (const lbl of labelQueue) {
      const { ch, ix, iy, type, x0, yTop, yBottom, cw, chPx, val, textColor } = lbl;
      const valStr = val === null ? "∞" : val.toFixed(fieldMeta.digits);

      if (type === "corner") {
        // Corner: place only #ch at the free outer corner (full values in tooltip/inspector)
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

    // Outer shroud/duct border
    ctx.strokeStyle = "#0f172a";
    ctx.lineWidth = 2;
    ctx.strokeRect(ox, oy, drawW, drawH);

    // Axis dimensions in mm
    ctx.fillStyle = "#475569";
    ctx.font = "11px 'Cascadia Code', monospace";
    ctx.textAlign = "center";
    ctx.fillText(`x [mm] (0 → ${(domainX * 1e3).toFixed(1)} mm)`, ox + drawW * 0.5, oy + drawH + 24);
    ctx.save();
    ctx.translate(ox - 24, oy + drawH * 0.5);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText(`y [mm] (0 → ${(domainY * 1e3).toFixed(1)} mm)`, 0, 0);
    ctx.restore();

    // Colorbar
    const cbX = ox + drawW + 22;
    const cbW = 16;
    const cbH = drawH;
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
    const data = getActivePlotData();
    if (!hit || !data) return;
    const rect = mapCanvas.getBoundingClientRect();
    const mx = ev.clientX - rect.left;
    const my = ev.clientY - rect.top;
    const zIdx = Math.min(Math.max(0, appState.zIndex), data.meta.n_z - 1);

    // Prioritize rod / guide tube hit testing
    for (const r of hit.rodsHit) {
      const dx = mx - r.cx;
      const dy = my - r.cy;
      if (dx * dx + dy * dy <= r.rPx * r.rPx) {
        const fuel = data.fuel;
        const nRodsSide = Math.max(1, data.meta.n_rods || 1);
        const ry = Math.floor(r.rod / nRodsSide);
        const rx = r.rod % nRodsSide;
        let html;
        if (r.isGt) {
          html =
            `<strong>Guide Tube #${r.rod}</strong> (ry=${ry}, rx=${rx})` +
            `<br>Unheated (q' = 0 kW/m)` +
            `<br>D<sub>ext</sub>: ${((data.meta.guide_tube_diameter_m || 0.012) * 1e3).toFixed(2)} mm`;
          if (fuel) {
            html += `<br>T<sub>wall</sub> ≈ T<sub>bulk</sub>: ${fuel.t_bulk_K[zIdx][r.rod].toFixed(1)} K`;
          }
        } else {
          html = `<strong>Rod R${r.rod}</strong> (ry=${ry}, rx=${rx})`;
          if (fuel) {
            html +=
              `<br>q': ${fuel.linear_power_kW_m[zIdx][r.rod].toFixed(2)} kW/m` +
              `<br>T<sub>center</sub>: ${fuel.t_fuel_centerline_K[zIdx][r.rod].toFixed(1)} K` +
              `<br>T<sub>Doppler</sub>: ${fuel.t_fuel_doppler_K[zIdx][r.rod].toFixed(1)} K` +
              `<br>T<sub>clad,out</sub>: ${fuel.t_clad_outer_K[zIdx][r.rod].toFixed(1)} K`;
          } else {
            html += `<br>1D conduction disabled`;
          }
        }
        placeTooltip(mapTooltip, mx, my, rect.width, rect.height, html);
        mapCanvas.style.cursor = "pointer";
        return;
      }
    }

    // Subchannel hit testing
    for (const c of hit.cellsHit) {
      if (mx >= c.x0 && mx <= c.x1 && my >= c.y0 && my <= c.y1) {
        const fc = data.fields_cell;
        const valStr = c.val === null ? "∞" : c.val.toFixed(hit.fieldMeta.digits);
        const html =
          `<strong>Subchannel #${c.ch}</strong> (${data.geometry.channel_types[c.ch]})` +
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
    const data = getActivePlotData();
    if (!hit || !data) return;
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
    const data = getActivePlotData();
    if (!data || !data.fields_cell) return;
    const zIdx = Math.min(Math.max(0, appState.zIndex), data.meta.n_z - 1);
    const ch = Math.min(Math.max(0, appState.selectedChannel), data.meta.n_ch - 1);
    const fc = data.fields_cell;
    const typesPt = { corner: "Corner", edge: "Edge", interior: "Interior", single: "Center S1", lumped: "Lumped" };

    const dnbrVal = fc.dnbr[zIdx][ch];
    const rows = [
      ["Subchannel", `#${ch} (${typesPt[data.geometry.channel_types[ch]] || ""})`],
      ["Elevation z", `${data.geometry.z_mid[zIdx].toFixed(3)} m`],
      ["Area / D_h", `${data.geometry.area_mm2[ch].toFixed(1)} mm² / ${data.geometry.dh_mm[ch].toFixed(2)} mm`],
      ["Temperature", `${fc.temperature_K[zIdx][ch].toFixed(2)} K (${(fc.temperature_K[zIdx][ch] - 273.15).toFixed(1)} °C)`],
      ["Pressure", `${fc.pressure_MPa[zIdx][ch].toFixed(4)} MPa`],
      ["ΔP Loss cum. / local", `${fc.pressure_drop_kPa[zIdx][ch].toFixed(3)} / ${fc.pressure_drop_local_kPa[zIdx][ch].toFixed(3)} kPa`],
      ["K Coeff. cum. / local", `${fc.loss_coeff_cum[zIdx][ch].toFixed(3)} / ${fc.loss_coeff_local[zIdx][ch].toFixed(3)}`],
      ["Enthalpy", `${fc.enthalpy_kJ_kg[zIdx][ch].toFixed(2)} kJ/kg`],
      ["Mass flux G", `${fc.mass_flux_kg_m2s[zIdx][ch].toFixed(1)} kg/(m²·s)`],
      ["Axial velocity u", `${fc.axial_velocity_m_s[zIdx][ch].toFixed(3)} m/s`],
      ["Density ρ", `${fc.density_kg_m3[zIdx][ch].toFixed(2)} kg/m³`],
      ["Void fraction α", `${fc.void_fraction[zIdx][ch].toFixed(4)}`],
      ["Flow / eq. quality x / x_eq", `${fc.quality_flow[zIdx][ch].toFixed(4)} / ${fc.quality_eq[zIdx][ch].toFixed(4)}`],
      ["Linear power", `${fc.linear_power_kW_m[zIdx][ch].toFixed(2)} kW/m`],
      ["Factor F_ΔH(z) / F_R", `${fc.f_delta_h[zIdx][ch].toFixed(3)} / ${(data.geometry.f_radial ? data.geometry.f_radial[ch] : 0).toFixed(3)}`],
      ["Factor F_Q(z)", `${fc.f_q[zIdx][ch].toFixed(3)}`],
      ["DNBR (W-3)", dnbrVal === null ? "∞" : dnbrVal.toFixed(3)],
    ];

    if (data.fuel) {
      const r = appState.selectedRod;
      const isGt = (data.fuel.pin_types || [])[r] === "guide_tube";
      if (isGt) {
        rows.push(["Selected pin", `Guide Tube #${r} (q'=0 kW/m)`]);
        rows.push(["Guide tube D", `${(data.meta.guide_tube_diameter_m * 1e3).toFixed(2)} mm`]);
        rows.push(["Wall T (isotherm.)", `${data.fuel.t_bulk_K[zIdx][r].toFixed(1)} K`]);
      } else {
        const fShort = (data.fuel.fuel_material_label || "Fuel").split(" ")[0];
        rows.push(["Selected rod", `R${r} (q'=${data.fuel.linear_power_kW_m[zIdx][r].toFixed(1)} kW/m)`]);
        rows.push([`Centerline T ${fShort}`, `${data.fuel.t_fuel_centerline_K[zIdx][r].toFixed(1)} K`]);
        rows.push(["T Doppler", `${data.fuel.t_fuel_doppler_K[zIdx][r].toFixed(1)} K`]);
        rows.push(["Clad outer T", `${data.fuel.t_clad_outer_K[zIdx][r].toFixed(1)} K`]);
      }
    }

    inspectorBody.innerHTML = rows
      .map(([k, v]) => `<div class="kv-row"><span>${k}</span><strong>${v}</strong></div>`)
      .join("");
  }

  // ==================== VIEW 2: 1D AXIAL PROFILES ====================
  function renderAxialChart() {
    const data = getActivePlotData();
    if (!data || !data.fields_cell) return;
    const { ctx, w, h } = prepCanvas(axialCanvas);

    const fKey = appState.axialField;
    const fMeta = AXIAL_FIELDS.find((f) => f.key === fKey) || AXIAL_FIELDS[0];
    const ch = Math.min(Math.max(0, appState.selectedChannel), data.meta.n_ch - 1);

    let zAxis = fMeta.source === "node" ? data.geometry.z_nodes : data.geometry.z_mid;
    const series = [];

    if (fMeta.source === "fuel" && data.fuel) {
      const r = appState.selectedRod;
      const fShort = (data.fuel.fuel_material_label || "Fuel").split(" ")[0];
      zAxis = data.geometry.z_mid;
      series.push({
        label: `Centerline ${fShort} (R${r})`,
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
        label: `Pellet Surface (R${r})`,
        color: "#d97706",
        width: 2.0,
        y: data.fuel.t_fuel_surface_K.map((row) => row[r]),
      });
      series.push({
        label: `Outer Cladding (R${r})`,
        color: "#0284c7",
        width: 2.0,
        y: data.fuel.t_clad_outer_K.map((row) => row[r]),
      });
    } else {
      const table = fMeta.source === "node" ? data.fields_node[fKey] : data.fields_cell[fKey];
      const getCol = (cIdx) => table.map((row) => row[cIdx]);

      series.push({
        label: `Subchannel #${ch}`,
        color: "#1d4ed8",
        width: 2.6,
        y: getCol(ch),
      });

      if (appState.axialShowExtrema && data.meta.n_ch > 1) {
        const hot = data.summary.hot_channel;
        const cold = data.summary.cold_channel;
        if (hot !== ch) {
          series.push({ label: `Hot Channel (#${hot})`, color: "#dc2626", width: 2.0, y: getCol(hot) });
        }
        if (cold !== ch) {
          series.push({ label: `Cold Channel (#${cold})`, color: "#0f766e", width: 1.8, dashed: true, y: getCol(cold) });
        }
        const meanY = table.map((row) => {
          const valid = row.filter((v) => v !== null && Number.isFinite(v));
          if (valid.length === 0) return null;
          return valid.reduce((a, b) => a + b, 0) / valid.length;
        });
        series.push({ label: "Bundle Average", color: "#475569", width: 1.7, dashed: true, y: meanY });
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
      xLabel: "Axial elevation z [m]",
      yLabel: fMeta.label,
      yDigits: fMeta.digits,
    });

    // Vertical lines for spacer grids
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

    // Curves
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

    // PSBT experimental point when viewing void fraction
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

    const pData = getActivePlotData() || appState.result;
    const zHover = ((mx - pad.left) / pw) * pData.meta.height_m;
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

  // ==================== VIEW 3: RADIAL FUEL ROD PROFILE ====================
  function renderRadialChart() {
    const data = getActivePlotData();
    if (!data || !data.fuel) {
      radialUnavailable.innerHTML =
        "<p>1D radial fuel rod conduction is not available for this selection " +
        "(enable <em>1D radial rod conduction</em> in the left panel to compute pellet/cladding radial profiles).</p>";
      radialUnavailable.classList.remove("hidden");
      radialContent.classList.add("hidden");
      return;
    }
    const fuel = data.fuel;
    const rId = Math.min(Math.max(0, appState.selectedRod), fuel.n_rods_tot - 1);
    if ((fuel.pin_types || [])[rId] === "guide_tube") {
      radialUnavailable.innerHTML =
        `<p>Pin <strong>#${rId}</strong> is an unheated <strong>Guide Tube</strong> (q' = 0 kW/m, no UO₂ pellet). ` +
        `Select a fuel rod in the selector above or on the 2D Map to view the radial temperature profile.</p>`;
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

    const fuelName = fuel.fuel_material_label || "Fuel";
    const cladName = fuel.clad_material_label || "Cladding";
    const fuelShort = fuelName.split(" ")[0];
    const cladShort = cladName.split(" ")[0];

    // Continuous points (r_mm, T_K) to plot pellet + gap jump + cladding + boundary layer
    const pts = [{ r: 0, t: tCenter, tag: `Centerline ${fuelShort} (r = 0)` }];
    for (let k = 0; k < fuel.n_fuel_rings; k++) {
      pts.push({ r: fuel.r_nodes_mm[k], t: tRad[k], tag: `${fuelShort} Ring #${k + 1}` });
    }
    pts.push({ r: rFuel, t: tSurf, tag: `${fuelShort} Surface` });
    pts.push({ r: rCi, t: tCi, tag: `${cladShort} Inner Face` });
    for (let k = 0; k < fuel.n_clad_rings; k++) {
      pts.push({
        r: fuel.r_nodes_mm[fuel.n_fuel_rings + k],
        t: tRad[fuel.n_fuel_rings + k],
        tag: `${cladShort} Ring #${k + 1}`,
      });
    }
    pts.push({ r: rCo, t: tCo, tag: `${cladShort} Outer Face` });
    pts.push({ r: rBulk, t: tBulk, tag: "Coolant (T_bulk)" });

    const pad = { left: 74, right: 26, top: 42, bottom: 48 };
    const pw = Math.max(120, w - pad.left - pad.right);
    const ph = Math.max(120, h - pad.top - pad.bottom);

    const ymin = Math.floor((Math.min(tBulk, tCo) - 30) / 20) * 20;
    const ymax = Math.ceil((tCenter + 40) / 50) * 50;
    const x2px = (r) => pad.left + (r / rBulk) * pw;
    const y2px = (t) => pad.top + ph - ((t - ymin) / (ymax - ymin)) * ph;

    // Shaded material zones
    const zones = [
      { x0: 0, x1: rFuel, fill: "rgba(251, 146, 60, 0.13)", label: `${fuelShort} Pellet` },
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
      xLabel: "Radial radius r [mm]",
      yLabel: "Temperature T [K]",
      yDigits: 0,
    });

    // Horizontal T_Doppler (Rowlands) line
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

    // T(r) curve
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

    // Nodal points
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
      `Radial Profile — Rod R${rId} at z = ${data.geometry.z_mid[zIdx].toFixed(3)} m`,
      pad.left,
      22
    );

    // Radial slice side panel
    const metricsRows = [
      ["Rod", `R${rId}`],
      ["Materials", `${fuelShort} / ${cladShort}`],
      ["Elevation z", `${data.geometry.z_mid[zIdx].toFixed(3)} m`],
      ["Linear power q'", `${fuel.linear_power_kW_m[zIdx][rId].toFixed(2)} kW/m`],
      ["Convective HTC", `${fuel.htc_W_m2K[zIdx][rId].toFixed(0)} W/(m²·K)`],
      [`${fuelShort} centerline T`, `${tCenter.toFixed(1)} K (${(tCenter - 273.15).toFixed(0)} °C)`],
      [`${fuelShort} avg T`, `${fuel.t_fuel_avg_K[zIdx][rId].toFixed(1)} K`],
      ["T Doppler (Rowlands)", `${tDop.toFixed(1)} K`],
      ["Pellet surface T", `${tSurf.toFixed(1)} K`],
      ["He gap ΔT jump", `${(tSurf - tCi).toFixed(1)} K`],
      [`${cladShort} inner T`, `${tCi.toFixed(1)} K`],
      [`${cladShort} outer T`, `${tCo.toFixed(1)} K`],
      ["Bulk coolant T", `${tBulk.toFixed(2)} K`],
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

  // ==================== VIEW 4: DATA AND CONSERVATION ====================
  function populateDataView(data) {
    const s = data.summary;
    const m = data.meta;
    const kvs = [
      ["Scenario", m.preset],
      [
        "Arrangement",
        m.mode === "core" && data.core
          ? `Core ${data.core.symmetry} (${data.core.n_assemblies} assy. · ${m.n_fuel_rods} rods · ${m.n_guide_tubes} GT)`
          : m.n_rods >= 1
            ? `${m.n_rods}×${m.n_rods} (${m.n_fuel_rods} rods · ${m.n_guide_tubes} guide tubes)`
            : "Single subchannel S1",
      ],
      ["Mesh", `${m.n_ch} subchannels · ${m.n_gap} gaps · ${m.n_z} planes`],
      ["Boundary / Radial Profile", `${m.boundary_condition === "symmetry" ? "Symmetry" : "Wall / Duct"} · ${m.radial_profile || "uniform"}`],
      ["Properties", m.fluid_source.toUpperCase()],
      ["Regime / Void", m.two_phase ? `Two-phase (${m.void_model})` : "Single-phase"],
      ["SIMPLE Iterations", `${s.iterations}`],
      ["Residual P / H / Mom", `${s.res_pressure.toExponential(2)} / ${s.res_enthalpy.toExponential(2)} / ${s.res_momentum.toExponential(2)}`],
      ["Mass Conserv. Error", s.mass_conservation_rel_err.toExponential(3)],
      ["Energy Conserv. Error", s.energy_conservation_rel_err.toExponential(3)],
      ["Inlet Enthalpy", `${s.h_inlet_kJ_kg.toFixed(2)} kJ/kg`],
      ["Total Power", `${s.total_power_kW.toFixed(2)} kW`],
      ["F_ΔH (Hot Channel)", `${s.f_delta_h.toFixed(4)} (subchannel #${s.f_delta_h_channel})`],
      ["F_Q (Heat Flux Peak)", `${s.f_q.toFixed(4)} (#${s.f_q_channel} at z=${s.f_q_z_m.toFixed(2)} m)`],
      ["Max F_R (Radial)", `${s.f_radial_max.toFixed(4)}`],
      ["Total Pressure Drop ΔP", `${s.delta_p_kPa.toFixed(3)} kPa`],
      ["Irreversible Loss (Friction+Grids)", `${s.delta_p_friction_kPa.toFixed(3)} kPa`],
      ["Total Loss Coeff. K_tot", `${s.k_loss_total_avg.toFixed(3)} (hot: ${s.k_loss_total_hot.toFixed(3)})`],
      ["Max / Outlet Axial Velocity", `${s.max_velocity_m_s.toFixed(3)} / ${s.avg_velocity_out_m_s.toFixed(3)} m/s`],
      ["Max Cross-flow |w'|", `${s.max_crossflow_kg_ms.toFixed(5)} kg/(m·s)`],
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
        ["Pumping Power W_pump", `${(p.pumping_power_w * 1e-3).toFixed(3)} kW`],
        ["Thermal Ratio Q / W_pump", `${p.thermal_to_pumping_ratio.toFixed(1)}`],
        ["PEC Index (Webb)", `${p.pec_index.toFixed(4)}`],
        ["DNBR / ΔP", `${p.dnbr_per_delta_p_kpa.toFixed(4)} kPa⁻¹`],
        ["Mean Rod HTC", p.htc_mean_w_m2k > 0 ? `${p.htc_mean_w_m2k.toFixed(0)} W/(m²·K)` : "—"],
        ["DNBR Margin (≥ 1.30)", chip(p.margin_dnbr, "")],
        ["T_clad Margin (≤ 650 K)", chip(p.margin_t_clad_k, "K")],
        ["T_UO₂ Margin (≤ 2800 K)", chip(p.margin_t_fuel_k, "K")],
        ["ΔP Margin (≤ 300 kPa)", chip(p.margin_delta_p_pa * 1e-3, "kPa")],
        [
          "Design Constraints",
          p.all_constraints_satisfied > 0.5
            ? '<span class="badge-ok">FEASIBLE ✓</span>'
            : '<span class="badge-fail">VIOLATED ✗</span>',
        ],
      ];
      performanceSummary.innerHTML = perfRows
        .map(([k, v]) => `<div class="kv-row"><span>${k}</span><strong>${v}</strong></div>`)
        .join("");
    }

    const scopeToggle = $("data-table-scope-toggle");
    const headingEl = $("outlet-table-heading");
    const isCoreResult = m.mode === "core" && Boolean(data.core);
    const ddBv = isCoreResult ? getActivePlotData() : null;
    if (scopeToggle) {
      scopeToggle.classList.toggle("hidden", !(isCoreResult && ddBv && Array.isArray(ddBv.outlet_table)));
    }
    const showAssySubchannels = isCoreResult && appState.coreDataTableScope === "assembly" && Boolean(ddBv && Array.isArray(ddBv.outlet_table));
    if ($("data-scope-core-btn")) $("data-scope-core-btn").classList.toggle("active", !showAssySubchannels);
    if ($("data-scope-assy-btn")) $("data-scope-assy-btn").classList.toggle("active", showAssySubchannels);

    const activeRows = showAssySubchannels ? ddBv.outlet_table : data.outlet_table;
    const activeHotCh = showAssySubchannels ? ddBv.summary.hot_channel : s.hot_channel;
    if (headingEl) {
      headingEl.textContent = showAssySubchannels
        ? `Outlet State — Assembly (${ddBv.meta.core_ay}, ${ddBv.meta.core_ax}) Subchannels (z = L)`
        : (isCoreResult ? "Outlet State per Core Assembly (z = L)" : "Outlet State per Subchannel (z = L)");
    }

    const typesPt = { corner: "Corner", edge: "Edge", interior: "Interior", single: "Center S1", lumped: "Lumped" };
    tableCount.textContent =
      isCoreResult && !showAssySubchannels
        ? `${activeRows.length} assemblies`
        : `${activeRows.length} subchannels`;
    outletTbody.innerHTML = activeRows
      .map(
        (r) => `
        <tr data-ch="${r.ch}">
          <td>${isCoreResult && !showAssySubchannels ? r.ch : `#${r.ch}${r.ch === activeHotCh ? " ★" : ""}`}</td>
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

    if (!isCoreResult || showAssySubchannels) {
      outletTbody.querySelectorAll("tr").forEach((tr) => {
        tr.addEventListener("click", () => {
          appState.selectedChannel = parseInt(tr.dataset.ch, 10);
          axialChannelSel.value = String(appState.selectedChannel);
          highlightSelectedTableRow();
        });
      });
      highlightSelectedTableRow();
    }

    // ParaView & Post-Processing Files card
    const artCard = $("artifacts-card");
    const artList = $("artifacts-list");
    const artDirLbl = $("artifacts-dir-label");
    const artifacts = Array.isArray(m.artifacts) ? m.artifacts : [];
    if (artCard && artList) {
      if (artifacts.length > 0) {
        artCard.classList.remove("hidden");
        if (artDirLbl) artDirLbl.textContent = m.result_dir || "";
        const grpLabel = { paraview: "ParaView", csv: "CSV", json: "JSON", npz: "NPZ", other: "File" };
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

    // Neutronics <-> TH Coupling card (when present)
    const coupCard = $("coupling-data-card");
    const coupSum = $("coupling-data-summary");
    const coupTbl = $("coupling-history-table");
    const coupBadge = $("coupling-badge");
    const coup = data.coupling;
    if (coupCard && coupSum && coupTbl) {
      if (coup) {
        coupCard.classList.remove("hidden");
        if (coupBadge) {
          coupBadge.textContent = `${coup.openmc_backend || coup.source || "coupled"} · ${coup.converged ? "Converged" : "Partial"}`;
        }
        const kVal = Number(coup.k_eff);
        const kPcm = Number(coup.k_eff_std) * 1e5;
        const cRows = [
          ["k_eff", Number.isFinite(kVal) ? `${kVal.toFixed(5)}${Number.isFinite(kPcm) ? ` ± ${kPcm.toFixed(1)} pcm` : ""}` : "—"],
          ["Coupled Iterations", `${coup.iterations ?? (coup.history ? coup.history.length : 0)}`],
          ["Backend / Fluid", `${coup.openmc_backend || "—"} / ${coup.fluid_source || "—"}`],
          ["Doppler", `${coup.doppler_formula || "—"}`],
          ["Ratio P(4%)/P(2%)", coup.power_ratio_4pct_to_2pct != null ? Number(coup.power_ratio_4pct_to_2pct).toFixed(3) : "—"],
          ["z_peak (4%)", coup.z_peak_4pct_global_m != null ? `${Number(coup.z_peak_4pct_global_m).toFixed(3)} m` : "—"],
          ["T_fuel,eff (4% / 2%)", (coup.t_fuel_eff_4pct_avg_k != null && coup.t_fuel_eff_2pct_avg_k != null) ? `${Number(coup.t_fuel_eff_4pct_avg_k).toFixed(1)} / ${Number(coup.t_fuel_eff_2pct_avg_k).toFixed(1)} K` : "—"],
          ["T_out range", (coup.t_outlet_min_k != null && coup.t_outlet_max_k != null) ? `${Number(coup.t_outlet_min_k).toFixed(2)} – ${Number(coup.t_outlet_max_k).toFixed(2)} K` : "—"],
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

  // ==================== DRAWING HELPERS ====================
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

    // Axes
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

    // Labels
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

  // ==================== VIEW 5: OPTIMIZATION & DAKOTA (MULTI-OBJECTIVE + PARETO) ====================
  const OPT_OBJECTIVE_CATALOG = [
    { metric: "delta_p_core_pa", label: "Pressure Drop ΔP", unit: "kPa", scale: 1e-3, digits: 2, defaultSense: "minimize" },
    { metric: "min_dnbr", label: "Minimum DNBR", unit: "-", scale: 1, digits: 3, defaultSense: "maximize" },
    { metric: "pumping_power_w", label: "Pumping Power W_pump", unit: "kW", scale: 1e-3, digits: 3, defaultSense: "minimize" },
    { metric: "pec_index", label: "PEC Index (Webb)", unit: "-", scale: 1, digits: 4, defaultSense: "maximize" },
    { metric: "max_t_clad_outer_k", label: "Max T_clad", unit: "K", scale: 1, digits: 1, defaultSense: "minimize" },
    { metric: "max_t_fuel_centerline_k", label: "Max UO₂ Centerline T", unit: "K", scale: 1, digits: 1, defaultSense: "minimize" },
    { metric: "f_delta_h", label: "Factor F_ΔH", unit: "-", scale: 1, digits: 3, defaultSense: "minimize" },
    { metric: "max_void", label: "Max Void Fraction α", unit: "-", scale: 1, digits: 4, defaultSense: "minimize" },
    { metric: "thermal_to_pumping_ratio", label: "Thermal Ratio Q/W_pump", unit: "-", scale: 1, digits: 1, defaultSense: "maximize" },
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
    // Classic conflicting PWR pair: minimize ΔP (X axis) × maximize DNBR (Y axis)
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
      <div class="opt-obj-line-1">
        <select class="opt-obj-sel" title="Objective metric">${optsHtml}</select>
        <select class="opt-obj-sense" title="Optimization sense">
          <option value="maximize" ${sense === "maximize" ? "selected" : ""}>Maximize ↑</option>
          <option value="minimize" ${sense === "minimize" ? "selected" : ""}>Minimize ↓</option>
          <option value="target" ${sense === "target" ? "selected" : ""}>Target ◎</option>
        </select>
        <button type="button" class="btn-mini opt-obj-rm" title="Remove objective">×</button>
      </div>
      <div class="opt-obj-line-2">
        <input class="opt-obj-weight" type="number" min="1e-6" max="1000000" step="any" value="${defaultWeight}" title="Relative weight" placeholder="wt" />
        <input class="opt-obj-target ${sense === "target" ? "" : "hidden"}" type="number" step="any" placeholder="target" title="Target value (sense=target)" />
        <input class="opt-obj-expr" type="text" placeholder="expr (optional)" title="Optional safe math expression" />
      </div>
    `;
    const sel = row.querySelector(".opt-obj-sel");
    const senseSel = row.querySelector(".opt-obj-sense");
    const targetInp = row.querySelector(".opt-obj-target");
    senseSel.addEventListener("change", () => {
      if (targetInp) targetInp.classList.toggle("hidden", senseSel.value !== "target");
    });
    sel.addEventListener("change", () => {
      const meta = getObjectiveMeta(sel.value);
      senseSel.value = meta.defaultSense;
      if (targetInp) targetInp.classList.toggle("hidden", senseSel.value !== "target");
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
      <input class="opt-var-lo" type="number" step="any" value="${chosen.default_lower}" title="Lower bound" />
      <input class="opt-var-hi" type="number" step="any" value="${chosen.default_upper}" title="Upper bound" />
      <button type="button" class="btn-mini opt-var-rm" title="Remove variable">×</button>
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

  function updateDakotaEnvBadges() {
    const el = $("dak-env-badges");
    if (!el) return;
    const dak = appState.dakotaAvailable ? "Dakota: OK" : "Dakota: not found";
    const wsl = appState.dakotaWslAvailable ? "WSL: OK" : "WSL: n/a";
    el.textContent = `Native: OK · ${dak} · ${wsl}`;
  }

  function syncDakotaReferenceBanner() {
    const sumEl = $("dak-ref-summary");
    if (!sumEl) return;
    const wf = appState.workflow;
    const srcTab = wf.lastWorkedTab;
    const srcLabel = srcTab === "coupling" ? "Coupling" : (srcTab === "core" ? "Full Reactor" : (srcTab === "subchannel" ? "Assembly" : "Workspace"));
    const stem = (srcTab === "coupling" && wf.activeCouplingName)
      || (srcTab === "core" && wf.activeCoreName)
      || (srcTab === "subchannel" && wf.activeAssemblyName)
      || appState.activeStem
      || ($("case_name") && $("case_name").value.trim())
      || "unsaved_case";
    const mode = appState.caseMode || "bundle";
    const hasYaml = Boolean(appState.yamlText && appState.yamlText.trim());
    sumEl.textContent = `${srcLabel}: ${stem} (mode=${mode}${hasYaml ? ", YAML synced" : ", form-based"})`;
    updateDakotaEnvBadges();
  }

  let _dakStudioBound = false;
  function initDakotaStudioListeners() {
    if (_dakStudioBound) return;
    _dakStudioBound = true;
    const syncBtn = $("dak-sync-ref-btn");
    if (syncBtn) syncBtn.addEventListener("click", syncDakotaReferenceBanner);
    const customVarBtn = $("dak-add-custom-var-btn");
    if (customVarBtn) customVarBtn.addEventListener("click", () => addCustomMixedVarRow());
    const linkedBtn = $("dak-add-linked-btn");
    if (linkedBtn) linkedBtn.addEventListener("click", () => addLinkedDbVarRow());
    const preBtn = $("dak-pretest-btn");
    if (preBtn) preBtn.addEventListener("click", runDakotaPretestFromGui);
    const deckBtn = $("dak-deck-preview-btn");
    if (deckBtn) deckBtn.addEventListener("click", previewDakotaDeckFromGui);
    const applyBtn = $("dak-apply-best-btn");
    if (applyBtn) applyBtn.addEventListener("click", applyRecommendedDesignFromGui);
  }

  function addCustomMixedVarRow() {
    if (!optVarsList) return;
    const row = document.createElement("div");
    row.className = "opt-var-row opt-var-custom";
    row.innerHTML = `
      <select class="opt-var-type" title="Variable type">
        <option value="stepped">Stepped</option>
        <option value="list">List</option>
        <option value="dict">Linked Dict (JSON)</option>
      </select>
      <input class="opt-var-name" type="text" value="custom_var" placeholder="name" title="Variable name" />
      <button type="button" class="btn-mini opt-var-rm" title="Remove variable">×</button>
      <input class="opt-var-target" type="text" value="operating.mass_flux" placeholder="dotted.yaml.path" title="Target YAML dotted path" />
      <input class="opt-var-spec" type="text" value="2800,3600,400" placeholder="lo,hi,step OR vals OR JSON" title="For stepped: lo,hi,step. For list: v1,v2,v3. For dict: JSON {opt:{path:val}}" />
    `;
    const typeSel = row.querySelector(".opt-var-type");
    const targetInp = row.querySelector(".opt-var-target");
    const specInp = row.querySelector(".opt-var-spec");
    typeSel.addEventListener("change", () => {
      if (typeSel.value === "stepped") {
        targetInp.classList.remove("hidden");
        specInp.value = "2800,3600,400";
      } else if (typeSel.value === "list") {
        targetInp.classList.remove("hidden");
        specInp.value = "2800,3200,3600";
      } else {
        targetInp.classList.add("hidden");
        specInp.value = '{"low_k":{"spacer_grids.items.*.k_loss":0.7},"hi_k":{"spacer_grids.items.*.k_loss":1.1}}';
      }
    });
    row.querySelector(".opt-var-rm").addEventListener("click", () => {
      if (optVarsList.children.length > 1) row.remove();
    });
    optVarsList.appendChild(row);
  }

  function addLinkedDbVarRow() {
    if (!optVarsList) return;
    const presets = appState.dakotaLinkedPresets || {};
    const dbSources = Object.keys(presets);
    if (!dbSources.length) return;
    const row = document.createElement("div");
    row.className = "opt-var-row opt-var-linked";
    const srcOpts = dbSources.map((s) => `<option value="${s}">${s}</option>`).join("");
    row.innerHTML = `
      <select class="opt-var-db-src" title="Database preset source">${srcOpts}</select>
      <input class="opt-var-name" type="text" value="linked_opt" placeholder="var name" title="Variable name" />
      <button type="button" class="btn-mini opt-var-rm" title="Remove variable">×</button>
      <input class="opt-var-values" type="text" placeholder="keys comma-sep (empty=all)" title="Subset of DB keys" />
    `;
    row.querySelector(".opt-var-rm").addEventListener("click", () => {
      if (optVarsList.children.length > 1) row.remove();
    });
    optVarsList.appendChild(row);
  }

  async function runDakotaPretestFromGui() {
    showError("");
    const box = $("dak-pretest-summary");
    if (!box) return;
    box.classList.remove("hidden");
    box.textContent = "Running pre-test evaluation...";
    try {
      const payload = collectStudyPayload();
      payload.run_probe = Boolean($("dak-probe-chk") && $("dak-probe-chk").checked);
      payload.n_probe = payload.run_probe ? 2 : 1;
      const resp = await fetch("/api/study/pretest", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || "Pre-test failed.");
      const bOk = (data.boundary_checks || []).filter((b) => b.status === "OK").length;
      const bTot = (data.boundary_checks || []).length;
      const r = data.resources || {};
      const bud = data.budget || {};
      const advs = (data.advisories || [])
        .map((a) => `[${a.severity.toUpperCase()}] ${a.message}`)
        .join("\n");
      box.textContent =
        `Status: ${data.ready ? "READY" : "BLOCKED"} | Evals: ${bud.expected_evals} (${bud.min_evals}-${bud.max_evals}) | ` +
        `Boundary checks: ${bOk}/${bTot} OK | ` +
        `Est. time: ${r.estimated_wall_time_expected_s}s (${r.is_measured ? "measured" : "heuristic"}) | ` +
        `Peak RAM: ${r.estimated_peak_ram_mb} MB | Disk: ${r.estimated_disk_mb} MB\n${advs}`;
    } catch (err) {
      box.textContent = `Pre-test error: ${err.message}`;
    }
  }

  async function previewDakotaDeckFromGui() {
    showError("");
    const pre = $("dak-deck-preview");
    if (!pre) return;
    try {
      const resp = await fetch("/api/study/deck-preview", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(collectStudyPayload()),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || "Failed to build deck preview.");
      pre.textContent = data.deck || "";
      pre.classList.remove("hidden");
    } catch (err) {
      showError(err.message);
    }
  }

  async function applyRecommendedDesignFromGui() {
    showError("");
    if (!appState.optJobId && !appState.optBest) return;
    try {
      const payload = {
        job_id: appState.optJobId,
        base_yaml: appState.yamlText || "",
        variables: appState.optBest ? appState.optBest.variables : undefined,
      };
      const resp = await fetch("/api/study/apply-design", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || "Failed to apply design.");
      appState.yamlText = data.yaml;
      if (yamlEditor) yamlEditor.value = data.yaml;
      optStatusBadge.textContent = `Applied optimum to workspace YAML (${data.case_name})`;
    } catch (err) {
      showError(err.message);
    }
  }

  function collectStudyPayload() {
    const vars = Array.from(optVarsList.querySelectorAll(".opt-var-row")).map((row) => {
      if (row.classList.contains("opt-var-linked")) {
        const dbSrc = row.querySelector(".opt-var-db-src").value;
        const name = (row.querySelector(".opt-var-name").value || dbSrc.replace(".", "_")).trim();
        const rawKeys = (row.querySelector(".opt-var-values").value || "").trim();
        const values = rawKeys ? rawKeys.split(",").map((s) => s.trim()).filter(Boolean) : [];
        return { name, type: "dict", db_source: dbSrc, values };
      }
      if (row.classList.contains("opt-var-custom")) {
        const vtype = row.querySelector(".opt-var-type").value;
        const name = (row.querySelector(".opt-var-name").value || "custom_var").trim();
        const target = (row.querySelector(".opt-var-target").value || "").trim();
        const specStr = (row.querySelector(".opt-var-spec").value || "").trim();
        if (vtype === "stepped") {
          const parts = specStr.split(",").map((s) => parseFloat(s.trim()));
          return { name, type: "stepped", target, lower: parts[0], upper: parts[1], step: parts[2] };
        }
        if (vtype === "list") {
          const vals = specStr.split(",").map((s) => {
            const t = s.trim();
            const num = Number(t);
            return Number.isFinite(num) && t !== "" ? num : t;
          });
          return { name, type: "list", target, values: vals };
        }
        return { name, type: "dict", options: JSON.parse(specStr || "{}") };
      }
      return {
        name: row.querySelector(".opt-var-sel").value,
        lower: parseFloat(row.querySelector(".opt-var-lo").value),
        upper: parseFloat(row.querySelector(".opt-var-hi").value),
      };
    });
    const objectives = Array.from(optObjsList.querySelectorAll(".opt-obj-row")).map((row) => {
      const sense = row.querySelector(".opt-obj-sense").value;
      const tEl = row.querySelector(".opt-obj-target");
      const eEl = row.querySelector(".opt-obj-expr");
      const obj = {
        metric: row.querySelector(".opt-obj-sel").value,
        sense,
        weight: Math.max(0.01, parseFloat(row.querySelector(".opt-obj-weight").value) || 1.0),
      };
      if (sense === "target" && tEl && tEl.value !== "") {
        obj.target_value = parseFloat(tEl.value);
      }
      if (eEl && eEl.value.trim()) {
        obj.expression = eEl.value.trim();
      }
      return obj;
    });
    const hasMixed = vars.some((v) => v.type && v.type !== "continuous");
    const popVal = $("dak-pop-size") && $("dak-pop-size").value ? parseInt($("dak-pop-size").value, 10) : null;
    const rawLinesVal = $("dak-raw-lines") && $("dak-raw-lines").value.trim()
      ? $("dak-raw-lines").value.split(";").map((s) => s.trim()).filter(Boolean)
      : [];
    const algorithm = {
      method: optMethodSel.value,
      dakota_method: optDakotaMethodSel.value,
      samples: parseInt(optSamplesInp.value, 10) || 16,
      crossover_rate: $("dak-crossover") ? parseFloat($("dak-crossover").value) : 0.8,
      mutation_rate: $("dak-mutation") ? parseFloat($("dak-mutation").value) : 0.1,
      raw_method_lines: rawLinesVal,
    };
    if (popVal) algorithm.population_size = popVal;
    return {
      name: `gui_${appState.activeStem || ($("case_name") && $("case_name").value.trim()) || "case"}_study`,
      universal: hasMixed,
      base_yaml: appState.yamlText || "",
      base_request: collectFormPayload(),
      engine: $("opt-engine") ? $("opt-engine").value : "native",
      method: optMethodSel.value,
      dakota_method: optDakotaMethodSel.value,
      algorithm,
      artifact_policy: $("opt-artifact-policy") ? $("opt-artifact-policy").value : "minimal",
      resume: Boolean($("dak-resume-chk") && $("dak-resume-chk").checked),
      pareto_selection: optParetoSel ? optParetoSel.value : "utopia",
      n_samples: parseInt(optSamplesInp.value, 10) || 16,
      n_workers: parseInt(optWorkersInp.value, 10) || 1,
      threads_per_worker:
        $("opt-threads-per-worker") && $("opt-threads-per-worker").value.trim() !== ""
          ? Math.max(1, parseInt($("opt-threads-per-worker").value, 10))
          : null,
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
    optStatusBadge.textContent = "Starting...";

    try {
      const resp = await fetch("/api/study/start", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || "Failed to start study.");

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
            `${msg.completed}/${msg.total} · OK:${msg.n_ok} FAIL:${msg.n_fail} Feasible:${msg.n_feasible} · Pareto:${nFront}`;
          renderOptParetoBanner();
          renderOptTable();
          renderOptChart();
        } else if (msg.type === "done") {
          if (msg.best) appState.optBest = msg.best;
          if (msg.pareto) appState.optPareto = msg.pareto;
          const nFront = msg.pareto ? msg.pareto.n_front : 0;
          optProgressFill.style.width = "100%";
          optStatusBadge.textContent =
            `Completed (${msg.status}) · OK:${msg.n_ok} FAIL:${msg.n_fail} Feasible:${msg.n_feasible} · Pareto:${nFront} · ${msg.elapsed_s}s`;
          optRunBtn.disabled = false;
          optCancelBtn.classList.add("hidden");
          const applyBtn = $("dak-apply-best-btn");
          if (applyBtn && msg.best) applyBtn.classList.remove("hidden");
          closeOptStream();
          renderOptParetoBanner();
          renderOptTable();
          renderOptChart();
        } else if (msg.type === "error") {
          showError(msg.error || "Error during study.");
          optRunBtn.disabled = false;
          optCancelBtn.classList.add("hidden");
          const applyBtn = $("dak-apply-best-btn");
          if (applyBtn && msg.best) applyBtn.classList.remove("hidden");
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
      optStatusBadge.textContent = "Canceling...";
    } catch (_) {
      // ignore network error on cancel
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
      if (!resp.ok) throw new Error(data.error || "Failed to export Dakota deck.");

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
      knee: "Knee",
      weighted_sum: "Weighted Sum",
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
      ? ' <span class="badge-warn">(no 100% feasible point)</span>'
      : "";
    optParetoBanner.innerHTML =
      `<span class="badge-optimum">★ Recommended Optimum (#${b.eval_id})</span>` +
      `<span>Criterion: <strong>${crit}</strong>${dist !== null && dist !== undefined ? ` (d<sub>utopia</sub>=${Number(dist).toFixed(3)})` : ""}</span>` +
      `<span>Pareto Front: <strong>${p.n_front} pts</strong>${hvStr}${fbWarn}</span>` +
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
          .map(([k, v]) => {
            const fv = typeof v === "number" ? v.toPrecision(4) : String(v);
            return `${k}=${fv}`;
          })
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
          ? '<span class="badge-optimum">★ Optimum</span>'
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
      ctx.textBaseline = "middle";
      const line1 = "Configure variables and objectives on the left";
      const line2 = "and click 'Step 6 · Run Study' to visualize the Pareto Front in real time.";
      if (w < 540) {
        ctx.fillText(line1, w * 0.5, h * 0.5 - 10);
        ctx.fillText(line2, w * 0.5, h * 0.5 + 10);
      } else {
        ctx.fillText(`${line1} ${line2}`, w * 0.5, h * 0.5);
      }
      appState.optHitGeometry = null;
      return;
    }

    const compactHdr = w < 680;
    const pad = { left: 72, right: 28, top: compactHdr ? 48 : 44, bottom: 48 };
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
      xLabel = is1D ? varNames[0] : "Pressure Drop ΔP [kPa]";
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

    // Include Utopia point in the multi-objective chart scale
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

    // 1. 1D curve line or Pareto Front polyline (2D+)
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

    // 2. Dominated points (background)
    for (const p of pts) {
      if (frontIds.has(p.rec.eval_id) || p.rec.eval_id === bestId) continue;
      ctx.fillStyle = p.rec.all_constraints_satisfied
        ? "rgba(16, 185, 129, 0.52)"
        : "rgba(217, 119, 6, 0.55)";
      ctx.beginPath();
      ctx.arc(x2px(p.x), y2px(p.y), 4.2, 0, Math.PI * 2);
      ctx.fill();
    }

    // 3. Pareto Front points (except recommended optimum drawn as star)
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

    // 4. Utopia point + dashed line to the Recommended Optimum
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
      // Purple diamond (Utopia)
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

    // 5. Recommended Optimum star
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

    // Title and compact legend (wraps cleanly on narrow canvases)
    ctx.fillStyle = "#1e293b";
    ctx.font = "600 12px 'Segoe UI', sans-serif";
    ctx.textAlign = "left";
    ctx.textBaseline = "alphabetic";
    if (isMultiObj) {
      const hvPart = pareto ? ` · HV=${Number(pareto.hypervolume_norm || 0).toFixed(3)}` : "";
      const mainTitle = `Pareto Front (${frontIds.size} pts${hvPart})`;
      const legendStr = "Blue=Pareto · ★=Recommended · ◆=Utopia";
      if (compactHdr) {
        ctx.fillText(mainTitle, pad.left, 18);
        ctx.fillStyle = "#475569";
        ctx.font = "500 10.5px 'Segoe UI', sans-serif";
        ctx.fillText(legendStr, pad.left, 34);
      } else {
        ctx.fillText(`${mainTitle} — ${legendStr}`, pad.left, 22);
      }
    } else if (is1D) {
      ctx.fillText(`1D Sweep: ${yLabel} × ${xLabel}`, pad.left, 22);
    } else {
      ctx.fillText(`Trade-off: ${yLabel} × ΔP [kPa] (★ = best candidate)`, pad.left, 22);
    }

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
      ? " · <strong>★ RECOMMENDED OPTIMUM</strong>"
      : isPar
        ? " · <strong>Pareto Front</strong>"
        : "";
    const dU = p && p.utopia_distances && p.utopia_distances[r.eval_id] !== undefined
      ? `<br>d<sub>utopia</sub> = <strong>${Number(p.utopia_distances[r.eval_id]).toFixed(4)}</strong>`
      : "";
    const varsHtml = Object.entries(r.variables)
      .map(([k, v]) => `${k} = ${Number(v).toPrecision(4)}`)
      .join("<br>");
    const html =
      `<strong>Evaluation #${r.eval_id}</strong> (${r.all_constraints_satisfied ? "Feasible ✓" : "Constraint violated"})${pTag}<br>` +
      `${varsHtml}<br>` +
      `${hit.xLabel}: <strong>${best.x.toFixed(3)}</strong><br>` +
      `${hit.yLabel}: <strong>${best.y.toFixed(4)}</strong>${dU}`;
    placeTooltip(optTooltip, mx, my, rect.width, rect.height, html);
  }

  // ==================== YAML FILE STUDIO & "BANANA" VALIDATOR (v0.3.1 / v0.3.2) ====================
  function populateYamlPresetSelect() {
    if (!yamlPresetSelect) return;
    yamlPresetSelect.innerHTML = "";
    const official = appState.yamlPresets.filter((p) => p.category === "official");
    const dbTpls = appState.yamlPresets.filter((p) => p.category === "database");
    const examples = appState.yamlPresets.filter((p) => p.category === "example");

    if (official.length > 0) {
      const og = document.createElement("optgroup");
      og.label = "Official Presets (io/presets/)";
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
      og.label = "YAML Database Templates (Materials & Grids)";
      for (const p of dbTpls) {
        const opt = document.createElement("option");
        opt.value = p.id;
        opt.textContent = `${p.name} [YAML database]`;
        opt.title = p.description || "";
        og.appendChild(opt);
      }
      yamlPresetSelect.appendChild(og);
    }
    if (examples.length > 0) {
      const og = document.createElement("optgroup");
      og.label = "Tutorial Examples (examples/inputs/)";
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
    yamlMetaBadge.textContent = `${nLines} lines · ${kb} KB`;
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
      if (!resp.ok) throw new Error(data.error || `HTTP Error ${resp.status}`);
      if (yamlEditor) yamlEditor.value = data.yaml || "";
      appState.yamlLoadedOnce = true;
      const baseName = (data.filename || `${presetId}.yaml`).split("/").pop();
      appState.yamlCurrentFilename = baseName;
      if (yamlFilenameBadge) yamlFilenameBadge.textContent = data.filename || baseName;
      updateYamlMetaBadge();
      const loadHint =
        data.kind === "database"
          ? `Modular database template loaded: ${data.filename}\n\n` +
            `Edit the desired properties/grids, click "Validate (Banana)" to check SI laws, and ` +
            `click "Download .yaml" to save and reference via fuel.materials_db or spacer_grids.grids_db.`
          : `File loaded: ${data.filename}\n\nClick "Validate (Banana)" to verify SI parameters or "▶ Run YAML" to run and visualize in the GUI.`;
      setYamlDiagState("idle", "Loaded", "", loadHint);
    } catch (err) {
      setYamlDiagState("error", "Load error", "diag-err", err.message);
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
    setYamlDiagState("running", "Validating...", "", "Running declarative validator (Banana mode)...");
    try {
      const resp = await fetch("/api/case/validate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ yaml: yamlText }),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || `HTTP Error ${resp.status}`);
      if (data.ok) {
        const lines = [
          "[OK] YAML file is valid and ready to run!",
          "────────────────────────────────────────────────",
          ...(data.summary_lines || []).map((l) => `  • ${l}`),
        ];
        setYamlDiagState("ok", `Valid (${data.mode}) ✓`, "diag-ok", lines.join("\n"));
      } else {
        const pillTxt = data.has_banana
          ? `Banana Help (${data.n_issues})`
          : `${data.n_issues || 1} issue(s)`;
        setYamlDiagState(
          data.has_banana ? "warn" : "error",
          pillTxt,
          data.has_banana ? "diag-banana" : "diag-err",
          data.error || "YAML validation error."
        );
      }
      return data;
    } catch (err) {
      setYamlDiagState("error", "HTTP Error", "diag-err", err.message);
      return null;
    }
  }

  async function runYamlSimulation(explicitYaml = null) {
    if (!yamlEditor || appState.simRunning) return;
    const yamlText = (typeof explicitYaml === "string" && explicitYaml.trim())
      ? explicitYaml
      : (yamlEditor.value || appState.yamlText || "");
    if (!yamlText.trim()) {
      setYamlDiagState("warn", "Empty editor", "diag-banana", "Load a preset or write a YAML file before running.");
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
    setConsoleStatus("running", "Running YAML...");
    if (consoleIterMeta) consoleIterMeta.textContent = "Iterations: starting...";
    statusLine.textContent = "Validating and compiling full_input YAML file...";

    try {
      const resp = await fetch("/api/case/start", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ yaml: yamlText, case_file: appState.activeFile }),
      });
      const started = await resp.json();
      if (!resp.ok) {
        setSimRunningUI(false);
        setConsoleStatus("error", "Invalid YAML");
        const errText = started.error || `HTTP Error ${resp.status}`;
        showError(errText);
        statusLine.textContent = "Fix the YAML issues flagged by the Banana validator.";
        setYamlDiagState(
          started.banana ? "warn" : "error",
          started.banana ? "Banana Mode" : "Invalid YAML",
          started.banana ? "diag-banana" : "diag-err",
          errText
        );
        return;
      }

      // Immediately load the compiled RUN_NAME_full_input_XXXX.yaml into the YAML File viewer
      if (started.resolved_yaml) {
        appState.yamlText = started.resolved_yaml;
        yamlEditor.value = started.resolved_yaml;
        updateYamlMetaBadge();
      }
      if (started.resolved_input_file) {
        appState.resolvedInputFile = started.resolved_input_file;
        if (yamlFilenameBadge) {
          yamlFilenameBadge.textContent = started.resolved_input_file;
          yamlFilenameBadge.title = started.resolved_input_file;
        }
      }

      appendConsoleLog(
        "info",
        `━━━━━━━━ New run from ${started.resolved_input_name || "full_input.yaml"} (${started.preset} · mode=${started.mode}) ━━━━━━━━`
      );
      setActiveView("console");
      appState.simJobId = started.job_id;
      await streamSimulationJob(started.job_id, { autoSwitchMaster: true });
    } catch (err) {
      appendConsoleLog("error", err.message);
      showError(err.message);
      setConsoleStatus("error", "Error");
      statusLine.textContent = "Failed to run YAML.";
      setSimRunningUI(false);
    }
  }

  // ==================== VIEW 1B: MULTI-SCALE CORE + DRILL-DOWN (WAVE 3 + v0.3.2) ====================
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
        bypBadge.textContent = "Bypass: disabled";
      }
    }
    const typesBadge = $("core-types-badge");
    if (typesBadge) {
      if (core.is_heterogeneous && core.assembly_type_counts) {
        const parts = Object.entries(core.assembly_type_counts).map(([k, v]) => `${k}(${v})`);
        typesBadge.textContent = `Heterogeneous: ${parts.join(" · ")}`;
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
    const hetTag = core.is_heterogeneous ? " · heterogeneous" : "";
    ctx.fillText(
      `2D Core Map (${core.symmetry}, ${core.n_assemblies} assy., ${data.meta.n_ch} channels${hetTag}) — click for Drill-Down`,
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

      // Fidelity / value / type marker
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

    // Categorical legend (heterogeneous) or continuous colorbar
    const cbX = ox + gridW + 14;
    if (isCategorical) {
      ctx.font = "700 11px 'Segoe UI', sans-serif";
      ctx.fillStyle = "#152232";
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      ctx.fillText("Core Types:", cbX, oy + 8);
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
    if (titleEl) titleEl.textContent = `Drill-Down: Assembly (${dd.ay}, ${dd.ax})`;
    if (metaEl) {
      const blkTag = dd.has_axial_blockage ? " · Axial blk." : "";
      metaEl.textContent = `${aType} · ${dd.fidelity} · ${dd.ny}×${dd.nx} channels${blkTag}`;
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

        // Visual marker for full inlet/outlet blockage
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

    // Drill-down colorbar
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
        if (info.has_inlet_blockage) blkFlags.push("inlet nozzle");
        if (info.has_outlet_blockage) blkFlags.push("outlet nozzle");
        if (info.has_axial_blockage) blkFlags.push("localized axial blockage");
        const blkStr = blkFlags.length > 0 ? blkFlags.join(", ") : "none";
        inspEl.innerHTML =
          `<div><strong>Assembly (${info.ay}, ${info.ax})</strong> · Type: <code>${escapeHtmlText(info.assembly_type || "default")}</code> · <code>${info.fidelity}</code></div>` +
          `<div>Power: <strong>${info.power_MW.toFixed(2)} MW</strong> · Flow: <strong>${info.mass_flow_in_kg_s.toFixed(1)} → ${info.mass_flow_out_kg_s.toFixed(1)} kg/s</strong></div>` +
          `<div>T outlet max/avg: <strong>${info.t_out_max_K.toFixed(2)} / ${info.t_out_avg_K.toFixed(2)} K</strong> · max α: <strong>${info.max_void.toFixed(4)}</strong></div>` +
          `<div>min DNBR: <strong>${info.min_dnbr ?? "—"}</strong> · F_ΔH: <strong>${info.f_delta_h_max.toFixed(3)}</strong> · ΔP: <strong>${info.delta_p_kPa.toFixed(2)} kPa</strong></div>` +
          `<div>Fuel T_center: <strong>${info.max_t_fuel_centerline_K.toFixed(1)} K</strong> · Spider: <strong>${(info.spider_insertion * 100).toFixed(0)}%</strong> · Blk.: <strong>${blkStr}</strong></div>`;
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
    if (a.has_axial_blockage) flags.push("Axial blk.");
    if (a.has_inlet_blockage) flags.push("Inlet blk.");
    if (a.has_outlet_blockage) flags.push("Outlet blk.");
    const flagLine = flags.length > 0 ? `<br>⚠ <strong>${flags.join(" · ")}</strong>` : "";
    const html =
      `<strong>Assembly (${a.ay}, ${a.ax})</strong> [${a.fidelity}]<br>` +
      `Type: <strong>${escapeHtmlText(a.assembly_type || "default")}</strong><br>` +
      `Power: <strong>${a.power_MW.toFixed(2)} MW</strong> · Flow: <strong>${a.mass_flow_out_kg_s.toFixed(1)} kg/s</strong><br>` +
      `T<sub>out,max</sub>: <strong>${a.t_out_max_K.toFixed(2)} K</strong> · DNBR: <strong>${a.min_dnbr ?? "—"}</strong><br>` +
      `ΔP: <strong>${a.delta_p_kPa.toFixed(2)} kPa</strong> · Spider: <strong>${(a.spider_insertion * 100).toFixed(0)}%</strong>${flagLine}`;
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
    await selectCoreAssemblyAndLoad(ay, ax);
  }

  // ------------------------------------------------------------------
  // Multiphysics Coupling Studio (v0.5.0)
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
      return `<svg class="ts-svg" viewBox="0 0 ${w} ${h}"><text x="${w / 2}" y="${h / 2}" text-anchor="middle" font-size="12" fill="#64748b">Insufficient data</text></svg>`;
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
      // Silent when offline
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
        showCpError(data.error || "OpenMC coupling failed.");
        return;
      }
      renderCpKpis("cp-omc-kpis", [
        { label: "Status", value: data.converged ? "Converged" : "Partial" },
        { label: "Iterations", value: data.iterations },
        { label: "k_eff", value: Number(data.k_eff).toFixed(5) },
        { label: "Max T_fuel [K]", value: Number(data.max_t_fuel_k).toFixed(1) },
        { label: "Max void", value: Number(data.max_void).toFixed(4) },
        { label: "Power error", value: Number(data.power_conservation_err).toExponential(2) },
        { label: "Mass error", value: Number(data.mass_conservation_err).toExponential(2) },
        { label: "Energy error", value: Number(data.energy_conservation_err).toExponential(2) },
      ]);
      const charts = $("cp-omc-charts");
      if (charts) charts.classList.remove("hidden");
      const its = (data.history || []).map((r) => r.iteration);
      const ress = (data.history || []).map((r) => Math.max(Number(r.residual) || 1e-12, 1e-12));
      $("cp-omc-svg-res").innerHTML = buildCpSvgLine(its, ress, {
        logY: true,
        color: "#2563eb",
        xLabel: "Iteration",
        yLabel: "Rel. residual",
      });
      $("cp-omc-svg-ax").innerHTML = buildCpSvgLine(
        data.profiles.z_m,
        data.profiles.q_axial_kw_m,
        { color: "#dc2626", xLabel: "Height z [m]", yLabel: "q' [kW/m]" }
      );
      const gciWrap = $("cp-omc-gci-wrap");
      const gciTbl = $("cp-omc-gci-table");
      if (gciWrap && gciTbl && Array.isArray(data.gci) && data.gci.length > 0) {
        const hdr = "<thead><tr><th>QoI</th><th>Coarse</th><th>Medium</th><th>Fine</th><th>p</th><th>GCI<sub>fine</sub> [%]</th><th>U<sub>total</sub></th><th>Type</th></tr></thead>";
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
      showCpError(`Network error: ${err.message}`);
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
        showCpError(data.error || "Failed to generate precice-config.xml.");
        return;
      }
      $("cp-prc-xml").textContent = data.xml;
      const dl = $("cp-prc-dl");
      dl.href = data.download_url;
      dl.setAttribute("download", data.filename);
      $("cp-prc-xml-wrap").classList.remove("hidden");
    } catch (err) {
      showCpError(`Network error: ${err.message}`);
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
        showCpError(data.error || "preCICE demo failed.");
        return;
      }
      renderCpKpis("cp-prc-kpis", [
        { label: "Status", value: data.converged ? "Converged" : "Partial" },
        { label: "Steps / Iters", value: data.iterations },
        { label: "Max ΔR_clad [μm]", value: Number(data.max_delta_r_um).toFixed(1) },
        { label: "ΔP min–max [kPa]", value: `${(data.delta_p_min_pa * 1e-3).toFixed(1)}–${(data.delta_p_max_pa * 1e-3).toFixed(1)}` },
        { label: "Mass error", value: Number(data.mass_conservation_err).toExponential(2) },
        { label: "Energy error", value: Number(data.energy_conservation_err).toExponential(2) },
      ]);
      const fl = $("cp-prc-fields");
      if (fl) {
        const items = (data.exchanged_fields || []).map((f) => `<li>${escapeHtmlText(f)}</li>`).join("");
        fl.innerHTML = `<h3>Fields exchanged in scenario</h3><ul>${items}</ul>`;
        fl.classList.remove("hidden");
      }
    } catch (err) {
      showCpError(`Network error: ${err.message}`);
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
        showCpError(data.error || "Failed to export .fmu.");
        return;
      }
      $("cp-fmi-xml").textContent = data.model_description_xml;
      const dl = $("cp-fmi-dl");
      dl.href = data.download_url;
      dl.setAttribute("download", data.filename);
      $("cp-fmi-xml-wrap").classList.remove("hidden");
    } catch (err) {
      showCpError(`Network error: ${err.message}`);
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
        showCpError(data.error || "FMI co-simulation failed.");
        return;
      }
      renderCpKpis("cp-fmi-kpis", [
        { label: "Status", value: data.converged ? "Converged" : "Partial" },
        { label: "Mode", value: data.implicit ? `Implicit (${data.implicit_rollbacks} rb)` : "Explicit" },
        { label: "Inlet", value: data.inlet_bc_type },
        { label: "Max mass error", value: Number(data.max_mass_err).toExponential(2) },
        { label: "Max energy error", value: Number(data.max_energy_err).toExponential(2) },
        { label: "Time [s]", value: Number(data.elapsed_s).toFixed(2) },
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
      showCpError(`Network error: ${err.message}`);
    } finally {
      if (btn) btn.disabled = false;
    }
  }

  function updateOpenmcRunButtonLabel() {
    const btn = $("cp-omc-workflow-run-btn");
    const chk = $("omc_run_immediately");
    if (!btn || !chk) return;
    btn.textContent = chk.checked
      ? "Prepare & Run Coupled"
      : "Prepare Only (run_immediately=false)";
  }

  function updateOpenmcGeomBanner(d) {
    const txt = $("cp-omc-geom-text");
    if (!txt) return;
    const mode = (d && d.mode) || appState.caseMode || "bundle";
    const coreCard = $("omc-core-card");
    if (coreCard) coreCard.classList.toggle("hidden", mode !== "core");
    const sbCard = $("sidebar-openmc-card");
    if (sbCard) sbCard.classList.toggle("hidden", mode === "psbt");
    if (mode === "core") {
      const mask = (d && d.core_mask_grid) || appState.omcCoreMaskGrid || [];
      const nAy = mask.length;
      const nAx = nAy > 0 ? mask[0].length : 0;
      const nAct = mask.reduce((acc, r) => acc + r.filter(Boolean).length, 0);
      const sym = (d && d.core_symmetry) || ($("core_symmetry") ? $("core_symmetry").value : "full");
      const pAssy = Number((d && d.core_assembly_pitch_mm) ?? 215.0);
      const nZ = parseInt((d && d.n_z) ?? ($("n_z") ? $("n_z").value : 12), 10) || 12;
      txt.textContent = `Core ${nAy}×${nAx} (${nAct} active assemblies) · sym=${sym} · P_assy=${pAssy.toFixed(2)} mm · n_z=${nZ}`;
      return;
    }
    if (mode !== "bundle") {
      txt.textContent = `Current case mode is '${mode}'. Single-file OpenMC supports bundle and core geometries.`;
      return;
    }
    const nRods = parseInt((d && d.n_rods) ?? ($("n_rods") ? $("n_rods").value : 5), 10) || 5;
    const pitch = Number((d && d.pitch_mm) ?? ($("pitch_mm") ? $("pitch_mm").value : 12.6));
    const rodD = Number((d && d.rod_diameter_mm) ?? ($("rod_diameter_mm") ? $("rod_diameter_mm").value : 9.5));
    const gtCount = Array.isArray(d && d.guide_tube_positions)
      ? d.guide_tube_positions.length
      : getGuideTubeListSorted().length;
    const hM = Number((d && d.height_m) ?? ($("height_m") ? $("height_m").value : 3.66));
    const nZ = parseInt((d && d.n_z) ?? ($("n_z") ? $("n_z").value : 20), 10) || 20;
    txt.textContent = `${nRods}×${nRods} bundle · pitch ${pitch.toFixed(2)} mm · rod OD ${rodD.toFixed(2)} mm · ${gtCount} GT/IT · H=${hM.toFixed(3)} m · n_z=${nZ}`;
  }

  function updateOpenmcSidebarCard() {
    const badge = $("sidebar-openmc-badge");
    const sum = $("sidebar-openmc-summary");
    if (!badge || !sum) return;
    if (!appState.hasOpenmcConfig) {
      badge.textContent = "Standalone TH";
      badge.className = "mono-badge";
      sum.textContent = "Configure single-file neutronics, cross-sections, pin enrichments, and coupled runs.";
      return;
    }
    const cMode = ($("omc_coupling_mode") && $("omc_coupling_mode").value) || "openmc";
    const bk = ($("omc_backend") && $("omc_backend").value) || "auto";
    const batches = ($("omc_batches") && $("omc_batches").value) || "100";
    const parts = ($("omc_particles") && $("omc_particles").value) || "10000";
    const runImm = Boolean($("omc_run_immediately") && $("omc_run_immediately").checked);
    badge.textContent = cMode === "openmc" ? `OpenMC (${bk})` : "OpenMC off";
    badge.className = cMode === "openmc" ? "mono-badge ic-badge-ok" : "mono-badge";
    sum.textContent = `${batches} batches · ${parts} part./batch · run_immediately=${runImm ? "true" : "false"}`;
  }

  function renderOmcPinEnrichmentGrid() {
    const grid = $("omc-pin-enr-grid");
    if (!grid) return;
    const nRods = Math.max(1, parseInt($("n_rods") ? $("n_rods").value : 5, 10) || 5);
    const defEnr = parseFloat($("omc_enrichment_wt") ? $("omc_enrichment_wt").value : 3.1) || 3.1;
    const gtSet = new Set(getGuideTubeListSorted().map((p) => `${p[0]},${p[1]}`));
    if (
      !Array.isArray(appState.omcPinEnrichmentMatrix)
      || appState.omcPinEnrichmentMatrix.length !== nRods
      || appState.omcPinEnrichmentMatrix.some((r) => !Array.isArray(r) || r.length !== nRods)
    ) {
      appState.omcPinEnrichmentMatrix = Array.from({ length: nRods }, (_, ry) =>
        Array.from({ length: nRods }, (_, rx) => (gtSet.has(`${ry},${rx}`) ? 0.0 : defEnr))
      );
    }
    grid.style.gridTemplateColumns = `repeat(${nRods}, minmax(44px, 1fr))`;
    grid.innerHTML = "";
    // Display top row (ry = n_rods - 1) first to match geometric orientation
    for (let ry = nRods - 1; ry >= 0; ry -= 1) {
      for (let rx = 0; rx < nRods; rx += 1) {
        if (gtSet.has(`${ry},${rx}`)) {
          const gt = document.createElement("div");
          gt.className = "omc-enr-gt";
          gt.textContent = "GT";
          gt.title = `Guide/Instrument Tube (${ry}, ${rx})`;
          grid.appendChild(gt);
        } else {
          const inp = document.createElement("input");
          inp.type = "number";
          inp.step = "any";
          inp.min = "0";
          inp.max = "20";
          inp.className = "omc-enr-cell";
          inp.value = String(appState.omcPinEnrichmentMatrix[ry][rx] ?? defEnr);
          inp.title = `Pin (${ry}, ${rx}) wt% U-235`;
          inp.addEventListener("change", () => {
            const v = parseFloat(inp.value);
            appState.omcPinEnrichmentMatrix[ry][rx] = Number.isFinite(v) ? v : defEnr;
            if ($("omc_enr_mode")) $("omc_enr_mode").value = "grid";
            appState.hasOpenmcConfig = true;
            schedulePatchFromSidebar();
          });
          grid.appendChild(inp);
        }
      }
    }
  }

  function renderOmcCoreEnrichmentGrid() {
    const grid = $("omc-core-enr-grid");
    if (!grid) return;
    const mask = appState.omcCoreMaskGrid;
    if (!Array.isArray(mask) || mask.length === 0) {
      grid.innerHTML = '<span class="hint-text">Open a core case to edit assembly enrichments.</span>';
      return;
    }
    const nAy = mask.length;
    const nAx = mask[0].length;
    const defEnr = parseFloat($("omc_enrichment_wt") ? $("omc_enrichment_wt").value : 3.1) || 3.1;
    if (
      !Array.isArray(appState.omcCoreEnrichmentMatrix)
      || appState.omcCoreEnrichmentMatrix.length !== nAy
      || appState.omcCoreEnrichmentMatrix.some((r) => !Array.isArray(r) || r.length !== nAx)
    ) {
      appState.omcCoreEnrichmentMatrix = mask.map((row) => row.map((act) => (act ? defEnr : 0.0)));
    }
    grid.style.gridTemplateColumns = `repeat(${nAx}, minmax(44px, 1fr))`;
    grid.innerHTML = "";
    for (let ay = 0; ay < nAy; ay += 1) {
      for (let ax = 0; ax < nAx; ax += 1) {
        if (!mask[ay][ax]) {
          const empty = document.createElement("div");
          empty.className = "omc-enr-gt omc-enr-refl";
          empty.textContent = "R";
          empty.title = `Reflector slot (${ay}, ${ax})`;
          grid.appendChild(empty);
        } else {
          const inp = document.createElement("input");
          inp.type = "number";
          inp.step = "any";
          inp.min = "0";
          inp.max = "20";
          inp.className = "omc-enr-cell";
          inp.value = String(appState.omcCoreEnrichmentMatrix[ay][ax] ?? defEnr);
          inp.title = `Assembly (${ay}, ${ax}) wt% U-235`;
          inp.addEventListener("change", () => {
            const v = parseFloat(inp.value);
            appState.omcCoreEnrichmentMatrix[ay][ax] = Number.isFinite(v) ? v : defEnr;
            appState.hasOpenmcConfig = true;
            schedulePatchFromSidebar();
          });
          grid.appendChild(inp);
        }
      }
    }
  }

  function applyOpenmcFormState(d) {
    const n = d && d.neutronics;
    const co = d && d.coupling_openmc;
    const hasCfg = Boolean(n || (co && co.mode === "openmc"));
    appState.hasOpenmcConfig = hasCfg;
    appState.omcCoreMaskGrid = (d && Array.isArray(d.core_mask_grid)) ? d.core_mask_grid : null;
    const setVal = (id, val) => {
      const el = $(id);
      if (el && val !== undefined && val !== null) el.value = String(val);
    };
    const setChk = (id, val) => {
      const el = $(id);
      if (el && val !== undefined && val !== null) el.checked = Boolean(val);
    };

    if (n) {
      setVal("omc_cross_sections", n.cross_sections || "");
      setVal("omc_batches", n.batches ?? 100);
      setVal("omc_inactive", n.inactive ?? 25);
      setVal("omc_particles", n.particles ?? 10000);
      setVal("omc_seed", n.seed ?? "");
      setVal("omc_threads", n.threads ?? "");
      setVal("omc_temp_method", n.temperature_method || "interpolation");
      if (Array.isArray(n.temperature_range) && n.temperature_range.length === 2) {
        setVal("omc_temp_min", n.temperature_range[0]);
        setVal("omc_temp_max", n.temperature_range[1]);
      }
      setChk("omc_entropy_enabled", n.entropy_mesh_enabled !== false);
      setVal("omc_symmetry", n.symmetry || "full");
      setVal("omc_axial_mesh", n.axial_mesh || "match_th");
      setVal("omc_n_axial", n.n_axial ?? "");
      const bc = n.boundary_conditions || {};
      setVal("omc_bc_xmin", bc.x_min || "reflective");
      setVal("omc_bc_xmax", bc.x_max || "reflective");
      setVal("omc_bc_ymin", bc.y_min || "reflective");
      setVal("omc_bc_ymax", bc.y_max || "reflective");
      setVal("omc_bc_zmin", bc.z_min || "vacuum");
      setVal("omc_bc_zmax", bc.z_max || "vacuum");

      const mats = n.materials || {};
      const fm = mats.fuel || {};
      setVal("omc_enrichment_wt", fm.enrichment_wt ?? 3.1);
      if (Array.isArray(fm.pin_enrichment_map) && fm.pin_enrichment_map.length > 0) {
        appState.omcPinEnrichmentMatrix = fm.pin_enrichment_map.map((r) => r.map((v) => Number(v)));
        setVal("omc_enr_mode", "grid");
      } else {
        appState.omcPinEnrichmentMatrix = null;
        setVal("omc_enr_mode", "uniform");
      }
      setVal("omc_fuel_density", fm.density != null ? (Number(fm.density) > 50 ? (Number(fm.density) * 1e-3).toFixed(3) : fm.density) : "");
      const cm = mats.coolant || {};
      setVal("omc_boron_ppm", cm.boron_ppm ?? 1000);
      setVal("omc_sab", cm.s_alpha_beta || "");
      setVal("omc_mat_clad", mats.cladding || d.clad_material || "zircaloy_4");
      setVal("omc_mat_gt", mats.guide_tube || mats.cladding || d.clad_material || "zircaloy_4");
      setVal("omc_mat_grid_default", mats.spacer_grid_default || "zircaloy_4");
      setVal("omc_mat_grid_end", mats.spacer_grid_end || "inconel_718");

      const ax = n.axial_structures || {};
      const mToCm = (v) => (v != null ? Number((Number(v) * 100).toFixed(4)) : 0);
      setVal("omc_bot_refl_cm", mToCm(ax.bottom_reflector));
      setVal("omc_top_refl_cm", mToCm(ax.top_reflector));
      setChk("omc_include_grids", ax.include_spacer_grids !== false);
      setVal("omc_lo_plate_h", mToCm(ax.lower_core_plate_height));
      setVal("omc_lo_noz_h", mToCm(ax.lower_nozzle_height));
      setVal("omc_lo_noz_m", ax.lower_nozzle_mass ?? 0);
      setVal("omc_lo_plug_h", mToCm(ax.lower_end_plug_height));
      setVal("omc_gas_plenum_h", mToCm(ax.gas_plenum_height));
      setVal("omc_up_plug_h", mToCm(ax.upper_end_plug_height));
      setVal("omc_up_noz_h", mToCm(ax.upper_nozzle_height));
      setVal("omc_up_noz_m", ax.upper_nozzle_mass ?? 0);
      setVal("omc_up_plate_h", mToCm(ax.upper_core_plate_height));

      const tl = n.tallies || {};
      setVal("omc_power_score", tl.power_score || "heating-local");
      setVal("omc_energy_cutoff", tl.energy_cutoff_ev ?? 0.625);
      setChk("omc_flux_2g", tl.fuel_flux_2g !== false);

      const dep = n.depletion || {};
      setChk("omc_dep_enabled", Boolean(dep.enabled));
      setChk("omc_dep_bu_k", dep.burnup_k_degradation !== false);
      setVal("omc_dep_th_coupling", dep.th_coupling || "per_step");
      setVal("omc_dep_chain_file", dep.chain_file || "");
      setVal("omc_dep_integrator", dep.integrator || "predictor");
      setVal("omc_dep_norm", dep.normalization_mode || "fission-q");
      setVal("omc_dep_timesteps", Array.isArray(dep.timesteps) ? dep.timesteps.join(", ") : "");
      setVal("omc_dep_units", dep.timestep_units || "MWd/kg");
      setVal("omc_dep_boron_sched", Array.isArray(dep.boron_ppm_schedule) ? dep.boron_ppm_schedule.join(", ") : "");

      // Populate Multi-Material Fuel Zones from pin_types if present
      if (fm.pin_types && typeof fm.pin_types === "object" && Object.keys(fm.pin_types).length > 0) {
        const zones = [];
        for (const [zName, zSpec] of Object.entries(fm.pin_types)) {
          const zs = zSpec && typeof zSpec === "object" ? zSpec : {};
          const comps = Array.isArray(zs.components) && zs.components.length > 0
            ? zs.components.map((c) => ({
                material: String(c.material || "UO2"),
                fraction_pct: Number(c.fraction_pct ?? (c.fraction != null ? Number(c.fraction) * 100 : 100)),
              }))
            : [{ material: String(zs.material || "UO2"), fraction_pct: 100.0 }];
          zones.push({
            name: String(zName),
            enrichment_wt: Number(zs.enrichment_wt ?? fm.enrichment_wt ?? 3.1),
            components: comps,
          });
        }
        appState.workflow.cpFuelZones = zones;
      }

      const nc = n.core || {};
      setVal("omc_core_granularity", nc.coupling_granularity || "match_th");
      setVal("omc_core_baffle_cm", nc.baffle_thickness != null ? Number((Number(nc.baffle_thickness) * 100).toFixed(3)) : 2.22);
      setVal("omc_core_baffle_mat", nc.baffle_material || "ss304");
      setVal("omc_core_refl_cm", nc.radial_reflector_thickness != null ? Number((Number(nc.radial_reflector_thickness) * 100).toFixed(2)) : 20);
      setVal("omc_core_barrel_ir", nc.core_barrel_inner_radius ?? "");
      setVal("omc_core_barrel_or", nc.core_barrel_outer_radius ?? "");

      const cr = n.control_rods || {};
      setChk("omc_cr_enabled", Boolean(cr.enabled));
      setChk("omc_cr_sync_spider", cr.sync_with_spider !== false);
      setVal("omc_cr_mat", cr.absorber_material || "ag_in_cd");
      setVal("omc_cr_radius_mm", cr.absorber_radius != null ? Number((Number(cr.absorber_radius) * 1000).toFixed(3)) : 4.33);

      if (Array.isArray(fm.assembly_enrichment_map)) {
        appState.omcCoreEnrichmentMatrix = fm.assembly_enrichment_map.map((r) => r.map((v) => Number(v) || 0));
      } else {
        appState.omcCoreEnrichmentMatrix = null;
      }
    } else {
      appState.omcPinEnrichmentMatrix = null;
      appState.omcCoreEnrichmentMatrix = null;
      setVal("omc_enr_mode", "uniform");
    }

    if (co) {
      setVal("omc_coupling_mode", co.mode || "none");
      setVal("cp_engine", co.mode === "serpent" ? "serpent" : "openmc");
      setVal("cp_mapping_strategy", co.mapping_mode === "lumped" ? "lumped" : "one_to_one");
      if (co.serpent_material_name) setVal("serp_material_name", co.serpent_material_name);
      if (co.serpent_ifc_file) setVal("serp_ifc_file", co.serpent_ifc_file);
      if (co.serpent_power_file) setVal("serp_power_file", co.serpent_power_file);
      if (co.serpent_res_file) setVal("serp_res_file", co.serpent_res_file);
      setVal("omc_backend", co.backend || "auto");
      setVal("omc_docker_image", co.docker_image || "openmc/openmc:latest");
      setVal("omc_run_mode", co.run_mode || "coupled");
      setChk("omc_run_immediately", Boolean(co.run_immediately));
      setVal("omc_relax_scheme", co.relaxation_scheme || "aitken");
      setVal("omc_relax_omega", co.relaxation_omega ?? 0.5);
      setVal("omc_max_iter", co.max_iterations ?? 20);
      setVal("omc_conv_mode", co.convergence_mode || "hierarchical");
      setVal("omc_bypass", co.bypass_fraction ?? 0);
      setVal("omc_tol_keff", co.tol_keff_pcm ?? 25);
      setVal("omc_tol_power", co.tol_power ?? 0.005);
      setVal("omc_tol_tf", co.tol_t_fuel_k ?? 1.0);
      setVal("omc_tol_tc", co.tol_rms_t_cool_k ?? 0.05);
      setVal("omc_working_dir", co.working_dir || "");
      setChk("omc_keep_sp", Boolean(co.keep_statepoints));
    } else {
      setVal("omc_coupling_mode", "none");
      setVal("cp_engine", "openmc");
      setVal("cp_mapping_strategy", "one_to_one");
      setChk("omc_run_immediately", false);
    }

    updateOpenmcGeomBanner(d);
    updateCouplingEngineUI();
    updateOmcActiveBatchesBadge();
    renderCpFuelZones();
    renderOmcPinEnrichmentGrid();
    renderOmcCoreEnrichmentGrid();
    updateOpenmcRunButtonLabel();
    updateOpenmcSidebarCard();
  }

  function collectOpenmcFormPayload() {
    const numList = (raw) =>
      String(raw || "")
        .split(/[,\s;]+/)
        .map((s) => s.trim())
        .filter(Boolean)
        .map((s) => Number(s))
        .filter((v) => Number.isFinite(v));

    const optNum = (id) => {
      const el = $(id);
      if (!el || el.value.trim() === "") return null;
      const v = Number(el.value);
      return Number.isFinite(v) ? v : null;
    };
    const optStr = (id) => {
      const el = $(id);
      if (!el || el.value.trim() === "") return null;
      return el.value.trim();
    };
    const nRods = Math.max(1, parseInt($("n_rods") ? $("n_rods").value : 5, 10) || 5);
    const fuelObj = {
      enrichment_wt: parseFloat($("omc_enrichment_wt").value) || 3.1,
    };
    const fDens = optNum("omc_fuel_density");
    if (fDens !== null) fuelObj.density = `${fDens} g/cm^3`;
    if ($("omc_enr_mode") && $("omc_enr_mode").value === "grid" && Array.isArray(appState.omcPinEnrichmentMatrix) && appState.omcPinEnrichmentMatrix.length === nRods) {
      fuelObj.pin_enrichment_map = appState.omcPinEnrichmentMatrix.map((row) => row.map((v) => Number(v) || 0));
    } else {
      fuelObj.pin_enrichment_map = null;
    }
    if (Array.isArray(appState.workflow.cpFuelZones) && appState.workflow.cpFuelZones.length > 0) {
      const pinTypes = {};
      for (const z of appState.workflow.cpFuelZones) {
        const zKey = String(z.name || "UO2_Zone").trim() || "UO2_Zone";
        pinTypes[zKey] = {
          enrichment_wt: Number(z.enrichment_wt) || 3.1,
          components: (z.components || []).map((c) => ({
            material: String(c.material || "UO2"),
            fraction_pct: Number(c.fraction_pct) || 0.0,
          })),
        };
      }
      fuelObj.pin_types = pinTypes;
    }

    const axObj = {
      bottom_reflector: `${parseFloat($("omc_bot_refl_cm").value) || 0} cm`,
      top_reflector: `${parseFloat($("omc_top_refl_cm").value) || 0} cm`,
      include_spacer_grids: Boolean($("omc_include_grids").checked),
    };
    const addAxCm = (id, key) => {
      const v = optNum(id);
      if (v !== null && v > 0) axObj[key] = `${v} cm`;
    };
    const addAxKg = (id, key) => {
      const v = optNum(id);
      if (v !== null && v > 0) axObj[key] = `${v} kg`;
    };
    addAxCm("omc_lo_plate_h", "lower_core_plate_height");
    addAxCm("omc_lo_noz_h", "lower_nozzle_height");
    addAxKg("omc_lo_noz_m", "lower_nozzle_mass");
    addAxCm("omc_lo_plug_h", "lower_end_plug_height");
    addAxCm("omc_gas_plenum_h", "gas_plenum_height");
    addAxCm("omc_up_plug_h", "upper_end_plug_height");
    addAxCm("omc_up_noz_h", "upper_nozzle_height");
    addAxKg("omc_up_noz_m", "upper_nozzle_mass");
    addAxCm("omc_up_plate_h", "upper_core_plate_height");

    const tsList = numList($("omc_dep_timesteps").value).filter((v) => v > 0);
    const bSched = numList($("omc_dep_boron_sched").value).filter((v) => v >= 0);
    const depObj = {
      enabled: Boolean($("omc_dep_enabled").checked),
      chain_file: optStr("omc_dep_chain_file"),
      timesteps: tsList,
      timestep_units: $("omc_dep_units").value || "MWd/kg",
      integrator: $("omc_dep_integrator").value || "predictor",
      normalization_mode: $("omc_dep_norm") ? ($("omc_dep_norm").value || "fission-q") : "fission-q",
      th_coupling: $("omc_dep_th_coupling").value || "per_step",
      burnup_k_degradation: Boolean($("omc_dep_bu_k").checked),
    };
    if (bSched.length > 0) depObj.boron_ppm_schedule = bSched;

    const neutObj = {
      cross_sections: optStr("omc_cross_sections"),
      batches: parseInt($("omc_batches").value, 10) || 100,
      inactive: parseInt($("omc_inactive").value, 10) || 25,
      particles: parseInt($("omc_particles").value, 10) || 10000,
      symmetry: $("omc_symmetry").value || "full",
      axial_mesh: $("omc_axial_mesh").value || "match_th",
      temperature_method: $("omc_temp_method").value || "interpolation",
      temperature_range: [
        parseFloat($("omc_temp_min").value) || 293.6,
        parseFloat($("omc_temp_max").value) || 2500.0,
      ],
      entropy_mesh_enabled: Boolean($("omc_entropy_enabled").checked),
      boundary_conditions: {
        x_min: $("omc_bc_xmin").value,
        x_max: $("omc_bc_xmax").value,
        y_min: $("omc_bc_ymin").value,
        y_max: $("omc_bc_ymax").value,
        z_min: $("omc_bc_zmin").value,
        z_max: $("omc_bc_zmax").value,
      },
      materials: {
        fuel: fuelObj,
        coolant: {
          boron_ppm: parseFloat($("omc_boron_ppm").value) || 0.0,
          s_alpha_beta: optStr("omc_sab"),
        },
        cladding: $("omc_mat_clad").value || "zircaloy_4",
        guide_tube: $("omc_mat_gt").value || "zircaloy_4",
        spacer_grid_default: $("omc_mat_grid_default").value || "zircaloy_4",
        spacer_grid_end: $("omc_mat_grid_end").value || "inconel_718",
      },
      axial_structures: axObj,
      tallies: {
        power_score: $("omc_power_score").value || "heating-local",
        fuel_flux_2g: Boolean($("omc_flux_2g").checked),
        energy_cutoff_ev: parseFloat($("omc_energy_cutoff").value) || 0.625,
      },
      depletion: depObj,
    };
    const seedVal = optNum("omc_seed");
    if (seedVal !== null) neutObj.seed = Math.round(seedVal);
    const thrVal = optNum("omc_threads");
    if (thrVal !== null && thrVal >= 1) neutObj.threads = Math.round(thrVal);
    const nAxVal = optNum("omc_n_axial");
    if (nAxVal !== null && nAxVal >= 1 && neutObj.axial_mesh === "uniform") neutObj.n_axial = Math.round(nAxVal);

    if (appState.caseMode === "core") {
      if (Array.isArray(appState.omcCoreEnrichmentMatrix) && appState.omcCoreEnrichmentMatrix.length > 0) {
        fuelObj.assembly_enrichment_map = appState.omcCoreEnrichmentMatrix.map((r) => r.map((v) => Number(v) || 0));
      }
      const coreObj = {
        coupling_granularity: $("omc_core_granularity") ? $("omc_core_granularity").value : "match_th",
        baffle_thickness: `${optNum("omc_core_baffle_cm") ?? 2.22} cm`,
        baffle_material: $("omc_core_baffle_mat") ? $("omc_core_baffle_mat").value : "ss304",
        radial_reflector_thickness: `${optNum("omc_core_refl_cm") ?? 20} cm`,
      };
      const bir = optNum("omc_core_barrel_ir");
      const bor = optNum("omc_core_barrel_or");
      if (bir !== null && bor !== null && bor > bir) {
        coreObj.core_barrel_inner_radius = bir;
        coreObj.core_barrel_outer_radius = bor;
      }
      neutObj.core = coreObj;
      neutObj.control_rods = {
        enabled: Boolean($("omc_cr_enabled") && $("omc_cr_enabled").checked),
        sync_with_spider: Boolean(!$("omc_cr_sync_spider") || $("omc_cr_sync_spider").checked),
        absorber_material: $("omc_cr_mat") ? $("omc_cr_mat").value : "ag_in_cd",
        absorber_radius: `${optNum("omc_cr_radius_mm") ?? 4.33} mm`,
      };
    }

    const cpEngine = $("cp_engine") ? $("cp_engine").value : "openmc";
    const coModeRaw = $("omc_coupling_mode") ? $("omc_coupling_mode").value : cpEngine;
    const coObj = {
      mode: coModeRaw === "none" ? "none" : (cpEngine === "serpent" ? "serpent" : coModeRaw || "openmc"),
      mapping_mode: $("cp_mapping_strategy") ? $("cp_mapping_strategy").value : "one_to_one",
      serpent_ifc_file: optStr("serp_ifc_file") || "serpent_th.ifc",
      serpent_power_file: optStr("serp_power_file") || "serpent_power.out",
      serpent_res_file: optStr("serp_res_file") || "serpent_res.m",
      serpent_material_name: optStr("serp_material_name") || "water",
      backend: $("omc_backend").value || "auto",
      docker_image: optStr("omc_docker_image") || "openmc/openmc:latest",
      run_mode: $("omc_run_mode").value || "coupled",
      run_immediately: Boolean($("omc_run_immediately").checked),
      relaxation_scheme: $("omc_relax_scheme").value || "aitken",
      relaxation_omega: parseFloat($("omc_relax_omega").value) || 0.5,
      max_iterations: parseInt($("omc_max_iter").value, 10) || 20,
      convergence_mode: $("omc_conv_mode").value || "hierarchical",
      tol_keff_pcm: parseFloat($("omc_tol_keff").value) || 25.0,
      tol_power: parseFloat($("omc_tol_power").value) || 0.005,
      tol_t_fuel_k: parseFloat($("omc_tol_tf").value) || 1.0,
      tol_rms_t_cool_k: parseFloat($("omc_tol_tc").value) || 0.05,
      bypass_fraction: parseFloat($("omc_bypass").value) || 0.0,
      keep_statepoints: Boolean($("omc_keep_sp").checked),
      working_dir: optStr("omc_working_dir") || "",
    };
    return { neutronics: neutObj, coupling_openmc: coObj };
  }

  function renderOmcPreparedFiles(files, preview) {
    const wrap = $("cp-omc-live-wrap");
    const list = $("cp-omc-files-list");
    const pre = $("cp-omc-file-preview");
    if (wrap) wrap.classList.remove("hidden");
    appState.omcPreparedPreviews = preview || {};
    if (!list) return;
    list.innerHTML = "";
    for (const f of files || []) {
      const chip = document.createElement("span");
      chip.className = "omc-file-chip";
      const lbl = document.createElement("span");
      lbl.textContent = f.name;
      chip.appendChild(lbl);
      if (appState.omcPreparedPreviews[f.name]) {
        const pBtn = document.createElement("button");
        pBtn.type = "button";
        pBtn.className = "btn-mini";
        pBtn.textContent = "Preview";
        pBtn.addEventListener("click", () => {
          if (pre) {
            pre.textContent = appState.omcPreparedPreviews[f.name];
            pre.classList.remove("hidden");
          }
        });
        chip.appendChild(pBtn);
      }
      if (f.download_url) {
        const a = document.createElement("a");
        a.href = f.download_url;
        a.download = f.name;
        a.textContent = "⬇";
        a.title = `Download ${f.name}`;
        chip.appendChild(a);
      }
      list.appendChild(chip);
    }
  }

  function renderOmcBurnupSection(burnupHistory) {
    const wrap = $("cp-omc-burnup-wrap");
    const svgBox = $("cp-omc-svg-bu");
    const tbl = $("cp-omc-burnup-table");
    if (!wrap || !tbl) return;
    if (!Array.isArray(burnupHistory) || burnupHistory.length === 0) {
      wrap.classList.add("hidden");
      return;
    }
    wrap.classList.remove("hidden");
    const xs = burnupHistory.map((r) => Number(r.burnup_mwd_kghm) || 0);
    const ys = burnupHistory.map((r) => Number(r.k_eff) || 0);
    if (svgBox) {
      svgBox.innerHTML = buildCpSvgLine(xs, ys, {
        color: "#059669",
        xLabel: "Burnup [MWd/kgHM]",
        yLabel: "k_eff",
      });
    }
    const hdr = "<thead><tr><th>Step</th><th>BU [MWd/kgHM]</th><th>k<sub>eff</sub></th><th>Boron [ppmw]</th><th>Max T<sub>f,CL</sub> [K]</th><th>Coupling</th></tr></thead>";
    const rows = burnupHistory
      .map(
        (r) =>
          `<tr><td>${r.step ?? "—"}</td><td>${Number(r.burnup_mwd_kghm ?? 0).toFixed(2)}</td><td>${Number(r.k_eff ?? 0).toFixed(5)}</td><td>${r.boron_ppm != null ? Number(r.boron_ppm).toFixed(0) : "—"}</td><td>${r.max_t_fuel_cl_k != null ? Number(r.max_t_fuel_cl_k).toFixed(1) : "—"}</td><td>${escapeHtmlText(String(r.th_coupling || "—"))}</td></tr>`
      )
      .join("");
    tbl.innerHTML = `${hdr}<tbody>${rows}</tbody>`;
  }

  async function flushPendingYamlPatch() {
    if (appState.patchTimer) {
      clearTimeout(appState.patchTimer);
      appState.patchTimer = null;
      await patchYamlFromSidebarNow();
    }
  }

  function appendOmcLiveLog(line) {
    const el = $("cp-omc-live-log");
    const wrap = $("cp-omc-live-wrap");
    if (wrap) wrap.classList.remove("hidden");
    if (!el) return;
    el.textContent += `${line}\n`;
    el.scrollTop = el.scrollHeight;
  }

  function setOmcRunningButtons(running) {
    const cancelBtn = $("cp-omc-cancel-btn");
    const prepBtn = $("cp-omc-prepare-btn");
    const runBtn = $("cp-omc-workflow-run-btn");
    const isoBtn = $("cp-omc-isothermal-btn");
    if (cancelBtn) cancelBtn.disabled = !running;
    if (prepBtn) prepBtn.disabled = running;
    if (runBtn) runBtn.disabled = running;
    if (isoBtn) isoBtn.disabled = running;
  }

  async function runOmcPrepare() {
    showCpError("");
    appState.hasOpenmcConfig = true;
    await flushPendingYamlPatch();
    const ytxt = yamlEditor && appState.activeView === "yaml" ? yamlEditor.value : appState.yamlText;
    if (!ytxt || !ytxt.trim()) {
      showCpError("Open or create a bundle case before preparing OpenMC files.");
      return;
    }
    const statusBadge = $("cp-omc-live-status");
    const logEl = $("cp-omc-live-log");
    if (logEl) logEl.textContent = "";
    if (statusBadge) {
      statusBadge.textContent = "Preparing…";
      statusBadge.className = "mono-badge";
    }
    setOmcRunningButtons(true);
    try {
      const resp = await fetch("/api/coupling/openmc/prepare", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          yaml: ytxt,
          backend: $("omc_backend") ? $("omc_backend").value : undefined,
        }),
      });
      const data = await resp.json();
      if (!resp.ok || !data.ok) {
        showCpError(data.error || "Failed to prepare OpenMC files.");
        if (statusBadge) statusBadge.textContent = "Error";
        return;
      }
      if (statusBadge) {
        statusBadge.textContent = data.xml_generated ? "XML Ready" : "Scripts Ready";
        statusBadge.className = "mono-badge ic-badge-ok";
      }
      appendOmcLiveLog(`[PREPARE] ${data.message}`);
      appendOmcLiveLog(`[DIR] ${data.openmc_dir}`);
      renderOmcPreparedFiles(data.files || [], data.preview || {});
      showToast("OpenMC files prepared successfully.", "ok");
    } catch (err) {
      showCpError(`Network error: ${err.message}`);
    } finally {
      setOmcRunningButtons(false);
    }
  }

  async function runOmcWorkflow(opts = {}) {
    showCpError("");
    const fuelCheck = validateCpFuelZones();
    if (!fuelCheck.valid) {
      showCpError(fuelCheck.message);
      logGuiClientEvent("validation_error", `Blocked Coupling run: ${fuelCheck.message}`);
      return;
    }
    const nBat = parseInt($("omc_batches") ? $("omc_batches").value : 100, 10) || 0;
    const nInact = parseInt($("omc_inactive") ? $("omc_inactive").value : 25, 10) || 0;
    if (nBat <= nInact) {
      const msg = `Total batches (${nBat}) must be strictly greater than inactive batches (${nInact}).`;
      showCpError(msg);
      logGuiClientEvent("validation_error", `Blocked Coupling run: ${msg}`);
      return;
    }
    appState.hasOpenmcConfig = true;
    appState.workflow.workedTabs.coupling = true;
    appState.workflow.lastWorkedTab = "coupling";
    logGuiClientEvent("run_launch", "Launching OpenMC/Serpent coupled workflow", {
      engine: $("cp_engine") ? $("cp_engine").value : "openmc",
      batches: nBat,
      inactive: nInact,
    });
    await flushPendingYamlPatch();
    const ytxt = yamlEditor && appState.activeView === "yaml" ? yamlEditor.value : appState.yamlText;
    if (!ytxt || !ytxt.trim()) {
      showCpError("Open or create a bundle case first.");
      return;
    }
    const statusBadge = $("cp-omc-live-status");
    const pFill = $("cp-omc-progress-fill");
    const logEl = $("cp-omc-live-log");
    if (logEl) logEl.textContent = "";
    if (pFill) pFill.style.width = "5%";
    if (statusBadge) {
      statusBadge.textContent = "Starting…";
      statusBadge.className = "mono-badge";
    }
    appState.omcLiveHistory = [];
    setOmcRunningButtons(true);

    try {
      const resp = await fetch("/api/coupling/openmc/start", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          yaml: ytxt,
          run_immediately: opts.run_immediately !== undefined ? Boolean(opts.run_immediately) : Boolean($("omc_run_immediately").checked),
          run_mode: opts.run_mode || ($("omc_run_mode") ? $("omc_run_mode").value : "coupled"),
          backend: $("omc_backend") ? $("omc_backend").value : undefined,
        }),
      });
      const started = await resp.json();
      if (!resp.ok || !started.job_id) {
        showCpError(started.error || "Failed to start OpenMC workflow.");
        if (statusBadge) statusBadge.textContent = "Error";
        setOmcRunningButtons(false);
        return;
      }
      const jobId = started.job_id;
      appState.omcJobId = jobId;
      if (appState.omcEventSource) {
        try { appState.omcEventSource.close(); } catch { /* ignore */ }
      }
      const es = new EventSource(`/api/simulate/stream/${encodeURIComponent(jobId)}`);
      appState.omcEventSource = es;

      const finish = () => {
        try { es.close(); } catch { /* ignore */ }
        appState.omcEventSource = null;
        appState.omcJobId = null;
        setOmcRunningButtons(false);
      };

      es.onmessage = (msgEv) => {
        let ev;
        try { ev = JSON.parse(msgEv.data); } catch { return; }
        if (ev.type === "heartbeat") return;
        if (ev.type === "log") {
          appendOmcLiveLog(`[${ev.level || "info"}] ${ev.message || ""}`);
          return;
        }
        if (ev.type === "progress") {
          appendOmcLiveLog(ev.message || JSON.stringify(ev));
          if (statusBadge) statusBadge.textContent = ev.phase ? `Running (${ev.phase})` : "Running";
          if (ev.k_eff != null) {
            appState.omcLiveHistory.push(ev);
            const maxIt = Math.max(1, parseInt($("omc_max_iter").value, 10) || 20);
            const pct = Math.min(95, Math.round(((ev.iteration || appState.omcLiveHistory.length) / maxIt) * 100));
            if (pFill) pFill.style.width = `${pct}%`;
            const charts = $("cp-omc-charts");
            if (charts) charts.classList.remove("hidden");
            const its = appState.omcLiveHistory.map((r, i) => Number(r.iteration ?? i + 1));
            const ress = appState.omcLiveHistory.map((r) => Math.max(Number(r.rms_s ?? r.residual) || 1e-12, 1e-12));
            if ($("cp-omc-svg-res")) {
              $("cp-omc-svg-res").innerHTML = buildCpSvgLine(its, ress, {
                logY: true,
                color: "#2563eb",
                xLabel: "Iteration",
                yLabel: "RMS(S)",
              });
            }
          }
          return;
        }
        if (ev.type === "done") {
          if (pFill) pFill.style.width = "100%";
          const res = ev.result || {};
          const wf = res.openmc_workflow || {};
          if (statusBadge) {
            statusBadge.textContent = wf.status === "completed" ? (wf.converged ? "Converged ✓" : "Completed") : "Prepared";
            statusBadge.className = "mono-badge ic-badge-ok";
          }
          appendOmcLiveLog(`[DONE] ${wf.message || "Completed."}`);
          if (Array.isArray(wf.files) && wf.files.length > 0) {
            renderOmcPreparedFiles(wf.files, {});
          }
          if (wf.status === "completed" && res.summary) {
            appState.result = res;
            const tgtMaster = (res.meta && res.meta.mode === "core") ? "core" : "subchannel";
            appState.resultByMaster[tgtMaster] = res;
            onSimulationComplete(res, { keepConsoleIfActive: true, keepYamlIfActive: true });
            renderOmcBurnupSection(wf.burnup_history || []);
            showToast("OpenMC coupled run loaded into GUI.", "ok");
          }
          refreshWorkdirResults();
          finish();
          return;
        }
        if (ev.type === "cancelled") {
          if (statusBadge) statusBadge.textContent = "Cancelled";
          appendOmcLiveLog("[CANCELLED] Workflow stopped by user.");
          finish();
          return;
        }
        if (ev.type === "error") {
          showCpError(ev.error || "OpenMC workflow failed.");
          if (statusBadge) statusBadge.textContent = "Error";
          appendOmcLiveLog(`[ERROR] ${ev.error || "Unknown error"}`);
          finish();
        }
      };

      es.onerror = () => {
        if (appState.omcJobId) {
          appendOmcLiveLog("[ERROR] SSE connection interrupted.");
          finish();
        }
      };
    } catch (err) {
      showCpError(`Network error: ${err.message}`);
      setOmcRunningButtons(false);
    }
  }

  async function cancelOmcWorkflow() {
    if (!appState.omcJobId) return;
    try {
      await fetch(`/api/simulate/cancel/${encodeURIComponent(appState.omcJobId)}`, { method: "POST" });
    } catch {
      // silent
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

    // Single-file OpenMC Studio wiring
    const cfgForm = $("cp-omc-config-form");
    if (cfgForm) {
      cfgForm.addEventListener("change", (ev) => {
        if (appState.suppressPatch) return;
        if (ev.target && ev.target.classList && ev.target.classList.contains("omc-enr-cell")) return;
        appState.hasOpenmcConfig = true;
        if ($("omc_coupling_mode") && $("omc_coupling_mode").value === "none" && ev.target && ev.target.id !== "omc_coupling_mode") {
          $("omc_coupling_mode").value = "openmc";
        }
        updateOpenmcRunButtonLabel();
        updateOpenmcSidebarCard();
        schedulePatchFromSidebar();
      });
    }
    if ($("omc_run_immediately")) {
      $("omc_run_immediately").addEventListener("change", updateOpenmcRunButtonLabel);
    }
    if ($("btn-omc-enr-uniform")) {
      $("btn-omc-enr-uniform").addEventListener("click", () => {
        const nRods = Math.max(1, parseInt($("n_rods") ? $("n_rods").value : 5, 10) || 5);
        const enr = parseFloat($("omc_enrichment_wt").value) || 3.1;
        const gtSet = new Set(getGuideTubeListSorted().map((p) => `${p[0]},${p[1]}`));
        appState.omcPinEnrichmentMatrix = Array.from({ length: nRods }, (_, ry) =>
          Array.from({ length: nRods }, (_, rx) => (gtSet.has(`${ry},${rx}`) ? 0.0 : enr))
        );
        if ($("omc_enr_mode")) $("omc_enr_mode").value = "uniform";
        appState.hasOpenmcConfig = true;
        renderOmcPinEnrichmentGrid();
        schedulePatchFromSidebar();
      });
    }
    if ($("btn-omc-enr-checker")) {
      $("btn-omc-enr-checker").addEventListener("click", () => {
        const nRods = Math.max(1, parseInt($("n_rods") ? $("n_rods").value : 5, 10) || 5);
        const gtSet = new Set(getGuideTubeListSorted().map((p) => `${p[0]},${p[1]}`));
        appState.omcPinEnrichmentMatrix = Array.from({ length: nRods }, (_, ry) =>
          Array.from({ length: nRods }, (_, rx) => (gtSet.has(`${ry},${rx}`) ? 0.0 : ((ry + rx) % 2 === 0 ? 4.0 : 2.0)))
        );
        if ($("omc_enr_mode")) $("omc_enr_mode").value = "grid";
        appState.hasOpenmcConfig = true;
        renderOmcPinEnrichmentGrid();
        schedulePatchFromSidebar();
      });
    }
    if ($("btn-omc-pick-xs")) {
      $("btn-omc-pick-xs").addEventListener("click", async () => {
        const picked = await pickPathWithDialogOrFallback({ kind: "open_file", filter: "all", initial_dir: appState.workdir, title: "Select cross_sections.xml" });
        if (picked && picked.path && $("omc_cross_sections")) {
          $("omc_cross_sections").value = picked.path;
          appState.hasOpenmcConfig = true;
          schedulePatchFromSidebar();
        }
      });
    }
    if ($("btn-omc-pick-chain")) {
      $("btn-omc-pick-chain").addEventListener("click", async () => {
        const picked = await pickPathWithDialogOrFallback({ kind: "open_file", filter: "all", initial_dir: appState.workdir, title: "Select Depletion Chain XML" });
        if (picked && picked.path && $("omc_dep_chain_file")) {
          $("omc_dep_chain_file").value = picked.path;
          appState.hasOpenmcConfig = true;
          schedulePatchFromSidebar();
        }
      });
    }
    if ($("btn-omc-core-enr-uniform")) {
      $("btn-omc-core-enr-uniform").addEventListener("click", () => {
        const mask = appState.omcCoreMaskGrid;
        if (!Array.isArray(mask) || mask.length === 0) return;
        const enr = parseFloat($("omc_enrichment_wt").value) || 3.1;
        appState.omcCoreEnrichmentMatrix = mask.map((row) => row.map((act) => (act ? enr : 0.0)));
        appState.hasOpenmcConfig = true;
        renderOmcCoreEnrichmentGrid();
        schedulePatchFromSidebar();
      });
    }
    if ($("btn-omc-core-enr-3batch")) {
      $("btn-omc-core-enr-3batch").addEventListener("click", () => {
        const mask = appState.omcCoreMaskGrid;
        if (!Array.isArray(mask) || mask.length === 0) return;
        const nAy = mask.length;
        const nAx = mask[0].length;
        const cy = 0.5 * (nAy - 1);
        const cx = 0.5 * (nAx - 1);
        const rMax = Math.max(Math.hypot(cy, cx), 1.0);
        appState.omcCoreEnrichmentMatrix = mask.map((row, ay) =>
          row.map((act, ax) => {
            if (!act) return 0.0;
            const rn = Math.hypot(ay - cy, ax - cx) / rMax;
            if (rn < 0.35) return 3.1;
            if (rn < 0.72) return 2.6;
            return 2.1;
          })
        );
        appState.hasOpenmcConfig = true;
        renderOmcCoreEnrichmentGrid();
        schedulePatchFromSidebar();
      });
    }
    if ($("cp-omc-prepare-btn")) $("cp-omc-prepare-btn").addEventListener("click", runOmcPrepare);
    if ($("cp-omc-workflow-run-btn")) $("cp-omc-workflow-run-btn").addEventListener("click", () => runOmcWorkflow());
    if ($("cp-omc-isothermal-btn")) $("cp-omc-isothermal-btn").addEventListener("click", () => runOmcWorkflow({ run_immediately: true, run_mode: "isothermal" }));
    if ($("cp-omc-cancel-btn")) $("cp-omc-cancel-btn").addEventListener("click", cancelOmcWorkflow);
    updateOpenmcGeomBanner(null);
    renderOmcPinEnrichmentGrid();
    updateOpenmcRunButtonLabel();
  }

  // Start the application

  // ==================== PROJECT, FILES, EXAMPLES & IC CONTROLLER (v0.5.3) ====================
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
    if (wdBtn) wdBtn.title = `Working directory: ${appState.workdir}`;
    const welWd = $("welcome-workdir-path");
    if (welWd) welWd.textContent = appState.workdir || "—";

    const nameLbl = $("case-filename-label");
    if (nameLbl) {
      nameLbl.textContent = appState.activeFilename || ($("case_name") && $("case_name").value.trim()) || "New case (unsaved)";
      nameLbl.title = appState.activeFile || "Not saved to disk yet";
    }
    if (yamlFilenameBadge) {
      yamlFilenameBadge.textContent =
        appState.resolvedInputFile ||
        appState.activeFilename ||
        appState.activeFile ||
        "full_input.yaml";
    }
    const dirtyDot = $("case-dirty-dot");
    if (dirtyDot) dirtyDot.classList.toggle("hidden", !appState.isDirty);

    const exBadge = $("case-example-badge");
    if (exBadge) exBadge.classList.toggle("hidden", !appState.activeIsExample);

    const modeBadge = $("case-mode-badge");
    if (modeBadge) {
      if (appState.yamlText && appState.yamlText.trim()) {
        const modeMap = { bundle: "Bundle", core: "Core", psbt: "PSBT" };
        modeBadge.textContent = (modeMap[appState.caseMode] || appState.caseMode) + (appState.transientEnabled ? " · Transient" : "");
        modeBadge.classList.remove("hidden");
      } else {
        modeBadge.classList.add("hidden");
      }
    }

    const resBadge = $("result-status-badge");
    if (resBadge) {
      const rName = appState.activeResultDir ? String(appState.activeResultDir).split(/[\\/]/).pop() : "NAME_RES";
      resBadge.className = "pb-badge";
      if (appState.resultStatus === "loaded") {
        resBadge.classList.add("pb-badge-res-loaded");
        resBadge.textContent = `Loaded from ${rName}`;
      } else if (appState.resultStatus === "saved") {
        resBadge.classList.add("pb-badge-res-saved");
        resBadge.textContent = `Saved to ${rName}`;
      } else if (appState.resultStatus === "stale") {
        resBadge.classList.add("pb-badge-res-stale");
        resBadge.textContent = "Input modified";
      } else {
        resBadge.classList.add("pb-badge-res-none");
        resBadge.textContent = "No result";
      }
    }
  }

  function updateICPanelUI(compatInfo = null) {
    const lbl = $("ic-source-label");
    const badge = $("ic-compat-badge");
    const clearBtn = $("btn-ic-clear");
    if (lbl) {
      lbl.textContent = appState.icEnabled && appState.icSource ? appState.icSource : "Cold start (default)";
    }
    if (clearBtn) clearBtn.disabled = !(appState.icEnabled && appState.icSource);
    if (badge) {
      badge.className = "mono-badge";
      if (!appState.icEnabled || !appState.icSource) {
        badge.classList.add("ic-badge-none");
        badge.textContent = "None";
      } else if (compatInfo) {
        if (compatInfo.status === "exact") {
          badge.classList.add("ic-badge-exact");
          badge.textContent = "Exact";
        } else if (compatInfo.status === "axial_interpolation") {
          badge.classList.add("ic-badge-interp");
          badge.textContent = `Interp. ${compatInfo.src_n_z}→${$("n_z") ? $("n_z").value : "?"}`;
        } else {
          badge.classList.add("ic-badge-err");
          badge.textContent = "Incompatible";
        }
        badge.title = compatInfo.message || "";
      } else {
        badge.classList.add("ic-badge-interp");
        badge.textContent = "Active";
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
          ut.textContent = `Advanced blocks preserved: ${appState.unmappedBlocks.join(", ")}`;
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
        "bundle_lower_nozzle_geometry_type", "bundle_upper_nozzle_geometry_type",
        "core_flow_imported_text",
        "mpi_hostfile", "mpi_map_by", "mpi_bind_to", "mpi_wsl_distro",
      ];
      for (const id of textIds) {
        const el = $(id);
        if (el && d[id] !== undefined && d[id] !== null) el.value = String(d[id]);
      }

      const numIds = [
        "n_rods", "n_z", "pitch_mm", "rod_diameter_mm", "wall_distance_mm", "height_m",
        "pressure_mpa", "mass_flux", "t_inlet_c", "q_rod_kw_m",
        "hot_rod_factor", "radial_peaking_factor", "total_power_kw", "beta_mixing", "max_outer_iter",
        "relax_axial_flow", "relax_crossflow", "relax_pressure", "h_gap",
        "n_fuel_rings", "n_clad_rings", "beus_theta_m", "void_drift_km",
        "core_total_power_mw", "core_total_flow_kg_s", "core_bypass_flow_fraction",
        "lower_nozzle_k", "upper_nozzle_k", "spider_k_seated", "spider_blockage_seated",
        "bundle_lower_nozzle_k", "bundle_lower_nozzle_length_mm", "bundle_lower_nozzle_blockage",
        "bundle_upper_nozzle_k", "bundle_upper_nozzle_length_mm", "bundle_upper_nozzle_blockage",
        "core_u_ext", "core_t_amb_c", "core_q_flux", "core_loss_fraction", "core_flow_dev_pct",
        "parallel_min_channels", "parallel_min_rods", "mpi_ranks",
      ];
      for (const id of numIds) {
        const el = $(id);
        if (el && d[id] !== undefined && d[id] !== null) el.value = String(d[id]);
      }

      if ($("fuel_porosity")) $("fuel_porosity").value = d.fuel_porosity != null ? String(d.fuel_porosity) : "";
      if ($("guide_tube_diameter_mm")) gtDiameterInput.value = d.guide_tube_diameter_mm != null ? String(d.guide_tube_diameter_mm) : "";

      const optGridNumIds = [
        "grid_strap_thickness_mm", "grid_strap_height_mm", "grid_blockage_ratio",
        "grid_eps_strap", "grid_eps_spring", "grid_eps_dimple",
        "grid_eps_weld_up", "grid_eps_weld_down", "grid_eps_vane",
        "grid_vane_angle_deg", "grid_delta_beta_mv",
        "grid_decay_length_mix_dh", "grid_decay_length_vane_dh",
        "grid_vane_decay_near_weight", "grid_decay_length_vane_near_dh",
      ];
      for (const id of optGridNumIds) {
        const el = $(id);
        if (el) el.value = d[id] != null ? String(d[id]) : "";
      }
      const optGridStrIds = [
        "grid_template", "grid_strap_shape", "grid_spring_shape", "grid_dimple_shape",
        "grid_vane_drag_type", "grid_chun_oh_form_mode", "grid_mixing_decay_model", "grids_db_path",
      ];
      for (const id of optGridStrIds) {
        const el = $(id);
        if (el) el.value = d[id] ? String(d[id]) : "";
      }

      const selectIds = [
        "boundary_condition", "radial_profile", "axial_profile", "axial_poly_coord",
        "sg_grid_type", "grid_loss_model", "vane_pattern", "vane_crossflow_mode", "decay_superposition",
        "fluid_source", "fluid_coolant", "friction_model", "heat_transfer_model", "boiling_htc_model",
        "void_model", "subcooled_boiling_model", "two_phase_friction_model", "two_phase_mixing_model",
        "void_drift_model", "chf_model", "fuel_material", "clad_material", "guide_tube_arrangement",
        "core_thermal_bc_mode", "core_heat_loss_model", "core_inlet_flow_mode", "core_flow_dev_shape",
        "parallel_mode", "parallel_threading_layer", "mpi_partitioner", "mpi_launcher",
      ];
      for (const id of selectIds) {
        const el = $(id);
        if (el && d[id] !== undefined && d[id] !== null) el.value = String(d[id]);
      }
      if ($("axial_sine_shift") && d.axial_sine_shift != null) {
        $("axial_sine_shift").value = String(d.axial_sine_shift);
      }
      if ($("axial_sine_shift_slider") && d.axial_sine_shift != null) {
        $("axial_sine_shift_slider").value = String(d.axial_sine_shift);
      }
      if (Array.isArray(d.axial_poly_coeffs) && d.axial_poly_coeffs.length > 0) {
        for (let k = 0; k < 5; k++) {
          const cel = $(`axial_poly_c${k}`);
          if (cel) cel.value = String(d.axial_poly_coeffs[k] ?? 0.0);
        }
      }
      if ($("core_fluid_coolant") && d.fluid_coolant) {
        $("core_fluid_coolant").value = String(d.fluid_coolant);
      }
      if ($("spacer_grid_preset")) {
        $("spacer_grid_preset").value = (d.spacer_grid_preset && d.spacer_grid_preset !== "none") ? String(d.spacer_grid_preset) : "";
      }
      if ($("sg_k_loss")) {
        $("sg_k_loss").value = d.sg_k_loss != null ? String(d.sg_k_loss) : "";
      }
      appState.sg.nGrids = Number(d.sg_n_grids || 0);
      appState.sg.spacingMode = d.sg_spacing_mode === "individual" ? "individual" : "uniform";
      appState.sg.bottomEndDist = d.sg_bottom_end_distance != null ? Number(d.sg_bottom_end_distance) : null;
      appState.sg.topEndDist = d.sg_top_end_distance != null ? Number(d.sg_top_end_distance) : null;
      appState.sg.definitionMode = d.sg_definition_mode === "individual" ? "individual" : "uniform";
      appState.sg.items = Array.isArray(d.sg_items) ? d.sg_items.map((it) => ({ ...it })) : [];
      appState.sg.selectedIdx = 0;
      if ($("fluid_source") && !appState.coolpropAvailable) $("fluid_source").value = "analytic";
      if ($("two_phase")) $("two_phase").value = d.two_phase ? "true" : "false";
      if ($("subcooled_boiling")) $("subcooled_boiling").checked = Boolean(d.subcooled_boiling);
      if ($("solve_fuel")) $("solve_fuel").checked = Boolean(d.solve_fuel);
      if ($("parallel_threads")) $("parallel_threads").value = d.parallel_threads != null ? String(d.parallel_threads) : "";
      if ($("parallel_guard_blas")) $("parallel_guard_blas").checked = d.parallel_guard_blas !== false;
      if ($("mpi_enabled")) $("mpi_enabled").checked = Boolean(d.mpi_enabled);
      if ($("mpi_oversubscribe")) $("mpi_oversubscribe").checked = Boolean(d.mpi_oversubscribe);
      if ($("mpi_vtk_distributed")) $("mpi_vtk_distributed").checked = Boolean(d.mpi_vtk_distributed);
      if ($("mpi_auto_launch")) $("mpi_auto_launch").checked = Boolean(d.mpi_auto_launch);
      if ($("core_bypass_enabled")) $("core_bypass_enabled").checked = Boolean(d.core_bypass_enabled);
      if (coreHeteroEnabledChk) coreHeteroEnabledChk.checked = Boolean(d.core_heterogeneous_enabled);
      if (coreHeteroTypesArea) coreHeteroTypesArea.value = d.core_assembly_types_yaml || "";
      if (coreHeteroMapArea) coreHeteroMapArea.value = d.core_assembly_type_map_spec || "";

      const nRodsParsed = parseInt($("n_rods").value, 10) || 3;
      setGuideTubeSetFromList(d.guide_tube_positions || [], nRodsParsed);
      setControlRodSetFromList(d.control_rod_positions || [], nRodsParsed);

      // Initial Condition (IC)
      appState.icEnabled = Boolean(d.ic_enabled && d.ic_source);
      appState.icSource = d.ic_source || "";
      appState.icAllowAxialInterpolation = d.ic_allow_axial_interpolation !== false;
      appState.icResetTime = Boolean(d.ic_reset_time);
      if ($("ic_allow_axial_interpolation")) $("ic_allow_axial_interpolation").checked = appState.icAllowAxialInterpolation;
      if ($("ic_reset_time")) $("ic_reset_time").checked = appState.icResetTime;
      updateICPanelUI(null);

      // Transient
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
      sgRenderAll();
      updateAdvancedOverrideBadge();
      renderPinMapEditor();
      syncBundleSizeSelect();
      updateBundleEnvelopeSummary();
      updateCoreCoolantOverrideUI();
      updateCoreThermalBcUI();
      updateCoreInletFlowUI();
      updateAxialProfileControls();
      applyOpenmcFormState(d);
      updateProjectBarUI();

      // Update cross-tab workflow state
      const wf = appState.workflow;
      const caseLbl = d.case_name || appState.activeStem || "Active Case";
      if (d.mode === "core") {
        wf.workedTabs.core = true;
        wf.lastWorkedTab = "core";
        wf.activeCoreName = caseLbl;
      } else {
        wf.workedTabs.subchannel = true;
        wf.lastWorkedTab = "subchannel";
        wf.activeAssemblyName = caseLbl;
        wf.activeAssemblyCoolant = d.fluid_coolant || "light_water";
      }
      if (appState.hasOpenmcConfig) {
        wf.workedTabs.coupling = true;
        wf.activeCouplingName = `${caseLbl} (${$("cp_engine") ? $("cp_engine").value : "openmc"})`;
      }
      updateWorkflowHandoffBanner(appState.masterMode);
    } finally {
      appState.suppressPatch = false;
    }
  }

  function schedulePatchFromSidebar() {
    if (appState.suppressPatch) return;
    appState.isDirty = true;
    appState.resolvedInputFile = null;
    const wf = appState.workflow;
    if (appState.masterMode === "subchannel") {
      wf.workedTabs.subchannel = true;
      wf.lastWorkedTab = "subchannel";
      wf.activeAssemblyName = ($("case_name") && $("case_name").value.trim()) || wf.activeAssemblyName || "Custom Assembly";
      if ($("fluid_coolant")) wf.activeAssemblyCoolant = $("fluid_coolant").value || "light_water";
    } else if (appState.masterMode === "core") {
      wf.workedTabs.core = true;
      wf.lastWorkedTab = "core";
      wf.activeCoreName = ($("case_name") && $("case_name").value.trim()) || wf.activeCoreName || "Custom Core";
    } else if (appState.masterMode === "coupling") {
      wf.workedTabs.coupling = true;
      wf.lastWorkedTab = "coupling";
      wf.activeCouplingName = ($("case_name") && $("case_name").value.trim()) || wf.activeCouplingName || "Coupled Run";
    }
    if (appState.resultStatus === "loaded" || appState.resultStatus === "saved") {
      appState.resultStatus = "stale";
    }
    updateProjectBarUI();
    if (appState.patchTimer) clearTimeout(appState.patchTimer);
    appState.patchTimer = window.setTimeout(patchYamlFromSidebarNow, 260);
  }

  async function patchYamlFromSidebarNow(opts = {}) {
    const forceEditor = Boolean(opts && opts.forceUpdateEditor);
    let fs;
    try {
      fs = collectFormPayload();
    } catch (err) {
      return { ok: false, error: err && err.message ? err.message : "Failed to collect form state." };
    }
    try {
      const resp = await fetch("/api/case/patch-form", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ yaml: appState.yamlText || "", form_state: fs, expand_full: true }),
      });
      const data = await resp.json();
      if (data.yaml) {
        appState.yamlText = data.yaml;
        if (yamlEditor && (forceEditor || document.activeElement !== yamlEditor)) {
          yamlEditor.value = data.yaml;
          updateYamlMetaBadge();
        }
        if (yamlFilenameBadge && !appState.activeFile) {
          const stem = (fs.case_name || appState.activeStem || "pysubchannel_run").replace(/[^a-zA-Z0-9_-]+/g, "_");
          yamlFilenameBadge.textContent = `${stem}_full_input.yaml`;
        }
      }
      if (!data.ok && data.error) {
        setYamlDiagState(data.has_banana ? "warn" : "error", "Review YAML", data.has_banana ? "diag-banana" : "diag-err", data.error);
      } else if (data.ok) {
        if (data.mode) appState.caseMode = data.mode;
        setYamlDiagState("ok", `Synced (${data.mode || fs.mode}) ✓`, "diag-ok", "[OK] full_input YAML synchronized with interface setup.");
      }
      return data;
    } catch (err) {
      return { ok: false, error: err && err.message ? err.message : "Network error syncing YAML." };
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
      showToast("Sidebar synchronized with YAML editor.", "ok");
      setYamlDiagState("ok", `Synchronized (${parsed.mode}) ✓`, "diag-ok", `[OK] Sidebar fields updated from YAML.`);
    } else {
      setYamlDiagState(parsed.has_banana ? "warn" : "error", "Invalid YAML", parsed.has_banana ? "diag-banana" : "diag-err", parsed.error || "Error parsing YAML.");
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
      // silent
    }
  }

  function renderWelcomePanel() {
    const rList = $("welcome-results-list");
    if (rList) {
      rList.innerHTML = "";
      if (!appState.resultsInWorkdir.length) {
        rList.innerHTML = '<div class="hint-text">No <code>*_RES</code> results found in this working directory yet.</div>';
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
              <button type="button" class="btn-mini" data-act="load">Open</button>
              <button type="button" class="btn-mini" data-act="ic">Use IC</button>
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
        fList.innerHTML = '<div class="hint-text">No recently opened files.</div>';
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
              <button type="button" class="btn-mini">Open</button>
            </div>`;
          row.querySelector("button").addEventListener("click", () => openCaseFile(fp));
          fList.appendChild(row);
        }
      }
    }
  }

  async function createNewCase(kind = "bundle") {
    if (appState.isDirty && !window.confirm("There are unsaved changes in the current case. Discard them and create a new case?")) {
      return false;
    }
    const resp = await fetch("/api/case/new", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ kind }),
    });
    const data = await resp.json();
    if (!resp.ok || !data.ok) {
      showError(data.error || "Failed to create new case.");
      return false;
    }
    appState.yamlText = data.yaml;
    if (yamlEditor) yamlEditor.value = data.yaml;
    updateYamlMetaBadge();
    appState.isDirty = false;
    appState.resultStatus = "none";
    appState.result = null;
    if (kind === "blank") {
      const wf = appState.workflow;
      wf.workedTabs = { subchannel: false, core: false, coupling: false };
      wf.lastWorkedTab = null;
      wf.activeAssemblyName = null;
      wf.activeAssemblyPreset = null;
      wf.activeAssemblyCoolant = "light_water";
      wf.activeCoreName = null;
      wf.activeCorePreset = null;
      wf.activeCouplingName = null;
      wf.activeCouplingPreset = null;
      wf.coreMultiAssemblies = [];
      wf.coreCompatValid = true;
      wf.coreCompatError = "";
      wf.cpFuelZones = [{ name: "UO2_Standard", enrichment_wt: 3.1, components: [{ material: "UO2", fraction_pct: 100.0 }] }];
      appState.hasOpenmcConfig = false;
      appState.guideTubeSet.clear();
      appState.controlRodSet.clear();
      appState.resultByMaster = { subchannel: null, core: null };
      if ($("assy-preset-sel")) $("assy-preset-sel").value = "";
      if ($("assy-active-preset-badge")) $("assy-active-preset-badge").textContent = "Blank";
      if ($("core-preset-sel")) $("core-preset-sel").value = "";
      if ($("core-active-preset-badge")) $("core-active-preset-badge").textContent = "Blank";
      if ($("cp-preset-sel")) $("cp-preset-sel").value = "";
      if ($("core-compat-status")) $("core-compat-status").classList.add("hidden");
      if ($("core-flow-preview-box")) $("core-flow-preview-box").classList.add("hidden");
      if ($("core-flow-imported-preview")) $("core-flow-imported-preview").classList.add("hidden");
    }
    applyWorkspaceState(data.workspace);
    applyFormStateFromParsed(data.parsed);
    if (kind === "blank") {
      appState.workflow.workedTabs = { subchannel: false, core: false, coupling: false };
      appState.workflow.lastWorkedTab = null;
    }
    setMasterMode(data.parsed && data.parsed.mode === "core" ? "core" : "subchannel");
    resetKpiDisplay();
    emptyState.classList.remove("hidden");
    showToast(
      kind === "blank"
        ? "Started a clean blank setup."
        : `New case created (${kind}). Save first or click Run.`,
      "ok"
    );
    logGuiClientEvent("new_case", `Created new case (${kind})`);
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
      appState.activeFilename = data.filename || "imported_case.yaml";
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
            ? `Result loaded from ${data.stem}_RES (warning: input modified!).`
            : `Result automatically loaded from ${data.stem}_RES.`,
          data.result_status === "stale" ? "warn" : "ok"
        );
      } else {
        appState.result = null;
        resetKpiDisplay();
        emptyState.classList.remove("hidden");
        const suffix = data.imported_from_browser ? " (imported from browser — use 'Save As' to write to disk)" : "";
        showToast(`Opened case: ${data.filename}${data.is_example ? " (PROTECTED EXAMPLE)" : ""}${suffix}`, "ok");
      }
      if (appState.icEnabled && appState.icSource) {
        checkInitialConditionNow(appState.icSource);
      }
    } else if (data.parsed && data.parsed.kind !== "simulation") {
      setActiveView("yaml");
      setYamlDiagState("ok", `Database (${data.parsed.kind})`, "diag-ok", `YAML database file loaded: ${data.filename}.`);
    } else {
      setActiveView("yaml");
      setYamlDiagState("warn", "Review YAML", "diag-banana", (data.parsed && data.parsed.error) || "YAML with warnings.");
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
      showError(data.error || "Failed to open file.");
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
      showError(data.error || "Failed to import file from browser.");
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
      showToast("No open case to save.", "warn");
      return true;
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
      showToast(`Saved to ${data.filename}.`, "ok");
      return true;
    }
    if (data.requires_save_as) {
      showToast(data.reason || "Use 'Save As' to write an editable copy.", "warn");
      return await saveActiveCaseAs();
    } else {
      showError(data.error || data.reason || "Failed to save.");
      return false;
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
      ? `${appState.activeStem}_copy.yaml`
      : `${($("case_name") && $("case_name").value.trim()) || "new_case"}.yaml`;
    const picked = await pickPathWithDialogOrFallback({
      kind: "save_file",
      filter: "yaml",
      initial_dir: appState.workdir,
      initial_file: defName,
      title: "Save PySubchannel Case As...",
      allowKeepExample: true,
    });
    if (!picked || !picked.path) return false;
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
      showToast(data.reason || data.error || "Could not save to this destination.", "err");
      return false;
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
    showToast(`New version saved: ${data.filename}.`, "ok");
    renderWelcomePanel();
    return true;
  }

  async function chooseWorkdir() {
    const picked = await pickPathWithDialogOrFallback({
      kind: "select_dir",
      filter: "dirs",
      initial_dir: appState.workdir,
      title: "Choose Working Directory (NAME_RES)",
    });
    if (!picked || !picked.path) return;
    const resp = await fetch("/api/workspace/workdir", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ path: picked.path }),
    });
    const data = await resp.json();
    if (!resp.ok) {
      showError(data.error || "Failed to change working directory.");
      return;
    }
    applyWorkspaceState(data.workspace);
    appState.resultsInWorkdir = data.results_in_workdir || [];
    renderWelcomePanel();
    showToast(`Active working directory: ${appState.workdir}`, "ok");
  }

  async function loadResultFolderIntoGui(resDir) {
    const resp = await fetch("/api/results/load", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ result_dir: resDir }),
    });
    const data = await resp.json();
    if (!resp.ok || !data.ok) {
      showError(data.error || "Failed to load result.");
      return;
    }
    if (!data.result) {
      showError("The selected folder does not contain loadable visualization data.");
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
    showToast(`Result loaded from ${String(data.result_dir || resDir).split(/[\\/]/).pop()}.`, "ok");
  }

  async function pickAndLoadExternalResult() {
    const picked = await pickPathWithDialogOrFallback({
      kind: "select_dir",
      filter: "dirs",
      initial_dir: appState.workdir,
      title: "Open Result Folder (*_RES)",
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
    showToast(`Initial condition set: ${String(sourcePath).split(/[\\/]/).pop()}`, "ok");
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

  // ---- Examples by Theme Modal ----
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
    mkTab("all", "All themes");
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
            <span class="mono-badge">${escapeHtmlText(item.mode)}${item.is_transient ? " · transient" : ""}</span>
            <button type="button" class="btn-mini">Open</button>
          </div>`;
        card.querySelector("button").addEventListener("click", async () => {
          $("examples-modal").classList.add("hidden");
          await openCaseFile(item.path);
        });
        list.appendChild(card);
      }
    }
    if (!list.children.length) {
      list.innerHTML = '<div class="hint-text">No examples found for the current filter.</div>';
    }
  }

  // ---- Results & IC Modal ----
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
      list.innerHTML = '<div class="hint-text">No <code>*_RES</code> folders found in the active working directory.</div>';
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
            Mode: <strong>${escapeHtmlText(r.mode)}</strong>${r.is_transient ? " (transient)" : ""} ·
            Mesh: ${r.n_z}×${r.n_ch} (gaps=${r.n_gap}) ·
            T<sub>out</sub>=${kp.t_out_max_k ?? "—"} K · α=${kp.alpha_max ?? "—"} ·
            DNBR=${kp.min_dnbr ?? "—"} · ${r.converged ? "Converged" : "Did not converge"}
          </div>
        </div>
        <div class="res-row-actions">
          <button type="button" class="btn-secondary" data-act="load">Load Result</button>
          <button type="button" class="btn-mini" data-act="ic">Use as IC</button>
        </div>`;
      row.querySelector('[data-act="load"]').addEventListener("click", () => loadResultFolderIntoGui(r.result_dir));
      row.querySelector('[data-act="ic"]').addEventListener("click", () => applyResultAsIC(r.result_dir));
      list.appendChild(row);
    }
  }

  // ---- Lightweight Web File Browser (/api/fs/list) + Native Browser Upload ----
  async function pickPathWithDialogOrFallback(opts) {
    return openWebFsModal(opts);
  }

  function openWebFsModal({ kind, filter = "yaml", initial_dir = null, initial_file = null, title = null, allowKeepExample = false }) {
    const modal = $("fs-browser-modal");
    $("fs-modal-title").textContent = title || "Select";
    $("fs-save-row").classList.toggle("hidden", kind !== "save_file");
    $("fs-keep-example-wrap").classList.toggle("hidden", !allowKeepExample);
    $("fs-keep-example-chk").checked = false;
    $("fs-filename-input").value = initial_file || "new_case.yaml";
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
      emptyEl.textContent = term ? "No items match the filter." : "Empty folder.";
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
    // Close modals
    document.querySelectorAll("[data-close-modal]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const id = btn.dataset.closeModal;
        if (id && $(id)) $(id).classList.add("hidden");
      });
    });

    // New Menu ▾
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

    // Top bar & welcome screen buttons
    if ($("workdir-btn")) $("workdir-btn").addEventListener("click", chooseWorkdir);
    if ($("welcome-workdir-btn")) $("welcome-workdir-btn").addEventListener("click", chooseWorkdir);
    const doOpen = async () => {
      const picked = await pickPathWithDialogOrFallback({ kind: "open_file", filter: "yaml", initial_dir: appState.workdir, title: "Open YAML Case" });
      if (picked && picked.path) await openCaseFile(picked.path);
    };
    if ($("btn-open-case")) $("btn-open-case").addEventListener("click", doOpen);
    if ($("welcome-open-btn")) $("welcome-open-btn").addEventListener("click", doOpen);
    if ($("welcome-open-result-btn")) $("welcome-open-result-btn").addEventListener("click", pickAndLoadExternalResult);
    if ($("yaml-open-btn")) $("yaml-open-btn").addEventListener("click", doOpen);
    if ($("btn-open-openmc-studio")) {
      $("btn-open-openmc-studio").addEventListener("click", () => {
        setMasterMode("coupling");
        setCpTab("openmc");
      });
    }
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
        const picked = await pickPathWithDialogOrFallback({ kind: "select_dir", filter: "dirs", initial_dir: appState.workdir, title: "Select *_RES Folder" });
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

    // Lightweight web file browser (/api/fs/list, /api/fs/mkdir) + native browser upload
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
        const name = window.prompt("New folder name:");
        if (!name || !name.trim()) return;
        const resp = await fetch("/api/fs/mkdir", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ parent: st.currentDir, name: name.trim(), filter: st.filter }),
        });
        const data = await resp.json();
        if (!resp.ok || !data.ok) {
          showToast(data.error || "Could not create folder.", "err");
          return;
        }
        await loadWebFsDirectory(data.path);
        showToast(`Folder created: ${name.trim()}`, "ok");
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
        const fname = ($("fs-filename-input").value || "new_case.yaml").trim();
        const sep = st.currentDir.includes("\\") ? "\\" : "/";
        const full = st.currentDir.endsWith(sep) ? `${st.currentDir}${fname}` : `${st.currentDir}${sep}${fname}`;
        finishWebFsModal({ path: full, keep_as_example: Boolean($("fs-keep-example-chk").checked) });
      } else if (st.mode === "select_dir") {
        finishWebFsModal({ path: st.selectedPath || st.currentDir, keep_as_example: false });
      } else {
        finishWebFsModal(st.selectedPath ? { path: st.selectedPath, keep_as_example: false } : null);
      }
    });

    // Global drag-and-drop for .yaml/.yml/.json files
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
        showToast("Drop a .yaml, .yml, or .json file.", "warn");
        return;
      }
      await openCaseFromBrowserFile(file);
    });

    // Automatic sidebar -> YAML synchronization
    if (form) {
      form.addEventListener("change", (ev) => {
        if (ev.target && (ev.target.closest("#ic-panel") || ev.target.closest("#sg-save-preset-box"))) return;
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

    // Classic keyboard shortcuts (Ctrl+O, Ctrl+S, Ctrl+Shift+S)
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

    // Warn before closing with unsaved changes
    window.addEventListener("beforeunload", (ev) => {
      if (appState.isDirty) {
        ev.preventDefault();
        ev.returnValue = "";
      }
    });
  }

  // ==================== SPACER GRID ANALYZER (AUXILIARY MODULE) ====================
  const gaState = {
    initialized: false,
    summary: null,
    gridsById: {},
  };

  function _gaSvgPolylineChart(seriesList, opts) {
    const W = opts.width || 520;
    const H = opts.height || 240;
    const padL = 52;
    const padR = 16;
    const padT = 18;
    const padB = 34;
    const xs = [];
    const ys = [];
    for (const s of seriesList) {
      for (const p of s.points || []) {
        if (Number.isFinite(p.x) && Number.isFinite(p.y)) {
          xs.push(p.x);
          ys.push(p.y);
        }
      }
    }
    if (!xs.length) return `<div class="hint-text">No data to plot.</div>`;
    let xMin = Math.min(...xs);
    let xMax = Math.max(...xs);
    let yMin = opts.yMin !== undefined ? opts.yMin : Math.min(...ys);
    let yMax = Math.max(...ys);
    if (xMax <= xMin) xMax = xMin + 1;
    if (yMax <= yMin) yMax = yMin + 1;
    const yPad = 0.08 * (yMax - yMin);
    if (opts.yMin === undefined) yMin -= yPad;
    yMax += yPad;
    const sx = (x) => padL + ((x - xMin) / (xMax - xMin)) * (W - padL - padR);
    const sy = (y) => H - padB - ((y - yMin) / (yMax - yMin)) * (H - padT - padB);

    let grid = "";
    for (let i = 0; i <= 4; i++) {
      const yv = yMin + (i / 4) * (yMax - yMin);
      const yy = sy(yv);
      grid += `<line x1="${padL}" y1="${yy.toFixed(1)}" x2="${W - padR}" y2="${yy.toFixed(1)}" stroke="rgba(100,116,139,0.22)" stroke-width="1"/>`;
      grid += `<text x="${padL - 6}" y="${(yy + 3).toFixed(1)}" text-anchor="end" font-size="10" fill="#475569">${yv.toFixed(2)}</text>`;
    }
    for (let i = 0; i <= 4; i++) {
      const xv = xMin + (i / 4) * (xMax - xMin);
      const xx = sx(xv);
      grid += `<text x="${xx.toFixed(1)}" y="${H - 12}" text-anchor="middle" font-size="10" fill="#475569">${opts.xFmt ? opts.xFmt(xv) : xv.toFixed(1)}</text>`;
    }

    let body = "";
    let legend = "";
    seriesList.forEach((s, idx) => {
      const color = s.color || ["#0284c7", "#ea580c", "#16a34a", "#9333ea"][idx % 4];
      if (s.type === "scatter") {
        for (const p of s.points || []) {
          if (!Number.isFinite(p.x) || !Number.isFinite(p.y)) continue;
          body += `<circle cx="${sx(p.x).toFixed(1)}" cy="${sy(p.y).toFixed(1)}" r="${s.r || 3.5}" fill="${color}" fill-opacity="0.85"><title>${escapeHtmlText(p.label || "")}</title></circle>`;
        }
      } else {
        const pts = (s.points || [])
          .filter((p) => Number.isFinite(p.x) && Number.isFinite(p.y))
          .map((p) => `${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`)
          .join(" ");
        if (pts) {
          body += `<polyline fill="none" stroke="${color}" stroke-width="${s.width || 2.2}" ${s.dash ? `stroke-dasharray="${s.dash}"` : ""} points="${pts}"/>`;
        }
      }
      legend += `<span style="display:inline-flex;align-items:center;gap:4px;margin-right:10px;font-size:11px;color:#334155;"><i style="display:inline-block;width:10px;height:3px;background:${color};"></i>${escapeHtmlText(s.label || "")}</span>`;
    });

    return `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;max-height:260px;">
      ${grid}
      <line x1="${padL}" y1="${H - padB}" x2="${W - padR}" y2="${H - padB}" stroke="#475569" stroke-width="1"/>
      <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${H - padB}" stroke="#475569" stroke-width="1"/>
      ${body}
      <text x="${(padL + W - padR) / 2}" y="${H - 1}" text-anchor="middle" font-size="10" fill="#1e293b">${escapeHtmlText(opts.xLabel || "")}</text>
      <text x="12" y="${(padT + H - padB) / 2}" text-anchor="middle" font-size="10" fill="#1e293b" transform="rotate(-90 12 ${(padT + H - padB) / 2})">${escapeHtmlText(opts.yLabel || "")}</text>
    </svg><div style="margin-top:4px;display:flex;flex-wrap:wrap;">${legend}</div>`;
  }

  function _gaCollectGridSpecA() {
    const sel = $("ga-grid-a-sel");
    const gid = sel && sel.value !== "__custom__" ? sel.value : null;
    const hasVanes = $("ga-has-vanes") ? $("ga-has-vanes").checked : true;
    return {
      grid_id: gid,
      label: gid || "Custom Grid A",
      has_vanes: hasVanes,
      blockage_ratio_alpha: parseFloat($("ga-alpha").value) || 0.24,
      vane_angle_deg: hasVanes ? (parseFloat($("ga-phi").value) || 0.0) : 0.0,
      vane_projected_area_ratio: hasVanes ? (parseFloat($("ga-av").value) || 0.0) : 0.0,
      strap_height_mm: parseFloat($("ga-h-mm").value) || 38.5,
      strap_thickness_mm: parseFloat($("ga-ts-mm").value) || 0.45,
    };
  }

  function _gaPopulateGridInputsFromPreset(gid) {
    const rec = gaState.gridsById[gid];
    if (!rec) return;
    const hasV = Number(rec.vane_angle_deg || 0) > 0.1 && Number(rec.vane_projected_area_ratio || 0) > 0;
    if ($("ga-has-vanes")) $("ga-has-vanes").checked = hasV;
    if ($("ga-alpha") && rec.blockage_ratio_alpha != null) $("ga-alpha").value = String(rec.blockage_ratio_alpha);
    if ($("ga-phi") && rec.vane_angle_deg != null) $("ga-phi").value = String(rec.vane_angle_deg);
    if ($("ga-av") && rec.vane_projected_area_ratio != null) $("ga-av").value = String(rec.vane_projected_area_ratio);
    if ($("ga-h-mm") && rec.strap_height_mm != null) $("ga-h-mm").value = String(rec.strap_height_mm);
    if ($("ga-re-op") && rec.reynolds_number != null) $("ga-re-op").value = String(Math.round(rec.reynolds_number));
    _gaUpdateVaneInputStates();
  }

  function _gaUpdateVaneInputStates() {
    const hasV = $("ga-has-vanes") ? $("ga-has-vanes").checked : true;
    if ($("ga-phi")) $("ga-phi").disabled = !hasV;
    if ($("ga-av")) $("ga-av").disabled = !hasV;
  }

  async function evaluateGridAnalyzer() {
    const specA = _gaCollectGridSpecA();
    const selB = $("ga-grid-b-sel");
    const gidB = selB && selB.value && selB.value !== "__none__" ? selB.value : null;
    const recB = gidB ? gaState.gridsById[gidB] : null;
    const specB = recB
      ? {
          grid_id: recB.grid_id,
          label: recB.grid_id,
          has_vanes: Number(recB.vane_angle_deg || 0) > 0.1 && Number(recB.vane_projected_area_ratio || 0) > 0,
          blockage_ratio_alpha: recB.blockage_ratio_alpha,
          vane_angle_deg: recB.vane_angle_deg,
          vane_projected_area_ratio: recB.vane_projected_area_ratio,
          strap_height_mm: recB.strap_height_mm || 38.5,
        }
      : null;

    const body = {
      grid_a: specA,
      grid_b: specB,
      k_model: $("ga-k-model") ? $("ga-k-model").value : "Chun & Oh (1998) [PySubchannel]",
      re_op: parseFloat($("ga-re-op").value) || 250000,
      pysubchannel_loss_model: $("ga-py-loss") ? $("ga-py-loss").value : "chun_oh_in",
      pysubchannel_mixing_model: $("ga-py-mix") ? $("ga-py-mix").value : "angle_dependent",
      pysubchannel_preset: $("ga-py-preset") ? $("ga-py-preset").value : "uniform_mv",
      n_grids: parseInt($("ga-py-ngrids").value, 10) || 5,
      vane_pattern: specA.has_vanes ? "checkerboard_swirl" : "none",
    };

    try {
      const resp = await fetch("/api/grid-analyzer/evaluate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      const data = await resp.json();
      if (!resp.ok || !data.ok) {
        showToast(data.error || "Grid evaluation failed.", "err");
        return;
      }
      const a = data.profile_a;
      const b = data.profile_b;
      const rec = data.recommendation;

      if ($("ga-rec-badge") && rec) {
        $("ga-rec-badge").innerHTML =
          `<div><strong>Recommended:</strong> <code>${escapeHtmlText(rec.loss_model)}</code> + <code>${escapeHtmlText(rec.mixing_decay_model)}</code> ` +
          `(${rec.has_vanes ? "vaned" : "no-vane"})</div>` +
          `<div style="margin-top:3px;">${escapeHtmlText(rec.rationale || "")}</div>`;
      }

      if ($("ga-kpis")) {
        const comps = a.k_components || {};
        const compStr = `grid=${comps["Form loss (grid)"] ?? 0} · vane=${comps["Form loss (vane)"] ?? 0} · fric=${((comps["Friction (grid)"] || 0) + (comps["Friction (rod)"] || 0)).toFixed(3)}`;
        $("ga-kpis").innerHTML = `
          <div class="kpi-card"><span class="kpi-label">K<sub>SG</sub> (${escapeHtmlText(a.has_vanes ? "Vaned" : "No-Vane")})</span><strong class="kpi-value">${a.k_op.toFixed(4)}</strong><span class="kpi-sub">${a.k_dataset != null ? `DB ref: ${a.k_dataset.toFixed(4)}` : escapeHtmlText(compStr)}</span></div>
          <div class="kpi-card"><span class="kpi-label">1-Phase ΔP<sub>grid</sub></span><strong class="kpi-value">${(a.dp_1p_Pa / 1000).toFixed(2)} kPa</strong><span class="kpi-sub">Re = ${Math.round(a.re_op).toLocaleString()}</span></div>
          <div class="kpi-card"><span class="kpi-label">Nu/Nu<sub>0</sub> (4 D<sub>h</sub>)</span><strong class="kpi-value">${a.nu_at_4.toFixed(3)}</strong><span class="kpi-sub">PEC = ${a.pec_4.toFixed(3)}</span></div>
          <div class="kpi-card"><span class="kpi-label">Peak SFI &amp; Decay</span><strong class="kpi-value">${a.sfi_peak.toFixed(3)}</strong><span class="kpi-sub">k=${a.decay_k.toFixed(3)}/D<sub>h</sub> · L<sub>0.05</sub>=${a.L_005_Dh.toFixed(1)} D<sub>h</sub></span></div>
        `;
      }

      if ($("ga-svg-k")) {
        const kSeries = [
          {
            label: `${a.label} K_SG(Re)`,
            color: "#38bdf8",
            points: a.re_arr.map((r, i) => ({ x: r / 1000, y: a.k_curve[i] })),
          },
        ];
        if (b) {
          kSeries.push({
            label: `${b.label} K_SG(Re)`,
            color: "#f97316",
            dash: "5,3",
            points: b.re_arr.map((r, i) => ({ x: r / 1000, y: b.k_curve[i] })),
          });
        }
        const comps = a.k_components || {};
        const compBadges = Object.entries(comps)
          .map(([k, v]) => `<span class="mono-badge" style="margin-right:6px;">${escapeHtmlText(k)}: ${Number(v).toFixed(4)}</span>`)
          .join("");
        $("ga-svg-k").innerHTML =
          _gaSvgPolylineChart(kSeries, { xLabel: "Reynolds Number [×10³]", yLabel: "K_SG [-]", yMin: 0 }) +
          `<div style="margin-top:8px;">${compBadges}</div>`;
      }

      if ($("ga-svg-mix")) {
        const mixSeries = [
          {
            label: `${a.label} Nu/Nu0`,
            color: "#22c55e",
            points: a.x_dh_arr.map((x, i) => ({ x, y: a.nu_curve[i] })),
          },
          {
            label: `${a.label} SFI`,
            color: "#38bdf8",
            points: a.x_dh_arr.map((x, i) => ({ x, y: a.sfi_curve[i] })),
          },
        ];
        if (a.dataset_nu_points && a.dataset_nu_points.length) {
          mixSeries.push({
            label: "Exp/CFD Nu/Nu0",
            type: "scatter",
            color: "#86efac",
            points: a.dataset_nu_points.map((p) => ({ x: p.x_dh, y: p.y, label: `Nu/Nu0=${p.y}` })),
          });
        }
        if (a.dataset_sfi_points && a.dataset_sfi_points.length) {
          mixSeries.push({
            label: "Exp/CFD SFI",
            type: "scatter",
            color: "#7dd3fc",
            points: a.dataset_sfi_points.map((p) => ({ x: p.x_dh, y: p.y, label: `SFI=${p.y}` })),
          });
        }
        if (b) {
          mixSeries.push({
            label: `${b.label} SFI`,
            color: "#f97316",
            dash: "5,3",
            points: b.x_dh_arr.map((x, i) => ({ x, y: b.sfi_curve[i] })),
          });
        }
        $("ga-svg-mix").innerHTML = _gaSvgPolylineChart(mixSeries, {
          xLabel: "Downstream Distance x / D_h [-]",
          yLabel: "Nu/Nu0 & SFI [-]",
          yMin: 0,
        });
      }

      if ($("ga-comp-wrap") && $("ga-comp-table")) {
        if (data.comparison_table && data.comparison_table.length) {
          $("ga-comp-wrap").classList.remove("hidden");
          $("ga-comp-table").innerHTML =
            `<thead><tr><th>Metric</th><th>Grid A (${escapeHtmlText(a.label)})</th><th>Grid B (${escapeHtmlText(b.label)})</th><th>Δ (B − A)</th><th>Δ %</th></tr></thead><tbody>` +
            data.comparison_table
              .map(
                (r) =>
                  `<tr><td>${escapeHtmlText(r.Metric)}</td><td>${r.Grid_A}</td><td>${r.Grid_B}</td><td>${r.Delta >= 0 ? "+" : ""}${r.Delta}</td><td>${r["Delta_%"] != null ? `${r["Delta_%"]}%` : "—"}</td></tr>`
              )
              .join("") +
            `</tbody>`;
        } else {
          $("ga-comp-wrap").classList.add("hidden");
        }
      }

      if ($("ga-yaml-preview")) {
        $("ga-yaml-preview").textContent = data.yaml_preview || "";
      }
    } catch (err) {
      showToast(`Grid Analyzer error: ${err.message}`, "err");
    }
  }

  async function runGridAnalyzerBenchmark() {
    try {
      const resp = await fetch("/api/grid-analyzer/benchmark", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          data_origin: $("ga-bm-origin") ? $("ga-bm-origin").value : "Published Literature (Extracted)",
          data_source: $("ga-bm-source") ? $("ga-bm-source").value : "All",
          category: $("ga-bm-cat") ? $("ga-bm-cat").value : "Pressure Loss (K_SG)",
        }),
      });
      const data = await resp.json();
      if (!resp.ok || !data.ok) {
        showToast(data.error || "Benchmark failed.", "err");
        return;
      }
      const bm = data.benchmark || { metrics: [] };
      if ($("ga-bm-table")) {
        $("ga-bm-table").innerHTML =
          `<thead><tr><th>Model</th><th>N</th><th>RMSE</th><th>MAPE %</th><th>Within ±15%</th><th>R²</th></tr></thead><tbody>` +
          bm.metrics
            .map(
              (m) =>
                `<tr><td>${escapeHtmlText(m.Model)}</td><td>${m.N}</td><td>${m.RMSE.toFixed(4)}</td><td>${m["MAPE_%"].toFixed(1)}%</td><td>${m["Within_15%"].toFixed(1)}%</td><td>${m.R2.toFixed(3)}</td></tr>`
            )
            .join("") +
          `</tbody>`;
      }
      const par = data.pareto || { points: [], pareto: [] };
      if ($("ga-svg-pareto")) {
        const expPts = par.points.filter((p) => p.data_source === "Experimental").map((p) => ({ x: p.x, y: p.y, label: `${p.grid_id} (Exp): K=${p.x}, Nu=${p.y}` }));
        const cfdPts = par.points.filter((p) => p.data_source !== "Experimental").map((p) => ({ x: p.x, y: p.y, label: `${p.grid_id} (CFD): K=${p.x}, Nu=${p.y}` }));
        const frontPts = par.pareto.map((p) => ({ x: p.x, y: p.y, label: `Pareto ${p.grid_id} (PEC=${p.PEC})` }));
        $("ga-svg-pareto").innerHTML = _gaSvgPolylineChart(
          [
            { label: "Experimental", type: "scatter", color: "#38bdf8", r: 4, points: expPts },
            { label: "CFD", type: "scatter", color: "#a78bfa", r: 3.2, points: cfdPts },
            { label: "Pareto Frontier", color: "#22c55e", width: 2.5, points: frontPts },
          ],
          { xLabel: "Loss Coefficient K_SG [-]", yLabel: "Heat Transfer Nu/Nu0 [-]" }
        );
      }
    } catch (err) {
      showToast(`Benchmark error: ${err.message}`, "err");
    }
  }

  async function runGridAnalyzerRegression() {
    try {
      const target = $("ga-reg-target") ? $("ga-reg-target").value : "loss_coefficient_K";
      const features =
        target === "loss_coefficient_K"
          ? ["alpha_sq", "vane_tan_phi", "reynolds_number"]
          : target === "nu_enhancement_Nu_Nu0"
            ? ["alpha_sq", "vane_tan_phi", "axial_distance_x_Dh"]
            : ["vane_angle_deg", "axial_distance_x_Dh"];
      const resp = await fetch("/api/grid-analyzer/regress", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          data_origin: $("ga-reg-origin") ? $("ga-reg-origin").value : "All",
          target,
          features,
          method: $("ga-reg-method") ? $("ga-reg-method").value : "Physics-Guided Coupled Correlation",
        }),
      });
      const data = await resp.json();
      if (!resp.ok || !data.ok) {
        showToast(data.error || "Regression failed.", "err");
        return;
      }
      const reg = data.regression;
      if ($("ga-reg-eq")) {
        $("ga-reg-eq").innerHTML =
          `<div><strong>${escapeHtmlText(reg.method)}</strong> (N=${reg.n} · R²=<strong>${reg.r2.toFixed(4)}</strong> · RMSE=${reg.rmse.toFixed(4)} · MAE=${reg.mae.toFixed(4)})</div>` +
          `<div style="margin-top:4px;font-family:monospace;word-break:break-all;">${escapeHtmlText(reg.equation)}</div>`;
      }
      if ($("ga-svg-reg")) {
        const pts = (reg.parity || []).map((p) => ({ x: p.y_true, y: p.y_pred, label: `${p.grid_id}: obs=${p.y_true}, pred=${p.y_pred}` }));
        const vals = pts.flatMap((p) => [p.x, p.y]);
        const lo = vals.length ? Math.min(...vals) : 0;
        const hi = vals.length ? Math.max(...vals) : 1;
        $("ga-svg-reg").innerHTML = _gaSvgPolylineChart(
          [
            { label: "y = x (Ideal)", color: "#94a3b8", dash: "4,4", width: 1.4, points: [{ x: lo, y: lo }, { x: hi, y: hi }] },
            { label: "Predictions", type: "scatter", color: "#38bdf8", r: 3.5, points: pts },
          ],
          { xLabel: `Observed ${target}`, yLabel: `Predicted ${target}` }
        );
      }
    } catch (err) {
      showToast(`Regression error: ${err.message}`, "err");
    }
  }

  async function applyGridAnalyzerToCase() {
    const specA = _gaCollectGridSpecA();
    const yamlText = yamlEditor ? yamlEditor.value : appState.yamlText;
    try {
      const resp = await fetch("/api/grid-analyzer/apply-to-case", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          yaml: yamlText,
          grid_spec: specA,
          loss_model: $("ga-py-loss") ? $("ga-py-loss").value : "chun_oh_in",
          mixing_decay_model: $("ga-py-mix") ? $("ga-py-mix").value : "angle_dependent",
          preset: $("ga-py-preset") ? $("ga-py-preset").value : "uniform_mv",
          n_grids: parseInt($("ga-py-ngrids").value, 10) || 5,
          vane_pattern: specA.has_vanes ? "checkerboard_swirl" : "none",
        }),
      });
      const data = await resp.json();
      if (!resp.ok || !data.yaml) {
        showToast(data.error || "Failed to apply grid to case.", "err");
        return;
      }
      appState.yamlText = data.yaml;
      appState.isDirty = true;
      if (yamlEditor) yamlEditor.value = data.yaml;
      if (data.parsed && data.parsed.ok) {
        applyFormStateFromParsed(data.parsed);
      }
      updateProjectBarUI();
      setMasterMode(appState.caseMode === "core" ? "core" : "subchannel");
      showToast(`Applied spacer grid (${data.spacer_grids.loss_model}, ${data.spacer_grids.mixing_decay_model}) to active case.`, "ok");
    } catch (err) {
      showToast(`Apply failed: ${err.message}`, "err");
    }
  }

  async function initGridAnalyzer() {
    if (!gaState.initialized) {
      gaState.initialized = true;
      document.querySelectorAll("[data-ga-tab]").forEach((btn) => {
        btn.addEventListener("click", () => {
          const tab = btn.dataset.gaTab || "profile";
          document.querySelectorAll("[data-ga-tab]").forEach((b) => b.classList.toggle("active", b === btn));
          ["profile", "benchmark", "regression", "database"].forEach((t) => {
            const p = $(`ga-pane-${t}`);
            if (p) p.classList.toggle("hidden", t !== tab);
          });
          if (tab === "benchmark") runGridAnalyzerBenchmark();
        });
      });
      if ($("ga-grid-a-sel")) {
        $("ga-grid-a-sel").addEventListener("change", () => {
          const gid = $("ga-grid-a-sel").value;
          if (gid && gid !== "__custom__") _gaPopulateGridInputsFromPreset(gid);
          evaluateGridAnalyzer();
        });
      }
      if ($("ga-has-vanes")) {
        $("ga-has-vanes").addEventListener("change", () => {
          _gaUpdateVaneInputStates();
          evaluateGridAnalyzer();
        });
      }
      ["ga-grid-b-sel", "ga-k-model", "ga-py-loss", "ga-py-mix", "ga-py-preset", "ga-py-ngrids"].forEach((id) => {
        const el = $(id);
        if (el) el.addEventListener("change", evaluateGridAnalyzer);
      });
      if ($("ga-eval-btn")) $("ga-eval-btn").addEventListener("click", evaluateGridAnalyzer);
      if ($("ga-apply-btn")) $("ga-apply-btn").addEventListener("click", applyGridAnalyzerToCase);
      if ($("ga-apply-inline-btn")) $("ga-apply-inline-btn").addEventListener("click", applyGridAnalyzerToCase);
      if ($("ga-bm-run-btn")) $("ga-bm-run-btn").addEventListener("click", runGridAnalyzerBenchmark);
      if ($("ga-reg-run-btn")) $("ga-reg-run-btn").addEventListener("click", runGridAnalyzerRegression);
      if ($("btn-ga-back-assembly")) $("btn-ga-back-assembly").addEventListener("click", () => setMasterMode("subchannel"));
      if ($("btn-ga-back-assembly-main")) $("btn-ga-back-assembly-main").addEventListener("click", () => setMasterMode("subchannel"));
    }

    if (!gaState.summary) {
      try {
        const resp = await fetch("/api/grid-analyzer/summary");
        const data = await resp.json();
        if (!resp.ok) {
          showToast(data.error || "Failed to load Grid Analyzer database.", "err");
          return;
        }
        gaState.summary = data;
        gaState.gridsById = {};
        for (const g of data.grids || []) gaState.gridsById[g.grid_id] = g;

        if ($("ga-status-line")) {
          $("ga-status-line").textContent = `${data.n_grids} grids (${data.n_published_grids} published) · ${data.n_rows} rows`;
        }

        const published = (data.grids || []).filter((g) => String(g.data_origin || "").includes("Published"));
        const synthetic = (data.grids || []).filter((g) => !String(g.data_origin || "").includes("Published"));
        const buildOpts = (includeNone) => {
          let html = includeNone
            ? `<option value="__none__">(None — Single Grid A)</option>`
            : `<option value="__custom__">Custom Geometry (Manual Dimensions)</option>`;
          html += `<optgroup label="Published Literature (${published.length} grids)">`;
          for (const g of published) {
            html += `<option value="${escapeHtmlText(g.grid_id)}">${escapeHtmlText(g.grid_id)} | ${escapeHtmlText(g.grid_type)} | Φ=${g.vane_angle_deg}° | α=${g.blockage_ratio_alpha} (${escapeHtmlText(g.data_source)})</option>`;
          }
          html += `</optgroup><optgroup label="Literature-Calibrated (${synthetic.length} grids)">`;
          for (const g of synthetic) {
            html += `<option value="${escapeHtmlText(g.grid_id)}">${escapeHtmlText(g.grid_id)} | ${escapeHtmlText(g.grid_type)} | Φ=${g.vane_angle_deg}° | α=${g.blockage_ratio_alpha}</option>`;
          }
          html += `</optgroup>`;
          return html;
        };
        if ($("ga-grid-a-sel")) {
          $("ga-grid-a-sel").innerHTML = buildOpts(false);
          if (gaState.gridsById["LIT_NAV2011_EXP25"]) {
            $("ga-grid-a-sel").value = "LIT_NAV2011_EXP25";
            _gaPopulateGridInputsFromPreset("LIT_NAV2011_EXP25");
          }
        }
        if ($("ga-grid-b-sel")) {
          $("ga-grid-b-sel").innerHTML = buildOpts(true);
          if (gaState.gridsById["LIT_ICONE09_00DEG"]) {
            $("ga-grid-b-sel").value = "LIT_ICONE09_00DEG";
          }
        }
        if ($("ga-k-model")) {
          $("ga-k-model").innerHTML = (data.pressure_models || [])
            .map((m) => `<option value="${escapeHtmlText(m)}">${escapeHtmlText(m)}</option>`)
            .join("");
        }
        if ($("ga-reg-method")) {
          $("ga-reg-method").innerHTML = (data.regression_methods || [])
            .map((m) => `<option value="${escapeHtmlText(m)}">${escapeHtmlText(m)}</option>`)
            .join("");
          $("ga-reg-method").value = "Physics-Guided Coupled Correlation";
        }
        if ($("ga-db-table")) {
          $("ga-db-table").innerHTML =
            `<thead><tr><th>Grid ID</th><th>Type</th><th>Source</th><th>Φ [°]</th><th>α</th><th>A<sub>v</sub>/A<sub>f</sub></th><th>Re</th><th>K<sub>SG</sub></th><th>SFI<sub>0</sub></th><th>Reference</th></tr></thead><tbody>` +
            published
              .map(
                (g) =>
                  `<tr><td><code>${escapeHtmlText(g.grid_id)}</code></td><td>${escapeHtmlText(g.grid_type)}</td><td>${escapeHtmlText(g.data_source)}</td><td>${g.vane_angle_deg}</td><td>${g.blockage_ratio_alpha}</td><td>${g.vane_projected_area_ratio}</td><td>${Math.round(g.reynolds_number || 0).toLocaleString()}</td><td>${g.loss_coefficient_K != null ? g.loss_coefficient_K.toFixed(4) : "—"}</td><td>${g.sfi_peak != null ? g.sfi_peak.toFixed(3) : "—"}</td><td><a href="${escapeHtmlText(g.reference_url || "#")}" target="_blank" rel="noopener">${escapeHtmlText(g.reference_authors)} (${g.reference_year || ""})</a></td></tr>`
              )
              .join("") +
            `</tbody>`;
        }
        if ($("ga-lit-table")) {
          $("ga-lit-table").innerHTML =
            `<thead><tr><th>Authors (Year)</th><th>Title</th><th>Method</th><th>Bundle</th><th>Key Findings</th><th>DOI</th></tr></thead><tbody>` +
            (data.literature_catalog || [])
              .map(
                (p) =>
                  `<tr><td>${escapeHtmlText(p.reference_authors)} (${p.reference_year || ""})</td><td>${escapeHtmlText(p.reference_title)}</td><td>${escapeHtmlText(p.methodology)}</td><td>${escapeHtmlText(p.bundle_geometry)}</td><td>${escapeHtmlText(p.key_findings)}</td><td><a href="${escapeHtmlText(p.reference_url || "#")}" target="_blank" rel="noopener">${escapeHtmlText(p.reference_doi)}</a></td></tr>`
              )
              .join("") +
            `</tbody>`;
        }
      } catch (err) {
        showToast(`Failed to initialize Grid Analyzer: ${err.message}`, "err");
        return;
      }
    }
    evaluateGridAnalyzer();
  }

  // ==================== SEQUENTIAL WORKFLOW, PRESETS, MULTI-ASSEMBLY & LOGGING (v0.5.8) ====================
  function logGuiClientEvent(eventType, message, extra = null) {
    try {
      fetch("/api/gui/log", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          event_type: String(eventType || "client"),
          message: String(message || ""),
          extra: extra && typeof extra === "object" ? extra : null,
        }),
      }).catch(() => {});
    } catch {
      // never throw from client telemetry
    }
  }

  function applyFeatureFlagsUI() {
    const extCoupling = Boolean(appState.featureFlags && appState.featureFlags.enable_extended_coupling);
    document.querySelectorAll("[data-extended-coupling]").forEach((el) => {
      el.classList.toggle("hidden", !extCoupling);
    });
    const cpSub = $("coupling-tab-sub");
    if (cpSub) {
      cpSub.textContent = extCoupling
        ? "OpenMC · Serpent 2 · preCICE · FMI"
        : "OpenMC · Serpent 2 · Burnup";
    }
  }

  function populateCoolantSelects() {
    const coolants = Array.isArray(appState.availableCoolants) && appState.availableCoolants.length
      ? appState.availableCoolants
      : [
          { id: "light_water", label: "Light Water (H2O)", single_phase_only: false },
          { id: "heavy_water", label: "Heavy Water (D2O)", single_phase_only: false },
          { id: "custom_npz", label: "Custom .npz Table", single_phase_only: false },
        ];
    const renderOpts = (sel, currentVal) => {
      if (!sel) return;
      sel.innerHTML = "";
      for (const c of coolants) {
        const opt = document.createElement("option");
        opt.value = c.id;
        opt.textContent = c.single_phase_only ? `${c.label} [1-phase]` : c.label;
        opt.dataset.singlePhaseOnly = c.single_phase_only ? "true" : "false";
        sel.appendChild(opt);
      }
      if (currentVal && coolants.some((c) => c.id === currentVal)) {
        sel.value = currentVal;
      } else {
        sel.value = "light_water";
      }
    };
    renderOpts($("fluid_coolant"), ($("fluid_coolant") && $("fluid_coolant").value) || "light_water");
    renderOpts($("core_fluid_coolant"), ($("core_fluid_coolant") && $("core_fluid_coolant").value) || "light_water");
  }

  function populateModelSelects() {
    const catalog = appState.modelsCatalog || {};
    document.querySelectorAll("select[data-model-category]").forEach((sel) => {
      const cat = sel.dataset.modelCategory;
      const entries = Array.isArray(catalog[cat]) ? catalog[cat] : [];
      if (!entries.length) return;
      const prev = sel.value;
      const includeBlank = sel.dataset.includeBlank;
      const explicitDefault = sel.dataset.defaultValue;
      sel.innerHTML = "";
      if (includeBlank !== undefined) {
        const blankOpt = document.createElement("option");
        blankOpt.value = "";
        blankOpt.textContent = includeBlank;
        sel.appendChild(blankOpt);
      }
      let regDefault = "";
      for (const m of entries) {
        const opt = document.createElement("option");
        opt.value = m.name;
        opt.textContent = m.display_name || m.name;
        if (m.description) opt.title = m.description;
        sel.appendChild(opt);
        if (m.default && !regDefault) regDefault = m.name;
      }
      if (prev && entries.some((m) => m.name === prev)) {
        sel.value = prev;
      } else if (includeBlank !== undefined && !prev) {
        sel.value = "";
      } else if (explicitDefault && entries.some((m) => m.name === explicitDefault)) {
        sel.value = explicitDefault;
      } else if (regDefault) {
        sel.value = regDefault;
      }
    });
  }

  function populateWorkflowPresetDropdowns() {
    const wp = appState.workflowPresets || { assemblies: [], full_cores: [], couplings: [] };
    const fillSelect = (selId, items, emptyLabel) => {
      const sel = $(selId);
      if (!sel) return;
      const prev = sel.value;
      sel.innerHTML = "";
      const defOpt = document.createElement("option");
      defOpt.value = "";
      defOpt.textContent = items.length ? `— Select ${emptyLabel} (${items.length}) —` : `No ${emptyLabel} presets`;
      sel.appendChild(defOpt);
      const builtin = items.filter((p) => p.source === "builtin");
      const user = items.filter((p) => p.source !== "builtin");
      const appendGroup = (label, list) => {
        if (!list.length) return;
        const og = document.createElement("optgroup");
        og.label = label;
        for (const p of list) {
          const opt = document.createElement("option");
          opt.value = p.name;
          opt.textContent = p.description ? `${p.name} — ${p.description.slice(0, 42)}` : p.name;
          og.appendChild(opt);
        }
        sel.appendChild(og);
      };
      appendGroup("User Presets", user);
      appendGroup("Built-in Presets", builtin);
      if (prev && items.some((p) => p.name === prev)) sel.value = prev;
    };
    fillSelect("assy-preset-sel", wp.assemblies || [], "Assembly Preset");
    fillSelect("core-preset-sel", wp.full_cores || [], "Full Core Preset");
    fillSelect("cp-preset-sel", wp.couplings || [], "Coupling Preset");
    renderCoreMultiAssemblyList();
  }

  function syncBundleSizeSelect() {
    const sel = $("bundle_size_preset");
    const nrEl = $("n_rods");
    if (!sel || !nrEl) return;
    const val = String(parseInt(nrEl.value, 10) || 3);
    const hasExact = Array.from(sel.options).some((o) => o.value === val);
    sel.value = hasExact ? val : "custom";
  }

  function updateBundleEnvelopeSummary() {
    const el = $("bundle-envelope-summary");
    if (!el) return;
    const nRods = Math.max(1, parseInt($("n_rods") ? $("n_rods").value : 3, 10) || 3);
    const pitchMm = parseFloat($("pitch_mm") ? $("pitch_mm").value : 12.6) || 12.6;
    const wallMm = parseFloat($("wall_distance_mm") ? $("wall_distance_mm").value : 6.3) || 6.3;
    const activeH = parseFloat($("height_m") ? $("height_m").value : 3.66) || 3.66;
    const loLenMm = parseFloat($("bundle_lower_nozzle_length_mm") ? $("bundle_lower_nozzle_length_mm").value : 0) || 0;
    const upLenMm = parseFloat($("bundle_upper_nozzle_length_mm") ? $("bundle_upper_nozzle_length_mm").value : 0) || 0;
    const totalL = activeH + (loLenMm + upLenMm) * 1e-3;
    const boxW = (nRods - 1) * pitchMm + 2.0 * wallMm;
    el.textContent = `Total L = ${totalL.toFixed(4)} m · Box W = ${boxW.toFixed(2)} mm`;
  }

  function _enforceSinglePhaseIfNeeded(coolantId) {
    const meta = (appState.availableCoolants || []).find((c) => c.id === coolantId);
    if (meta && meta.single_phase_only) {
      if ($("two_phase")) $("two_phase").value = "false";
      if ($("subcooled_boiling")) $("subcooled_boiling").checked = false;
      updateTwoPhaseControls();
      showToast(`Single-phase coolant '${coolantId}': two-phase & subcooled boiling disabled automatically.`, "warn");
    }
  }

  function updateCoreCoolantOverrideUI() {
    const sel = $("core_fluid_coolant");
    const note = $("core-coolant-override-note");
    if (!sel || !note) return;
    const coreCoolant = sel.value || "light_water";
    const assyCoolant = appState.workflow.activeAssemblyCoolant || ($("fluid_coolant") && $("fluid_coolant").value) || "light_water";
    if (coreCoolant !== assyCoolant) {
      note.innerHTML = `<strong>Active Override:</strong> Core coolant <code>${escapeHtmlText(coreCoolant)}</code> explicitly overrides Assembly coolant <code>${escapeHtmlText(assyCoolant)}</code>.`;
    } else {
      note.innerHTML = `Core coolant <code>${escapeHtmlText(coreCoolant)}</code> overrides Assembly coolant (currently matching).`;
    }
  }

  function updateCoreThermalBcUI() {
    const mode = $("core_thermal_bc_mode") ? $("core_thermal_bc_mode").value : "adiabatic";
    const box = $("core-heat-loss-fields");
    if (box) box.classList.toggle("hidden", mode !== "lateral_heat_loss");
    const model = $("core_heat_loss_model") ? $("core_heat_loss_model").value : "convective";
    if ($("core-hl-uext-wrap")) $("core-hl-uext-wrap").classList.toggle("hidden", model !== "convective");
    if ($("core-hl-tamb-wrap")) $("core-hl-tamb-wrap").classList.toggle("hidden", model !== "convective");
    if ($("core-hl-qflux-wrap")) $("core-hl-qflux-wrap").classList.toggle("hidden", model !== "fixed_flux");
    if ($("core-hl-frac-wrap")) $("core-hl-frac-wrap").classList.toggle("hidden", model !== "fixed_power");
  }

  function updateCoreInletFlowUI() {
    const mode = $("core_inlet_flow_mode") ? $("core_inlet_flow_mode").value : "uniform";
    if ($("core-flow-dev-fields")) $("core-flow-dev-fields").classList.toggle("hidden", mode !== "center_deviation");
    if ($("core-flow-imported-fields")) $("core-flow-imported-fields").classList.toggle("hidden", mode !== "imported");
  }

  function renderCoreMultiAssemblyList() {
    const container = $("core-multi-assy-list");
    if (!container) return;
    const list = appState.workflow.coreMultiAssemblies || [];
    const presets = (appState.workflowPresets && appState.workflowPresets.assemblies) || [];
    container.innerHTML = "";
    if (!list.length) {
      container.innerHTML = '<div class="hint-text">No multi-assembly overrides added (uses base Assembly setup).</div>';
      return;
    }
    list.forEach((item, idx) => {
      const row = document.createElement("div");
      row.className = "multi-assy-row";
      const opts = presets
        .map((p) => `<option value="${escapeHtmlText(p.name)}" ${p.name === item.preset ? "selected" : ""}>${escapeHtmlText(p.name)}</option>`)
        .join("");
      row.innerHTML = `
        <input type="text" class="ma-slot-inp" value="${escapeHtmlText(item.slot)}" placeholder="Slot" title="Assembly Type Label" />
        <select class="ma-preset-sel" aria-label="Assembly preset for slot">${opts}</select>
        <button type="button" class="btn-mini ma-rm-btn" title="Remove assembly type">×</button>
      `;
      row.querySelector(".ma-slot-inp").addEventListener("change", (ev) => {
        item.slot = ev.target.value.trim() || `Type_${idx + 1}`;
      });
      row.querySelector(".ma-preset-sel").addEventListener("change", (ev) => {
        item.preset = ev.target.value;
        validateCoreMultiAssemblies();
      });
      row.querySelector(".ma-rm-btn").addEventListener("click", () => {
        appState.workflow.coreMultiAssemblies.splice(idx, 1);
        renderCoreMultiAssemblyList();
        if (appState.workflow.coreMultiAssemblies.length >= 2) {
          validateCoreMultiAssemblies();
        } else {
          appState.workflow.coreCompatValid = true;
          appState.workflow.coreCompatError = "";
          if ($("core-compat-status")) $("core-compat-status").classList.add("hidden");
        }
      });
      container.appendChild(row);
    });
  }

  async function validateCoreMultiAssemblies() {
    const statusEl = $("core-compat-status");
    const list = appState.workflow.coreMultiAssemblies || [];
    if (!list.length) {
      appState.workflow.coreCompatValid = true;
      appState.workflow.coreCompatError = "";
      if (statusEl) statusEl.classList.add("hidden");
      return true;
    }
    const assembliesMap = {};
    for (const item of list) {
      if (item.slot && item.preset) assembliesMap[item.slot] = item.preset;
    }
    try {
      const resp = await fetch("/api/core/validate-assemblies", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ assemblies: assembliesMap }),
      });
      const data = await resp.json();
      if (data.ok && data.compatible) {
        appState.workflow.coreCompatValid = true;
        appState.workflow.coreCompatError = "";
        if (statusEl) {
          const nonConf = data.non_conforming_axial_mesh
            ? " · Non-conforming internal meshes detected (Nearest-Projection / Shape-Function enabled)."
            : " · Conforming axial meshes.";
          statusEl.className = "compat-status compat-ok";
          statusEl.textContent = `✓ Dimensions match within 1e-6 m: Total L = ${Number(data.total_axial_length_m).toFixed(4)} m, Box W = ${(Number(data.outer_lateral_width_m) * 1000).toFixed(2)} mm${nonConf}`;
        }
        return true;
      }
      const errMsg = data.error || "Assembly presets have incompatible axial length or lateral box width.";
      appState.workflow.coreCompatValid = false;
      appState.workflow.coreCompatError = errMsg;
      if (statusEl) {
        statusEl.className = "compat-status compat-err";
        statusEl.textContent = `✗ Blocked: ${errMsg}`;
      }
      logGuiClientEvent("validation_error", `Multi-assembly mismatch: ${errMsg}`);
      return false;
    } catch (err) {
      appState.workflow.coreCompatValid = false;
      appState.workflow.coreCompatError = err.message;
      if (statusEl) {
        statusEl.className = "compat-status compat-err";
        statusEl.textContent = `✗ Validation error: ${err.message}`;
      }
      return false;
    }
  }

  async function previewCoreInletFlow(overrideMode = null) {
    const mode = overrideMode || ($("core_inlet_flow_mode") ? $("core_inlet_flow_mode").value : "uniform");
    const box = mode === "imported" ? $("core-flow-imported-preview") : $("core-flow-preview-box");
    const payload = {
      mode,
      symmetry: $("core_symmetry") ? $("core_symmetry").value : "quarter",
      center_deviation_pct: parseFloat($("core_flow_dev_pct") ? $("core_flow_dev_pct").value : 0) || 0,
      center_deviation_shape: $("core_flow_dev_shape") ? $("core_flow_dev_shape").value : "linear",
      imported_text: $("core_flow_imported_text") ? $("core_flow_imported_text").value : "",
    };
    if (Array.isArray(appState.omcCoreMaskGrid) && appState.omcCoreMaskGrid.length) {
      payload.core_mask = appState.omcCoreMaskGrid.map((r) => r.map((v) => (v ? "X" : ".")).join(""));
    }
    try {
      const resp = await fetch("/api/core/preview-flow-profile", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await resp.json();
      if (!box) return;
      box.classList.remove("hidden");
      if (!resp.ok || !data.ok) {
        box.innerHTML = `<span style="color:#b91c1c;font-weight:600;">✗ ${escapeHtmlText(data.error || "Invalid flow profile.")}</span>`;
        logGuiClientEvent("validation_error", `Flow profile preview failed: ${data.error}`);
        return;
      }
      box.innerHTML =
        `<div><strong>✓ Mass-Conserving Profile (${data.n_assemblies} assemblies)</strong></div>` +
        `<div>Min factor: <code>${data.min_factor}</code> · Max factor: <code>${data.max_factor}</code> · Mean: <code>${data.mean_factor}</code> (err=${Number(data.conservation_err).toExponential(1)})</div>`;
    } catch (err) {
      if (box) {
        box.classList.remove("hidden");
        box.textContent = `Preview error: ${err.message}`;
      }
    }
  }

  async function loadWorkflowPresetIntoUi(category, name) {
    if (!name) return;
    try {
      const resp = await fetch("/api/presets/load", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ category, name }),
      });
      const data = await resp.json();
      if (!resp.ok || !data.ok) {
        showToast(data.error || `Failed to load ${category} preset '${name}'.`, "err");
        return;
      }
      logGuiClientEvent("preset_load", `Loaded ${category} preset '${data.name}'`, { category, name: data.name });
      const wf = appState.workflow;

      if (category === "assemblies") {
        const fullYaml = data.yaml || data.sim_yaml || "";
        appState.yamlText = fullYaml;
        appState.activeFile = null;
        appState.resolvedInputFile = null;
        appState.activeStem = data.name;
        appState.activeFilename = data.full_input_name || `${data.name}_full_input.yaml`;
        if (yamlEditor) yamlEditor.value = fullYaml;
        if (yamlFilenameBadge) yamlFilenameBadge.textContent = appState.activeFilename;
        updateYamlMetaBadge();
        appState.isDirty = false;
        if (data.parsed && data.parsed.ok) {
          applyFormStateFromParsed(data.parsed);
        }
        wf.workedTabs.subchannel = true;
        wf.lastWorkedTab = "subchannel";
        wf.activeAssemblyName = data.name;
        wf.activeAssemblyPreset = data.name;
        wf.activeAssemblyCoolant = (data.preset && data.preset.coolant && data.preset.coolant.coolant_type) || "light_water";
        if ($("assy-active-preset-badge")) $("assy-active-preset-badge").textContent = data.name;
        if (appState.masterMode === "core") {
          if (!wf.coreMultiAssemblies.some((x) => x.preset === data.name)) {
            wf.coreMultiAssemblies.push({ slot: `Type_${wf.coreMultiAssemblies.length + 1}`, preset: data.name });
            renderCoreMultiAssemblyList();
          }
          updateCoreCoolantOverrideUI();
        }
        updateProjectBarUI();
        updateWorkflowHandoffBanner(appState.masterMode);
        showToast(`Loaded Assembly Preset '${data.name}' into ${appState.activeFilename}.`, "ok");
        return;
      }

      if (category === "full_cores") {
        const fullYaml = data.yaml || data.sim_yaml || "";
        appState.yamlText = fullYaml;
        appState.activeFile = null;
        appState.resolvedInputFile = null;
        appState.activeStem = data.name;
        appState.activeFilename = data.full_input_name || `${data.name}_full_input.yaml`;
        if (yamlEditor) yamlEditor.value = fullYaml;
        if (yamlFilenameBadge) yamlFilenameBadge.textContent = appState.activeFilename;
        updateYamlMetaBadge();
        appState.isDirty = false;
        if (data.parsed && data.parsed.ok) {
          applyFormStateFromParsed(data.parsed);
        }
        wf.workedTabs.core = true;
        wf.lastWorkedTab = "core";
        wf.activeCoreName = data.name;
        wf.activeCorePreset = data.name;
        if (data.preset && data.preset.assembly_presets && typeof data.preset.assembly_presets === "object") {
          wf.coreMultiAssemblies = Object.entries(data.preset.assembly_presets).map(([slot, ref]) => ({
            slot: String(slot),
            preset: typeof ref === "string" ? ref : String(ref.name || slot),
          }));
          renderCoreMultiAssemblyList();
          validateCoreMultiAssemblies();
        }
        if ($("core-active-preset-badge")) $("core-active-preset-badge").textContent = data.name;
        updateProjectBarUI();
        if (appState.masterMode === "subchannel") setMasterMode("core");
        else updateWorkflowHandoffBanner(appState.masterMode);
        showToast(`Loaded Full Core Preset '${data.name}' into ${appState.activeFilename}.`, "ok");
        return;
      }

      if (category === "couplings") {
        const p = data.preset || {};
        appState.hasOpenmcConfig = true;
        wf.workedTabs.coupling = true;
        wf.lastWorkedTab = "coupling";
        wf.activeCouplingName = data.name;
        wf.activeCouplingPreset = data.name;
        if ($("cp_engine")) $("cp_engine").value = p.engine === "serpent" ? "serpent" : "openmc";
        if ($("omc_coupling_mode")) $("omc_coupling_mode").value = p.engine === "serpent" ? "serpent" : "openmc";
        if ($("cp_mapping_strategy")) $("cp_mapping_strategy").value = p.mapping_strategy === "lumped" ? "lumped" : "one_to_one";
        if ($("omc_cross_sections") && p.cross_sections) $("omc_cross_sections").value = p.cross_sections;
        const tr = p.transport || {};
        if ($("omc_batches") && tr.total_batches != null) $("omc_batches").value = String(tr.total_batches);
        if ($("omc_inactive") && tr.inactive_batches != null) $("omc_inactive").value = String(tr.inactive_batches);
        if ($("omc_particles") && tr.particles_per_batch != null) $("omc_particles").value = String(tr.particles_per_batch);
        const dep = p.depletion || {};
        if ($("omc_dep_enabled")) $("omc_dep_enabled").checked = Boolean(dep.enabled);
        if ($("omc_dep_chain_file") && dep.chain_file) $("omc_dep_chain_file").value = dep.chain_file;
        if ($("omc_dep_timesteps") && Array.isArray(dep.timesteps)) $("omc_dep_timesteps").value = dep.timesteps.join(", ");
        if ($("omc_dep_units") && dep.timestep_units) $("omc_dep_units").value = dep.timestep_units;
        if ($("omc_dep_norm") && dep.normalization_mode) $("omc_dep_norm").value = dep.normalization_mode;
        if (Array.isArray(p.fuel_materials) && p.fuel_materials.length) {
          wf.cpFuelZones = p.fuel_materials.map((z) => ({
            name: String(z.name || "UO2"),
            enrichment_wt: Number(z.enrichment_wt ?? 3.1),
            components: (z.components || []).map((c) => ({
              material: String(c.material || "UO2"),
              fraction_pct: Number((Number(c.fraction ?? 1.0) * 100.0).toFixed(4)),
            })),
          }));
        }
        const srp = p.serpent || {};
        if ($("serp_ifc_file") && srp.ifc_file) $("serp_ifc_file").value = srp.ifc_file;
        if ($("serp_power_file") && srp.power_file) $("serp_power_file").value = srp.power_file;
        if ($("serp_res_file") && srp.res_file) $("serp_res_file").value = srp.res_file;
        if ($("serp_material_name") && srp.material_name) $("serp_material_name").value = srp.material_name;
        if ($("omc_relax_scheme") && p.relaxation_scheme) $("omc_relax_scheme").value = p.relaxation_scheme;
        if ($("omc_relax_omega") && p.relaxation_omega != null) $("omc_relax_omega").value = String(p.relaxation_omega);
        if ($("omc_max_iter") && p.max_iterations != null) $("omc_max_iter").value = String(p.max_iterations);
        updateCouplingEngineUI();
        updateOmcActiveBatchesBadge();
        renderCpFuelZones();
        updateOpenmcSidebarCard();
        schedulePatchFromSidebar();
        updateWorkflowHandoffBanner(appState.masterMode);
        showToast(`Loaded Coupling Preset '${data.name}'.`, "ok");
      }
    } catch (err) {
      showToast(`Preset load error: ${err.message}`, "err");
    }
  }

  async function saveAssemblyPresetFromUi() {
    const name = ($("assy-save-name") && $("assy-save-name").value.trim()) || "";
    if (!name) {
      showToast("Enter a name for the Assembly Preset.", "err");
      return;
    }
    const desc = ($("assy-save-desc") && $("assy-save-desc").value.trim()) || "";
    const nRods = getEditorNRods();
    const pitchM = (parseFloat($("pitch_mm").value) || 12.6) * 1e-3;
    const rodDM = (parseFloat($("rod_diameter_mm").value) || 9.5) * 1e-3;
    const wallM = (parseFloat($("wall_distance_mm").value) || 6.3) * 1e-3;
    const gtD = _optFloat("guide_tube_diameter_mm");
    const presetData = {
      preset_type: "assembly",
      name,
      description: desc,
      n_rods: nRods,
      pitch_m: pitchM,
      rod_diameter_m: rodDM,
      active_height_m: parseFloat($("height_m").value) || 3.66,
      n_z: parseInt($("n_z").value, 10) || 24,
      wall_distance_m: wallM,
      boundary_condition: $("boundary_condition") ? $("boundary_condition").value : "wall",
      lower_nozzle: {
        k_loss: _optFloat("bundle_lower_nozzle_k") ?? 0.0,
        blockage_ratio: _optFloat("bundle_lower_nozzle_blockage") ?? 0.0,
        length_m: (_optFloat("bundle_lower_nozzle_length_mm") ?? 0.0) * 1e-3,
        geometry_type: _optStr("bundle_lower_nozzle_geometry_type") || "standard",
      },
      upper_nozzle: {
        k_loss: _optFloat("bundle_upper_nozzle_k") ?? 0.0,
        blockage_ratio: _optFloat("bundle_upper_nozzle_blockage") ?? 0.0,
        length_m: (_optFloat("bundle_upper_nozzle_length_mm") ?? 0.0) * 1e-3,
        geometry_type: _optStr("bundle_upper_nozzle_geometry_type") || "standard",
      },
      guide_tube_arrangement: gtArrangementSel ? (gtArrangementSel.value || "none") : "none",
      guide_tube_positions: getGuideTubeListSorted(),
      guide_tube_diameter_m: gtD != null ? gtD * 1e-3 : null,
      control_rod_positions: getControlRodListSorted(),
      spacer_grids: {
        n_grids: appState.sg.nGrids,
        loss_model: $("grid_loss_model") ? $("grid_loss_model").value : "direct",
        vane_pattern: $("vane_pattern") ? $("vane_pattern").value : "checkerboard_swirl",
        items: appState.sg.items.map((it) => ({ ...it })),
      },
      coolant: {
        coolant_type: ($("fluid_coolant") && $("fluid_coolant").value) || "light_water",
        source: $("fluid_source") ? $("fluid_source").value : "auto",
      },
      fuel_material: _optStr("fuel_material") || "uo2_95td",
      clad_material: _optStr("clad_material") || "zircaloy_4",
      operating: {
        pressure_out: (parseFloat($("pressure_mpa").value) || 15.5) * 1e6,
        t_inlet: (parseFloat($("t_inlet_c").value) || 292.0) + 273.15,
        mass_flux: parseFloat($("mass_flux").value) || 3200.0,
        q_rod_avg: (parseFloat($("q_rod_kw_m").value) || 18.0) * 1e3,
        axial_profile: $("axial_profile") ? $("axial_profile").value : "sine",
        axial_sine_shift: _optFloat("axial_sine_shift") ?? 0.0,
        ...(($("axial_profile") && $("axial_profile").value === "polynomial")
          ? {
              axial_poly_coeffs: [0, 1, 2, 3, 4].map((k) => _optFloat(`axial_poly_c${k}`) ?? 0.0),
              axial_poly_coord: $("axial_poly_coord") ? $("axial_poly_coord").value : "normalized",
            }
          : {}),
        radial_profile: $("radial_profile") ? $("radial_profile").value : "uniform",
      },
      transient: appState.transientEnabled ? collectTransientConfig() : { enabled: false },
    };
    try {
      const resp = await fetch("/api/presets/save", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ category: "assemblies", name, data: presetData }),
      });
      const res = await resp.json();
      if (!resp.ok || !res.ok) {
        showToast(res.error || "Failed to save Assembly Preset.", "err");
        return;
      }
      appState.workflowPresets.assemblies = res.presets || [];
      appState.workflow.activeAssemblyName = name;
      appState.workflow.activeAssemblyPreset = name;
      appState.workflow.workedTabs.subchannel = true;
      appState.workflow.lastWorkedTab = "subchannel";
      populateWorkflowPresetDropdowns();
      if ($("assy-preset-sel")) $("assy-preset-sel").value = name;
      if ($("assy-active-preset-badge")) $("assy-active-preset-badge").textContent = name;
      if ($("assy-save-preset-box")) $("assy-save-preset-box").classList.add("hidden");
      showToast(`Saved Assembly Preset '${name}'.`, "ok");
      logGuiClientEvent("preset_save", `Saved assembly preset '${name}'`);
    } catch (err) {
      showToast(`Save failed: ${err.message}`, "err");
    }
  }

  async function saveCorePresetFromUi() {
    const name = ($("core-save-name") && $("core-save-name").value.trim()) || "";
    if (!name) {
      showToast("Enter a name for the Full Core Preset.", "err");
      return;
    }
    if (!appState.workflow.coreCompatValid) {
      showToast("Fix multi-assembly dimension mismatch before saving Full Core Preset.", "err");
      return;
    }
    const desc = ($("core-save-desc") && $("core-save-desc").value.trim()) || "";
    const assyMap = {};
    for (const item of appState.workflow.coreMultiAssemblies || []) {
      if (item.slot && item.preset) assyMap[item.slot] = item.preset;
    }
    if (!Object.keys(assyMap).length) {
      assyMap.default = appState.workflow.activeAssemblyPreset || "pwr_3x3_standard";
    }
    const presetData = {
      preset_type: "full_core",
      name,
      description: desc,
      assembly_presets: assyMap,
      symmetry: $("core_symmetry") ? $("core_symmetry").value : "full",
      default_fidelity: $("core_fidelity") && $("core_fidelity").value !== "zooming" ? $("core_fidelity").value : "lumped_1ch",
      boundary_mode: $("core_boundary_mode") ? $("core_boundary_mode").value : "shared",
      n_z: parseInt($("n_z") ? $("n_z").value : 12, 10) || 12,
      coolant_override: {
        coolant_type: ($("core_fluid_coolant") && $("core_fluid_coolant").value) || "light_water",
        source: $("fluid_source") ? $("fluid_source").value : "auto",
      },
      pressure_out_pa: (parseFloat($("pressure_mpa") ? $("pressure_mpa").value : 15.5) || 15.5) * 1e6,
      t_inlet_k: (parseFloat($("t_inlet_c") ? $("t_inlet_c").value : 292.0) || 292.0) + 273.15,
      total_power_w: (parseFloat($("core_total_power_mw") ? $("core_total_power_mw").value : 150.0) || 150.0) * 1e6,
      total_mass_flow_kg_s: parseFloat($("core_total_flow_kg_s") ? $("core_total_flow_kg_s").value : 750.0) || 750.0,
      thermal_bc: {
        mode: $("core_thermal_bc_mode") ? $("core_thermal_bc_mode").value : "adiabatic",
        loss_model: $("core_heat_loss_model") ? $("core_heat_loss_model").value : "convective",
        u_ext_w_m2k: _optFloat("core_u_ext") ?? 250.0,
        t_amb_k: (_optFloat("core_t_amb_c") ?? 50.0) + 273.15,
        q_flux_w_m2: _optFloat("core_q_flux") ?? 5000.0,
        loss_fraction: _optFloat("core_loss_fraction") ?? 0.02,
      },
      inlet_flow: {
        mode: $("core_inlet_flow_mode") ? $("core_inlet_flow_mode").value : "uniform",
        center_deviation_pct: _optFloat("core_flow_dev_pct") ?? 0.0,
        center_deviation_shape: $("core_flow_dev_shape") ? $("core_flow_dev_shape").value : "linear",
        imported_text: $("core_flow_imported_text") ? $("core_flow_imported_text").value : null,
      },
      radial_profile: $("core_radial_profile") ? $("core_radial_profile").value : "cosine",
      axial_profile: $("axial_profile") ? $("axial_profile").value : "sine",
      axial_sine_shift: _optFloat("axial_sine_shift") ?? 0.0,
      axial_poly_coeffs: ($("axial_profile") && $("axial_profile").value === "polynomial")
        ? [0, 1, 2, 3, 4].map((k) => _optFloat(`axial_poly_c${k}`) ?? 0.0)
        : null,
      axial_poly_coord: $("axial_poly_coord") ? $("axial_poly_coord").value : "normalized",
    };
    try {
      const resp = await fetch("/api/presets/save", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ category: "full_cores", name, data: presetData }),
      });
      const res = await resp.json();
      if (!resp.ok || !res.ok) {
        showToast(res.error || "Failed to save Full Core Preset.", "err");
        return;
      }
      appState.workflowPresets.full_cores = res.presets || [];
      appState.workflow.activeCoreName = name;
      appState.workflow.activeCorePreset = name;
      appState.workflow.workedTabs.core = true;
      appState.workflow.lastWorkedTab = "core";
      populateWorkflowPresetDropdowns();
      if ($("core-preset-sel")) $("core-preset-sel").value = name;
      if ($("core-active-preset-badge")) $("core-active-preset-badge").textContent = name;
      if ($("core-save-preset-box")) $("core-save-preset-box").classList.add("hidden");
      showToast(`Saved Full Core Preset '${name}'.`, "ok");
      logGuiClientEvent("preset_save", `Saved full core preset '${name}'`);
    } catch (err) {
      showToast(`Save failed: ${err.message}`, "err");
    }
  }

  async function saveCouplingPresetFromUi() {
    const name = ($("cp-preset-save-name") && $("cp-preset-save-name").value.trim()) || "";
    if (!name) {
      showToast("Enter a name for the Coupling Preset.", "err");
      return;
    }
    const fuelCheck = validateCpFuelZones();
    if (!fuelCheck.valid) {
      showToast(fuelCheck.message, "err");
      return;
    }
    const tsList = String($("omc_dep_timesteps") ? $("omc_dep_timesteps").value : "")
      .split(/[,\s;]+/)
      .map((s) => Number(s.trim()))
      .filter((v) => Number.isFinite(v) && v > 0);
    const presetData = {
      preset_type: "coupling",
      name,
      description: `Coupling preset (${$("cp_engine") ? $("cp_engine").value : "openmc"})`,
      engine: $("cp_engine") ? $("cp_engine").value : "openmc",
      cross_sections: ($("omc_cross_sections") && $("omc_cross_sections").value.trim()) || null,
      mapping_strategy: $("cp_mapping_strategy") ? $("cp_mapping_strategy").value : "one_to_one",
      fuel_materials: (appState.workflow.cpFuelZones || []).map((z) => ({
        name: String(z.name || "UO2"),
        enrichment_wt: Number(z.enrichment_wt) || 3.1,
        components: (z.components || []).map((c) => ({
          material: String(c.material || "UO2"),
          fraction: Number(((Number(c.fraction_pct) || 0.0) / 100.0).toFixed(6)),
          unit: "wt_frac",
        })),
      })),
      transport: {
        inactive_batches: parseInt($("omc_inactive") ? $("omc_inactive").value : 25, 10) || 25,
        total_batches: parseInt($("omc_batches") ? $("omc_batches").value : 100, 10) || 100,
        particles_per_batch: parseInt($("omc_particles") ? $("omc_particles").value : 10000, 10) || 10000,
      },
      depletion: {
        enabled: Boolean($("omc_dep_enabled") && $("omc_dep_enabled").checked),
        chain_file: ($("omc_dep_chain_file") && $("omc_dep_chain_file").value.trim()) || null,
        timesteps: tsList,
        timestep_units: $("omc_dep_units") ? $("omc_dep_units").value : "MWd/kg",
        normalization_mode: $("omc_dep_norm") ? $("omc_dep_norm").value : "fission-q",
        integrator: $("omc_dep_integrator") ? $("omc_dep_integrator").value : "predictor",
        th_coupling: $("omc_dep_th_coupling") ? $("omc_dep_th_coupling").value : "per_step",
        burnup_k_degradation: Boolean(!$("omc_dep_bu_k") || $("omc_dep_bu_k").checked),
      },
      relaxation_scheme: $("omc_relax_scheme") ? $("omc_relax_scheme").value : "aitken",
      relaxation_omega: parseFloat($("omc_relax_omega") ? $("omc_relax_omega").value : 0.5) || 0.5,
      max_iterations: parseInt($("omc_max_iter") ? $("omc_max_iter").value : 20, 10) || 20,
      serpent: {
        ifc_type: parseInt($("serp_ifc_type") ? $("serp_ifc_type").value : 7, 10) || 7,
        material_name: ($("serp_material_name") && $("serp_material_name").value.trim()) || "water",
        ifc_file: ($("serp_ifc_file") && $("serp_ifc_file").value.trim()) || "serpent_th.ifc",
        power_file: ($("serp_power_file") && $("serp_power_file").value.trim()) || "serpent_power.out",
        res_file: ($("serp_res_file") && $("serp_res_file").value.trim()) || "serpent_res.m",
      },
    };
    try {
      const resp = await fetch("/api/presets/save", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ category: "couplings", name, data: presetData }),
      });
      const res = await resp.json();
      if (!resp.ok || !res.ok) {
        showToast(res.error || "Failed to save Coupling Preset.", "err");
        return;
      }
      appState.workflowPresets.couplings = res.presets || [];
      appState.workflow.activeCouplingName = name;
      appState.workflow.activeCouplingPreset = name;
      appState.workflow.workedTabs.coupling = true;
      appState.workflow.lastWorkedTab = "coupling";
      populateWorkflowPresetDropdowns();
      if ($("cp-preset-sel")) $("cp-preset-sel").value = name;
      showToast(`Saved Coupling Preset '${name}'.`, "ok");
      logGuiClientEvent("preset_save", `Saved coupling preset '${name}'`);
    } catch (err) {
      showToast(`Save failed: ${err.message}`, "err");
    }
  }

  function _populateHandoffPicker(categories) {
    const sel = $("handoff-preset-select");
    if (!sel) return;
    sel.innerHTML = "";
    const labels = { assemblies: "Assembly Presets", full_cores: "Full Core Presets", couplings: "Coupling Presets" };
    for (const cat of categories) {
      const items = (appState.workflowPresets && appState.workflowPresets[cat]) || [];
      if (!items.length) continue;
      const og = document.createElement("optgroup");
      og.label = labels[cat] || cat;
      for (const p of items) {
        const opt = document.createElement("option");
        opt.value = `${cat}::${p.name}`;
        opt.textContent = p.name;
        og.appendChild(opt);
      }
      sel.appendChild(og);
    }
  }

  function updateWorkflowHandoffBanner(masterMode) {
    const banner = $("workflow-handoff-banner");
    const titleEl = $("handoff-banner-title");
    const msgEl = $("handoff-banner-msg");
    const picker = $("handoff-preset-picker");
    if (!banner || !titleEl || !msgEl || !picker) return;

    const wf = appState.workflow;
    if (masterMode === "subchannel" || masterMode === "grids") {
      banner.classList.add("hidden");
      return;
    }

    banner.classList.remove("hidden", "handoff-ok", "handoff-prompt");

    if (masterMode === "core") {
      if (wf.workedTabs.subchannel) {
        const aName = wf.activeAssemblyName || ($("case_name") && $("case_name").value.trim()) || "Active Assembly";
        banner.classList.add("handoff-ok");
        titleEl.textContent = "Assembly Handoff Active";
        msgEl.textContent = `Fuel assembly '${aName}' loaded from Assembly tab and ready for Full Reactor setup.`;
        picker.classList.add("hidden");
        logGuiClientEvent("handoff", `Assembly '${aName}' handed off to Full Reactor`);
      } else if (wf.workedTabs.core) {
        const cName = wf.activeCoreName || ($("case_name") && $("case_name").value.trim()) || "Active Core";
        banner.classList.add("handoff-ok");
        titleEl.textContent = "Full Reactor Active";
        msgEl.textContent = `Full Reactor configuration '${cName}' is loaded and ready.`;
        picker.classList.add("hidden");
      } else {
        banner.classList.add("handoff-prompt");
        titleEl.textContent = "Load Assembly Preset(s)";
        msgEl.textContent = "You opened Full Reactor directly. Load one or more saved Assembly Presets to begin:";
        _populateHandoffPicker(["assemblies", "full_cores"]);
        picker.classList.remove("hidden");
      }
      return;
    }

    if (masterMode === "coupling") {
      if (wf.workedTabs.core && (wf.lastWorkedTab === "core" || appState.caseMode === "core")) {
        const cName = wf.activeCoreName || ($("case_name") && $("case_name").value.trim()) || "Active Core";
        banner.classList.add("handoff-ok");
        titleEl.textContent = "Full Reactor Handoff Active";
        msgEl.textContent = `Full Reactor setup '${cName}' loaded from Full Reactor tab and ready for Coupling setup.`;
        picker.classList.add("hidden");
        logGuiClientEvent("handoff", `Full Reactor '${cName}' handed off to Coupling`);
      } else if (wf.workedTabs.subchannel) {
        const aName = wf.activeAssemblyName || ($("case_name") && $("case_name").value.trim()) || "Active Assembly";
        banner.classList.add("handoff-ok");
        titleEl.textContent = "Assembly Handoff Active";
        msgEl.textContent = `Fuel assembly '${aName}' loaded from Assembly tab and ready for Coupling setup.`;
        picker.classList.add("hidden");
        logGuiClientEvent("handoff", `Assembly '${aName}' handed off to Coupling`);
      } else {
        banner.classList.add("handoff-prompt");
        titleEl.textContent = "Select Base Configuration";
        msgEl.textContent = "You jumped directly to Coupling. Load an Assembly Preset or Full Core Preset first:";
        _populateHandoffPicker(["assemblies", "full_cores"]);
        picker.classList.remove("hidden");
      }
      return;
    }

    if (masterMode === "dakota") {
      const src = wf.lastWorkedTab;
      if (src === "coupling" || (wf.workedTabs.coupling && !src)) {
        const n = wf.activeCouplingName || ($("case_name") && $("case_name").value.trim()) || "Coupled Run";
        banner.classList.add("handoff-ok");
        titleEl.textContent = "Coupling Handoff Active";
        msgEl.textContent = `Coupled setup '${n}' loaded from Coupling tab for Dakota UQ / optimization.`;
        picker.classList.add("hidden");
        logGuiClientEvent("handoff", `Coupling '${n}' handed off to Dakota`);
      } else if (src === "core" || (wf.workedTabs.core && !src)) {
        const n = wf.activeCoreName || ($("case_name") && $("case_name").value.trim()) || "Full Core";
        banner.classList.add("handoff-ok");
        titleEl.textContent = "Full Reactor Handoff Active";
        msgEl.textContent = `Full Reactor setup '${n}' loaded from Full Reactor tab for Dakota UQ / optimization.`;
        picker.classList.add("hidden");
        logGuiClientEvent("handoff", `Full Reactor '${n}' handed off to Dakota`);
      } else if (src === "subchannel" || wf.workedTabs.subchannel) {
        const n = wf.activeAssemblyName || ($("case_name") && $("case_name").value.trim()) || "Fuel Assembly";
        banner.classList.add("handoff-ok");
        titleEl.textContent = "Assembly Handoff Active";
        msgEl.textContent = `Fuel assembly '${n}' loaded from Assembly tab for Dakota UQ / optimization.`;
        picker.classList.add("hidden");
        logGuiClientEvent("handoff", `Assembly '${n}' handed off to Dakota`);
      } else {
        banner.classList.add("handoff-prompt");
        titleEl.textContent = "Load Reference Preset";
        msgEl.textContent = "No prior tab is active. Load an Assembly, Full Core, or Coupling Preset before configuring Dakota:";
        _populateHandoffPicker(["assemblies", "full_cores", "couplings"]);
        picker.classList.remove("hidden");
      }
    }
  }

  function updateCouplingEngineUI() {
    const engine = $("cp_engine") ? $("cp_engine").value : "openmc";
    const serpCard = $("cp-serpent-card");
    if (serpCard) serpCard.classList.toggle("hidden", engine !== "serpent");
    if ($("omc_coupling_mode") && $("omc_coupling_mode").value !== "none") {
      $("omc_coupling_mode").value = engine === "serpent" ? "serpent" : "openmc";
    }
  }

  function updateOmcActiveBatchesBadge() {
    const badge = $("omc_active_batches_badge");
    if (!badge) return;
    const total = parseInt($("omc_batches") ? $("omc_batches").value : 100, 10) || 0;
    const inact = parseInt($("omc_inactive") ? $("omc_inactive").value : 25, 10) || 0;
    const act = total - inact;
    if (act <= 0) {
      badge.textContent = `Invalid (${act} active — increase total batches)`;
      badge.style.color = "#b91c1c";
    } else {
      badge.textContent = `${act} active batches (${total} total − ${inact} inactive)`;
      badge.style.color = "";
    }
  }

  function validateCpFuelZones() {
    const zones = appState.workflow.cpFuelZones || [];
    const el = $("cp-fuel-zones-validation");
    const errs = [];
    for (const z of zones) {
      const sum = (z.components || []).reduce((acc, c) => acc + (Number(c.fraction_pct) || 0), 0);
      if (Math.abs(sum - 100.0) > 0.05) {
        errs.push(`Zone '${z.name || "unnamed"}' sums to ${sum.toFixed(2)}% (must equal 100.0%).`);
      }
    }
    const valid = errs.length === 0;
    appState.workflow.cpFuelValid = valid;
    appState.workflow.cpFuelError = errs.join(" ");
    if (el) {
      el.classList.remove("hidden", "compat-ok", "compat-err");
      if (valid) {
        el.classList.add("compat-ok");
        el.textContent = `✓ All ${zones.length} fuel material zone(s) sum to 100.0%.`;
      } else {
        el.classList.add("compat-err");
        el.textContent = `✗ ${errs.join(" ")}`;
      }
    }
    return { valid, message: errs.join(" ") };
  }

  function renderCpFuelZones() {
    const list = $("cp-fuel-zones-list");
    if (!list) return;
    const zones = appState.workflow.cpFuelZones || [];
    list.innerHTML = "";
    zones.forEach((zone, zIdx) => {
      const card = document.createElement("div");
      card.className = "cp-fuel-zone-card";
      const sumPct = (zone.components || []).reduce((acc, c) => acc + (Number(c.fraction_pct) || 0), 0);
      const sumOk = Math.abs(sumPct - 100.0) <= 0.05;
      card.innerHTML = `
        <div class="cp-fuel-zone-head">
          <input type="text" class="fz-name" value="${escapeHtmlText(zone.name)}" placeholder="Zone name" />
          <label style="font-size:11px;display:inline-flex;align-items:center;gap:4px;">U-235 wt%:
            <input type="number" class="fz-enr" min="0" max="20" step="any" value="${Number(zone.enrichment_wt ?? 3.1)}" style="width:66px;" />
          </label>
          <span class="mono-badge" style="color:${sumOk ? "#166534" : "#b91c1c"};">Σ = ${sumPct.toFixed(1)}%</span>
          <button type="button" class="btn-mini fz-add-comp">+ Component</button>
          <button type="button" class="btn-mini fz-rm-zone" ${zones.length <= 1 ? "disabled" : ""}>×</button>
        </div>
        <div class="fz-comps"></div>
      `;
      card.querySelector(".fz-name").addEventListener("change", (ev) => {
        zone.name = ev.target.value.trim() || `Zone_${zIdx + 1}`;
        appState.hasOpenmcConfig = true;
        schedulePatchFromSidebar();
      });
      card.querySelector(".fz-enr").addEventListener("change", (ev) => {
        zone.enrichment_wt = parseFloat(ev.target.value) || 0.0;
        appState.hasOpenmcConfig = true;
        schedulePatchFromSidebar();
      });
      card.querySelector(".fz-add-comp").addEventListener("click", () => {
        zone.components.push({ material: "Gd2O3", fraction_pct: 5.0 });
        renderCpFuelZones();
        appState.hasOpenmcConfig = true;
        schedulePatchFromSidebar();
      });
      card.querySelector(".fz-rm-zone").addEventListener("click", () => {
        if (zones.length <= 1) return;
        zones.splice(zIdx, 1);
        renderCpFuelZones();
        appState.hasOpenmcConfig = true;
        schedulePatchFromSidebar();
      });
      const compsWrap = card.querySelector(".fz-comps");
      (zone.components || []).forEach((comp, cIdx) => {
        const row = document.createElement("div");
        row.className = "cp-fuel-comp-row";
        row.innerHTML = `
          <input type="text" class="fc-mat" value="${escapeHtmlText(comp.material)}" placeholder="Material (e.g., UO2, Gd2O3, PuO2)" />
          <input type="number" class="fc-frac" min="0" max="100" step="any" value="${Number(comp.fraction_pct ?? 0)}" title="Weight/Volume percentage [%]" />
          <span style="font-size:11px;color:#475569;">%</span>
          <button type="button" class="btn-mini fc-rm" ${zone.components.length <= 1 ? "disabled" : ""}>×</button>
        `;
        row.querySelector(".fc-mat").addEventListener("change", (ev) => {
          comp.material = ev.target.value.trim() || "UO2";
          appState.hasOpenmcConfig = true;
          schedulePatchFromSidebar();
        });
        row.querySelector(".fc-frac").addEventListener("input", (ev) => {
          comp.fraction_pct = parseFloat(ev.target.value) || 0.0;
          validateCpFuelZones();
          const newSum = zone.components.reduce((acc, c) => acc + (Number(c.fraction_pct) || 0), 0);
          const badge = card.querySelector(".mono-badge");
          if (badge) {
            badge.textContent = `Σ = ${newSum.toFixed(1)}%`;
            badge.style.color = Math.abs(newSum - 100.0) <= 0.05 ? "#166534" : "#b91c1c";
          }
          appState.hasOpenmcConfig = true;
          schedulePatchFromSidebar();
        });
        row.querySelector(".fc-rm").addEventListener("click", () => {
          if (zone.components.length <= 1) return;
          zone.components.splice(cIdx, 1);
          renderCpFuelZones();
          appState.hasOpenmcConfig = true;
          schedulePatchFromSidebar();
        });
        compsWrap.appendChild(row);
      });
      list.appendChild(card);
    });
    validateCpFuelZones();
  }

  function initWorkflowRefactorUI() {
    // Global uncaught UI error logging to logs/pysubchannel_gui.log
    window.addEventListener("error", (ev) => {
      logGuiClientEvent("ui_exception", ev.message || "Uncaught UI error", {
        filename: ev.filename || "",
        lineno: ev.lineno || 0,
      });
    });
    window.addEventListener("unhandledrejection", (ev) => {
      const msg = ev.reason ? String(ev.reason.message || ev.reason) : "Unhandled promise rejection";
      logGuiClientEvent("ui_exception", msg);
    });

    // Assembly Preset Bar
    if ($("btn-assy-load-preset")) {
      $("btn-assy-load-preset").addEventListener("click", () => {
        const name = $("assy-preset-sel") ? $("assy-preset-sel").value : "";
        if (name) loadWorkflowPresetIntoUi("assemblies", name);
      });
    }
    if ($("btn-assy-save-toggle")) {
      $("btn-assy-save-toggle").addEventListener("click", () => {
        const box = $("assy-save-preset-box");
        if (box) box.classList.toggle("hidden");
      });
    }
    if ($("btn-assy-save-cancel")) {
      $("btn-assy-save-cancel").addEventListener("click", () => {
        if ($("assy-save-preset-box")) $("assy-save-preset-box").classList.add("hidden");
      });
    }
    if ($("btn-assy-save-confirm")) {
      $("btn-assy-save-confirm").addEventListener("click", saveAssemblyPresetFromUi);
    }

    // Bundle Size Selector <-> n_rods two-way sync
    if ($("bundle_size_preset")) {
      $("bundle_size_preset").addEventListener("change", () => {
        const v = $("bundle_size_preset").value;
        if (v !== "custom" && $("n_rods")) {
          $("n_rods").value = v;
          handleNRodsChange();
          schedulePatchFromSidebar();
        }
      });
    }
    [
      "n_rods", "pitch_mm", "wall_distance_mm", "height_m",
      "bundle_lower_nozzle_k", "bundle_lower_nozzle_length_mm", "bundle_lower_nozzle_blockage", "bundle_lower_nozzle_geometry_type",
      "bundle_upper_nozzle_k", "bundle_upper_nozzle_length_mm", "bundle_upper_nozzle_blockage", "bundle_upper_nozzle_geometry_type",
    ].forEach((id) => {
      const el = $(id);
      if (el) {
        el.addEventListener("change", () => {
          updateBundleEnvelopeSummary();
          schedulePatchFromSidebar();
        });
      }
    });

    // Assembly Coolant
    if ($("fluid_coolant")) {
      $("fluid_coolant").addEventListener("change", () => {
        const cid = $("fluid_coolant").value || "light_water";
        appState.workflow.activeAssemblyCoolant = cid;
        _enforceSinglePhaseIfNeeded(cid);
        updateCoreCoolantOverrideUI();
        schedulePatchFromSidebar();
      });
    }

    // Full Reactor Presets & Multi-Assembly
    if ($("btn-core-load-preset")) {
      $("btn-core-load-preset").addEventListener("click", () => {
        const name = $("core-preset-sel") ? $("core-preset-sel").value : "";
        if (name) loadWorkflowPresetIntoUi("full_cores", name);
      });
    }
    if ($("btn-core-save-toggle")) {
      $("btn-core-save-toggle").addEventListener("click", () => {
        const box = $("core-save-preset-box");
        if (box) box.classList.toggle("hidden");
      });
    }
    if ($("btn-core-save-cancel")) {
      $("btn-core-save-cancel").addEventListener("click", () => {
        if ($("core-save-preset-box")) $("core-save-preset-box").classList.add("hidden");
      });
    }
    if ($("btn-core-save-confirm")) {
      $("btn-core-save-confirm").addEventListener("click", saveCorePresetFromUi);
    }
    if ($("btn-core-add-assy-preset")) {
      $("btn-core-add-assy-preset").addEventListener("click", () => {
        const presets = (appState.workflowPresets && appState.workflowPresets.assemblies) || [];
        const defName = presets.length ? presets[0].name : "pwr_3x3_standard";
        const idx = appState.workflow.coreMultiAssemblies.length + 1;
        appState.workflow.coreMultiAssemblies.push({ slot: `Type_${idx}`, preset: defName });
        renderCoreMultiAssemblyList();
        validateCoreMultiAssemblies();
      });
    }
    if ($("btn-core-validate-compat")) {
      $("btn-core-validate-compat").addEventListener("click", validateCoreMultiAssemblies);
    }

    // Full Reactor Coolant Override, Thermal BC & Inlet Flow
    if ($("core_fluid_coolant")) {
      $("core_fluid_coolant").addEventListener("change", () => {
        const cid = $("core_fluid_coolant").value || "light_water";
        _enforceSinglePhaseIfNeeded(cid);
        updateCoreCoolantOverrideUI();
        schedulePatchFromSidebar();
      });
    }
    if ($("core_thermal_bc_mode")) {
      $("core_thermal_bc_mode").addEventListener("change", () => {
        updateCoreThermalBcUI();
        schedulePatchFromSidebar();
      });
    }
    if ($("core_heat_loss_model")) {
      $("core_heat_loss_model").addEventListener("change", () => {
        updateCoreThermalBcUI();
        schedulePatchFromSidebar();
      });
    }
    if ($("core_inlet_flow_mode")) {
      $("core_inlet_flow_mode").addEventListener("change", () => {
        updateCoreInletFlowUI();
        schedulePatchFromSidebar();
      });
    }
    if ($("btn-core-preview-flow")) {
      $("btn-core-preview-flow").addEventListener("click", () => previewCoreInletFlow("center_deviation"));
    }
    if ($("btn-core-preview-imported-flow")) {
      $("btn-core-preview-imported-flow").addEventListener("click", () => previewCoreInletFlow("imported"));
    }
    if ($("core_flow_file_input")) {
      $("core_flow_file_input").addEventListener("change", async (ev) => {
        const f = ev.target.files && ev.target.files[0];
        if (!f) return;
        const txt = await f.text();
        if ($("core_flow_imported_text")) $("core_flow_imported_text").value = txt;
        schedulePatchFromSidebar();
        previewCoreInletFlow("imported");
      });
    }

    // Handoff Banner Inline Preset Picker
    if ($("handoff-preset-load-btn")) {
      $("handoff-preset-load-btn").addEventListener("click", () => {
        const raw = $("handoff-preset-select") ? $("handoff-preset-select").value : "";
        if (!raw || !raw.includes("::")) return;
        const [cat, name] = raw.split("::");
        loadWorkflowPresetIntoUi(cat, name);
      });
    }

    // Coupling Presets, Engine Selector, Active Batches & Multi-Material Fuel Zones
    if ($("btn-cp-load-preset")) {
      $("btn-cp-load-preset").addEventListener("click", () => {
        const name = $("cp-preset-sel") ? $("cp-preset-sel").value : "";
        if (name) loadWorkflowPresetIntoUi("couplings", name);
      });
    }
    if ($("btn-cp-save-preset")) {
      $("btn-cp-save-preset").addEventListener("click", saveCouplingPresetFromUi);
    }
    if ($("cp_engine")) {
      $("cp_engine").addEventListener("change", () => {
        appState.hasOpenmcConfig = true;
        updateCouplingEngineUI();
        schedulePatchFromSidebar();
      });
    }
    if ($("cp_mapping_strategy")) {
      $("cp_mapping_strategy").addEventListener("change", () => {
        appState.hasOpenmcConfig = true;
        schedulePatchFromSidebar();
      });
    }
    ["serp_ifc_type", "serp_material_name", "serp_ifc_file", "serp_power_file", "serp_res_file"].forEach((id) => {
      const el = $(id);
      if (el) {
        el.addEventListener("change", () => {
          appState.hasOpenmcConfig = true;
          schedulePatchFromSidebar();
        });
      }
    });
    ["omc_batches", "omc_inactive"].forEach((id) => {
      const el = $(id);
      if (el) el.addEventListener("input", updateOmcActiveBatchesBadge);
    });
    if ($("btn-cp-add-fuel-zone")) {
      $("btn-cp-add-fuel-zone").addEventListener("click", () => {
        const idx = appState.workflow.cpFuelZones.length + 1;
        appState.workflow.cpFuelZones.push({
          name: `Fuel_Zone_${idx}`,
          enrichment_wt: 2.6,
          components: [
            { material: "UO2", fraction_pct: 95.0 },
            { material: "Gd2O3", fraction_pct: 5.0 },
          ],
        });
        renderCpFuelZones();
        appState.hasOpenmcConfig = true;
        schedulePatchFromSidebar();
      });
    }

    updateBundleEnvelopeSummary();
    updateCoreThermalBcUI();
    updateCoreInletFlowUI();
    updateAxialProfileControls();
    updateOmcActiveBatchesBadge();
    renderCpFuelZones();

    // Axial profile controls (Shifted Sine + 4th-order Polynomial)
    if ($("axial_profile")) {
      $("axial_profile").addEventListener("change", () => {
        updateAxialProfileControls();
        schedulePatchFromSidebar();
      });
    }
    if ($("axial_sine_shift_slider")) {
      $("axial_sine_shift_slider").addEventListener("input", () => {
        if ($("axial_sine_shift")) $("axial_sine_shift").value = $("axial_sine_shift_slider").value;
        updateAxialProfileControls();
        schedulePatchFromSidebar();
      });
    }
    if ($("axial_sine_shift")) {
      $("axial_sine_shift").addEventListener("input", () => {
        const v = parseFloat($("axial_sine_shift").value);
        if (Number.isFinite(v) && $("axial_sine_shift_slider")) {
          $("axial_sine_shift_slider").value = String(Math.max(-0.45, Math.min(0.45, v)));
        }
        updateAxialProfileControls();
        schedulePatchFromSidebar();
      });
    }
    ["axial_poly_coord", "axial_poly_c0", "axial_poly_c1", "axial_poly_c2", "axial_poly_c3", "axial_poly_c4", "height_m"].forEach((id) => {
      const el = $(id);
      if (el) {
        el.addEventListener("input", () => {
          updateAxialProfileControls();
          schedulePatchFromSidebar();
        });
      }
    });

    // Full Reactor Assembly Drill-Down quick-jump buttons & context bar
    if ($("btn-core-open-map2d")) $("btn-core-open-map2d").addEventListener("click", () => setActiveView("map2d"));
    if ($("btn-core-open-axial")) $("btn-core-open-axial").addEventListener("click", () => setActiveView("axial"));
    if ($("btn-core-open-radial")) $("btn-core-open-radial").addEventListener("click", () => setActiveView("radial"));
    if ($("btn-core-open-data")) {
      $("btn-core-open-data").addEventListener("click", () => {
        appState.coreDataTableScope = "assembly";
        if (appState.result) populateDataView(appState.result);
        setActiveView("data");
      });
    }
    if ($("btn-back-core-2d")) $("btn-back-core-2d").addEventListener("click", () => setActiveView("core"));
    document.querySelectorAll("[data-core-jump]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const tgt = btn.dataset.coreJump;
        if (tgt === "data") {
          appState.coreDataTableScope = "assembly";
          if (appState.result) populateDataView(appState.result);
        }
        if (tgt) setActiveView(tgt);
      });
    });
    if ($("core-drill-assy-select")) {
      $("core-drill-assy-select").addEventListener("change", () => {
        const raw = $("core-drill-assy-select").value;
        if (!raw || !raw.includes(",")) return;
        const [ayS, axS] = raw.split(",");
        selectCoreAssemblyAndLoad(parseInt(ayS, 10), parseInt(axS, 10));
      });
    }
    if ($("data-scope-core-btn")) {
      $("data-scope-core-btn").addEventListener("click", () => {
        appState.coreDataTableScope = "core";
        if (appState.result) populateDataView(appState.result);
      });
    }
    if ($("data-scope-assy-btn")) {
      $("data-scope-assy-btn").addEventListener("click", () => {
        appState.coreDataTableScope = "assembly";
        if (appState.result) populateDataView(appState.result);
      });
    }

    // Reset buttons next to presets (Assembly, Full Reactor, Coupling)
    if ($("btn-assy-reset")) {
      $("btn-assy-reset").addEventListener("click", resetAssemblySetup);
    }
    if ($("btn-core-reset")) {
      $("btn-core-reset").addEventListener("click", resetCoreSetup);
    }
    if ($("btn-cp-reset")) {
      $("btn-cp-reset").addEventListener("click", resetCouplingSetup);
    }

    // Top-bar Exit button & clean shutdown modal
    if ($("btn-exit-app")) {
      $("btn-exit-app").addEventListener("click", openExitModal);
    }
    if ($("btn-exit-cancel")) {
      $("btn-exit-cancel").addEventListener("click", () => {
        if ($("exit-modal")) $("exit-modal").classList.add("hidden");
      });
    }
    if ($("btn-exit-discard")) {
      $("btn-exit-discard").addEventListener("click", () => performCleanShutdown());
    }
    if ($("btn-exit-save")) {
      $("btn-exit-save").addEventListener("click", async () => {
        if ($("exit-modal")) $("exit-modal").classList.add("hidden");
        const hasCase = Boolean(appState.yamlText && appState.yamlText.trim());
        if (hasCase) {
          const saved = await saveActiveCase();
          if (!saved) return; // user cancelled Save As or save failed — keep app open
        }
        await performCleanShutdown();
      });
    }
  }

  async function resetAssemblySetup() {
    if (!window.confirm("Reset the Assembly setup to a clean blank start?")) return;
    appState.isDirty = false; // confirmed by user above
    await createNewCase("blank");
    logGuiClientEvent("reset", "Reset Assembly setup to clean blank start");
  }

  async function resetCoreSetup() {
    if (!window.confirm("Reset the Full Reactor setup to clean defaults?")) return;
    const wf = appState.workflow;
    wf.activeCoreName = null;
    wf.activeCorePreset = null;
    wf.coreMultiAssemblies = [];
    wf.coreCompatValid = true;
    wf.coreCompatError = "";
    wf.workedTabs.core = false;
    if ($("core-preset-sel")) $("core-preset-sel").value = "";
    if ($("core-active-preset-badge")) $("core-active-preset-badge").textContent = "Core Setup";
    if ($("core-compat-status")) $("core-compat-status").classList.add("hidden");
    if ($("core-flow-preview-box")) $("core-flow-preview-box").classList.add("hidden");
    if ($("core-flow-imported-preview")) $("core-flow-imported-preview").classList.add("hidden");
    if ($("core_fluid_coolant")) $("core_fluid_coolant").value = "light_water";
    if ($("core_thermal_bc_mode")) $("core_thermal_bc_mode").value = "adiabatic";
    if ($("core_inlet_flow_mode")) $("core_inlet_flow_mode").value = "uniform";
    if ($("core_flow_dev_pct")) $("core_flow_dev_pct").value = "0";
    if ($("core_flow_imported_text")) $("core_flow_imported_text").value = "";
    appState.isDirty = false;
    await createNewCase("core");
    appState.workflow.workedTabs.core = false;
    renderCoreMultiAssemblyList();
    updateCoreCoolantOverrideUI();
    updateCoreThermalBcUI();
    updateCoreInletFlowUI();
    updateWorkflowHandoffBanner("core");
    showToast("Full Reactor setup reset to clean defaults.", "ok");
    logGuiClientEvent("reset", "Reset Full Reactor setup to clean defaults");
  }

  function resetCouplingSetup() {
    if (!window.confirm("Reset the Coupling setup (OpenMC / Serpent 2) to clean defaults?")) return;
    const wf = appState.workflow;
    wf.activeCouplingName = null;
    wf.activeCouplingPreset = null;
    wf.workedTabs.coupling = false;
    wf.cpFuelZones = [{ name: "UO2_Standard", enrichment_wt: 3.1, components: [{ material: "UO2", fraction_pct: 100.0 }] }];
    appState.hasOpenmcConfig = false;
    appState.omcPinEnrichmentMatrix = null;
    appState.omcCoreEnrichmentMatrix = null;
    if ($("cp-preset-sel")) $("cp-preset-sel").value = "";
    if ($("cp-preset-save-name")) $("cp-preset-save-name").value = "";
    if ($("cp_engine")) $("cp_engine").value = "openmc";
    if ($("omc_coupling_mode")) $("omc_coupling_mode").value = "none";
    if ($("cp_mapping_strategy")) $("cp_mapping_strategy").value = "one_to_one";
    if ($("omc_cross_sections")) $("omc_cross_sections").value = "";
    if ($("omc_batches")) $("omc_batches").value = "100";
    if ($("omc_inactive")) $("omc_inactive").value = "25";
    if ($("omc_particles")) $("omc_particles").value = "10000";
    if ($("omc_dep_enabled")) $("omc_dep_enabled").checked = false;
    if ($("omc_dep_chain_file")) $("omc_dep_chain_file").value = "";
    if ($("omc_dep_timesteps")) $("omc_dep_timesteps").value = "";
    if ($("omc_dep_norm")) $("omc_dep_norm").value = "fission-q";
    if ($("omc_dep_boron_sched")) $("omc_dep_boron_sched").value = "";
    if ($("serp_ifc_file")) $("serp_ifc_file").value = "serpent_th.ifc";
    if ($("serp_power_file")) $("serp_power_file").value = "serpent_power.out";
    if ($("serp_res_file")) $("serp_res_file").value = "serpent_res.m";
    if ($("serp_material_name")) $("serp_material_name").value = "water";
    updateCouplingEngineUI();
    updateOmcActiveBatchesBadge();
    renderCpFuelZones();
    renderOmcPinEnrichmentGrid();
    updateOpenmcSidebarCard();
    updateWorkflowHandoffBanner("coupling");
    showToast("Coupling setup reset to clean defaults.", "ok");
    logGuiClientEvent("reset", "Reset Coupling setup to clean defaults");
  }

  function openExitModal() {
    const modal = $("exit-modal");
    if (!modal) {
      performCleanShutdown();
      return;
    }
    const msgEl = $("exit-modal-message");
    const jobsEl = $("exit-modal-jobs-note");
    const saveBtn = $("btn-exit-save");
    const hasCase = Boolean(appState.yamlText && appState.yamlText.trim());
    if (msgEl) {
      msgEl.textContent = appState.isDirty
        ? "You have unsaved changes in your active setup. Would you like to save before shutting down PySubchannel?"
        : (hasCase
            ? "Save your current case or exit PySubchannel cleanly now?"
            : "Exit PySubchannel and stop the local server cleanly?");
    }
    if (saveBtn) {
      saveBtn.classList.toggle("hidden", !hasCase);
    }
    const activeThings = [];
    if (appState.simRunning) activeThings.push("simulation");
    if (appState.omcJobId) activeThings.push("coupling workflow");
    if (appState.optJobId) activeThings.push("Dakota study");
    if (jobsEl) {
      if (activeThings.length) {
        jobsEl.textContent = `Active ${activeThings.join(", ")} will be cancelled and stopped safely on exit.`;
        jobsEl.classList.remove("hidden");
      } else {
        jobsEl.classList.add("hidden");
      }
    }
    modal.classList.remove("hidden");
  }

  async function performCleanShutdown() {
    if ($("exit-modal")) $("exit-modal").classList.add("hidden");
    try {
      stopAxialPlay();
      if (typeof closeSimStream === "function") closeSimStream();
      if (appState.omcEventSource) {
        try { appState.omcEventSource.close(); } catch { /* ignore */ }
        appState.omcEventSource = null;
      }
      if (appState.optEventSource) {
        try { appState.optEventSource.close(); } catch { /* ignore */ }
        appState.optEventSource = null;
      }
    } catch {
      // continue shutdown
    }
    try {
      await fetch("/api/app/shutdown", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({}),
      });
    } catch {
      // server may close connection immediately upon shutdown
    }
    if ($("shutdown-overlay")) $("shutdown-overlay").classList.remove("hidden");
    try { window.close(); } catch { /* browser may block script-closed tabs */ }
  }

  function updateAxialProfileControls() {
    const mode = $("axial_profile") ? $("axial_profile").value : "sine";
    if ($("axial-sine-shift-box")) $("axial-sine-shift-box").classList.toggle("hidden", mode !== "sine");
    if ($("axial-poly-box")) $("axial-poly-box").classList.toggle("hidden", mode !== "polynomial");

    const H = Math.max(0.1, parseFloat($("height_m") ? $("height_m").value : 3.66) || 3.66);
    const nPts = 48;
    const xis = Array.from({ length: nPts }, (_, i) => (i + 0.5) / nPts);
    let raw = xis.map(() => 1.0);
    let statusMsg = "Normalized to unit integral power along z.";
    let statusErr = false;

    if (mode === "sine") {
      const shRaw = parseFloat($("axial_sine_shift") ? $("axial_sine_shift").value : 0);
      const shift = Number.isFinite(shRaw) ? Math.max(-0.45, Math.min(0.45, shRaw)) : 0.0;
      const xiPeak = 0.5 + shift;
      const zPeakM = xiPeak * H;
      if ($("axial-sine-peak-badge")) {
        $("axial-sine-peak-badge").textContent = `Peak z/H = ${xiPeak.toFixed(3)} (${zPeakM.toFixed(2)} m)`;
      }
      if (Math.abs(shift) <= 1e-12) {
        raw = xis.map((xi) => Math.sin(Math.PI * xi));
      } else {
        const gamma = Math.log(0.5) / Math.log(xiPeak);
        raw = xis.map((xi) => Math.sin(Math.PI * Math.pow(xi, gamma)));
      }
    } else if (mode === "polynomial") {
      const coord = $("axial_poly_coord") ? $("axial_poly_coord").value : "normalized";
      const coeffs = [0, 1, 2, 3, 4].map((k) => {
        const v = parseFloat($(`axial_poly_c${k}`) ? $(`axial_poly_c${k}`).value : 0);
        return Number.isFinite(v) ? v : 0.0;
      });
      raw = xis.map((xi) => {
        const x = coord === "z_m" ? xi * H : xi;
        return coeffs[0] + x * (coeffs[1] + x * (coeffs[2] + x * (coeffs[3] + x * coeffs[4])));
      });
      const minV = Math.min(...raw);
      const meanRaw = raw.reduce((a, b) => a + b, 0) / nPts;
      if (minV < -1e-9) {
        statusErr = true;
        statusMsg = `Warning: polynomial dips negative (min=${minV.toFixed(3)}). Adjust c₀..c₄ so P(z) ≥ 0.`;
      } else if (meanRaw <= 1e-12) {
        statusErr = true;
        statusMsg = "Warning: integral power is zero. Enter positive coefficients.";
      } else {
        const maxNorm = Math.max(...raw) / meanRaw;
        statusMsg = `Valid ✓ · Axial peaking F_z = ${maxNorm.toFixed(3)} (normalized to mean 1.0).`;
      }
      if ($("axial-poly-status")) {
        $("axial-poly-status").textContent = statusMsg;
        $("axial-poly-status").style.color = statusErr ? "#b91c1c" : "";
      }
    }

    const previewEl = $("axial-shape-preview");
    if (previewEl) {
      const mean = raw.reduce((a, b) => a + Math.max(b, 0), 0) / nPts;
      const norm = mean > 1e-12 ? raw.map((v) => Math.max(v, 0) / mean) : xis.map(() => 1.0);
      const yMax = Math.max(1.25, ...norm) * 1.08;
      const W = 240;
      const Hp = 52;
      const padL = 8;
      const padR = 8;
      const padT = 6;
      const padB = 10;
      const sx = (xi) => padL + xi * (W - padL - padR);
      const sy = (val) => Hp - padB - (val / yMax) * (Hp - padT - padB);
      const pts = xis.map((xi, i) => `${sx(xi).toFixed(1)},${sy(norm[i]).toFixed(1)}`).join(" ");
      const avgY = sy(1.0).toFixed(1);
      const stroke = statusErr ? "#dc2626" : "#1d4ed8";
      const fill = statusErr ? "rgba(220,38,38,0.12)" : "rgba(29,78,216,0.12)";
      const areaPts = `${sx(0).toFixed(1)},${(Hp - padB).toFixed(1)} ${pts} ${sx(1).toFixed(1)},${(Hp - padB).toFixed(1)}`;
      previewEl.innerHTML =
        `<svg viewBox="0 0 ${W} ${Hp}" style="width:100%;height:100%;display:block;">` +
        `<line x1="${padL}" y1="${avgY}" x2="${W - padR}" y2="${avgY}" stroke="#94a3b8" stroke-dasharray="3,3" stroke-width="1"/>` +
        `<polygon points="${areaPts}" fill="${fill}"/>` +
        `<polyline points="${pts}" fill="none" stroke="${stroke}" stroke-width="2"/>` +
        `<text x="${padL}" y="${Hp - 1}" font-size="8.5" fill="#64748b">z=0</text>` +
        `<text x="${W / 2}" y="${Hp - 1}" text-anchor="middle" font-size="8.5" fill="#64748b">Normalized q'(z)/q'_avg</text>` +
        `<text x="${W - padR}" y="${Hp - 1}" text-anchor="end" font-size="8.5" fill="#64748b">z=H</text>` +
        `</svg>`;
    }
  }

  function updateCoreDrillContextBarVisibility() {
    const bar = $("core-drill-context-bar");
    if (!bar) return;
    const isCoreResult = Boolean(appState.result && appState.result.meta && appState.result.meta.mode === "core" && appState.result.core);
    const showViews = new Set(["map2d", "axial", "radial", "data"]);
    bar.classList.toggle("hidden", !(isCoreResult && showViews.has(appState.activeView)));
  }

  function syncCoreDrilldownPlotContext(opts = {}) {
    const res = appState.result;
    if (!res || !res.core) {
      updateCoreDrillContextBarVisibility();
      return;
    }
    const sel = $("core-drill-assy-select");
    const assemblies = res.core.assemblies || [];
    if (sel) {
      sel.innerHTML = assemblies
        .map((a) => {
          const val = `${a.ay},${a.ax}`;
          const hotTag = res.core.hot_assembly && res.core.hot_assembly[0] === a.ay && res.core.hot_assembly[1] === a.ax ? " ★ Hot" : "";
          return `<option value="${val}">(${a.ay}, ${a.ax}) · ${escapeHtmlText(a.assembly_type || "default")} [${a.fidelity}]${hotTag}</option>`;
        })
        .join("");
      if (appState.coreSelectedAssembly) {
        sel.value = `${appState.coreSelectedAssembly[0]},${appState.coreSelectedAssembly[1]}`;
      }
    }

    const dd = appState.coreDrilldown;
    const bv = dd && dd.bundle_view ? dd.bundle_view : null;
    const badge = $("core-drill-ctx-badge");
    if (badge && dd) {
      const fuelTag = bv && bv.fuel ? ` · ${bv.fuel.n_rods_tot} rod(s)` : " · No radial fuel";
      badge.textContent = `${dd.assembly_type || "default"} · ${dd.fidelity} · ${dd.ny}×${dd.nx} ch${fuelTag}`;
    }

    const hasRadial = Boolean(bv && bv.fuel);
    if ($("btn-core-open-radial")) $("btn-core-open-radial").disabled = !hasRadial;
    if ($("btn-ctx-radial")) $("btn-ctx-radial").disabled = !hasRadial;
    if ($("btn-core-open-map2d")) $("btn-core-open-map2d").disabled = !bv;
    if ($("btn-core-open-axial")) $("btn-core-open-axial").disabled = !bv;
    if ($("btn-core-open-data")) $("btn-core-open-data").disabled = !bv;

    if (bv) {
      populateFieldSelectors(bv);
      if (opts.resetIndices || appState.selectedChannel >= bv.meta.n_ch) {
        appState.selectedChannel = bv.summary.hot_channel || 0;
      }
      if (bv.fuel && (opts.resetIndices || appState.selectedRod >= bv.fuel.n_rods_tot)) {
        appState.selectedRod = bv.fuel.hot_rod || 0;
      } else if (!bv.fuel) {
        appState.selectedRod = 0;
      }
      zSlider.max = String(bv.meta.n_z - 1);
      radialZSlider.max = String(bv.meta.n_z - 1);
      if (opts.resetIndices || appState.zIndex >= bv.meta.n_z) {
        appState.zIndex = bv.meta.n_z - 1;
      }
      zSlider.value = String(appState.zIndex);
      radialZSlider.value = String(appState.zIndex);
      const zVal = bv.geometry.z_mid[appState.zIndex];
      const txt = `z = ${zVal.toFixed(3)} m (#${appState.zIndex + 1}/${bv.meta.n_z})`;
      zReadout.textContent = txt;
      radialZReadout.textContent = txt;
      populateChannelAndRodSelectors(bv);
    }
    updateCoreDrillContextBarVisibility();
  }

  async function selectCoreAssemblyAndLoad(ay, ax) {
    appState.coreSelectedAssembly = [ay, ax];
    if (appState.activeView === "core") renderCoreView();
    try {
      const resp = await fetch(`/api/core/assembly?ay=${ay}&ax=${ax}`);
      const dd = await resp.json();
      if (resp.ok) {
        appState.coreDrilldown = dd;
        syncCoreDrilldownPlotContext({ resetIndices: true });
        if (appState.result && appState.coreDataTableScope === "assembly") {
          populateDataView(appState.result);
        }
        renderActiveView();
      } else {
        showError(dd.error || `Failed to load assembly (${ay},${ax}).`);
      }
    } catch (err) {
      showError(`Error loading drill-down (${ay},${ax}): ${err.message}`);
    }
  }

  init();
})();
