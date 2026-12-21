export type CellState = 'pending' | 'clean' | 'stale' | 'queued' | 'running' | 'error';

export type ParamKind =
  | 'float'
  | 'int'
  | 'bool'
  | 'enum'
  | 'string'
  | 'model_param'
  | 'datatype_ref';

export interface ToolParamVisibleWhen {
  param: string;
  values: string[];
  negate?: boolean;
}

export interface ToolParamSpec {
  name: string;
  label: string;
  kind: ParamKind;
  description: string;
  default: unknown;
  has_range: boolean;
  min: number;
  max: number;
  choices?: string[];
  datatype_filter?: string;
  multiline?: boolean;
  visible_when?: ToolParamVisibleWhen;
}

export function isParamVisible(
  p: ToolParamSpec,
  cellParams: Record<string, unknown>,
  spec?: ToolSpec
): boolean {
  const vw = p.visible_when;
  if (!vw || !vw.param) return true;
  let cur: unknown = cellParams[vw.param];
  if (cur === undefined && spec) {
    const def = spec.params.find((sp) => sp.name === vw.param);
    if (def) cur = def.default;
  }
  const curStr =
    typeof cur === 'string'
      ? cur
      : typeof cur === 'boolean'
        ? cur
          ? 'true'
          : 'false'
        : cur === null || cur === undefined
          ? ''
          : String(cur);
  const matched = vw.values.includes(curStr);
  return vw.negate ? !matched : matched;
}

export interface ToolSpec {
  id: string;
  title: string;
  category: string;
  description: string;
  exec_mode: 'interactive' | 'queued';
  params: ToolParamSpec[];
}

export interface WorkflowStepSpec {
  tool_id: string;
  label: string;
  default_params: Record<string, unknown>;
}

export interface WorkflowSpec {
  id: string;
  title: string;
  category: string;
  description: string;
  steps: WorkflowStepSpec[];
}

export interface SuggestedItem {
  is_workflow: boolean;
  id: string;
  title: string;
  category: string;
  description: string;
  match_score: number;
  type_compatible: boolean;
  matched_input_hint: string;
}

export interface PlotPolyline {
  label: string;
  xs: number[];
  ys: number[];
  color_rgba: number;
  dashed: boolean;
  width: number;
}

export interface PlotMarker {
  label: string;
  detail: string;
  x: number;
  y: number;
  shape: string;
  color_rgba: number;
  size: number;
  tag: string;
}

export interface PlotArrow {
  x: number;
  y: number;
  dx: number;
  dy: number;
  mag: number;
}

export interface PlotHeatmap {
  rows: number;
  cols: number;
  values: number[];
  vmin: number;
  vmax: number;
  diverging: boolean;
}

export interface PlotBadge {
  label: string;
  value: string;
  color_rgba?: number;
}

export interface Plot2DScene {
  id: string;
  title: string;
  tab_label?: string;
  x_label: string;
  y_label: string;
  x_min: number;
  x_max: number;
  y_min: number;
  y_max: number;
  has_heatmap: boolean;
  heatmap?: PlotHeatmap;
  polylines: PlotPolyline[];
  markers: PlotMarker[];
  arrows: PlotArrow[];
  badges?: PlotBadge[];
}

export interface SessionCell {
  id: string;
  seq_num: number;
  branch_id: string;
  tool_id: string;
  title: string;
  params: Record<string, unknown>;
  input_bindings: Record<string, string>;
  state: CellState;
  last_elapsed_ms: number;
  has_run_once: boolean;
  summary: string;
  error: string;
  output_gids: string[];
  output_types: string[];
  payload: Record<string, unknown>;
  scenes: Plot2DScene[];
  logs: string[];
  active_scene_idx: number;
  collapsed: boolean;
}

export interface SessionBranch {
  id: string;
  name: string;
  forked_from_branch: string;
  forked_after_cell_id: string;
}

export interface AutoRerunPolicy {
  threshold_ms: number;
  always_rerun_all: boolean;
  enabled: boolean;
}

export interface SessionSnapshot {
  version: number;
  session_id: string;
  title: string;
  active_branch_id: string;
  next_seq: number;
  next_branch_seq: number;
  policy: AutoRerunPolicy;
  branches: SessionBranch[];
  cells: SessionCell[];
  active_branch_cell_ids?: string[];
  stale_count?: number;
  running_or_queued_count?: number;
}

export interface SessionListItem {
  id: string;
  project_id: number;
  title: string;
  active_branch: string;
  updated_at: string;
}

export interface ProjectSummary {
  project_id: number;
  name: string;
  description: string;
  gid: string;
  last_updated: string;
  datatype_count: number;
  disk_bytes: number;
}

export interface DatatypeItem {
  datatype_id?: number;
  gid: string;
  type?: string;
  type_name?: string;
  raw_type?: string;
  title: string;
  subject?: string;
  state?: string;
  create_date?: string;
  shape_summary: string;
  h5_path?: string;
  disk_size: number;
  is_linked?: boolean;
  origin_session_id?: string;
}

export interface CatalogItem {
  item_id: string;
  name: string;
  description: string;
  filename: string;
  category: string;
  approx_bytes: number;
  in_starter_pack: boolean;
  cached: boolean;
}

export interface QueuedJobInfo {
  job_id: number;
  project_id: number;
  badge: string;
  title: string;
  est_duration_s: number;
}

export interface CompletedJobRecord {
  job_id: number;
  badge: string;
  title: string;
  message: string;
  success: boolean;
  cancelled: boolean;
  duration_s: number;
}

export interface QueueSnapshot {
  has_active: boolean;
  active_id: number;
  active_badge: string;
  active_title: string;
  active_status: string;
  active_progress_01: number;
  active_elapsed_s: number;
  active_eta_s: number;
  total_eta_s: number;
  total_eta_partial: boolean;
  session_completed_count: number;
  session_failed_count: number;
  queued: QueuedJobInfo[];
  recent_history: CompletedJobRecord[];
}

export interface QueueNotice {
  severity: number;
  title: string;
  body: string;
  worthy: boolean;
}

export interface ResourceSnapshot {
  proc_cpu_pct: number;
  logical_cores: number;
  proc_rss_bytes: number;
  available_memory_bytes: number;
  total_memory_bytes: number;
  active_project_disk_bytes: number;
  total_tvb_disk_bytes: number;
  volume_free_bytes: number;
}

export interface ModelParamCatalogEntry {
  name: string;
  label: string;
  default_val: number;
  lo: number;
  hi: number;
  step: number;
  doc: string;
}

export interface SweepParamEntry {
  key: string;
  label: string;
  category: string;
  description: string;
  default_val: number;
  lo: number;
  hi: number;
}

export interface ConnectivityRegionInfo {
  idx: number;
  label: string;
  hemi: string;
  cortical: boolean;
  owner: string;
  selected: boolean;
}

export interface BuildBrainMeshOpts {
  cellId: string;
  surfGid: string;
  rmGid: string;
  connGid: string;
  sensGid: string;
  tractsGid: string;
  tsGid: string;
  mosaicJson: string;
  mode: number;
  splitHemi: boolean;
  showEdges: boolean;
  showBorders: boolean;
  edgeThresh: number;
  timeIdx: number;
  stateVarIdx: number;
  selectedRegion: number;
  scalarMapGid?: string;
  overlayMode?: string;
  scalarRow?: number;
}

export interface BrainMeshPayload {
  triVertices: Float32Array;
  triIndices: Uint32Array;
  lineVertices: Float32Array;
  center: [number, number, number];
  boundingRadius: number;
  tsMin: number;
  tsMax: number;
  samplePeriodMs: number;
  nTime: number;
  nStateVars: number;
  nVertices: number;
  regionLabels: string[];
  scalarLabel?: string;
}

export function stripIndexSuffix(t: string): string {
  return t.length > 5 && t.endsWith('Index') ? t.slice(0, -5) : t;
}

export function isMatrixAnalysisType(raw: string): boolean {
  const t = stripIndexSuffix(raw);
  return (
    t === 'MatrixAnalysis' ||
    t === 'CorrelationCoefficients' ||
    t === 'FcdMatrix' ||
    t === 'Fcd' ||
    t === 'CrossCorrelation' ||
    t === 'FourierSpectrum' ||
    t === 'CoherenceSpectrum' ||
    t === 'WaveletCoefficients' ||
    t === 'PrincipalComponents' ||
    t === 'ConnectivityMeasure' ||
    t === 'MultiscaleEntropy' ||
    t === 'KuramotoMetastability' ||
    t === 'EvokedComplexity' ||
    t === 'SurfaceScalarMap' ||
    t === 'RegionalScalarMap' ||
    t === 'GeometricEigenmodes'
  );
}

export function datatypeMatchesFilter(actualType: string, filter: string): boolean {
  if (!filter) return true;
  if (!actualType) return false;
  if (filter.includes('|')) {
    return filter
      .split('|')
      .map((part) => part.trim())
      .some((part) => part.length > 0 && datatypeMatchesFilter(actualType, part));
  }
  const a = stripIndexSuffix(actualType);
  const f = stripIndexSuffix(filter);
  if (a === f || actualType === filter) return true;
  if (f === 'DynamicsRange' || f === 'DynamicalRegime') {
    return a === 'DynamicsRange' || a === 'DynamicalRegime';
  }
  if (f === 'ParameterSpace' || f === 'FeaturePipeline' || f === 'FitWarmStart') {
    return a === f;
  }
  if (f === 'MosaicConfig' || f === 'MosaicNetwork') {
    return a === 'MosaicConfig' || a === 'MosaicNetwork' || a.includes('Mosaic');
  }
  if (f === 'TimeSeries') {
    return a.includes('TimeSeries');
  }
  if (f === 'MatrixAnalysis') {
    return isMatrixAnalysisType(a);
  }
  if (f === 'PseSweepGroup' || f === 'DataTypeGroup') {
    return a === 'PseSweepGroup' || a === 'DataTypeGroup';
  }
  if (f === 'Sensors') {
    return a.includes('Sensors');
  }
  if (f === 'Surface') {
    return a.includes('Surface') && !a.includes('Projection') && !a.includes('TimeSeries');
  }
  if (f === 'Connectivity') {
    return a === 'Connectivity';
  }
  return a.includes(f);
}

export function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return '0 B';
  const units = ['B', 'KB', 'MB', 'GB'];
  let val = bytes;
  let i = 0;
  while (val >= 1024 && i < units.length - 1) {
    val /= 1024;
    i += 1;
  }
  return `${val < 10 && i > 0 ? val.toFixed(1) : Math.round(val)} ${units[i]}`;
}

export function rgbaToCss(rgba: number): string {
  const r = (rgba >>> 24) & 0xff;
  const g = (rgba >>> 16) & 0xff;
  const b = (rgba >>> 8) & 0xff;
  const a = (rgba & 0xff) / 255;
  return `rgba(${r}, ${g}, ${b}, ${a.toFixed(3)})`;
}
