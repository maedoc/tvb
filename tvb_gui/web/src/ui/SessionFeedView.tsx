import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  BrainMeshPayload,
  BuildBrainMeshOpts,
  DatatypeItem,
  isParamVisible,
  Plot2DScene,
  rgbaToCss,
  SessionCell,
  SessionSnapshot,
  SuggestedItem,
  ToolSpec,
  WorkflowSpec,
} from '../model/tvbModels';
import { Plot2DCanvas } from '../viz/Plot2DCanvas';
import { BrainWebGL2View } from '../viz/BrainWebGL2View';

interface SessionFeedViewProps {
  session: SessionSnapshot | null;
  dark: boolean;
  toolsById: Map<string, ToolSpec>;
  workflows: WorkflowSpec[];
  datatypes: DatatypeItem[];
  liveProgress: { status: string; progress01: number } | null;
  onAddCell: (toolId: string, params?: Record<string, unknown>, afterId?: string) => Promise<string>;
  onAddWorkflow: (wfId: string, afterId?: string) => Promise<string[]>;
  onRunCell: (cellId: string) => Promise<boolean>;
  onRemoveCell: (cellId: string) => Promise<boolean>;
  onForkBranch: (afterId: string, name: string) => Promise<string>;
  onSwitchBranch: (branchId: string) => Promise<boolean>;
  onSetCellParam: (cellId: string, key: string, val: unknown) => Promise<void>;
  onSetCellModel: (cellId: string, nextModel: string) => Promise<void>;
  onSuggestNext: (anchorId: string, query: string) => Promise<SuggestedItem[]>;
  onInspectCell: (cellId: string) => void;
  onOpenToolComposer: () => void;
  onOpenNodeAssigner: (cellId: string) => void;
  onOpenModelEditor: (cellId: string) => void;
  onOpenParamSpace: (cellId: string, axisIndex: 0 | 1) => void;
  onUploadIntoCell: (cellId: string, file: File) => Promise<void>;
  buildBrainMesh: (opts: BuildBrainMeshOpts) => Promise<BrainMeshPayload | null>;
  updateBrainMeshColors: (
    cellId: string,
    timeIdx: number,
    stateVarIdx: number,
    selectedRegion: number
  ) => Promise<Float32Array | null>;
  pickBrainRegion: (
    cellId: string,
    ox: number,
    oy: number,
    oz: number,
    dx: number,
    dy: number,
    dz: number
  ) => Promise<number>;
}

const STARTER_BRICKS = [
  { toolId: 'dyn.phase_plane_2d', title: 'Phase Plane', subtitle: '2D nullclines & attractor' },
  { toolId: 'conn.synthetic', title: 'Connectome', subtitle: 'Build / load structural matrix' },
  { toolId: 'model.configure', title: 'Neural Mass', subtitle: 'Pick model & regime preset' },
  { toolId: 'sbi.sample_bank', title: 'SBI Inference', subtitle: 'Amortized Bayesian fitting' },
  { toolId: 'analyze.run', title: 'Analyzers', subtitle: 'FC, FCD, PSD & Kuramoto' },
];

export const SessionFeedView: React.FC<SessionFeedViewProps> = ({
  session,
  dark,
  toolsById,
  workflows,
  datatypes,
  liveProgress,
  onAddCell,
  onAddWorkflow,
  onRunCell,
  onRemoveCell,
  onForkBranch,
  onSwitchBranch,
  onSetCellParam,
  onSetCellModel,
  onSuggestNext,
  onInspectCell,
  onOpenToolComposer,
  onOpenNodeAssigner,
  onOpenModelEditor,
  onOpenParamSpace,
  onUploadIntoCell,
  buildBrainMesh,
  updateBrainMeshColors,
  pickBrainRegion,
}) => {
  const [query, setQuery] = useState('');
  const [suggestions, setSuggestions] = useState<SuggestedItem[]>([]);
  const [sceneIdxMap, setSceneIdxMap] = useState<Record<string, number>>({});
  const [twoUpMap, setTwoUpMap] = useState<Record<string, boolean>>({});
  const [expandedBrainMap, setExpandedBrainMap] = useState<Record<string, boolean>>({});
  const [probeMap, setProbeMap] = useState<
    Record<string, { x: number; y: number; row?: number; col?: number; value?: number }>
  >({});
  const [wfCategory, setWfCategory] = useState<'all' | 'dynamics' | 'mosaic' | 'fit'>('all');
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const uploadTargetCellRef = useRef<string>('');

  const activeCells = useMemo(() => {
    if (!session) return [];
    const activeIds = session.active_branch_cell_ids;
    if (activeIds && activeIds.length > 0) {
      const byId = new Map(session.cells.map((c) => [c.id, c]));
      return activeIds.map((id) => byId.get(id)).filter((c): c is SessionCell => Boolean(c));
    }
    return session.cells;
  }, [session]);

  const anchorId = activeCells.length > 0 ? activeCells[activeCells.length - 1].id : '';

  useEffect(() => {
    let cancelled = false;
    void onSuggestNext(anchorId, query).then((items) => {
      if (!cancelled) setSuggestions(items.slice(0, 8));
    });
    return () => {
      cancelled = true;
    };
  }, [anchorId, query, session?.cells.length, onSuggestNext]);

  const datatypesByGid = useMemo(() => {
    const m = new Map<string, DatatypeItem>();
    for (const d of datatypes) m.set(d.gid, d);
    return m;
  }, [datatypes]);

  const resolveBrainGids = (cell: SessionCell) => {
    const strPayload = (k: string) =>
      typeof cell.payload?.[k] === 'string' ? (cell.payload[k] as string) : '';

    let surfGid = strPayload('surf_gid');
    let rmGid = strPayload('rm_gid');
    let connGid = strPayload('conn_gid');
    let sensGid = strPayload('sensors_gid') || strPayload('sens_gid');
    let tractsGid = strPayload('tracts_gid');
    let tsGid = strPayload('ts_gid');
    const scalarMapGid =
      strPayload('scalar_map_gid') ||
      (typeof cell.params?.scalar_map_gid === 'string' ? cell.params.scalar_map_gid : '');
    const overlayMode =
      strPayload('overlay_mode') ||
      (typeof cell.params?.overlay_mode === 'string' ? cell.params.overlay_mode : '') ||
      'Auto';
    const rawScalarRow = cell.payload?.scalar_row ?? cell.params?.scalar_row;
    const scalarRow =
      typeof rawScalarRow === 'number' && Number.isFinite(rawScalarRow)
        ? Math.max(0, Math.floor(rawScalarRow))
        : 0;
    const modeStr = (
      strPayload('mode') || (typeof cell.params?.mode === 'string' ? cell.params.mode : '')
    ).toLowerCase();
    const initialMode =
      modeStr === 'surface'
        ? 0
        : modeStr === 'connectome'
          ? 1
          : modeStr === 'sensors'
            ? 2
            : modeStr === 'tracts'
              ? 3
              : undefined;
    const splitRaw = cell.payload?.split_hemispheres ?? cell.params?.split_hemispheres;
    const initialSplit = typeof splitRaw === 'boolean' ? splitRaw : undefined;
    const mosaicJson = strPayload('mosaic_json') || strPayload('mosaic_gid');

    cell.output_gids.forEach((gid, idx) => {
      const tn = (cell.output_types[idx] || datatypesByGid.get(gid)?.type_name || '').toLowerCase();
      if (!connGid && tn === 'connectivity') connGid = gid;
      if (!surfGid && tn.includes('surface')) surfGid = gid;
      if (!rmGid && tn.includes('regionmapping')) rmGid = gid;
      if (!sensGid && tn.includes('sensors')) sensGid = gid;
      if (!tractsGid && tn.includes('tracts')) tractsGid = gid;
      if (!tsGid && tn.includes('timeseries')) tsGid = gid;
    });

    for (const [port, binding] of Object.entries(cell.input_bindings || {})) {
      if (!binding.startsWith('gid:')) continue;
      const gid = binding.slice(4);
      const p = port.toLowerCase();
      if (!connGid && p.includes('conn')) connGid = gid;
      if (!surfGid && p.includes('surf')) surfGid = gid;
      if (!rmGid && (p.includes('rm') || p.includes('region_map'))) rmGid = gid;
      if (!sensGid && p.includes('sens')) sensGid = gid;
      if (!tractsGid && p.includes('tract')) tractsGid = gid;
      if (!tsGid && p.includes('ts')) tsGid = gid;
    }

    for (const dt of datatypes) {
      const tn = (dt.type_name || dt.type || '').toLowerCase();
      if (!connGid && tn === 'connectivity') connGid = dt.gid;
      if (!surfGid && tn.includes('surface')) surfGid = dt.gid;
      if (!rmGid && tn.includes('regionmapping')) rmGid = dt.gid;
      if (!sensGid && tn.includes('sensors')) sensGid = dt.gid;
      if (!tractsGid && tn.includes('tracts')) tractsGid = dt.gid;
    }

    return {
      surfGid,
      rmGid,
      connGid,
      sensGid,
      tractsGid,
      tsGid,
      mosaicJson,
      scalarMapGid,
      overlayMode,
      scalarRow,
      initialMode,
      initialSplit,
    };
  };

  const makePlotClickHandler = (cell: SessionCell, sc: Plot2DScene) => {
    if (cell.tool_id === 'dyn.phase_plane_2d') {
      return (x: number, y: number) => {
        const existing = Array.isArray(cell.params?.orbit_seeds)
          ? (cell.params.orbit_seeds as number[][])
          : [];
        const next = [...existing.slice(-11), [x, y]];
        void onSetCellParam(cell.id, 'orbit_seeds', next);
      };
    }
    if (cell.tool_id === 'dyn.continue_1d' || cell.tool_id === 'dyn.continue_codim2') {
      return (x: number, y: number) => setProbeMap((m) => ({ ...m, [cell.id]: { x, y } }));
    }
    if (
      cell.tool_id === 'explore.run_sweep' &&
      sc.has_heatmap &&
      sc.heatmap &&
      sc.heatmap.rows > 0 &&
      sc.heatmap.cols > 0
    ) {
      const hm = sc.heatmap;
      return (x: number, y: number) => {
        const ux = Math.max(0, Math.min(1, (x - sc.x_min) / Math.max(1e-12, sc.x_max - sc.x_min)));
        const uy = Math.max(0, Math.min(1, (y - sc.y_min) / Math.max(1e-12, sc.y_max - sc.y_min)));
        const row_i = Math.max(0, Math.min(hm.rows - 1, Math.floor((1 - uy) * hm.rows)));
        const col_i = Math.max(0, Math.min(hm.cols - 1, Math.floor(ux * hm.cols)));
        const value = hm.values[row_i * hm.cols + col_i];
        setProbeMap((m) => ({ ...m, [cell.id]: { x, y, row: row_i, col: col_i, value } }));
      };
    }
    return undefined;
  };

  return (
    <div className="session-container">
      {session && session.branches.length > 1 && (
        <div className="branch-bar">
          <span className="muted-label">Branch:</span>
          {session.branches.map((b) => (
            <button
              key={b.id}
              type="button"
              className={`mini-chip ${b.id === session.active_branch_id ? 'active' : ''}`}
              onClick={() => void onSwitchBranch(b.id)}
            >
              {b.name}
            </button>
          ))}
        </div>
      )}

      {activeCells.length === 0 ? (
        <div className="welcome-wrap">
          <div className="welcome-hero">
            <img src="./icon-192.png" alt="TVB Studio" className="welcome-icon" />
            <div>
              <h2>TVB Studio Workbench</h2>
              <p className="muted">
                Build reactive computational neuroscience pipelines directly in WebAssembly.
              </p>
            </div>
          </div>

          <div className="section-label">Start From a Building Block</div>
          <div className="brick-grid">
            {STARTER_BRICKS.map((b) => (
              <button
                key={b.toolId}
                type="button"
                className="brick-card"
                onClick={() => void onAddCell(b.toolId, {}, '')}
              >
                <span className="brick-title">{b.title}</span>
                <span className="brick-sub">{b.subtitle}</span>
              </button>
            ))}
          </div>

          <div className="section-label">One-Tap Scientific Workflows ({workflows.length})</div>
          <div className="chip-row" style={{ marginBottom: 8 }}>
            {(
              [
                ['all', 'All'],
                ['dynamics', 'Dynamics'],
                ['mosaic', 'Mosaic & Sim'],
                ['fit', 'Fit & SBI'],
              ] as const
            ).map(([cid, label]) => (
              <button
                key={cid}
                type="button"
                className={`mini-chip ${wfCategory === cid ? 'active' : ''}`}
                onClick={() => setWfCategory(cid)}
              >
                {label}
              </button>
            ))}
          </div>
          <div className="wf-list">
            {workflows
              .filter((wf) => {
                if (wfCategory === 'all') return true;
                if (wfCategory === 'dynamics') return wf.category === 'dynamics';
                if (wfCategory === 'mosaic')
                  return wf.category === 'mosaic' || wf.category === 'simulate' || wf.category === 'analyze';
                return wf.category === 'fit' || wf.category === 'sbi' || wf.category === 'explore';
              })
              .map((wf) => (
                <button
                  key={wf.id}
                  type="button"
                  className="wf-card"
                  onClick={() => void onAddWorkflow(wf.id, '')}
                >
                  <div className="wf-head">
                    <span className="wf-title">{wf.title}</span>
                    <span className="badge">{wf.steps.length} steps</span>
                  </div>
                  <p className="wf-desc">{wf.description}</p>
                </button>
              ))}
          </div>
        </div>
      ) : (
        <div className="cell-feed">
          {activeCells.map((cell) => {
            const spec = toolsById.get(cell.tool_id);
            const activeSceneIdx = Math.min(
              sceneIdxMap[cell.id] ?? cell.active_scene_idx ?? 0,
              Math.max(0, cell.scenes.length - 1)
            );
            const isTwoUp = cell.scenes.length >= 2 && Boolean(twoUpMap[cell.id]);
            const secondSceneIdx =
              cell.scenes.length >= 2 ? (activeSceneIdx + 1) % cell.scenes.length : 0;
            const brainEligible =
              cell.state === 'clean' &&
              (cell.tool_id === 'sim.run_mosaic' ||
                cell.tool_id === 'viz.brain' ||
                cell.tool_id === 'conn.synthetic' ||
                cell.tool_id === 'mosaic.configure' ||
                cell.tool_id === 'data.create_synthetic_kit' ||
                Boolean(cell.payload?.scalar_map_gid) ||
                cell.output_types.some((t) => t.includes('TimeSeries') || t === 'Connectivity'));
            const autoMountBrain =
              cell.tool_id === 'viz.brain' || cell.tool_id === 'data.create_synthetic_kit';
            const showBrain = brainEligible && (autoMountBrain || Boolean(expandedBrainMap[cell.id]));
            const brainGids = brainEligible ? resolveBrainGids(cell) : null;
            const modelParamSpec = spec?.params.find((p) => p.name === 'model' && p.kind === 'enum' && p.choices?.length);
            const activeModel =
              (cell.params?.inherit_mosaic !== false &&
                typeof cell.payload?.model === 'string' &&
                cell.payload.model) ||
              (typeof cell.params?.model === 'string' && cell.params.model) ||
              (typeof modelParamSpec?.default === 'string' ? modelParamSpec.default : '');
            const paramKeys = Object.entries(cell.params || {})
              .filter(([k]) => {
                if (
                  k === 'model' ||
                  k === 'dyn_range' ||
                  k === 'mosaic_gid' ||
                  k === 'inherit_mosaic' ||
                  k === 'params' ||
                  k === 'model_params'
                ) {
                  return false;
                }
                const pSpec = spec?.params.find((sp) => sp.name === k);
                if (pSpec && !isParamVisible(pSpec, cell.params ?? {}, spec)) return false;
                return true;
              })
              .slice(0, 4);

            return (
              <article key={cell.id} className={`cell-card state-${cell.state}`}>
                <header className="cell-header" onClick={() => onInspectCell(cell.id)}>
                  <div className="cell-title-group">
                    <span className="cell-seq">#{cell.seq_num}</span>
                    <div>
                      <div className="cell-title">{cell.title || spec?.title || cell.tool_id}</div>
                      <div className="cell-sub">{cell.tool_id}</div>
                    </div>
                  </div>
                  <div className="cell-status-group">
                    <span className={`state-pill state-${cell.state}`}>{cell.state}</span>
                    {cell.last_elapsed_ms > 0 && (
                      <span className="mono-small">
                        {cell.last_elapsed_ms < 1000
                          ? `${Math.round(cell.last_elapsed_ms)}ms`
                          : `${(cell.last_elapsed_ms / 1000).toFixed(1)}s`}
                      </span>
                    )}
                  </div>
                </header>

                {cell.state === 'running' && liveProgress && (
                  <div className="progress-banner">
                    <div className="progress-text">
                      <span>{liveProgress.status || 'Running...'}</span>
                      <span>{Math.round(liveProgress.progress01 * 100)}%</span>
                    </div>
                    <div className="progress-track">
                      <div
                        className="progress-fill"
                        style={{ width: `${Math.round(liveProgress.progress01 * 100)}%` }}
                      />
                    </div>
                  </div>
                )}

                {modelParamSpec && modelParamSpec.choices && (
                  <div className="inline-model-row">
                    <span className="muted-sm">Model:</span>
                    <select
                      className="inline-model-select"
                      value={activeModel}
                      onChange={(e) => void onSetCellModel(cell.id, e.target.value)}
                    >
                      {modelParamSpec.choices.map((ch) => (
                        <option key={ch} value={ch}>
                          {ch}
                        </option>
                      ))}
                    </select>
                  </div>
                )}

                {paramKeys.length > 0 && (
                  <div className="param-chips" onClick={() => onInspectCell(cell.id)}>
                    {paramKeys.map(([k, v]) => (
                      <span key={k} className="param-chip">
                        {k}: <b>{typeof v === 'object' ? JSON.stringify(v) : String(v)}</b>
                      </span>
                    ))}
                  </div>
                )}

                {cell.summary && <div className="cell-summary">{cell.summary}</div>}
                {cell.error && <div className="cell-error">{cell.error}</div>}

                {cell.scenes.length > 0 && (
                  <div className="cell-scenes">
                    {cell.scenes.length > 1 && (
                      <div className="chip-row">
                        {cell.scenes.map((sc, idx) => (
                          <button
                            key={sc.id || idx}
                            type="button"
                            className={`mini-chip ${
                              idx === activeSceneIdx || (isTwoUp && idx === secondSceneIdx)
                                ? 'active'
                                : ''
                            }`}
                            onClick={() => setSceneIdxMap((m) => ({ ...m, [cell.id]: idx }))}
                          >
                            {sc.tab_label || sc.title || `Plot ${idx + 1}`}
                          </button>
                        ))}
                        <button
                          type="button"
                          className={`mini-chip ${isTwoUp ? 'active' : ''}`}
                          onClick={() => setTwoUpMap((m) => ({ ...m, [cell.id]: !m[cell.id] }))}
                          title="Toggle side-by-side 2-up subplot layout"
                        >
                          {isTwoUp ? '[1-Up]' : '[2-Up]'}
                        </button>
                      </div>
                    )}
                    {isTwoUp ? (
                      <div
                        style={{
                          display: 'grid',
                          gridTemplateColumns: 'repeat(auto-fit, minmax(260px, 1fr))',
                          gap: 10,
                        }}
                      >
                        {[activeSceneIdx, secondSceneIdx].map((sidx, slotPos) => {
                          const sc = cell.scenes[sidx];
                          return (
                            <div key={sc.id || sidx}>
                              {sc.badges && sc.badges.length > 0 && (
                                <div className="chip-row" style={{ marginBottom: 6 }}>
                                  {sc.badges.map((bg, bi) => {
                                    const accent =
                                      bg.color_rgba !== undefined ? rgbaToCss(bg.color_rgba) : undefined;
                                    return (
                                      <span
                                        key={bi}
                                        className="mini-chip"
                                        style={
                                          accent
                                            ? { cursor: 'default', borderColor: accent, color: accent }
                                            : { cursor: 'default' }
                                        }
                                      >
                                        <strong>{bg.label}:</strong> {bg.value}
                                      </span>
                                    );
                                  })}
                                </div>
                              )}
                              <Plot2DCanvas
                                scene={sc}
                                dark={dark}
                                onPlotClick={slotPos === 0 ? makePlotClickHandler(cell, sc) : undefined}
                              />
                            </div>
                          );
                        })}
                      </div>
                    ) : (
                      <>
                        {cell.scenes[activeSceneIdx].badges &&
                          cell.scenes[activeSceneIdx].badges!.length > 0 && (
                            <div className="chip-row" style={{ marginBottom: 6 }}>
                              {cell.scenes[activeSceneIdx].badges!.map((bg, bi) => {
                                const accent =
                                  bg.color_rgba !== undefined ? rgbaToCss(bg.color_rgba) : undefined;
                                return (
                                  <span
                                    key={bi}
                                    className="mini-chip"
                                    style={
                                      accent
                                        ? { cursor: 'default', borderColor: accent, color: accent }
                                        : { cursor: 'default' }
                                    }
                                  >
                                    <strong>{bg.label}:</strong> {bg.value}
                                  </span>
                                );
                              })}
                            </div>
                          )}
                        <Plot2DCanvas
                          scene={cell.scenes[activeSceneIdx]}
                          dark={dark}
                          onPlotClick={makePlotClickHandler(cell, cell.scenes[activeSceneIdx])}
                        />
                      </>
                    )}
                    {cell.tool_id === 'dyn.phase_plane_2d' && (
                      <div className="chip-row" style={{ marginTop: 6 }}>
                        {Array.isArray(cell.params?.orbit_seeds) &&
                          cell.params.orbit_seeds.length > 0 && (
                            <button
                              type="button"
                              className="mini-chip"
                              onClick={() => void onSetCellParam(cell.id, 'orbit_seeds', [])}
                            >
                              Clear Orbits ({cell.params.orbit_seeds.length})
                            </button>
                          )}
                        <span className="muted-sm">Tap plot to drop RK4 orbit seed</span>
                      </div>
                    )}
                    {probeMap[cell.id] &&
                      (cell.tool_id === 'dyn.continue_1d' ||
                        cell.tool_id === 'dyn.continue_codim2') && (
                        <div className="chip-row" style={{ marginTop: 6, alignItems: 'center' }}>
                          <span className="mono-small">
                            Probe: ({probeMap[cell.id].x.toFixed(3)}, {probeMap[cell.id].y.toFixed(3)})
                          </span>
                          <button
                            type="button"
                            className="mini-chip active"
                            onClick={() => {
                              const pr = probeMap[cell.id];
                              const pOverrides: Record<string, number> =
                                cell.tool_id === 'dyn.continue_1d'
                                  ? { [String(cell.params?.param_name ?? 'eta')]: pr.x }
                                  : {
                                      [String(cell.params?.param1 ?? 'eta')]: pr.x,
                                      [String(cell.params?.param2 ?? 'J')]: pr.y,
                                    };
                              void onAddCell(
                                'dyn.phase_plane_2d',
                                { model: activeModel, params: pOverrides, inherit_mosaic: false },
                                cell.id
                              );
                              setProbeMap((m) => {
                                const nm = { ...m };
                                delete nm[cell.id];
                                return nm;
                              });
                            }}
                          >
                            Spawn Phase Plane Here
                          </button>
                          <button
                            type="button"
                            className="mini-chip"
                            onClick={() =>
                              setProbeMap((m) => {
                                const nm = { ...m };
                                delete nm[cell.id];
                                return nm;
                              })
                            }
                          >
                            Dismiss
                          </button>
                        </div>
                      )}
                    {probeMap[cell.id] && cell.tool_id === 'explore.run_sweep' && (
                      <div className="chip-row" style={{ marginTop: 6, alignItems: 'center' }}>
                        <span className="mono-small">
                          Probe [r{probeMap[cell.id].row ?? 0}, c{probeMap[cell.id].col ?? 0}]: (
                          {typeof cell.payload?.axis1 === 'string' ? `${cell.payload.axis1}=` : ''}
                          {probeMap[cell.id].x.toFixed(3)},{' '}
                          {typeof cell.payload?.axis0 === 'string' ? `${cell.payload.axis0}=` : ''}
                          {probeMap[cell.id].y.toFixed(3)})
                          {typeof probeMap[cell.id].value === 'number' &&
                          Number.isFinite(probeMap[cell.id].value)
                            ? ` = ${probeMap[cell.id].value!.toFixed(3)}`
                            : ''}
                        </span>
                        <button
                          type="button"
                          className="mini-chip"
                          onClick={() =>
                            setProbeMap((m) => {
                              const nm = { ...m };
                              delete nm[cell.id];
                              return nm;
                            })
                          }
                        >
                          Dismiss
                        </button>
                      </div>
                    )}
                  </div>
                )}

                {brainEligible && brainGids && (brainGids.connGid || brainGids.surfGid) && (
                  showBrain ? (
                    <div className="cell-brain">
                      {!autoMountBrain && (
                        <div className="chip-row" style={{ marginBottom: 6 }}>
                          <button
                            type="button"
                            className="mini-chip"
                            onClick={() => setExpandedBrainMap((m) => ({ ...m, [cell.id]: false }))}
                          >
                            Hide 3D Brain
                          </button>
                        </div>
                      )}
                      <BrainWebGL2View
                        cellId={cell.id}
                        surfGid={brainGids.surfGid}
                        rmGid={brainGids.rmGid}
                        connGid={brainGids.connGid}
                        sensGid={brainGids.sensGid}
                        tractsGid={brainGids.tractsGid}
                        tsGid={brainGids.tsGid}
                        mosaicJson={brainGids.mosaicJson}
                        scalarMapGid={brainGids.scalarMapGid}
                        overlayMode={brainGids.overlayMode}
                        scalarRow={brainGids.scalarRow}
                        initialMode={brainGids.initialMode}
                        initialSplit={brainGids.initialSplit}
                        buildMesh={buildBrainMesh}
                        updateColors={updateBrainMeshColors}
                        pickRegion={pickBrainRegion}
                      />
                    </div>
                  ) : (
                    <div className="chip-row" style={{ marginTop: 8 }}>
                      <button
                        type="button"
                        className="mini-chip"
                        onClick={() => setExpandedBrainMap((m) => ({ ...m, [cell.id]: true }))}
                      >
                        Show 3D Brain
                      </button>
                    </div>
                  )
                )}

                <footer className="cell-actions">
                  <button
                    type="button"
                    className="btn-inline primary"
                    onClick={() => void onRunCell(cell.id)}
                  >
                    {cell.state === 'clean' ? 'Re-run' : 'Run'}
                  </button>
                  <button
                    type="button"
                    className="btn-inline"
                    onClick={() => onInspectCell(cell.id)}
                  >
                    Inspect
                  </button>
                  {cell.tool_id === 'mosaic.add_subnetwork' && (
                    <button
                      type="button"
                      className="btn-inline"
                      onClick={() => onOpenNodeAssigner(cell.id)}
                    >
                      Nodes
                    </button>
                  )}
                  {(cell.tool_id.startsWith('dyn.') ||
                    cell.tool_id === 'model.configure' ||
                    cell.tool_id === 'mosaic.add_subnetwork') && (
                    <button
                      type="button"
                      className="btn-inline"
                      onClick={() => onOpenModelEditor(cell.id)}
                    >
                      Model Params
                    </button>
                  )}
                  {cell.tool_id === 'fit.bayesian_posterior' && (
                    <>
                      <button
                        type="button"
                        className="btn-inline"
                        onClick={() => onOpenParamSpace(cell.id, 0)}
                      >
                        Pick Param 0…
                      </button>
                      <button
                        type="button"
                        className="btn-inline"
                        onClick={() => onOpenParamSpace(cell.id, 1)}
                      >
                        Pick Param 1…
                      </button>
                    </>
                  )}
                  {(cell.tool_id === 'fit.run_adjoint' || cell.tool_id === 'fit.score_sweep') && (
                    <button
                      type="button"
                      className="btn-inline"
                      onClick={() => onOpenParamSpace(cell.id, 0)}
                    >
                      Pick Fit Param…
                    </button>
                  )}
                  {cell.tool_id === 'param.space' && (
                    <>
                      <button
                        type="button"
                        className="btn-inline"
                        onClick={() => onOpenParamSpace(cell.id, 0)}
                      >
                        Pick Axis 0…
                      </button>
                      <button
                        type="button"
                        className="btn-inline"
                        onClick={() => onOpenParamSpace(cell.id, 1)}
                      >
                        Pick Axis 1…
                      </button>
                    </>
                  )}
                  {cell.tool_id === 'data.import_file' && (
                    <button
                      type="button"
                      className="btn-inline"
                      onClick={() => {
                        uploadTargetCellRef.current = cell.id;
                        fileInputRef.current?.click();
                      }}
                    >
                      Upload File
                    </button>
                  )}
                  <button
                    type="button"
                    className="btn-inline"
                    onClick={() => void onForkBranch(cell.id, `Branch ${cell.id}`)}
                  >
                    Fork
                  </button>
                  <button
                    type="button"
                    className="btn-inline danger"
                    onClick={() => void onRemoveCell(cell.id)}
                  >
                    Delete
                  </button>
                </footer>
              </article>
            );
          })}
        </div>
      )}

      <input
        ref={fileInputRef}
        type="file"
        style={{ display: 'none' }}
        onChange={(e) => {
          const file = e.target.files?.[0];
          const cid = uploadTargetCellRef.current;
          if (file && cid) {
            void onUploadIntoCell(cid, file);
          }
          e.target.value = '';
        }}
      />

      {/* Tail-anchored bottom composer */}
      <div className="composer-dock">
        {suggestions.length > 0 && (
          <div className="suggest-strip">
            <span className="suggest-prefix">Next:</span>
            {suggestions.map((s) => (
              <button
                key={`${s.is_workflow ? 'wf' : 'tool'}:${s.id}`}
                type="button"
                className={`suggest-chip ${s.type_compatible ? 'compat' : ''}`}
                onClick={() => {
                  if (s.is_workflow) void onAddWorkflow(s.id, anchorId);
                  else void onAddCell(s.id, {}, anchorId);
                  setQuery('');
                }}
              >
                {s.is_workflow ? '⚡ ' : '+ '}
                {s.title}
              </button>
            ))}
          </div>
        )}
        <div className="composer-row">
          <input
            type="search"
            className="composer-input"
            placeholder="Add tool or workflow (e.g. phase plane, mosaic, sbi, fcd)..."
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter' && suggestions.length > 0) {
                const top = suggestions[0];
                if (top.is_workflow) void onAddWorkflow(top.id, anchorId);
                else void onAddCell(top.id, {}, anchorId);
                setQuery('');
              }
            }}
          />
          <button type="button" className="btn-catalog" onClick={onOpenToolComposer}>
            Catalog
          </button>
        </div>
      </div>
    </div>
  );
};
