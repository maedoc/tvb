import React, { useEffect, useMemo, useState } from 'react';
import {
  ConnectivityRegionInfo,
  DatatypeItem,
  datatypeMatchesFilter,
  formatBytes,
  isMatrixAnalysisType,
  isParamVisible,
  ModelParamCatalogEntry,
  SessionCell,
  SessionListItem,
  SessionSnapshot,
  SweepParamEntry,
  ToolParamSpec,
  ToolSpec,
  WorkflowSpec,
} from '../model/tvbModels';

interface SheetModalProps {
  title: string;
  onClose: () => void;
  children: React.ReactNode;
}

const SheetModal: React.FC<SheetModalProps> = ({ title, onClose, children }) => (
  <div className="sheet-backdrop" onClick={onClose}>
    <div className="sheet-panel" onClick={(e) => e.stopPropagation()}>
      <div className="sheet-header">
        <h3>{title}</h3>
        <button type="button" className="mini-btn" onClick={onClose}>
          Close
        </button>
      </div>
      <div className="sheet-body">{children}</div>
    </div>
  </div>
);

export const ToolComposerSheet: React.FC<{
  tools: ToolSpec[];
  workflows: WorkflowSpec[];
  onAddCell: (toolId: string) => void;
  onAddWorkflow: (wfId: string) => void;
  onClose: () => void;
}> = ({ tools, workflows, onAddCell, onAddWorkflow, onClose }) => {
  const [search, setSearch] = useState('');
  const [category, setCategory] = useState('all');

  const categories = useMemo(() => {
    const dynamic = Array.from(new Set(tools.map((t) => t.category.toLowerCase()).filter(Boolean))).sort();
    return ['all', 'workflows', ...dynamic];
  }, [tools]);

  const q = search.trim().toLowerCase();

  const filteredWorkflows = workflows.filter(
    (w) =>
      (category === 'all' || category === 'workflows') &&
      (!q || w.title.toLowerCase().includes(q) || w.description.toLowerCase().includes(q))
  );

  const filteredTools = tools.filter(
    (t) =>
      category !== 'workflows' &&
      (category === 'all' || t.category.toLowerCase() === category) &&
      (!q ||
        t.title.toLowerCase().includes(q) ||
        t.id.toLowerCase().includes(q) ||
        t.description.toLowerCase().includes(q))
  );

  return (
    <SheetModal title="Tool & Workflow Catalog" onClose={onClose}>
      <input
        type="search"
        className="search-input"
        placeholder="Search tools, models, analyzers, SBI..."
        value={search}
        onChange={(e) => setSearch(e.target.value)}
        autoFocus
      />
      <div className="chip-row scroll-x">
        {categories.map((c) => (
          <button
            key={c}
            type="button"
            className={`mini-chip ${category === c ? 'active' : ''}`}
            onClick={() => setCategory(c)}
          >
            {c}
          </button>
        ))}
      </div>

      {filteredWorkflows.length > 0 && (
        <>
          <div className="section-label">Workflows</div>
          <div className="card-list">
            {filteredWorkflows.map((wf) => (
              <button
                key={wf.id}
                type="button"
                className="wf-card"
                onClick={() => {
                  onAddWorkflow(wf.id);
                  onClose();
                }}
              >
                <div className="wf-head">
                  <span className="wf-title">⚡ {wf.title}</span>
                  <span className="badge">{wf.steps.length} steps</span>
                </div>
                <p className="wf-desc">{wf.description}</p>
              </button>
            ))}
          </div>
        </>
      )}

      <div className="section-label">Tools ({filteredTools.length})</div>
      <div className="card-list">
        {filteredTools.map((t) => (
          <button
            key={t.id}
            type="button"
            className="item-card clickable"
            onClick={() => {
              onAddCell(t.id);
              onClose();
            }}
          >
            <div className="item-title">{t.title}</div>
            <div className="item-meta">
              <span className="badge">{t.category}</span>
              <span className="mono-small">{t.id}</span>
            </div>
            <p className="muted-sm">{t.description}</p>
          </button>
        ))}
      </div>
    </SheetModal>
  );
};

const CUSTOM_EXPR_PRESETS: Record<string, Record<string, unknown>> = {
  FitzHughNagumo: {
    preset: 'FitzHughNagumo',
    model_name: 'CustomFHN',
    state_vars: 'V, W',
    parameters: 'a=0.7, b=0.8, tau=12.5, I_ext=0.5',
    equations: 'dV = V - (V*V*V)/3.0 - W + I_ext + c_0;\ndW = (V + a - b*W) / tau',
    cvar_indices: '0',
  },
  ThetaNeuron: {
    preset: 'ThetaNeuron',
    model_name: 'CustomTheta',
    state_vars: 'theta, I_syn',
    parameters: 'eta=-0.4, J=2.5, tau_s=4.0',
    equations:
      'let r = (1.0 - cos(theta));\ndtheta = (1.0 - cos(theta)) + (1.0 + cos(theta)) * (eta + J * I_syn + c_0);\ndI_syn = (-I_syn + r) / tau_s',
    cvar_indices: '0',
  },
  WilsonCowan2D: {
    preset: 'WilsonCowan2D',
    model_name: 'CustomWC',
    state_vars: 'E, I',
    parameters: 'w_ee=12.0, w_ei=10.0, w_ie=10.0, w_ii=2.0, P=1.25, Q=0.0, tau_e=10.0, tau_i=10.0',
    equations:
      'let se = 1.0 / (1.0 + exp(-(w_ee*E - w_ei*I + P + c_0)));\nlet si = 1.0 / (1.0 + exp(-(w_ie*E - w_ii*I + Q)));\ndE = (-E + se) / tau_e;\ndI = (-I + si) / tau_i',
    cvar_indices: '0',
  },
  RobinsonCorticothalamic: {
    preset: 'RobinsonCorticothalamic',
    model_name: 'CustomRobinson',
    state_vars: 'phi_e, dphi_e, V_e, V_t',
    parameters:
      'gamma_e=0.116, alpha=0.083, beta=0.77, nu_ee=1.2, nu_ei=-1.8, nu_es=0.8, nu_se=1.0, Q_max=0.34, theta_thr=13.0, sigma_r=3.8',
    equations:
      'let Q_e = Q_max / (1.0 + exp(-(V_e - theta_thr) / sigma_r));\nlet Q_t = Q_max / (1.0 + exp(-(V_t - theta_thr) / sigma_r));\ndphi_e = dphi_e;\nddphi_e = gamma_e * gamma_e * (Q_e - phi_e) - 2.0 * gamma_e * dphi_e;\ndV_e = alpha * beta * (nu_ee * phi_e + nu_ei * Q_e + nu_es * Q_t + c_0 - V_e);\ndV_t = alpha * beta * (nu_se * phi_e - V_t)',
    cvar_indices: '0',
  },
  SupHopfNormalForm: {
    preset: 'SupHopfNormalForm',
    model_name: 'CustomHopf',
    state_vars: 'x, y',
    parameters: 'a=0.25, omega=1.0',
    equations:
      'let r2 = x*x + y*y;\ndx = (a - r2)*x - omega*y + c_0;\ndy = omega*x + (a - r2)*y',
    cvar_indices: '0',
  },
};

export const CellInspectorSheet: React.FC<{
  cell: SessionCell;
  spec?: ToolSpec;
  compatibleSources: (cellId: string, port: string) => Promise<string[]>;
  loadModelCatalog: (modelName: string) => Promise<ModelParamCatalogEntry[]>;
  onSetParam: (key: string, val: unknown) => Promise<void>;
  onSetParams?: (patch: Record<string, unknown>) => Promise<void>;
  onSetModel?: (nextModel: string) => Promise<void>;
  onSetBinding: (port: string, target: string) => Promise<void>;
  onRun: () => Promise<boolean>;
  onClose: () => void;
}> = ({ cell, spec, compatibleSources, loadModelCatalog, onSetParam, onSetParams, onSetModel, onSetBinding, onRun, onClose }) => {
  const [compatMap, setCompatMap] = useState<Record<string, string[]>>({});
  const [drafts, setDrafts] = useState<Record<string, string>>({});
  const [sliderDrafts, setSliderDrafts] = useState<Record<string, number>>({});
  const [modelCatalog, setModelCatalog] = useState<ModelParamCatalogEntry[]>([]);

  const activeModel =
    (cell.params?.inherit_mosaic !== false &&
      typeof cell.payload?.model === 'string' &&
      cell.payload.model) ||
    (typeof cell.params?.model === 'string' && cell.params.model) ||
    'MontbrioPazoRoxin';

  const hasModelParam = Boolean(spec?.params.some((p) => p.kind === 'model_param'));

  useEffect(() => {
    setDrafts({});
    setSliderDrafts({});
  }, [cell.id]);

  useEffect(() => {
    if (!hasModelParam) return;
    let cancelled = false;
    void loadModelCatalog(activeModel).then((list) => {
      if (!cancelled) setModelCatalog(list);
    });
    return () => {
      cancelled = true;
    };
  }, [hasModelParam, activeModel, loadModelCatalog]);

  useEffect(() => {
    if (!spec) return;
    let cancelled = false;
    const refParams = spec.params.filter((p) => p.kind === 'datatype_ref');
    void Promise.all(
      refParams.map(async (p) => [p.name, await compatibleSources(cell.id, p.name)] as const)
    ).then((pairs) => {
      if (cancelled) return;
      const next: Record<string, string[]> = {};
      for (const [k, list] of pairs) next[k] = list;
      setCompatMap(next);
    });
    return () => {
      cancelled = true;
    };
  }, [cell.id, spec, compatibleSources]);

  const renderParam = (p: ToolParamSpec) => {
    if (!isParamVisible(p, cell.params ?? {}, spec)) return null;
    const val = cell.params?.[p.name] ?? p.default;

    if (p.kind === 'datatype_ref') {
      const bound = cell.input_bindings?.[p.name] ?? '';
      const opts = compatMap[p.name] ?? [];
      return (
        <div key={p.name} className="param-row">
          <label>{p.label || p.name}</label>
          <select
            value={bound}
            onChange={(e) => void onSetBinding(p.name, e.target.value)}
          >
            <option value="">-- auto / unbound --</option>
            {opts.map((o) => (
              <option key={o} value={o}>
                {o}
              </option>
            ))}
          </select>
        </div>
      );
    }

    if (p.kind === 'bool') {
      return (
        <label key={p.name} className="param-check">
          <input
            type="checkbox"
            checked={Boolean(val)}
            onChange={(e) => void onSetParam(p.name, e.target.checked)}
          />
          <span>{p.label || p.name}</span>
        </label>
      );
    }

    if (p.kind === 'enum' && p.choices && p.choices.length > 0) {
      const selected = p.name === 'model' ? activeModel : String(val ?? p.choices[0]);
      return (
        <div key={p.name} className="param-row">
          <label>{p.label || p.name}</label>
          <select
            value={selected}
            onChange={(e) => {
              const nextVal = e.target.value;
              if (p.name === 'model' && onSetModel) {
                void onSetModel(nextVal);
                return;
              }
              if (cell.tool_id === 'model.configure' && p.name === 'preset' && onSetParams) {
                if (nextVal !== 'custom') {
                  setDrafts((d) => {
                    const nd = { ...d };
                    delete nd.label;
                    return nd;
                  });
                  void onSetParams({ preset: nextVal, params: {}, label: '' });
                  return;
                }
              }
              if (cell.tool_id === 'model.custom_expr' && p.name === 'preset' && onSetParams) {
                const presetPatch = CUSTOM_EXPR_PRESETS[nextVal];
                if (presetPatch) {
                  setDrafts((d) => {
                    const nd = { ...d };
                    delete nd.model_name;
                    delete nd.state_vars;
                    delete nd.parameters;
                    delete nd.equations;
                    delete nd.cvar_indices;
                    return nd;
                  });
                  void onSetParams(presetPatch);
                  return;
                }
              }
              void onSetParam(p.name, nextVal);
            }}
          >
            {p.choices.map((ch) => (
              <option key={ch} value={ch}>
                {ch}
              </option>
            ))}
          </select>
        </div>
      );
    }

    if (p.kind === 'model_param' && modelCatalog.length > 0) {
      const curName = String(val ?? modelCatalog[0].name);
      return (
        <div key={p.name} className="param-row">
          <label>{p.label || p.name}</label>
          <select
            value={curName}
            onChange={(e) => void onSetParam(p.name, e.target.value)}
          >
            {modelCatalog.map((mp) => (
              <option key={mp.name} value={mp.name}>
                {mp.name} — {mp.label}
              </option>
            ))}
            {!modelCatalog.some((mp) => mp.name === curName) && (
              <option value={curName}>{curName}</option>
            )}
          </select>
        </div>
      );
    }

    if ((p.kind === 'float' || p.kind === 'int') && p.has_range) {
      const liveVal = sliderDrafts[p.name] ?? Number(val ?? 0);
      const commitSlider = (v: number) => {
        if (!Number.isFinite(v)) return;
        const nextVal = p.kind === 'int' ? Math.round(v) : v;
        void onSetParam(p.name, nextVal);
      };
      return (
        <div key={p.name} className="param-row">
          <div className="param-label-row">
            <label>{p.label || p.name}</label>
            <span className="mono-small">
              {p.kind === 'int' ? Math.round(liveVal) : liveVal.toFixed(3)}
            </span>
          </div>
          <input
            type="range"
            min={p.min}
            max={p.max}
            step={p.kind === 'int' ? 1 : (p.max - p.min) / 100}
            value={liveVal}
            onChange={(e) => {
              const v = p.kind === 'int' ? parseInt(e.target.value, 10) : parseFloat(e.target.value);
              setSliderDrafts((s) => ({ ...s, [p.name]: v }));
            }}
            onPointerUp={(e) => commitSlider(parseFloat((e.target as HTMLInputElement).value))}
            onBlur={(e) => commitSlider(parseFloat(e.target.value))}
          />
        </div>
      );
    }

    const isObjVal = val !== null && typeof val === 'object';
    const strVal = drafts[p.name] ?? (isObjVal ? JSON.stringify(val) : String(val ?? ''));
    if (p.multiline) {
      return (
        <div key={p.name} className="param-row">
          <label>{p.label || p.name}</label>
          <textarea
            rows={5}
            style={{ width: '100%', fontFamily: 'monospace', fontSize: 12 }}
            value={strVal}
            onChange={(e) => setDrafts((d) => ({ ...d, [p.name]: e.target.value }))}
          />
          <button
            type="button"
            className="mini-btn"
            style={{ marginTop: 4 }}
            onClick={() => void onSetParam(p.name, drafts[p.name] ?? strVal)}
          >
            Apply
          </button>
        </div>
      );
    }
    return (
      <div key={p.name} className="param-row">
        <label>{p.label || p.name}</label>
        <div className="inline-edit">
          <input
            type="text"
            value={strVal}
            onChange={(e) => setDrafts((d) => ({ ...d, [p.name]: e.target.value }))}
          />
          <button
            type="button"
            className="mini-btn"
            onClick={() => {
              const raw = drafts[p.name] ?? strVal;
              if (p.kind === 'float') {
                const n = parseFloat(raw);
                if (Number.isFinite(n)) void onSetParam(p.name, n);
              } else if (p.kind === 'int') {
                const n = parseInt(raw, 10);
                if (Number.isFinite(n)) void onSetParam(p.name, n);
              } else if (isObjVal) {
                try {
                  const parsed = JSON.parse(raw);
                  if (parsed && typeof parsed === 'object') {
                    void onSetParam(p.name, parsed);
                  }
                } catch {
                  // ignore malformed JSON edit
                }
              } else {
                void onSetParam(p.name, raw);
              }
            }}
          >
            Apply
          </button>
        </div>
      </div>
    );
  };

  return (
    <SheetModal title={`Cell #${cell.seq_num}: ${cell.title || cell.tool_id}`} onClose={onClose}>
      {spec?.description && <p className="muted-sm">{spec.description}</p>}
      <div className="sheet-actions-top">
        <button
          type="button"
          className="btn primary"
          onClick={() => {
            void onRun();
            onClose();
          }}
        >
          Run Cell &amp; Downstream
        </button>
      </div>
      <div className="param-list">{spec?.params.map(renderParam)}</div>
      {cell.logs.length > 0 && (
        <>
          <div className="section-label">Execution Logs</div>
          <pre className="log-box">{cell.logs.join('\n')}</pre>
        </>
      )}
    </SheetModal>
  );
};

export const NodeAssignerSheet: React.FC<{
  cell: SessionCell;
  loadRegions: (cellId: string) => Promise<ConnectivityRegionInfo[]>;
  onSaveIndices: (indices: number[]) => Promise<void>;
  onClose: () => void;
}> = ({ cell, loadRegions, onSaveIndices, onClose }) => {
  const [regions, setRegions] = useState<ConnectivityRegionInfo[]>([]);
  const [selected, setSelected] = useState<Set<number>>(new Set());
  const [search, setSearch] = useState('');

  useEffect(() => {
    let cancelled = false;
    void loadRegions(cell.id).then((list) => {
      if (cancelled) return;
      setRegions(list);
      const initSel = list.filter((r) => r.selected).map((r) => r.idx);
      setSelected(new Set(initSel));
    });
    return () => {
      cancelled = true;
    };
  }, [cell.id, loadRegions]);

  const toggle = (idx: number) => {
    setSelected((prev) => {
      const next = new Set(prev);
      if (next.has(idx)) next.delete(idx);
      else next.add(idx);
      return next;
    });
  };

  const q = search.trim().toLowerCase();
  const visibleRegions = useMemo(
    () =>
      !q
        ? regions
        : regions.filter(
            (r) =>
              r.label.toLowerCase().includes(q) ||
              String(r.idx).includes(q) ||
              r.hemi.toLowerCase().includes(q) ||
              r.owner.toLowerCase().includes(q)
          ),
    [regions, q]
  );

  return (
    <SheetModal title="Subnetwork Node Assigner" onClose={onClose}>
      <input
        type="search"
        className="search-input"
        placeholder="Filter regions by name, index, hemi, owner..."
        value={search}
        onChange={(e) => setSearch(e.target.value)}
        style={{ marginBottom: '8px' }}
      />
      <div className="chip-row" style={{ marginBottom: '10px', flexWrap: 'wrap' }}>
        <button
          type="button"
          className="mini-btn"
          onClick={() => setSelected(new Set(regions.map((r) => r.idx)))}
        >
          All
        </button>
        <button
          type="button"
          className="mini-btn"
          onClick={() => setSelected(new Set(regions.filter((r) => !r.owner).map((r) => r.idx)))}
        >
          Free
        </button>
        <button
          type="button"
          className="mini-btn"
          onClick={() => setSelected(new Set(regions.filter((r) => r.cortical).map((r) => r.idx)))}
        >
          Cortical
        </button>
        <button
          type="button"
          className="mini-btn"
          onClick={() => setSelected(new Set(regions.filter((r) => !r.cortical).map((r) => r.idx)))}
        >
          Subcortical
        </button>
        <button
          type="button"
          className="mini-btn"
          onClick={() =>
            setSelected(
              new Set(
                regions
                  .filter(
                    (r) =>
                      r.hemi.toUpperCase() === 'L' || r.label.toLowerCase().startsWith('l')
                  )
                  .map((r) => r.idx)
              )
            )
          }
        >
          Left Hemi
        </button>
        <button
          type="button"
          className="mini-btn"
          onClick={() =>
            setSelected(
              new Set(
                regions
                  .filter(
                    (r) =>
                      r.hemi.toUpperCase() === 'R' || r.label.toLowerCase().startsWith('r')
                  )
                  .map((r) => r.idx)
              )
            )
          }
        >
          Right Hemi
        </button>
        <button type="button" className="mini-btn" onClick={() => setSelected(new Set())}>
          None
        </button>
      </div>
      <div className="node-grid">
        {visibleRegions.map((r) => (
          <button
            key={r.idx}
            type="button"
            className={`node-pill ${selected.has(r.idx) ? 'active' : ''}`}
            onClick={() => toggle(r.idx)}
            title={r.owner ? `Assigned: ${r.owner}` : r.hemi}
          >
            {r.idx}: {r.label}
            {r.owner ? ` [${r.owner}]` : ''}
          </button>
        ))}
      </div>
      <div className="sheet-actions-bottom">
        <button
          type="button"
          className="btn primary"
          onClick={() => {
            void onSaveIndices(Array.from(selected).sort((a, b) => a - b));
            onClose();
          }}
        >
          Apply {selected.size} Region(s)
        </button>
      </div>
    </SheetModal>
  );
};

export const ModelParamEditorSheet: React.FC<{
  cell: SessionCell;
  loadCatalog: (modelName: string) => Promise<ModelParamCatalogEntry[]>;
  onSaveParamsPatch: (patch: Record<string, unknown>) => Promise<void>;
  onClose: () => void;
}> = ({ cell, loadCatalog, onSaveParamsPatch, onClose }) => {
  const modelName =
    (cell.params?.inherit_mosaic !== false &&
      typeof cell.payload?.model === 'string' &&
      cell.payload.model) ||
    String(cell.params?.model ?? 'Generic2dOscillator');
  const paramKey = cell.tool_id === 'mosaic.add_subnetwork' ? 'model_params' : 'params';
  const [entries, setEntries] = useState<ModelParamCatalogEntry[]>([]);
  const [vals, setVals] = useState<Record<string, number>>(() => {
    const raw = cell.params?.[paramKey];
    if (raw && typeof raw === 'object' && !Array.isArray(raw)) {
      return { ...(raw as Record<string, number>) };
    }
    if (typeof raw === 'string' && raw.trim().startsWith('{')) {
      try {
        return JSON.parse(raw) as Record<string, number>;
      } catch {
        return {};
      }
    }
    return {};
  });

  useEffect(() => {
    void loadCatalog(modelName).then(setEntries);
  }, [modelName, loadCatalog]);

  return (
    <SheetModal title={`Neural Mass Parameters (${modelName})`} onClose={onClose}>
      <div className="param-list">
        {entries.map((p) => {
          const v = vals[p.name] ?? p.default_val;
          return (
            <div key={p.name} className="param-row">
              <div className="param-label-row">
                <label>{p.label || p.name}</label>
                <span className="mono-small">{v.toFixed(3)}</span>
              </div>
              <input
                type="range"
                min={p.lo}
                max={p.hi}
                step={p.step > 0 ? p.step : (p.hi - p.lo) / 100}
                value={v}
                onChange={(e) => setVals((prev) => ({ ...prev, [p.name]: parseFloat(e.target.value) }))}
              />
              {p.doc && <div className="muted-sm">{p.doc}</div>}
            </div>
          );
        })}
      </div>
      <div className="sheet-actions-bottom">
        <button
          type="button"
          className="btn primary"
          onClick={() => {
            void onSaveParamsPatch({ [paramKey]: vals });
            onClose();
          }}
        >
          Apply Parameters
        </button>
      </div>
    </SheetModal>
  );
};

export const SessionsSheet: React.FC<{
  sessions: SessionListItem[];
  activeSessionId?: string;
  onNewSession: (title: string) => Promise<void>;
  onLoadSession: (id: string) => Promise<void>;
  onClose: () => void;
}> = ({ sessions, activeSessionId, onNewSession, onLoadSession, onClose }) => {
  const [title, setTitle] = useState('');
  return (
    <SheetModal title="Saved Sessions" onClose={onClose}>
      <form
        className="inline-form"
        onSubmit={(e) => {
          e.preventDefault();
          void onNewSession(title.trim() || 'Untitled Session').then(onClose);
        }}
      >
        <input
          type="text"
          placeholder="New session title..."
          value={title}
          onChange={(e) => setTitle(e.target.value)}
        />
        <button type="submit" className="btn primary">
          + New
        </button>
      </form>
      <div className="card-list">
        {sessions.map((s) => (
          <button
            key={s.id}
            type="button"
            className={`item-card clickable ${s.id === activeSessionId ? 'active-border' : ''}`}
            onClick={() => {
              void onLoadSession(s.id).then(onClose);
            }}
          >
            <div className="item-title">{s.title}</div>
            <div className="item-meta">
              <span className="badge">{s.active_branch}</span>
              <span>{s.updated_at}</span>
            </div>
          </button>
        ))}
      </div>
    </SheetModal>
  );
};

export const ParamSpacePickerSheet: React.FC<{
  cell: SessionCell;
  axisIndex: 0 | 1;
  loadSweepParams: (cellId: string) => Promise<SweepParamEntry[]>;
  loadModelCatalog: (modelName: string) => Promise<ModelParamCatalogEntry[]>;
  onSelect: (patch: Record<string, unknown>) => Promise<void>;
  onClose: () => void;
}> = ({ cell, axisIndex, loadSweepParams, loadModelCatalog, onSelect, onClose }) => {
  const [query, setQuery] = useState('');
  const [entries, setEntries] = useState<SweepParamEntry[]>([]);
  const [loading, setLoading] = useState(true);

  const isFitBayesian = cell.tool_id === 'fit.bayesian_posterior';
  const isFitSingle = cell.tool_id === 'fit.run_adjoint' || cell.tool_id === 'fit.score_sweep';
  const isFitTool = isFitBayesian || isFitSingle;

  const keyField = isFitBayesian
    ? axisIndex === 0
      ? 'param0_key'
      : 'param1_key'
    : isFitSingle
      ? 'param_path'
      : axisIndex === 0
        ? 'axis0_key'
        : 'axis1_key';
  const loField = axisIndex === 0 ? 'axis0_lo' : 'axis1_lo';
  const hiField = axisIndex === 0 ? 'axis0_hi' : 'axis1_hi';
  const currentKey = String(cell.params?.[keyField] ?? '');
  const allowNone = (cell.tool_id === 'param.space' || isFitBayesian) && axisIndex === 1;

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    const load = async () => {
      if (isFitTool) {
        const modelName =
          (typeof cell.payload?.model === 'string' && cell.payload.model) ||
          (typeof cell.params?.model === 'string' && cell.params.model) ||
          'MontbrioPazoRoxin';
        const base: SweepParamEntry[] = [
          {
            key: 'coupling_scale',
            label: 'coupling_scale',
            category: 'global',
            default_val: 1.0,
            lo: 0.1,
            hi: 3.0,
            description: 'Global projection coupling multiplier',
          },
          {
            key: 'cv',
            label: 'cv',
            category: 'global',
            default_val: 4.0,
            lo: 1.0,
            hi: 12.0,
            description: 'Axonal conduction velocity (mm/ms)',
          },
        ];
        const cat = await loadModelCatalog(modelName);
        for (const mp of cat) {
          base.push({
            key: `model.${mp.name}`,
            label: `${modelName}.${mp.name}`,
            category: modelName,
            default_val: mp.default_val,
            lo: mp.hi > mp.lo ? mp.lo : mp.default_val - 2.0,
            hi: mp.hi > mp.lo ? mp.hi : mp.default_val + 2.0,
            description: mp.doc || mp.label,
          });
        }
        return base;
      }
      return loadSweepParams(cell.id);
    };
    void load().then((list) => {
      if (!cancelled) {
        setEntries(list);
        setLoading(false);
      }
    });
    return () => {
      cancelled = true;
    };
  }, [cell.id, cell.payload?.model, cell.params?.model, isFitTool, loadModelCatalog, loadSweepParams]);

  const q = query.trim().toLowerCase();
  const filtered = entries.filter(
    (e) =>
      !q ||
      e.key.toLowerCase().includes(q) ||
      e.label.toLowerCase().includes(q) ||
      e.category.toLowerCase().includes(q) ||
      e.description.toLowerCase().includes(q)
  );

  const modalTitle = isFitBayesian
    ? `Pick Fit Parameter ${axisIndex}`
    : isFitSingle
      ? 'Pick Fit Parameter'
      : `Pick Sweep Axis ${axisIndex} Parameter`;

  return (
    <SheetModal title={modalTitle} onClose={onClose}>
      <input
        type="search"
        className="search-input"
        placeholder="Fuzzy search parameters (e.g. coupling, cv, eta, tau)..."
        value={query}
        onChange={(e) => setQuery(e.target.value)}
        autoFocus
      />
      <div className="card-list">
        {allowNone && (
          <button
            type="button"
            className={`item-card clickable ${!currentKey || currentKey === 'none' ? 'active-border' : ''}`}
            onClick={() => {
              void onSelect({ [keyField]: 'none' });
              onClose();
            }}
          >
            <div className="item-title">{isFitTool ? '(none — 1D inference)' : '(none — 1D sweep)'}</div>
            <div className="muted-sm">
              {isFitTool ? 'Disable second parameter for 1D Bayesian fitting' : 'Disable second axis for a 1D parameter sweep'}
            </div>
          </button>
        )}
        {loading ? (
          <p className="muted">Loading parameters...</p>
        ) : filtered.length === 0 ? (
          <p className="muted">
            {isFitTool ? 'No matching model parameters.' : 'No matching parameters. Bind a MosaicConfig upstream first.'}
          </p>
        ) : (
          filtered.map((p) => (
            <button
              key={p.key}
              type="button"
              className={`item-card clickable ${p.key === currentKey ? 'active-border' : ''}`}
              onClick={() => {
                const patch: Record<string, unknown> = isFitTool
                  ? { [keyField]: p.key }
                  : {
                      [keyField]: p.key,
                      [loField]: p.lo,
                      [hiField]: p.hi,
                    };
                void onSelect(patch);
                onClose();
              }}
            >
              <div className="item-title">
                {p.key}{' '}
                <span className="badge">{p.category}</span>
              </div>
              <div className="item-meta">
                <span>default {p.default_val.toFixed(3)}</span>
                <span>range [{p.lo.toFixed(3)}, {p.hi.toFixed(3)}]</span>
              </div>
              {p.description && <div className="muted-sm">{p.description}</div>}
            </button>
          ))
        )}
      </div>
    </SheetModal>
  );
};

export const ProjectLibrarySheet: React.FC<{
  items: DatatypeItem[];
  focusedCell?: SessionCell | null;
  focusedToolSpec?: ToolSpec;
  onBindToCell?: (cellId: string, port: string, gid: string) => Promise<void>;
  onSpawnToolForDatatype: (dt: DatatypeItem) => Promise<void>;
  onClose: () => void;
}> = ({ items, focusedCell, focusedToolSpec, onBindToCell, onSpawnToolForDatatype, onClose }) => {
  const [query, setQuery] = useState('');
  const [category, setCategory] = useState('All');
  const categories = ['All', 'Regimes', 'Connectomes', 'Mosaics', 'TimeSeries', 'Analyses', 'Sweeps', 'Posteriors'];

  const refPorts = useMemo(
    () => (focusedToolSpec?.params ?? []).filter((p) => p.kind === 'datatype_ref'),
    [focusedToolSpec]
  );

  const filtered = useMemo(() => {
    const catItems = items.filter((d) => {
      const t = d.type || d.type_name || '';
      switch (category) {
        case 'Regimes':
          return t.includes('Regime') || t.includes('DynamicsRange');
        case 'Connectomes':
          return t.includes('Connectivity') || t.includes('Surface') || t.includes('RegionMapping');
        case 'Mosaics':
          return t.includes('Mosaic');
        case 'TimeSeries':
          return t.includes('TimeSeries');
        case 'Analyses':
          return isMatrixAnalysisType(t) || t.includes('Graph') || t.includes('Fcd');
        case 'Sweeps':
          return t.includes('Sweep') || t.includes('Pse');
        case 'Posteriors':
          return t.includes('Posterior') || t.includes('Calibration') || t.includes('Bank');
        default:
          return true;
      }
    });
    const q = query.trim().toLowerCase();
    if (!q) return catItems;
    return catItems.filter(
      (d) =>
        (d.title || '').toLowerCase().includes(q) ||
        (d.type || '').toLowerCase().includes(q) ||
        (d.gid || '').toLowerCase().includes(q)
    );
  }, [items, query, category]);

  return (
    <SheetModal title={`Project Datatype Library (${items.length})`} onClose={onClose}>
      <input
        type="search"
        className="search-input"
        placeholder="Search datatypes across sessions..."
        value={query}
        onChange={(e) => setQuery(e.target.value)}
      />
      <div className="chip-row scroll-x">
        {categories.map((c) => (
          <button
            key={c}
            type="button"
            className={`mini-chip ${category === c ? 'active' : ''}`}
            onClick={() => setCategory(c)}
          >
            {c}
          </button>
        ))}
      </div>
      <div className="card-list">
        {filtered.length === 0 ? (
          <p className="muted">No matching datatypes saved in this project.</p>
        ) : (
          filtered.map((d) => {
            const actualType = d.type || d.type_name || '';
            const matchingPorts =
              focusedCell && onBindToCell
                ? refPorts.filter((p) => datatypeMatchesFilter(actualType, p.datatype_filter || ''))
                : [];
            return (
              <div key={d.gid} className="item-card">
                <div className="item-title">{d.title}</div>
                <div className="item-meta">
                  <span className="badge">{d.type}</span>
                  <span>{d.shape_summary}</span>
                  <span>{formatBytes(d.disk_size)}</span>
                </div>
                <div className="item-actions">
                  <button
                    type="button"
                    className="btn-inline primary"
                    onClick={() => {
                      void onSpawnToolForDatatype(d).then(onClose);
                    }}
                  >
                    Open in Session
                  </button>
                  {focusedCell && onBindToCell && matchingPorts.map((mp) => (
                    <button
                      key={mp.name}
                      type="button"
                      className="btn-inline"
                      title={`Bind to Cell #${focusedCell.seq_num} (${mp.label || mp.name})`}
                      onClick={() => {
                        void onBindToCell(focusedCell.id, mp.name, d.gid).then(onClose);
                      }}
                    >
                      {matchingPorts.length === 1
                        ? 'Bind to Focused Cell'
                        : `Bind → ${mp.name}`}
                    </button>
                  ))}
                </div>
              </div>
            );
          })
        )}
      </div>
    </SheetModal>
  );
};

export const PolicySheet: React.FC<{
  session: SessionSnapshot;
  onUpdate: (enabled: boolean, thresholdMs: number, alwaysAll: boolean) => Promise<void>;
  onClose: () => void;
}> = ({ session, onUpdate, onClose }) => {
  const [enabled, setEnabled] = useState(session.policy.enabled);
  const [thresholdMs, setThresholdMs] = useState(session.policy.threshold_ms);
  const [alwaysAll, setAlwaysAll] = useState(session.policy.always_rerun_all);
  return (
    <SheetModal title="Auto-Rerun Reactivity Policy" onClose={onClose}>
      <label className="param-check">
        <input
          type="checkbox"
          checked={enabled}
          onChange={(e) => setEnabled(e.target.checked)}
        />
        <span>Auto-rerun downstream fast cells when edited</span>
      </label>
      <div className="param-row" style={{ marginTop: '10px' }}>
        <div className="param-label-row">
          <label>Auto-rerun threshold (ms)</label>
          <span className="mono-small">{Math.round(thresholdMs)} ms</span>
        </div>
        <input
          type="range"
          min={100}
          max={5000}
          step={100}
          value={thresholdMs}
          onChange={(e) => setThresholdMs(Number(e.target.value))}
        />
      </div>
      <label className="param-check" style={{ marginTop: '10px' }}>
        <input
          type="checkbox"
          checked={alwaysAll}
          onChange={(e) => setAlwaysAll(e.target.checked)}
        />
        <span>Always rerun heavy queued cells automatically</span>
      </label>
      <div className="sheet-actions-bottom">
        <button
          type="button"
          className="btn primary"
          onClick={() => {
            void onUpdate(enabled, thresholdMs, alwaysAll).then(onClose);
          }}
        >
          Save Policy
        </button>
      </div>
    </SheetModal>
  );
};
