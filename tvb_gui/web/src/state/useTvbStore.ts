import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  BrainMeshPayload,
  BuildBrainMeshOpts,
  CatalogItem,
  ConnectivityRegionInfo,
  DatatypeItem,
  ModelParamCatalogEntry,
  ProjectSummary,
  QueueNotice,
  QueueSnapshot,
  ResourceSnapshot,
  SessionListItem,
  SessionSnapshot,
  SuggestedItem,
  SweepParamEntry,
  ToolSpec,
  WorkflowSpec,
} from '../model/tvbModels';

export type AppTab = 'session' | 'data' | 'queue';

interface ToastItem {
  id: number;
  severity: number;
  title: string;
  body: string;
}

type PendingResolver = {
  resolve: (val: unknown) => void;
  reject: (err: Error) => void;
};

export function useTvbStore() {
  const workerRef = useRef<Worker | null>(null);
  const nextRpcId = useRef(1);
  const pendingRef = useRef<Map<number, PendingResolver>>(new Map());
  const nextToastId = useRef(1);
  const refreshEpochRef = useRef(0);

  const [ready, setReady] = useState(false);
  const [initError, setInitError] = useState<string | null>(null);
  const [darkTheme, setDarkTheme] = useState<boolean>(() => {
    try {
      const saved = localStorage.getItem('tvb_theme');
      if (saved === 'light') return false;
      if (saved === 'dark') return true;
    } catch {
      // ignore storage failure
    }
    return true;
  });
  const [activeTab, setActiveTab] = useState<AppTab>('session');
  const [activeProjectId, setActiveProjectId] = useState<number>(1);
  const [tools, setTools] = useState<ToolSpec[]>([]);
  const [workflows, setWorkflows] = useState<WorkflowSpec[]>([]);
  const [session, setSession] = useState<SessionSnapshot | null>(null);
  const [queue, setQueue] = useState<QueueSnapshot | null>(null);
  const [resources, setResources] = useState<ResourceSnapshot | null>(null);
  const [projects, setProjects] = useState<ProjectSummary[]>([]);
  const [datatypes, setDatatypes] = useState<DatatypeItem[]>([]);
  const [libraryItems, setLibraryItems] = useState<DatatypeItem[]>([]);
  const [catalog, setCatalog] = useState<CatalogItem[]>([]);
  const [sessionList, setSessionList] = useState<SessionListItem[]>([]);
  const [toasts, setToasts] = useState<ToastItem[]>([]);
  const [selectedCellId, setSelectedCellId] = useState<string | null>(null);
  const [liveProgress, setLiveProgress] = useState<{ status: string; progress01: number } | null>(null);

  const activeProjectIdRef = useRef(activeProjectId);
  activeProjectIdRef.current = activeProjectId;
  const selectedCellIdRef = useRef(selectedCellId);
  selectedCellIdRef.current = selectedCellId;
  const sessionRef = useRef(session);
  sessionRef.current = session;

  const pushToast = useCallback((severity: number, title: string, body: string) => {
    const tid = nextToastId.current++;
    setToasts((prev) => [...prev.slice(-3), { id: tid, severity, title, body }]);
    window.setTimeout(() => {
      setToasts((prev) => prev.filter((t) => t.id !== tid));
    }, 4500);
  }, []);

  const dismissToast = useCallback((id: number) => {
    setToasts((prev) => prev.filter((t) => t.id !== id));
  }, []);

  const callWorker = useCallback(<T = unknown>(method: string, args: unknown[] = [], transfers: Transferable[] = []): Promise<T> => {
    return new Promise<T>((resolve, reject) => {
      const worker = workerRef.current;
      if (!worker) {
        reject(new Error('Worker not ready'));
        return;
      }
      const id = nextRpcId.current++;
      pendingRef.current.set(id, {
        resolve: resolve as (val: unknown) => void,
        reject,
      });
      worker.postMessage({ id, method, args }, transfers);
    });
  }, []);

  const applyEventsAndNotices = useCallback(
    (eventsJson: string) => {
      try {
        const parsed = JSON.parse(eventsJson) as {
          notices?: QueueNotice[];
        };
        if (Array.isArray(parsed.notices)) {
          for (const n of parsed.notices) {
            pushToast(n.severity, n.title, n.body);
          }
        }
      } catch {
        // ignore parse errors
      }
    },
    [pushToast]
  );

  const refreshData = useCallback(async (pid?: number) => {
    const targetPid = pid ?? activeProjectIdRef.current;
    const epoch = ++refreshEpochRef.current;
    const [projStr, dtStr, libStr, catStr, sessStr, resStr, qStr] = await Promise.all([
      callWorker<string>('listProjectsJson'),
      callWorker<string>('listDatatypesJson', [targetPid, '']),
      callWorker<string>('projectLibraryJson'),
      callWorker<string>('listCatalogJson'),
      callWorker<string>('sessionListJson'),
      callWorker<string>('resourceSnapshotJson', [targetPid]),
      callWorker<string>('queueSnapshotJson'),
    ]);
    if (epoch !== refreshEpochRef.current) return;
    setProjects(JSON.parse(projStr));
    setDatatypes(JSON.parse(dtStr));
    setLibraryItems(JSON.parse(libStr));
    setCatalog(JSON.parse(catStr));
    setSessionList(JSON.parse(sessStr));
    setResources(JSON.parse(resStr));
    setQueue(JSON.parse(qStr));
  }, [callWorker]);

  const refreshDataRef = useRef(refreshData);
  refreshDataRef.current = refreshData;

  useEffect(() => {
    document.documentElement.dataset.theme = darkTheme ? 'dark' : 'light';
    try {
      localStorage.setItem('tvb_theme', darkTheme ? 'dark' : 'light');
    } catch {
      // ignore
    }
  }, [darkTheme]);

  useEffect(() => {
    const worker = new Worker(new URL('../worker/tvbEngine.worker.ts', import.meta.url), {
      type: 'module',
    });
    workerRef.current = worker;

    worker.onerror = (ev) => {
      const msg = ev.message || 'TVB WASM worker crashed unexpectedly.';
      for (const resolver of pendingRef.current.values()) {
        resolver.reject(new Error(msg));
      }
      pendingRef.current.clear();
      setInitError((prev) => prev ?? msg);
      pushToast(2, 'Engine Worker Error', msg);
    };

    worker.onmessageerror = () => {
      pushToast(2, 'Engine Message Error', 'Malformed structured-clone message from WASM worker.');
    };

    worker.onmessage = (ev: MessageEvent<Record<string, unknown>>) => {
      const msg = ev.data;
      if (msg.type === 'reply') {
        const id = Number(msg.id);
        const resolver = pendingRef.current.get(id);
        if (!resolver) return;
        pendingRef.current.delete(id);
        if (msg.ok) resolver.resolve(msg.result);
        else resolver.reject(new Error(String(msg.error || 'Worker RPC failed')));
      } else if (msg.type === 'push') {
        try {
          if (typeof msg.sessionJson === 'string') {
            setSession(JSON.parse(msg.sessionJson));
          }
          if (typeof msg.queueJson === 'string') {
            const q = JSON.parse(msg.queueJson) as QueueSnapshot;
            setQueue(q);
            if (!q.has_active) setLiveProgress(null);
          }
          if (typeof msg.eventsJson === 'string') {
            applyEventsAndNotices(msg.eventsJson);
          }
          const pushPid = typeof msg.projectId === 'number' ? msg.projectId : undefined;
          void refreshDataRef.current(pushPid).catch(() => {});
        } catch {
          // ignore transient push JSON issues
        }
      } else if (msg.type === 'progress') {
        setLiveProgress({
          status: String(msg.status ?? ''),
          progress01: Number(msg.progress01 ?? 0),
        });
      }
    };

    const wasmJsUrl = new URL('./wasm/tvb_studio_wasm.js', window.location.href).href;
    void callWorker<{
      handle: number;
      projectId: number;
      toolsJson: string;
      workflowsJson: string;
      sessionJson: string;
      queueJson: string;
    }>('init', [wasmJsUrl])
      .then(async (initRes) => {
        activeProjectIdRef.current = initRes.projectId;
        setActiveProjectId(initRes.projectId);
        setTools(JSON.parse(initRes.toolsJson));
        setWorkflows(JSON.parse(initRes.workflowsJson));
        setSession(JSON.parse(initRes.sessionJson));
        setQueue(JSON.parse(initRes.queueJson));
        await refreshDataRef.current(initRes.projectId);
        setReady(true);
      })
      .catch((err) => {
        setInitError(err instanceof Error ? err.message : String(err));
      });

    return () => {
      worker.terminate();
      workerRef.current = null;
      pendingRef.current.clear();
    };
  }, [applyEventsAndNotices, callWorker, pushToast]);

  // Periodic light resource refresh while active
  useEffect(() => {
    if (!ready) return;
    const id = window.setInterval(() => {
      void callWorker<string>('resourceSnapshotJson', [activeProjectIdRef.current])
        .then((s) => {
          setResources(JSON.parse(s));
        })
        .catch(() => {});
    }, 3000);
    return () => window.clearInterval(id);
  }, [ready, callWorker]);

  const toolsById = useMemo(() => {
    const map = new Map<string, ToolSpec>();
    for (const t of tools) map.set(t.id, t);
    return map;
  }, [tools]);
  const toolsByIdRef = useRef(toolsById);
  toolsByIdRef.current = toolsById;

  const actions = useMemo(() => ({
    toggleTheme: () => setDarkTheme((d) => !d),
    newSession: async (title: string) => {
      const snapStr = await callWorker<string>('sessionNew', [title]);
      setSession(JSON.parse(snapStr));
      await refreshData();
    },
    loadSessionById: async (id: string) => {
      const snapStr = await callWorker<string>('sessionLoadById', [id]);
      setSession(JSON.parse(snapStr));
      await refreshData();
    },
    setSessionTitle: async (title: string) => {
      const snapStr = await callWorker<string>('setSessionTitle', [title]);
      setSession(JSON.parse(snapStr));
      await refreshData();
    },
    bindProject: async (pid: number) => {
      activeProjectIdRef.current = pid;
      setActiveProjectId(pid);
      const snapStr = await callWorker<string>('bindProject', [pid]);
      setSession(JSON.parse(snapStr));
      await refreshData(pid);
    },
    createProject: async (name: string, desc: string) => {
      const resStr = await callWorker<string>('createProjectJson', [name, desc]);
      const parsed = JSON.parse(resStr) as { ok: boolean; project_id?: number; error?: string };
      if (parsed.ok && parsed.project_id) {
        activeProjectIdRef.current = parsed.project_id;
        setActiveProjectId(parsed.project_id);
        const snapStr = await callWorker<string>('bindProject', [parsed.project_id]);
        setSession(JSON.parse(snapStr));
        await refreshData(parsed.project_id);
      }
      return parsed;
    },
    deleteProject: async (pid: number) => {
      const resStr = await callWorker<string>('deleteProjectJson', [pid]);
      const parsed = JSON.parse(resStr) as { ok: boolean; error?: string };
      if (parsed.ok) {
        await refreshData();
      }
      return parsed;
    },
    addCell: async (toolId: string, params: Record<string, unknown> = {}, afterId = '', autoRun = true) => {
      const res = await callWorker<{ cellId: string; sessionJson: string }>('sessionAddCell', [
        toolId,
        JSON.stringify(params),
        afterId,
        autoRun,
      ]);
      setSession(JSON.parse(res.sessionJson));
      return res.cellId;
    },
    addWorkflow: async (wfId: string, afterId = '', autoRun = true) => {
      const res = await callWorker<{ cellIdsJson: string; sessionJson: string }>('sessionAddWorkflow', [
        wfId,
        afterId,
        autoRun,
      ]);
      setSession(JSON.parse(res.sessionJson));
      return JSON.parse(res.cellIdsJson) as string[];
    },
    removeCell: async (cellId: string) => {
      const res = await callWorker<{ removed: boolean; sessionJson: string }>('sessionRemoveCell', [cellId]);
      setSession(JSON.parse(res.sessionJson));
      if (selectedCellIdRef.current === cellId) setSelectedCellId(null);
      return res.removed;
    },
    setCellParam: async (cellId: string, paramName: string, val: unknown) => {
      if (
        (paramName === 'param_name' || paramName === 'param1' || paramName === 'param2') &&
        typeof val === 'string' &&
        val.length > 0
      ) {
        const cell = sessionRef.current?.cells.find((c) => c.id === cellId);
        const spec = cell ? toolsByIdRef.current.get(cell.tool_id) : undefined;
        const paramSpec = spec?.params.find((p) => p.name === paramName);
        if (cell && paramSpec?.kind === 'model_param') {
          const activeModel =
            (cell.params?.inherit_mosaic !== false &&
              typeof cell.payload?.model === 'string' &&
              cell.payload.model) ||
            (typeof cell.params?.model === 'string' && cell.params.model) ||
            'MontbrioPazoRoxin';
          const catStr = await callWorker<string>('modelCatalogParamsJson', [activeModel]);
          const catalog = JSON.parse(catStr) as ModelParamCatalogEntry[];
          const pm = catalog.find((m) => m.name === val);
          if (pm) {
            const lo = pm.hi > pm.lo ? pm.lo : pm.default_val - 2.0;
            const hi = pm.hi > pm.lo ? pm.hi : pm.default_val + 2.0;
            const patch: Record<string, unknown> = { [paramName]: val };
            if (paramName === 'param_name') {
              patch.p_min = lo;
              patch.p_max = hi;
            } else if (paramName === 'param1') {
              patch.p1_min = lo;
              patch.p1_max = hi;
            } else if (paramName === 'param2') {
              patch.p2_min = lo;
              patch.p2_max = hi;
            }
            const snapStr = await callWorker<string>('sessionSetCellParams', [
              cellId,
              JSON.stringify(patch),
            ]);
            setSession(JSON.parse(snapStr));
            return;
          }
        }
      }
      const snapStr = await callWorker<string>('sessionSetCellParam', [
        cellId,
        paramName,
        JSON.stringify(val),
      ]);
      setSession(JSON.parse(snapStr));
    },
    setCellParams: async (cellId: string, patch: Record<string, unknown>) => {
      const snapStr = await callWorker<string>('sessionSetCellParams', [
        cellId,
        JSON.stringify(patch),
      ]);
      setSession(JSON.parse(snapStr));
    },
    setCellModel: async (cellId: string, nextModel: string) => {
      const cell = sessionRef.current?.cells.find((c) => c.id === cellId);
      const spec = cell ? toolsByIdRef.current.get(cell.tool_id) : undefined;
      const hasParam = (name: string) => Boolean(spec?.params.some((p) => p.name === name));
      const patch: Record<string, unknown> = {
        model: nextModel,
        inherit_mosaic: false,
        dyn_range: '',
        params: {},
        model_params: {},
      };
      const catStr = await callWorker<string>('modelCatalogParamsJson', [nextModel]);
      const catalog = JSON.parse(catStr) as ModelParamCatalogEntry[];
      if (catalog.length > 0) {
        const pickBounds = (pm: ModelParamCatalogEntry): [number, number] =>
          pm.hi > pm.lo ? [pm.lo, pm.hi] : [pm.default_val - 2.0, pm.default_val + 2.0];
        const pickAlt = (avoid: string): ModelParamCatalogEntry => {
          for (const pref of ['I', 'a', 'G']) {
            if (pref !== avoid) {
              const found = catalog.find((m) => m.name === pref);
              if (found) return found;
            }
          }
          return catalog.find((m) => m.name !== avoid) ?? catalog[0];
        };
        if (cell?.tool_id.startsWith('dyn.')) {
          if (hasParam('param_name')) {
            const pm = catalog[0];
            const [lo, hi] = pickBounds(pm);
            patch.param_name = pm.name;
            if (hasParam('p_min')) patch.p_min = lo;
            if (hasParam('p_max')) patch.p_max = hi;
          }
          if (hasParam('param1')) {
            const pm1 = catalog[0];
            const [lo1, hi1] = pickBounds(pm1);
            patch.param1 = pm1.name;
            if (hasParam('p1_min')) patch.p1_min = lo1;
            if (hasParam('p1_max')) patch.p1_max = hi1;
            if (hasParam('param2')) {
              const pm2 = pickAlt(pm1.name);
              const [lo2, hi2] = pickBounds(pm2);
              patch.param2 = pm2.name;
              if (hasParam('p2_min')) patch.p2_min = lo2;
              if (hasParam('p2_max')) patch.p2_max = hi2;
            }
          } else if (hasParam('param2')) {
            const pm2 = pickAlt('');
            const [lo2, hi2] = pickBounds(pm2);
            patch.param2 = pm2.name;
            if (hasParam('p2_min')) patch.p2_min = lo2;
            if (hasParam('p2_max')) patch.p2_max = hi2;
          }
        }
        if (cell?.tool_id.startsWith('fit.')) {
          if (hasParam('param0_key')) patch.param0_key = `model.${catalog[0].name}`;
          if (hasParam('param1_key')) patch.param1_key = `model.${pickAlt(catalog[0].name).name}`;
          if (hasParam('param_path')) patch.param_path = `model.${catalog[0].name}`;
        }
      }
      const snapStr = await callWorker<string>('sessionSetCellParams', [
        cellId,
        JSON.stringify(patch),
      ]);
      setSession(JSON.parse(snapStr));
    },
    setCellBinding: async (cellId: string, port: string, target: string) => {
      const snapStr = await callWorker<string>('sessionSetCellBinding', [cellId, port, target]);
      setSession(JSON.parse(snapStr));
    },
    compatibleSources: async (cellId: string, port: string): Promise<string[]> => {
      const str = await callWorker<string>('sessionCompatibleSourcesJson', [cellId, port]);
      return JSON.parse(str);
    },
    runCell: async (cellId: string, cascade = true) => {
      const res = await callWorker<{ ok: boolean; sessionJson: string }>('sessionRunCell', [
        cellId,
        cascade,
      ]);
      setSession(JSON.parse(res.sessionJson));
      return res.ok;
    },
    runStale: async () => {
      const res = await callWorker<{ launched: number; sessionJson: string }>('sessionRunStale');
      setSession(JSON.parse(res.sessionJson));
      return res.launched;
    },
    forkBranch: async (afterId: string, name: string) => {
      const res = await callWorker<{ branchId: string; sessionJson: string }>('sessionForkBranch', [
        afterId,
        name,
      ]);
      setSession(JSON.parse(res.sessionJson));
      return res.branchId;
    },
    switchBranch: async (branchId: string) => {
      const res = await callWorker<{ ok: boolean; sessionJson: string }>('sessionSwitchBranch', [
        branchId,
      ]);
      setSession(JSON.parse(res.sessionJson));
      return res.ok;
    },
    renameBranch: async (branchId: string, newName: string) => {
      const res = await callWorker<{ ok: boolean; sessionJson: string }>('renameBranch', [
        branchId,
        newName,
      ]);
      setSession(JSON.parse(res.sessionJson));
      return res.ok;
    },
    setAutoRerunPolicy: async (enabled: boolean, thresholdMs: number, alwaysAll: boolean) => {
      const snapStr = await callWorker<string>('sessionSetAutoRerunPolicy', [
        enabled,
        thresholdMs,
        alwaysAll,
      ]);
      setSession(JSON.parse(snapStr));
    },
    suggestNext: async (anchorId: string, query: string): Promise<SuggestedItem[]> => {
      const str = await callWorker<string>('sessionSuggestNextJson', [anchorId, query]);
      return JSON.parse(str);
    },
    connectivityRegionsForCell: async (cellId: string): Promise<ConnectivityRegionInfo[]> => {
      const str = await callWorker<string>('connectivityRegionsJsonForCell', [cellId]);
      return JSON.parse(str);
    },
    availableSweepParams: async (cellId: string): Promise<SweepParamEntry[]> => {
      const str = await callWorker<string>('sessionAvailableSweepParamsJson', [cellId]);
      return JSON.parse(str);
    },
    defaultToolForDatatype: async (typeName: string): Promise<{ tool_id: string; port_name: string } | null> => {
      const str = await callWorker<string>('defaultToolForDatatypeJson', [typeName]);
      return str ? (JSON.parse(str) as { tool_id: string; port_name: string }) : null;
    },
    modelCatalogParams: async (modelName: string): Promise<ModelParamCatalogEntry[]> => {
      const str = await callWorker<string>('modelCatalogParamsJson', [modelName]);
      return JSON.parse(str);
    },
    renameDatatype: async (gid: string, title: string) => {
      const ok = await callWorker<boolean>('renameDatatypeGid', [gid, title]);
      await refreshData();
      return ok;
    },
    deleteDatatype: async (gid: string) => {
      const ok = await callWorker<boolean>('deleteDatatypeGid', [gid]);
      await refreshData();
      return ok;
    },
    importFile: async (file: File, cellId = '') => {
      const buf = new Uint8Array(await file.arrayBuffer());
      const res = await callWorker<{ resJson: string; sessionJson?: string }>(
        'importUploadedFile',
        [file.name, buf, cellId],
        [buf.buffer]
      );
      if (res.sessionJson) setSession(JSON.parse(res.sessionJson));
      await refreshData();
      return JSON.parse(res.resJson) as { ok: boolean; error?: string; message?: string };
    },
    createOfflineTestKit: async () => {
      const ok = await callWorker<boolean>('createOfflineTestKit', [activeProjectIdRef.current]);
      await refreshData();
      return ok;
    },
    launchStarterPackDownload: async () => {
      return callWorker<boolean>('launchStarterPackDownload', [activeProjectIdRef.current]);
    },
    launchCatalogDownload: async (itemId: string) => {
      return callWorker<boolean>('launchCatalogDownload', [itemId, activeProjectIdRef.current]);
    },
    queueAction: async (cmd: number, jobId = 0, delta = 0) => {
      const ok = await callWorker<boolean>('queueAction', [cmd, jobId, delta]);
      await refreshData();
      return ok;
    },
    buildBrainMesh: async (opts: BuildBrainMeshOpts) => {
      return callWorker<BrainMeshPayload | null>('buildBrainMesh', [
        opts.cellId,
        opts.surfGid,
        opts.rmGid,
        opts.connGid,
        opts.sensGid,
        opts.tractsGid,
        opts.tsGid,
        opts.mosaicJson,
        opts.mode,
        opts.splitHemi,
        opts.showEdges,
        opts.showBorders,
        opts.edgeThresh,
        opts.timeIdx,
        opts.stateVarIdx,
        opts.selectedRegion,
        opts.scalarMapGid ?? '',
        opts.overlayMode ?? 'Auto',
        opts.scalarRow ?? 0,
      ]);
    },
    updateBrainMeshColors: (cellId: string, timeIdx: number, stateVarIdx: number, selectedRegion: number) =>
      callWorker<Float32Array | null>('updateBrainMeshColors', [
        cellId,
        timeIdx,
        stateVarIdx,
        selectedRegion,
      ]),
    pickBrainRegion: (
      cellId: string,
      ox: number,
      oy: number,
      oz: number,
      dx: number,
      dy: number,
      dz: number
    ) => callWorker<number>('pickBrainRegion', [cellId, ox, oy, oz, dx, dy, dz]),
    exportDatatype: async (gid: string) => {
      const res = await callWorker<{ ok: boolean; filename?: string; bytes?: Uint8Array; error?: string }>(
        'exportDatatypeFile',
        [gid]
      );
      if (res.ok && res.bytes) {
        const blob = new Blob([new Uint8Array(res.bytes)], { type: 'application/octet-stream' });
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = res.filename || `${gid}.h5`;
        a.click();
        window.setTimeout(() => URL.revokeObjectURL(url), 1500);
      } else {
        pushToast(2, 'Export Failed', res.error || 'Could not export file');
      }
    },
    exportProjectZip: async (pid = activeProjectIdRef.current) => {
      const res = await callWorker<{ ok: boolean; filename?: string; bytes?: Uint8Array; error?: string }>(
        'exportProjectZip',
        [pid]
      );
      if (res.ok && res.bytes) {
        const blob = new Blob([new Uint8Array(res.bytes)], { type: 'application/zip' });
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = res.filename || 'tvb_project.zip';
        a.click();
        window.setTimeout(() => URL.revokeObjectURL(url), 1500);
      } else {
        pushToast(2, 'Export Failed', res.error || 'Could not export project ZIP');
      }
    },
  }), [callWorker, pushToast, refreshData]);

  return {
    ready,
    initError,
    darkTheme,
    activeTab,
    setActiveTab,
    activeProjectId,
    tools,
    toolsById,
    workflows,
    session,
    queue,
    resources,
    projects,
    datatypes,
    libraryItems,
    catalog,
    sessionList,
    toasts,
    dismissToast,
    selectedCellId,
    setSelectedCellId,
    liveProgress,
    refreshData,
    pushToast,
    actions,
  };
}
