/// <reference lib="webworker" />

interface EmbindModule {
  FS: {
    mkdirTree(path: string): void;
    writeFile(path: string, data: Uint8Array): void;
    unlink(path: string): void;
    mount(fs: unknown, opts: Record<string, unknown>, mountpoint: string): void;
    syncfs(populate: boolean, callback: (err: unknown) => void): void;
  };
  IDBFS: unknown;
  init(storageRoot: string): number;
  destroy(handle: number): void;
  defaultProjectId(handle: number): number;
  bindProject(handle: number, projectId: number): void;
  workbenchToolsJson(handle: number): string;
  workbenchWorkflowsJson(handle: number): string;
  sessionNew(handle: number, title: string): string;
  sessionLoadLatest(handle: number): string;
  sessionLoadById(handle: number, id: string): string;
  sessionListJson(handle: number): string;
  sessionSnapshotJson(handle: number): string;
  sessionAddCell(handle: number, toolId: string, paramsJson: string, afterId: string, autoRun: boolean): string;
  sessionAddWorkflow(handle: number, wfId: string, afterId: string, autoRun: boolean): string;
  sessionRemoveCell(handle: number, cellId: string): boolean;
  sessionSetCellParam(handle: number, cellId: string, paramName: string, valJson: string): void;
  sessionSetCellParams(handle: number, cellId: string, paramsJson: string): boolean;
  sessionSetCellBinding(handle: number, cellId: string, port: string, target: string): void;
  sessionCompatibleSourcesJson(handle: number, cellId: string, port: string): string;
  sessionRunCell(handle: number, cellId: string, cascadeOrForce: boolean, blocking: boolean): boolean;
  sessionRunStale(handle: number): number;
  sessionRunAllBlocking(handle: number): boolean;
  sessionPollAsync(handle: number): boolean;
  sessionForkBranch(handle: number, afterId: string, name: string): string;
  sessionSwitchBranch(handle: number, branchId: string): boolean;
  sessionSetAutoRerunPolicy(handle: number, enabled: boolean, thresholdMs: number, alwaysAll: boolean): void;
  sessionSuggestNextJson(handle: number, anchorId: string, query: string): string;
  sessionSave(handle: number): boolean;
  setSessionTitle(handle: number, title: string): void;
  renameBranch(handle: number, branchId: string, newName: string): boolean;
  connectivityRegionsJsonForCell(handle: number, cellId: string): string;
  sessionAvailableSweepParamsJson(handle: number, cellId: string): string;
  defaultToolForDatatypeJson(typeName: string): string;
  modelCatalogParamsJson(modelName: string): string;
  projectLibraryJson(handle: number): string;
  renameDatatypeGid(handle: number, gid: string, newTitle: string): boolean;
  deleteDatatypeGid(handle: number, gid: string): boolean;
  importFileIntoCell(handle: number, cellId: string, path: string): string;
  listProjectsJson(handle: number): string;
  createProjectJson(handle: number, name: string, desc: string): string;
  deleteProjectJson(handle: number, projectId: number): string;
  listDatatypesJson(handle: number, projectId: number, filter: string): string;
  provenanceEdgesJson(handle: number, projectId: number): string;
  importFileJson(handle: number, projectId: number, path: string): string;
  createOfflineTestKit(handle: number, projectId: number): boolean;
  regionLabelsJson(handle: number, connGid: string): string;
  cloneModifiedConnectivity(
    handle: number,
    srcGid: string,
    projectId: number,
    newTitle: string,
    normMode: number,
    weightScale: number,
    tractScale: number,
    lesionedJson: string
  ): string;
  createSyntheticConnectivity(
    handle: number,
    projectId: number,
    title: string,
    nRegions: number,
    weightScale: number
  ): string;
  listCatalogJson(handle: number): string;
  launchStarterPackDownload(handle: number, projectId: number): boolean;
  launchCatalogDownload(handle: number, itemId: string, projectId: number): boolean;
  queueSnapshotJson(handle: number): string;
  pollEventsAndNoticesJson(handle: number): string;
  resourceSnapshotJson(handle: number, projectId: number): string;
  queueAction(handle: number, cmd: number, jobId: number, delta: number): boolean;
  pumpOneJob(handle: number): boolean;
  buildBrainMesh(
    handle: number,
    cellId: string,
    surfGid: string,
    rmGid: string,
    connGid: string,
    sensGid: string,
    tractsGid: string,
    tsGid: string,
    mosaicJson: string,
    mode: number,
    splitHemi: boolean,
    showEdges: boolean,
    showBorders: boolean,
    edgeThresh: number,
    timeIdx: number,
    stateVarIdx: number,
    selectedRegion: number,
    scalarMapGid: string,
    overlayMode: string,
    scalarRow: number
  ): Record<string, unknown> | null;
  updateBrainMeshColors(
    handle: number,
    cellId: string,
    timeIdx: number,
    stateVarIdx: number,
    selectedRegion: number
  ): Float32Array | null;
  pickBrainRegion(
    handle: number,
    cellId: string,
    ox: number,
    oy: number,
    oz: number,
    dx: number,
    dy: number,
    dz: number
  ): number;
  exportDatatypeFile(handle: number, gid: string): Record<string, unknown>;
  exportProjectZip(handle: number, projectId: number): Record<string, unknown>;
}

let Module: EmbindModule | null = null;
let handle = 0;
let activeProjectId = 1;
let idbfsMounted = false;
let pumping = false;
let persistTimer: ReturnType<typeof setTimeout> | null = null;
let syncChain: Promise<void> = Promise.resolve();

function syncFs(populate: boolean): Promise<void> {
  if (!Module || !idbfsMounted) return Promise.resolve();
  const run = () =>
    new Promise<void>((resolve) => {
      try {
        Module!.FS.syncfs(populate, (err: unknown) => {
          if (err) {
            console.warn('[tvb-worker] IDBFS syncfs warning:', err);
          }
          resolve();
        });
      } catch (e) {
        console.warn('[tvb-worker] IDBFS syncfs threw:', e);
        resolve();
      }
    });
  syncChain = syncChain.then(run, run);
  return syncChain;
}

function schedulePersist(): void {
  if (!idbfsMounted) return;
  if (persistTimer) clearTimeout(persistTimer);
  persistTimer = setTimeout(() => {
    persistTimer = null;
    void syncFs(false);
  }, 150);
}

function postStatePush(): void {
  if (!Module || !handle) return;
  self.postMessage({
    type: 'push',
    projectId: activeProjectId,
    sessionJson: Module.sessionSnapshotJson(handle),
    queueJson: Module.queueSnapshotJson(handle),
    eventsJson: Module.pollEventsAndNoticesJson(handle),
  });
}

async function runPumpLoop(): Promise<void> {
  if (pumping || !Module || !handle) return;
  pumping = true;
  try {
    let anyRan = false;
    while (handle && Module && Module.pumpOneJob(handle)) {
      anyRan = true;
      Module.sessionPollAsync(handle);
      postStatePush();
      await syncFs(false);
      await new Promise((r) => setTimeout(r, 0));
    }
    if (anyRan && handle && Module) {
      Module.sessionPollAsync(handle);
      postStatePush();
      await syncFs(false);
    }
  } finally {
    pumping = false;
  }
}

function collectTransferables(val: unknown): Transferable[] {
  const transfers: Transferable[] = [];
  if (!val || typeof val !== 'object') return transfers;
  if (ArrayBuffer.isView(val)) {
    transfers.push(val.buffer);
    return transfers;
  }
  const rec = val as Record<string, unknown>;
  for (const key of ['triVertices', 'triIndices', 'lineVertices', 'bytes']) {
    const v = rec[key];
    if (v && ArrayBuffer.isView(v)) {
      transfers.push(v.buffer);
    }
  }
  return transfers;
}

(globalThis as Record<string, unknown>).__tvbOnJobProgress = (status: string, progress01: number) => {
  self.postMessage({ type: 'progress', status, progress01 });
};

self.onmessage = async (ev: MessageEvent<{ id: number; method: string; args?: unknown[] }>) => {
  const { id, method, args = [] } = ev.data;
  try {
    if (method === 'init') {
      const wasmJsUrl = String(args[0] ?? '');
      if (!wasmJsUrl) throw new Error('Missing wasmJsUrl for init');
      if (handle && Module) {
        Module.destroy(handle);
        handle = 0;
      }
      const mod = await import(/* @vite-ignore */ wasmJsUrl);
      const createTvbModule = mod.default as (opts: Record<string, unknown>) => Promise<EmbindModule>;
      Module = await createTvbModule({
        locateFile: (file: string) => new URL(file, wasmJsUrl).href,
      });

      const root = '/tvb_storage';
      Module.FS.mkdirTree(root);
      try {
        Module.FS.mount(Module.IDBFS, { autoPersist: false }, root);
        idbfsMounted = true;
        await syncFs(true);
      } catch {
        idbfsMounted = false;
      }

      handle = Module.init(root);
      if (!handle) throw new Error('Module.init returned 0');
      activeProjectId = Module.defaultProjectId(handle);
      Module.bindProject(handle, activeProjectId);
      const snapshotJson = Module.sessionLoadLatest(handle);
      await syncFs(false);
      self.postMessage({
        type: 'reply',
        id,
        ok: true,
        result: {
          handle,
          projectId: activeProjectId,
          idbfsMounted,
          toolsJson: Module.workbenchToolsJson(handle),
          workflowsJson: Module.workbenchWorkflowsJson(handle),
          sessionJson: snapshotJson,
          queueJson: Module.queueSnapshotJson(handle),
        },
      });
      return;
    }

    if (!Module || !handle) {
      throw new Error('TVB WASM engine is not initialized');
    }

    let result: unknown = null;
    let shouldPersist = false;
    let shouldPump = false;

    switch (method) {
      case 'bindProject': {
        activeProjectId = Number(args[0]);
        Module.bindProject(handle, activeProjectId);
        result = Module.sessionLoadLatest(handle);
        shouldPersist = true;
        break;
      }
      case 'sessionNew':
        result = Module.sessionNew(handle, String(args[0] ?? 'Untitled Session'));
        shouldPersist = true;
        break;
      case 'sessionLoadLatest':
        result = Module.sessionLoadLatest(handle);
        break;
      case 'sessionLoadById':
        result = Module.sessionLoadById(handle, String(args[0] ?? ''));
        break;
      case 'sessionListJson':
        result = Module.sessionListJson(handle);
        break;
      case 'sessionSnapshotJson':
        result = Module.sessionSnapshotJson(handle);
        break;
      case 'sessionAddCell': {
        const cid = Module.sessionAddCell(
          handle,
          String(args[0] ?? ''),
          String(args[1] ?? '{}'),
          String(args[2] ?? ''),
          Boolean(args[3])
        );
        result = { cellId: cid, sessionJson: Module.sessionSnapshotJson(handle) };
        shouldPersist = true;
        shouldPump = true;
        break;
      }
      case 'sessionAddWorkflow': {
        const ids = Module.sessionAddWorkflow(
          handle,
          String(args[0] ?? ''),
          String(args[1] ?? ''),
          Boolean(args[2])
        );
        result = { cellIdsJson: ids, sessionJson: Module.sessionSnapshotJson(handle) };
        shouldPersist = true;
        shouldPump = true;
        break;
      }
      case 'sessionRemoveCell':
        result = {
          removed: Module.sessionRemoveCell(handle, String(args[0] ?? '')),
          sessionJson: Module.sessionSnapshotJson(handle),
        };
        shouldPersist = true;
        break;
      case 'sessionSetCellParam':
        Module.sessionSetCellParam(
          handle,
          String(args[0] ?? ''),
          String(args[1] ?? ''),
          String(args[2] ?? '')
        );
        result = Module.sessionSnapshotJson(handle);
        shouldPersist = true;
        shouldPump = true;
        break;
      case 'sessionSetCellParams':
        Module.sessionSetCellParams(handle, String(args[0] ?? ''), String(args[1] ?? '{}'));
        result = Module.sessionSnapshotJson(handle);
        shouldPersist = true;
        shouldPump = true;
        break;
      case 'sessionSetCellBinding':
        Module.sessionSetCellBinding(
          handle,
          String(args[0] ?? ''),
          String(args[1] ?? ''),
          String(args[2] ?? '')
        );
        result = Module.sessionSnapshotJson(handle);
        shouldPersist = true;
        shouldPump = true;
        break;
      case 'sessionCompatibleSourcesJson':
        result = Module.sessionCompatibleSourcesJson(handle, String(args[0] ?? ''), String(args[1] ?? ''));
        break;
      case 'sessionRunCell':
        result = {
          ok: Module.sessionRunCell(handle, String(args[0] ?? ''), Boolean(args[1] ?? true), false),
          sessionJson: Module.sessionSnapshotJson(handle),
        };
        shouldPersist = true;
        shouldPump = true;
        break;
      case 'sessionRunStale':
        result = {
          launched: Module.sessionRunStale(handle),
          sessionJson: Module.sessionSnapshotJson(handle),
        };
        shouldPersist = true;
        shouldPump = true;
        break;
      case 'sessionForkBranch':
        result = {
          branchId: Module.sessionForkBranch(handle, String(args[0] ?? ''), String(args[1] ?? '')),
          sessionJson: Module.sessionSnapshotJson(handle),
        };
        shouldPersist = true;
        break;
      case 'sessionSwitchBranch':
        result = {
          ok: Module.sessionSwitchBranch(handle, String(args[0] ?? '')),
          sessionJson: Module.sessionSnapshotJson(handle),
        };
        shouldPersist = true;
        break;
      case 'sessionSetAutoRerunPolicy':
        Module.sessionSetAutoRerunPolicy(handle, Boolean(args[0]), Number(args[1]), Boolean(args[2]));
        result = Module.sessionSnapshotJson(handle);
        shouldPersist = true;
        break;
      case 'sessionSuggestNextJson':
        result = Module.sessionSuggestNextJson(handle, String(args[0] ?? ''), String(args[1] ?? ''));
        break;
      case 'sessionSave':
        result = Module.sessionSave(handle);
        shouldPersist = true;
        break;
      case 'setSessionTitle':
        Module.setSessionTitle(handle, String(args[0] ?? ''));
        result = Module.sessionSnapshotJson(handle);
        shouldPersist = true;
        break;
      case 'renameBranch':
        result = {
          ok: Module.renameBranch(handle, String(args[0] ?? ''), String(args[1] ?? '')),
          sessionJson: Module.sessionSnapshotJson(handle),
        };
        shouldPersist = true;
        break;
      case 'connectivityRegionsJsonForCell':
        result = Module.connectivityRegionsJsonForCell(handle, String(args[0] ?? ''));
        break;
      case 'sessionAvailableSweepParamsJson':
        result = Module.sessionAvailableSweepParamsJson(handle, String(args[0] ?? ''));
        break;
      case 'defaultToolForDatatypeJson':
        result = Module.defaultToolForDatatypeJson(String(args[0] ?? ''));
        break;
      case 'modelCatalogParamsJson':
        result = Module.modelCatalogParamsJson(String(args[0] ?? ''));
        break;
      case 'projectLibraryJson':
        result = Module.projectLibraryJson(handle);
        break;
      case 'renameDatatypeGid':
        result = Module.renameDatatypeGid(handle, String(args[0] ?? ''), String(args[1] ?? ''));
        shouldPersist = true;
        break;
      case 'deleteDatatypeGid':
        result = Module.deleteDatatypeGid(handle, String(args[0] ?? ''));
        shouldPersist = true;
        break;
      case 'importUploadedFile': {
        const filename = String(args[0] ?? 'upload.bin').replace(/[^a-zA-Z0-9._-]/g, '_');
        const bytes = args[1] as Uint8Array;
        const cellId = String(args[2] ?? '');
        if (cellId) {
          const uploadDir = '/tvb_storage/uploads';
          Module.FS.mkdirTree(uploadDir);
          const destPath = `${uploadDir}/${Date.now()}_${filename}`;
          Module.FS.writeFile(destPath, bytes);
          result = {
            resJson: Module.importFileIntoCell(handle, cellId, destPath),
            sessionJson: Module.sessionSnapshotJson(handle),
          };
          shouldPump = true;
        } else {
          const tempDir = '/tmp/tvb_uploads';
          Module.FS.mkdirTree(tempDir);
          const destPath = `${tempDir}/${Date.now()}_${filename}`;
          Module.FS.writeFile(destPath, bytes);
          try {
            result = { resJson: Module.importFileJson(handle, activeProjectId, destPath) };
          } finally {
            try {
              Module.FS.unlink(destPath);
            } catch {
              // ignore cleanup error
            }
          }
        }
        shouldPersist = true;
        break;
      }
      case 'listProjectsJson':
        result = Module.listProjectsJson(handle);
        break;
      case 'createProjectJson':
        result = Module.createProjectJson(handle, String(args[0] ?? ''), String(args[1] ?? ''));
        shouldPersist = true;
        break;
      case 'deleteProjectJson':
        result = Module.deleteProjectJson(handle, Number(args[0]));
        shouldPersist = true;
        break;
      case 'listDatatypesJson':
        result = Module.listDatatypesJson(handle, Number(args[0] ?? activeProjectId), String(args[1] ?? ''));
        break;
      case 'provenanceEdgesJson':
        result = Module.provenanceEdgesJson(handle, Number(args[0] ?? activeProjectId));
        break;
      case 'createOfflineTestKit':
        result = Module.createOfflineTestKit(handle, Number(args[0] ?? activeProjectId));
        shouldPersist = true;
        shouldPump = true;
        break;
      case 'regionLabelsJson':
        result = Module.regionLabelsJson(handle, String(args[0] ?? ''));
        break;
      case 'cloneModifiedConnectivity':
        result = Module.cloneModifiedConnectivity(
          handle,
          String(args[0] ?? ''),
          Number(args[1] ?? activeProjectId),
          String(args[2] ?? ''),
          Number(args[3] ?? 0),
          Number(args[4] ?? 1.0),
          Number(args[5] ?? 1.0),
          String(args[6] ?? '[]')
        );
        shouldPersist = true;
        break;
      case 'createSyntheticConnectivity':
        result = Module.createSyntheticConnectivity(
          handle,
          Number(args[0] ?? activeProjectId),
          String(args[1] ?? ''),
          Number(args[2] ?? 16),
          Number(args[3] ?? 0.25)
        );
        shouldPersist = true;
        break;
      case 'listCatalogJson':
        result = Module.listCatalogJson(handle);
        break;
      case 'launchStarterPackDownload':
        result = Module.launchStarterPackDownload(handle, Number(args[0] ?? activeProjectId));
        shouldPersist = true;
        shouldPump = true;
        break;
      case 'launchCatalogDownload':
        result = Module.launchCatalogDownload(
          handle,
          String(args[0] ?? ''),
          Number(args[1] ?? activeProjectId)
        );
        shouldPersist = true;
        shouldPump = true;
        break;
      case 'queueSnapshotJson':
        result = Module.queueSnapshotJson(handle);
        break;
      case 'pollEventsAndNoticesJson':
        result = Module.pollEventsAndNoticesJson(handle);
        break;
      case 'resourceSnapshotJson':
        result = Module.resourceSnapshotJson(handle, Number(args[0] ?? activeProjectId));
        break;
      case 'queueAction':
        result = Module.queueAction(
          handle,
          Number(args[0]),
          Number(args[1] ?? 0),
          Number(args[2] ?? 0)
        );
        shouldPersist = true;
        break;
      case 'buildBrainMesh':
        result = Module.buildBrainMesh(
          handle,
          String(args[0] ?? ''),
          String(args[1] ?? ''),
          String(args[2] ?? ''),
          String(args[3] ?? ''),
          String(args[4] ?? ''),
          String(args[5] ?? ''),
          String(args[6] ?? ''),
          String(args[7] ?? ''),
          Number(args[8] ?? 0),
          Boolean(args[9] ?? false),
          Boolean(args[10] ?? true),
          Boolean(args[11] ?? true),
          Number(args[12] ?? 0.2),
          Number(args[13] ?? 0),
          Number(args[14] ?? 0),
          Number(args[15] ?? -1),
          String(args[16] ?? ''),
          String(args[17] ?? 'Auto'),
          Number(args[18] ?? 0)
        );
        break;
      case 'updateBrainMeshColors':
        result = Module.updateBrainMeshColors(
          handle,
          String(args[0] ?? ''),
          Number(args[1] ?? 0),
          Number(args[2] ?? 0),
          Number(args[3] ?? -1)
        );
        break;
      case 'pickBrainRegion':
        result = Module.pickBrainRegion(
          handle,
          String(args[0] ?? ''),
          Number(args[1]),
          Number(args[2]),
          Number(args[3]),
          Number(args[4]),
          Number(args[5]),
          Number(args[6])
        );
        break;
      case 'exportDatatypeFile':
        result = Module.exportDatatypeFile(handle, String(args[0] ?? ''));
        break;
      case 'exportProjectZip':
        result = Module.exportProjectZip(handle, Number(args[0] ?? activeProjectId));
        break;
      default:
        throw new Error(`Unknown worker method: ${method}`);
    }

    if (shouldPersist) schedulePersist();
    const transfers = collectTransferables(result);
    self.postMessage({ type: 'reply', id, ok: true, result }, transfers);

    if (shouldPump) {
      void runPumpLoop();
    }
  } catch (err) {
    self.postMessage({
      type: 'reply',
      id,
      ok: false,
      error: err instanceof Error ? err.message : String(err),
    });
  }
};
