import React, { useCallback, useMemo, useState } from 'react';
import { DatatypeItem } from '../model/tvbModels';
import { useTvbStore } from '../state/useTvbStore';
import { DataScreen } from './DataScreen';
import { QueueScreen } from './QueueScreen';
import { SessionFeedView } from './SessionFeedView';
import {
  CellInspectorSheet,
  ModelParamEditorSheet,
  NodeAssignerSheet,
  ParamSpacePickerSheet,
  PolicySheet,
  ProjectLibrarySheet,
  SessionsSheet,
  ToolComposerSheet,
} from './Sheets';

export const App: React.FC = () => {
  const store = useTvbStore();
  const [showComposer, setShowComposer] = useState(false);
  const [showSessions, setShowSessions] = useState(false);
  const [showLibrary, setShowLibrary] = useState(false);
  const [showPolicy, setShowPolicy] = useState(false);
  const [nodeAssignerCellId, setNodeAssignerCellId] = useState<string | null>(null);
  const [modelEditorCellId, setModelEditorCellId] = useState<string | null>(null);
  const [paramSpaceTarget, setParamSpaceTarget] = useState<{ cellId: string; axisIndex: 0 | 1 } | null>(null);

  const cellsById = useMemo(() => {
    const m = new Map<string, NonNullable<typeof store.session>['cells'][number]>();
    for (const c of store.session?.cells ?? []) m.set(c.id, c);
    return m;
  }, [store.session]);

  const inspectedCell = store.selectedCellId ? cellsById.get(store.selectedCellId) ?? null : null;
  const nodeAssignerCell = nodeAssignerCellId ? cellsById.get(nodeAssignerCellId) ?? null : null;
  const modelEditorCell = modelEditorCellId ? cellsById.get(modelEditorCellId) ?? null : null;
  const paramSpaceCell = paramSpaceTarget ? cellsById.get(paramSpaceTarget.cellId) ?? null : null;

  const activeCellIds = store.session?.active_branch_cell_ids;
  const tailCellId =
    activeCellIds && activeCellIds.length > 0 ? activeCellIds[activeCellIds.length - 1] : '';
  const focusedCell = inspectedCell ?? (tailCellId ? cellsById.get(tailCellId) ?? null : null);

  const openDatatypeInSession = useCallback(
    async (dt: DatatypeItem) => {
      const typeName = dt.type_name || dt.type || '';
      const spawn = await store.actions.defaultToolForDatatype(typeName);
      if (spawn?.tool_id) {
        await store.actions.addCell(
          spawn.tool_id,
          { [spawn.port_name]: dt.gid },
          tailCellId,
          true
        );
        store.setActiveTab('session');
      } else {
        store.pushToast(1, 'No Default Tool', `No session tool is registered for datatype "${typeName}".`);
      }
    },
    [store, tailCellId]
  );

  const pendingJobs =
    (store.queue?.has_active ? 1 : 0) + (store.queue?.queued.length ?? 0);
  const staleCount = store.session?.stale_count ?? 0;

  if (store.initError) {
    return (
      <div className="splash-screen">
        <img src="./icon-192.png" alt="TVB Studio" className="splash-icon" />
        <h2>Failed to Initialize WASM Core</h2>
        <p className="error-text">{store.initError}</p>
      </div>
    );
  }

  if (!store.ready) {
    return (
      <div className="splash-screen">
        <img src="./icon-192.png" alt="TVB Studio" className="splash-icon" />
        <h2>Starting TVB Studio WASM</h2>
        <p className="muted">Loading C++17 neural simulation engine &amp; IndexedDB store...</p>
      </div>
    );
  }

  return (
    <div className="app-shell">
      <header className="top-bar">
        <div className="top-left">
          <img src="./favicon.png" alt="" className="top-logo" />
          <div className="top-titles">
            <div className="app-name">TVB Studio</div>
            <button
              type="button"
              className="session-title-btn"
              onClick={() => setShowSessions(true)}
            >
              {store.session?.title || 'Untitled Session'} ▾
            </button>
          </div>
        </div>

        <div className="top-actions">
          {staleCount > 0 && (
            <button
              type="button"
              className="run-stale-pill"
              onClick={() => void store.actions.runStale()}
            >
              Run {staleCount} Stale
            </button>
          )}
          <button
            type="button"
            className="icon-btn"
            title="Project Library"
            onClick={() => setShowLibrary(true)}
          >
            Lib
          </button>
          <button
            type="button"
            className="icon-btn"
            title="Auto-Rerun Policy"
            onClick={() => setShowPolicy(true)}
          >
            ⚡
          </button>
          <button
            type="button"
            className="icon-btn"
            title="Toggle Dark/Light Theme"
            onClick={store.actions.toggleTheme}
          >
            {store.darkTheme ? '☀' : '☾'}
          </button>
        </div>
      </header>

      <div className="app-body">
        <aside className="desktop-nav">
          <button
            type="button"
            className={`nav-item ${store.activeTab === 'session' ? 'active' : ''}`}
            onClick={() => store.setActiveTab('session')}
          >
            Session
          </button>
          <button
            type="button"
            className={`nav-item ${store.activeTab === 'data' ? 'active' : ''}`}
            onClick={() => store.setActiveTab('data')}
          >
            Data ({store.datatypes.length})
          </button>
          <button
            type="button"
            className={`nav-item ${store.activeTab === 'queue' ? 'active' : ''}`}
            onClick={() => store.setActiveTab('queue')}
          >
            Queue {pendingJobs > 0 ? `(${pendingJobs})` : ''}
          </button>
        </aside>

        <main className="main-pane">
          {store.activeTab === 'session' && (
            <SessionFeedView
              session={store.session}
              dark={store.darkTheme}
              toolsById={store.toolsById}
              workflows={store.workflows}
              datatypes={store.datatypes}
              liveProgress={store.liveProgress}
              onAddCell={store.actions.addCell}
              onAddWorkflow={store.actions.addWorkflow}
              onRunCell={store.actions.runCell}
              onRemoveCell={store.actions.removeCell}
              onForkBranch={store.actions.forkBranch}
              onSwitchBranch={store.actions.switchBranch}
              onSetCellParam={store.actions.setCellParam}
              onSetCellModel={store.actions.setCellModel}
              onSuggestNext={store.actions.suggestNext}
              onInspectCell={(id) => store.setSelectedCellId(id)}
              onOpenToolComposer={() => setShowComposer(true)}
              onOpenNodeAssigner={(id) => setNodeAssignerCellId(id)}
              onOpenModelEditor={(id) => setModelEditorCellId(id)}
              onOpenParamSpace={(id, axisIndex) => setParamSpaceTarget({ cellId: id, axisIndex })}
              onUploadIntoCell={async (cid, file) => {
                const res = await store.actions.importFile(file, cid);
                if (!res.ok) store.pushToast(2, 'Import Failed', res.error || res.message || 'Error');
              }}
              buildBrainMesh={store.actions.buildBrainMesh}
              updateBrainMeshColors={store.actions.updateBrainMeshColors}
              pickBrainRegion={store.actions.pickBrainRegion}
            />
          )}

          {store.activeTab === 'data' && (
            <DataScreen
              activeProjectId={store.activeProjectId}
              projects={store.projects}
              datatypes={store.datatypes}
              catalog={store.catalog}
              onCreateTestKit={store.actions.createOfflineTestKit}
              onDownloadStarterPack={store.actions.launchStarterPackDownload}
              onDownloadCatalogItem={store.actions.launchCatalogDownload}
              onImportFile={async (file) => {
                const res = await store.actions.importFile(file);
                if (!res.ok) {
                  store.pushToast(2, 'Import Failed', res.error || res.message || 'Could not import file.');
                } else {
                  store.pushToast(0, 'Imported File', res.message || file.name);
                }
                return res;
              }}
              onCreateProject={store.actions.createProject}
              onBindProject={store.actions.bindProject}
              onExportDatatype={store.actions.exportDatatype}
              onExportProjectZip={() => store.actions.exportProjectZip()}
              onRenameDatatype={store.actions.renameDatatype}
              onDeleteDatatype={store.actions.deleteDatatype}
              onOpenDatatypeInSession={openDatatypeInSession}
            />
          )}

          {store.activeTab === 'queue' && (
            <QueueScreen
              queue={store.queue}
              resources={store.resources}
              liveProgress={store.liveProgress}
              onQueueAction={store.actions.queueAction}
            />
          )}
        </main>
      </div>

      <nav className="bottom-tabs">
        <button
          type="button"
          className={`bottom-tab ${store.activeTab === 'session' ? 'active' : ''}`}
          onClick={() => store.setActiveTab('session')}
        >
          <span className="tab-icon">⚡</span>
          <span>Session</span>
        </button>
        <button
          type="button"
          className={`bottom-tab ${store.activeTab === 'data' ? 'active' : ''}`}
          onClick={() => store.setActiveTab('data')}
        >
          <span className="tab-icon">🧬</span>
          <span>Data</span>
        </button>
        <button
          type="button"
          className={`bottom-tab ${store.activeTab === 'queue' ? 'active' : ''}`}
          onClick={() => store.setActiveTab('queue')}
        >
          <span className="tab-icon">
            ⏱{pendingJobs > 0 && <span className="tab-badge">{pendingJobs}</span>}
          </span>
          <span>Queue</span>
        </button>
      </nav>

      {store.toasts.length > 0 && (
        <div className="toast-stack">
          {store.toasts.map((t) => (
            <div
              key={t.id}
              className={`toast-card sev-${t.severity}`}
              onClick={() => store.dismissToast(t.id)}
            >
              <strong>{t.title}</strong>
              <div>{t.body}</div>
            </div>
          ))}
        </div>
      )}

      {showComposer && (
        <ToolComposerSheet
          tools={store.tools}
          workflows={store.workflows}
          onAddCell={(toolId) => void store.actions.addCell(toolId, {}, tailCellId, true)}
          onAddWorkflow={(wfId) => void store.actions.addWorkflow(wfId, tailCellId, true)}
          onClose={() => setShowComposer(false)}
        />
      )}

      {inspectedCell && (
        <CellInspectorSheet
          cell={inspectedCell}
          spec={store.toolsById.get(inspectedCell.tool_id)}
          compatibleSources={store.actions.compatibleSources}
          loadModelCatalog={store.actions.modelCatalogParams}
          onSetParam={(k, v) => store.actions.setCellParam(inspectedCell.id, k, v)}
          onSetParams={(patch) => store.actions.setCellParams(inspectedCell.id, patch)}
          onSetModel={(nextModel) => store.actions.setCellModel(inspectedCell.id, nextModel)}
          onSetBinding={(port, tgt) => store.actions.setCellBinding(inspectedCell.id, port, tgt)}
          onRun={() => store.actions.runCell(inspectedCell.id, true)}
          onClose={() => store.setSelectedCellId(null)}
        />
      )}

      {nodeAssignerCell && (
        <NodeAssignerSheet
          cell={nodeAssignerCell}
          loadRegions={store.actions.connectivityRegionsForCell}
          onSaveIndices={(indices) =>
            store.actions.setCellParam(nodeAssignerCell.id, 'nodes', indices.join(','))
          }
          onClose={() => setNodeAssignerCellId(null)}
        />
      )}

      {modelEditorCell && (
        <ModelParamEditorSheet
          cell={modelEditorCell}
          loadCatalog={store.actions.modelCatalogParams}
          onSaveParamsPatch={(patch) => store.actions.setCellParams(modelEditorCell.id, patch)}
          onClose={() => setModelEditorCellId(null)}
        />
      )}

      {paramSpaceCell && paramSpaceTarget && (
        <ParamSpacePickerSheet
          cell={paramSpaceCell}
          axisIndex={paramSpaceTarget.axisIndex}
          loadSweepParams={store.actions.availableSweepParams}
          loadModelCatalog={store.actions.modelCatalogParams}
          onSelect={(patch) => store.actions.setCellParams(paramSpaceCell.id, patch)}
          onClose={() => setParamSpaceTarget(null)}
        />
      )}

      {showSessions && (
        <SessionsSheet
          sessions={store.sessionList}
          activeSessionId={store.session?.session_id}
          onNewSession={store.actions.newSession}
          onLoadSession={store.actions.loadSessionById}
          onClose={() => setShowSessions(false)}
        />
      )}

      {showLibrary && (
        <ProjectLibrarySheet
          items={store.libraryItems}
          focusedCell={focusedCell}
          focusedToolSpec={focusedCell ? store.toolsById.get(focusedCell.tool_id) : undefined}
          onBindToCell={(cellId, port, gid) =>
            store.actions.setCellBinding(cellId, port, `gid:${gid}`)
          }
          onSpawnToolForDatatype={openDatatypeInSession}
          onClose={() => setShowLibrary(false)}
        />
      )}

      {showPolicy && store.session && (
        <PolicySheet
          session={store.session}
          onUpdate={store.actions.setAutoRerunPolicy}
          onClose={() => setShowPolicy(false)}
        />
      )}
    </div>
  );
};
