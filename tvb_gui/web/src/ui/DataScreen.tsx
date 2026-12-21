import React, { useRef, useState } from 'react';
import {
  CatalogItem,
  DatatypeItem,
  formatBytes,
  ProjectSummary,
} from '../model/tvbModels';

interface DataScreenProps {
  activeProjectId: number;
  projects: ProjectSummary[];
  datatypes: DatatypeItem[];
  catalog: CatalogItem[];
  onCreateTestKit: () => Promise<boolean>;
  onDownloadStarterPack: () => Promise<boolean>;
  onDownloadCatalogItem: (itemId: string) => Promise<boolean>;
  onImportFile: (file: File) => Promise<{ ok: boolean; error?: string; message?: string }>;
  onCreateProject: (name: string, desc: string) => Promise<{ ok: boolean; error?: string }>;
  onBindProject: (pid: number) => Promise<void>;
  onExportDatatype: (gid: string) => Promise<void>;
  onExportProjectZip: () => Promise<void>;
  onRenameDatatype: (gid: string, title: string) => Promise<boolean>;
  onDeleteDatatype: (gid: string) => Promise<boolean>;
  onOpenDatatypeInSession: (dt: DatatypeItem) => Promise<void>;
}

export const DataScreen: React.FC<DataScreenProps> = ({
  activeProjectId,
  projects,
  datatypes,
  catalog,
  onCreateTestKit,
  onDownloadStarterPack,
  onDownloadCatalogItem,
  onImportFile,
  onCreateProject,
  onBindProject,
  onExportDatatype,
  onExportProjectZip,
  onRenameDatatype,
  onDeleteDatatype,
  onOpenDatatypeInSession,
}) => {
  const [filter, setFilter] = useState('');
  const [showCreateProj, setShowCreateProj] = useState(false);
  const [projName, setProjName] = useState('');
  const [renamingGid, setRenamingGid] = useState<string | null>(null);
  const [renameText, setRenameText] = useState('');
  const [subTab, setSubTab] = useState<'datatypes' | 'catalog' | 'projects'>('datatypes');
  const fileRef = useRef<HTMLInputElement | null>(null);

  const filteredDatatypes = datatypes.filter((d) => {
    if (!filter.trim()) return true;
    const q = filter.toLowerCase();
    return (
      d.title.toLowerCase().includes(q) ||
      (d.type_name || d.type || '').toLowerCase().includes(q) ||
      d.gid.toLowerCase().includes(q)
    );
  });

  return (
    <div className="screen-scroll">
      <div className="pill-tabs">
        <button
          type="button"
          className={`pill-tab ${subTab === 'datatypes' ? 'active' : ''}`}
          onClick={() => setSubTab('datatypes')}
        >
          Datatypes ({datatypes.length})
        </button>
        <button
          type="button"
          className={`pill-tab ${subTab === 'catalog' ? 'active' : ''}`}
          onClick={() => setSubTab('catalog')}
        >
          TVB Catalog ({catalog.length})
        </button>
        <button
          type="button"
          className={`pill-tab ${subTab === 'projects' ? 'active' : ''}`}
          onClick={() => setSubTab('projects')}
        >
          Projects ({projects.length})
        </button>
      </div>

      {subTab === 'datatypes' && (
        <>
          <div className="action-bar-wrap">
            <button type="button" className="btn primary" onClick={() => void onCreateTestKit()}>
              + Offline Test Kit
            </button>
            <button type="button" className="btn" onClick={() => fileRef.current?.click()}>
              Import File
            </button>
            <button type="button" className="btn" onClick={() => void onExportProjectZip()}>
              Export ZIP
            </button>
          </div>
          <input
            ref={fileRef}
            type="file"
            style={{ display: 'none' }}
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) void onImportFile(f);
              e.target.value = '';
            }}
          />

          <input
            type="search"
            className="search-input"
            placeholder="Filter datatypes by name, type, or GID..."
            value={filter}
            onChange={(e) => setFilter(e.target.value)}
          />

          {filteredDatatypes.length === 0 ? (
            <div className="empty-state">
              <p>No datatypes in this project yet.</p>
              <p className="muted">
                Tap <b>+ Offline Test Kit</b> for a synthetic 16-region brain kit, or switch to{' '}
                <b>TVB Catalog</b> to download real TVB datasets.
              </p>
            </div>
          ) : (
            <div className="card-list">
              {filteredDatatypes.map((dt) => (
                <div key={dt.gid} className="item-card">
                  <div className="item-top">
                    <div>
                      <div className="item-title">
                        {renamingGid === dt.gid ? (
                          <span className="inline-edit">
                            <input
                              value={renameText}
                              onChange={(e) => setRenameText(e.target.value)}
                              autoFocus
                            />
                            <button
                              type="button"
                              className="mini-btn"
                              onClick={() => {
                                const trimmed = renameText.trim();
                                if (trimmed) {
                                  void onRenameDatatype(dt.gid, trimmed);
                                }
                                setRenamingGid(null);
                              }}
                            >
                              Save
                            </button>
                          </span>
                        ) : (
                          dt.title || dt.gid.slice(0, 8)
                        )}
                      </div>
                      <div className="item-meta">
                        <span className="badge">{dt.type_name || dt.type}</span>
                        <span>{dt.shape_summary}</span>
                        <span>{formatBytes(dt.disk_size)}</span>
                      </div>
                    </div>
                  </div>
                  <div className="item-actions">
                    <button
                      type="button"
                      className="btn-inline primary"
                      onClick={() => void onOpenDatatypeInSession(dt)}
                    >
                      Use in Session
                    </button>
                    <button
                      type="button"
                      className="btn-inline"
                      onClick={() => void onExportDatatype(dt.gid)}
                    >
                      Download
                    </button>
                    <button
                      type="button"
                      className="btn-inline"
                      onClick={() => {
                        setRenamingGid(dt.gid);
                        setRenameText(dt.title);
                      }}
                    >
                      Rename
                    </button>
                    <button
                      type="button"
                      className="btn-inline danger"
                      onClick={() => void onDeleteDatatype(dt.gid)}
                    >
                      Delete
                    </button>
                  </div>
                </div>
              ))}
            </div>
          )}
        </>
      )}

      {subTab === 'catalog' && (
        <>
          <div className="info-banner">
            <div>
              <strong>TVB Starter Pack</strong>
              <div className="muted">
                76-region connectome, 16k cortex surface, EEG sensors &amp; projection matrix
                (fetches via CORS inside Worker into IndexedDB).
              </div>
            </div>
            <button
              type="button"
              className="btn primary"
              onClick={() => void onDownloadStarterPack()}
            >
              Fetch Starter Pack
            </button>
          </div>
          <div className="card-list">
            {catalog.map((c) => (
              <div key={c.item_id} className="item-card">
                <div className="item-top">
                  <div>
                    <div className="item-title">{c.name}</div>
                    <div className="item-meta">
                      <span className="badge">{c.category}</span>
                      <span>{formatBytes(c.approx_bytes)}</span>
                      {c.cached && <span className="badge ok">Cached</span>}
                    </div>
                    <p className="muted-sm">{c.description}</p>
                  </div>
                </div>
                <div className="item-actions">
                  <button
                    type="button"
                    className="btn-inline primary"
                    onClick={() => void onDownloadCatalogItem(c.item_id)}
                  >
                    {c.cached ? 'Import Cached' : 'Download & Import'}
                  </button>
                </div>
              </div>
            ))}
          </div>
        </>
      )}

      {subTab === 'projects' && (
        <>
          <div className="action-bar-wrap">
            <button
              type="button"
              className="btn primary"
              onClick={() => setShowCreateProj((v) => !v)}
            >
              + New Project
            </button>
          </div>

          {showCreateProj && (
            <form
              className="inline-form"
              onSubmit={(e) => {
                e.preventDefault();
                if (!projName.trim()) return;
                void onCreateProject(projName.trim(), '').then((res) => {
                  if (res.ok) {
                    setProjName('');
                    setShowCreateProj(false);
                  }
                });
              }}
            >
              <input
                type="text"
                placeholder="Project name..."
                value={projName}
                onChange={(e) => setProjName(e.target.value)}
                required
              />
              <button type="submit" className="btn primary">
                Create
              </button>
            </form>
          )}

          <div className="card-list">
            {projects.map((p) => (
              <div
                key={p.project_id}
                className={`item-card ${p.project_id === activeProjectId ? 'active-border' : ''}`}
              >
                <div className="item-top">
                  <div>
                    <div className="item-title">
                      {p.name}{' '}
                      {p.project_id === activeProjectId && <span className="badge ok">Active</span>}
                    </div>
                    <div className="item-meta">
                      <span>{p.datatype_count} datatypes</span>
                      <span>{formatBytes(p.disk_bytes)}</span>
                    </div>
                  </div>
                </div>
                {p.project_id !== activeProjectId && (
                  <div className="item-actions">
                    <button
                      type="button"
                      className="btn-inline primary"
                      onClick={() => void onBindProject(p.project_id)}
                    >
                      Switch Project
                    </button>
                  </div>
                )}
              </div>
            ))}
          </div>
        </>
      )}
    </div>
  );
};
