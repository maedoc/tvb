import React from 'react';
import { formatBytes, QueueSnapshot, ResourceSnapshot } from '../model/tvbModels';

interface QueueScreenProps {
  queue: QueueSnapshot | null;
  resources: ResourceSnapshot | null;
  liveProgress: { status: string; progress01: number } | null;
  onQueueAction: (cmd: number, jobId?: number, delta?: number) => Promise<boolean>;
}

function formatDuration(s: number): string {
  if (!Number.isFinite(s) || s < 0) return 'estimating...';
  if (s < 1) return '<1s';
  if (s < 60) return `${Math.round(s)}s`;
  const m = Math.floor(s / 60);
  const rem = Math.round(s % 60);
  return `${m}m ${rem.toString().padStart(2, '0')}s`;
}

export const QueueScreen: React.FC<QueueScreenProps> = ({
  queue,
  resources,
  liveProgress,
  onQueueAction,
}) => {
  const prog = liveProgress?.progress01 ?? queue?.active_progress_01 ?? 0;
  const statusText = liveProgress?.status || queue?.active_status || 'IDLE';

  return (
    <div className="screen-scroll">
      <section className="panel-card">
        <div className="panel-head">
          <h3>Worker Engine Telemetry</h3>
          <span className="badge">{queue?.has_active ? 'Running' : 'Idle'}</span>
        </div>
        {resources ? (
          <div className="metrics-grid">
            <div className="metric-box">
              <div className="metric-label">WASM Heap</div>
              <div className="metric-value">{formatBytes(resources.proc_rss_bytes)}</div>
            </div>
            <div className="metric-box">
              <div className="metric-label">Project Disk</div>
              <div className="metric-value">{formatBytes(resources.active_project_disk_bytes)}</div>
            </div>
            <div className="metric-box">
              <div className="metric-label">Storage (IDBFS)</div>
              <div className="metric-value">{formatBytes(resources.total_tvb_disk_bytes)}</div>
            </div>
            <div className="metric-box">
              <div className="metric-label">Total ETA</div>
              <div className="metric-value">
                {queue && (queue.has_active || queue.queued.length > 0)
                  ? formatDuration(queue.total_eta_s)
                  : 'Idle'}
              </div>
            </div>
          </div>
        ) : (
          <p className="muted">Waiting for resource sample...</p>
        )}
      </section>

      <section className="panel-card">
        <div className="panel-head">
          <h3>Active Job</h3>
          {queue?.has_active && (
            <button
              type="button"
              className="btn-inline danger"
              onClick={() => void onQueueAction(0)}
            >
              Cancel Active
            </button>
          )}
        </div>
        {queue?.has_active ? (
          <div>
            <div className="item-title">
              <span className="badge">{queue.active_badge}</span> {queue.active_title}
            </div>
            <div className="progress-banner" style={{ marginTop: '8px' }}>
              <div className="progress-text">
                <span>{statusText}</span>
                <span>{Math.round(prog * 100)}%</span>
              </div>
              <div className="progress-track">
                <div className="progress-fill" style={{ width: `${Math.round(prog * 100)}%` }} />
              </div>
            </div>
            <div className="item-meta" style={{ marginTop: '6px' }}>
              <span>Elapsed: {formatDuration(queue.active_elapsed_s)}</span>
              <span>ETA: {formatDuration(queue.active_eta_s)}</span>
            </div>
          </div>
        ) : (
          <p className="muted">No active background computation.</p>
        )}
      </section>

      <section className="panel-card">
        <div className="panel-head">
          <h3>Queued ({queue?.queued.length ?? 0})</h3>
          {(queue?.queued.length ?? 0) > 0 && (
            <button
              type="button"
              className="btn-inline danger"
              onClick={() => void onQueueAction(3)}
            >
              Clear Queue
            </button>
          )}
        </div>
        {(queue?.queued.length ?? 0) === 0 ? (
          <p className="muted">Work queue is empty.</p>
        ) : (
          <div className="card-list">
            {queue!.queued.map((q) => (
              <div key={q.job_id} className="item-card compact">
                <div className="item-top">
                  <div>
                    <span className="badge">{q.badge}</span> <strong>{q.title}</strong>
                    <div className="muted-sm">Est. {formatDuration(q.est_duration_s)}</div>
                  </div>
                  <div className="chip-row">
                    <button
                      type="button"
                      className="mini-btn"
                      onClick={() => void onQueueAction(2, q.job_id, -1)}
                    >
                      ↑
                    </button>
                    <button
                      type="button"
                      className="mini-btn"
                      onClick={() => void onQueueAction(2, q.job_id, 1)}
                    >
                      ↓
                    </button>
                    <button
                      type="button"
                      className="mini-btn danger"
                      onClick={() => void onQueueAction(1, q.job_id)}
                    >
                      ✕
                    </button>
                  </div>
                </div>
              </div>
            ))}
          </div>
        )}
      </section>

      <section className="panel-card">
        <div className="panel-head">
          <h3>Recent History ({queue?.recent_history.length ?? 0})</h3>
          {(queue?.recent_history.length ?? 0) > 0 && (
            <button
              type="button"
              className="btn-inline"
              onClick={() => void onQueueAction(5)}
            >
              Clear History
            </button>
          )}
        </div>
        {(queue?.recent_history.length ?? 0) === 0 ? (
          <p className="muted">No completed jobs yet in this session.</p>
        ) : (
          <div className="card-list">
            {[...queue!.recent_history].reverse().map((h) => (
              <div key={h.job_id} className="item-card compact">
                <div className="item-title">
                  <span className={`badge ${h.success ? 'ok' : 'err'}`}>{h.badge}</span>{' '}
                  {h.title}
                </div>
                <div className="muted-sm">
                  {formatDuration(h.duration_s)} — {h.message}
                </div>
              </div>
            ))}
          </div>
        )}
      </section>
    </div>
  );
};
