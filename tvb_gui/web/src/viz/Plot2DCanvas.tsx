import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Plot2DScene, rgbaToCss } from '../model/tvbModels';

interface Plot2DCanvasProps {
  scene: Plot2DScene;
  dark: boolean;
  height?: number;
  onPlotClick?: (x: number, y: number) => void;
}

function niceTicks(lo: number, hi: number, target = 5): number[] {
  if (!Number.isFinite(lo) || !Number.isFinite(hi) || hi <= lo) return [0];
  const span = hi - lo;
  const rawStep = span / Math.max(2, target);
  const mag = Math.pow(10, Math.floor(Math.log10(rawStep)));
  const norm = rawStep / mag;
  let step = mag;
  if (norm > 5) step = 10 * mag;
  else if (norm > 2) step = 5 * mag;
  else if (norm > 1) step = 2 * mag;
  const start = Math.ceil(lo / step) * step;
  const ticks: number[] = [];
  for (let v = start; v <= hi + 1e-9 * span; v += step) {
    ticks.push(Math.abs(v) < 1e-12 * span ? 0 : v);
  }
  return ticks;
}

function formatNum(v: number): string {
  const a = Math.abs(v);
  if (a === 0) return '0';
  if (a >= 1000 || a < 0.01) return v.toExponential(1);
  if (a >= 100) return v.toFixed(0);
  if (a >= 10) return v.toFixed(1);
  return v.toFixed(2);
}

function sampleHeatmapRgb(t01: number, diverging: boolean): [number, number, number] {
  const t = Math.max(0, Math.min(1, t01));
  if (diverging) {
    if (t < 0.5) {
      const u = t * 2;
      return [
        Math.round(37 + (248 - 37) * u),
        Math.round(99 + (250 - 99) * u),
        Math.round(235 + (252 - 235) * u),
      ];
    }
    const u = (t - 0.5) * 2;
    return [
      Math.round(248 + (239 - 248) * u),
      Math.round(250 + (68 - 250) * u),
      Math.round(252 + (68 - 252) * u),
    ];
  }
  const r = Math.round(255 * Math.min(1, Math.max(0, -0.35 + 1.85 * t * t + 0.25 * Math.sin(t * 2.2))));
  const g = Math.round(255 * Math.min(1, Math.max(0, 0.05 + 0.9 * Math.pow(t, 0.85))));
  const b = Math.round(255 * Math.min(1, Math.max(0, 0.34 + 0.48 * Math.sin(t * Math.PI * 0.9) - 0.45 * t * t)));
  return [r, g, b];
}

export const Plot2DCanvas: React.FC<Plot2DCanvasProps> = ({ scene, dark, height = 240, onPlotClick }) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [zoom, setZoom] = useState<{ xMin: number; xMax: number; yMin: number; yMax: number } | null>(null);
  const [hoverInfo, setHoverInfo] = useState<string | null>(null);
  const pointersRef = useRef<Map<number, { x: number; y: number }>>(new Map());
  const pinchDistRef = useRef<number | null>(null);
  const downPosRef = useRef<{ x: number; y: number } | null>(null);

  useEffect(() => {
    setZoom(null);
    setHoverInfo(null);
  }, [scene.id, scene.x_min, scene.x_max, scene.y_min, scene.y_max]);

  const baseBounds = useMemo(() => {
    const dx = Math.abs(scene.x_max - scene.x_min) > 1e-12 ? 0 : 1;
    const dy = Math.abs(scene.y_max - scene.y_min) > 1e-12 ? 0 : 1;
    return {
      xMin: scene.x_min - dx,
      xMax: scene.x_max + dx,
      yMin: scene.y_min - dy,
      yMax: scene.y_max + dy,
    };
  }, [scene.x_min, scene.x_max, scene.y_min, scene.y_max]);

  const bounds = zoom ?? baseBounds;
  const boundsRef = useRef(bounds);
  boundsRef.current = bounds;
  const baseBoundsRef = useRef(baseBounds);
  baseBoundsRef.current = baseBounds;

  const hasColorbar = Boolean(scene.has_heatmap && scene.heatmap && scene.heatmap.rows > 0 && scene.heatmap.cols > 0);
  const pad = { l: 48, r: hasColorbar ? 58 : 14, t: 24, b: 32 };

  const heatmapCanvas = useMemo(() => {
    if (!scene.has_heatmap || !scene.heatmap || scene.heatmap.rows <= 0 || scene.heatmap.cols <= 0) {
      return null;
    }
    const hm = scene.heatmap;
    const off = document.createElement('canvas');
    off.width = hm.cols;
    off.height = hm.rows;
    const octx = off.getContext('2d');
    if (!octx) return null;
    const img = octx.createImageData(hm.cols, hm.rows);
    const span = Math.max(1e-12, hm.vmax - hm.vmin);
    for (let r = 0; r < hm.rows; r += 1) {
      for (let c = 0; c < hm.cols; c += 1) {
        const val = hm.values[r * hm.cols + c] ?? 0;
        const norm = Number.isFinite(val) ? (val - hm.vmin) / span : 0.5;
        const [cr, cg, cb] = sampleHeatmapRgb(norm, hm.diverging);
        const dstRow = r;
        const idx = (dstRow * hm.cols + c) * 4;
        img.data[idx] = cr;
        img.data[idx + 1] = cg;
        img.data[idx + 2] = cb;
        img.data[idx + 3] = 240;
      }
    }
    octx.putImageData(img, 0, 0);
    return off;
  }, [scene.has_heatmap, scene.heatmap]);

  const applyZoomFactor = (factor: number) => {
    const cur = boundsRef.current;
    const base = baseBoundsRef.current;
    const baseSpanX = Math.max(1e-9, base.xMax - base.xMin);
    const baseSpanY = Math.max(1e-9, base.yMax - base.yMin);
    const curSpanX = cur.xMax - cur.xMin;
    const curSpanY = cur.yMax - cur.yMin;
    const nextSpanX = Math.max(baseSpanX * 1e-4, Math.min(baseSpanX * 25, curSpanX * factor));
    const nextSpanY = Math.max(baseSpanY * 1e-4, Math.min(baseSpanY * 25, curSpanY * factor));
    const cx = (cur.xMin + cur.xMax) / 2;
    const cy = (cur.yMin + cur.yMax) / 2;
    setZoom({
      xMin: cx - nextSpanX / 2,
      xMax: cx + nextSpanX / 2,
      yMin: cy - nextSpanY / 2,
      yMax: cy + nextSpanY / 2,
    });
  };

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      const factor = e.deltaY > 0 ? 1.15 : 0.87;
      applyZoomFactor(factor);
    };
    canvas.addEventListener('wheel', onWheel, { passive: false });
    return () => canvas.removeEventListener('wheel', onWheel);
  }, []);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(240, Math.floor(rect.width));
    const h = Math.max(160, height);
    const dpr = window.devicePixelRatio || 1;
    if (canvas.width !== Math.floor(w * dpr) || canvas.height !== Math.floor(h * dpr)) {
      canvas.width = Math.floor(w * dpr);
      canvas.height = Math.floor(h * dpr);
    }
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    ctx.save();
    ctx.scale(dpr, dpr);

    const bg = dark ? '#0F172A' : '#FFFFFF';
    const gridColor = dark ? 'rgba(148, 163, 184, 0.16)' : 'rgba(15, 23, 42, 0.10)';
    const textColor = dark ? '#CBD5E1' : '#334155';
    const axisColor = dark ? '#475569' : '#94A3B8';

    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, w, h);

    const pw = Math.max(20, w - pad.l - pad.r);
    const ph = Math.max(20, h - pad.t - pad.b);
    const toPxX = (x: number) => pad.l + ((x - bounds.xMin) / (bounds.xMax - bounds.xMin)) * pw;
    const toPxY = (y: number) => pad.t + ph - ((y - bounds.yMin) / (bounds.yMax - bounds.yMin)) * ph;

    const xt = niceTicks(bounds.xMin, bounds.xMax, 5);
    const yt = niceTicks(bounds.yMin, bounds.yMax, 4);
    ctx.font = '10px ui-monospace, SFMono-Regular, Menlo, monospace';
    ctx.fillStyle = textColor;
    ctx.strokeStyle = gridColor;
    ctx.lineWidth = 1;

    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    for (const x of xt) {
      const px = toPxX(x);
      if (px < pad.l - 1 || px > pad.l + pw + 1) continue;
      ctx.beginPath();
      ctx.moveTo(px, pad.t);
      ctx.lineTo(px, pad.t + ph);
      ctx.stroke();
      ctx.fillText(formatNum(x), px, pad.t + ph + 4);
    }

    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    for (const y of yt) {
      const py = toPxY(y);
      if (py < pad.t - 1 || py > pad.t + ph + 1) continue;
      ctx.beginPath();
      ctx.moveTo(pad.l, py);
      ctx.lineTo(pad.l + pw, py);
      ctx.stroke();
      ctx.fillText(formatNum(y), pad.l - 5, py);
    }

    ctx.save();
    ctx.beginPath();
    ctx.rect(pad.l, pad.t, pw, ph);
    ctx.clip();

    if (heatmapCanvas) {
      const x0 = toPxX(scene.x_min);
      const x1 = toPxX(scene.x_max);
      const y0 = toPxY(scene.y_max);
      const y1 = toPxY(scene.y_min);
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(heatmapCanvas, x0, y0, x1 - x0, y1 - y0);
    }

    if (scene.arrows.length > 0) {
      const xSpan = Math.max(1e-9, bounds.xMax - bounds.xMin);
      const ySpan = Math.max(1e-9, bounds.yMax - bounds.yMin);
      ctx.strokeStyle = dark ? 'rgba(96, 165, 250, 0.65)' : 'rgba(37, 99, 235, 0.65)';
      ctx.lineWidth = 1.1;
      for (const a of scene.arrows) {
        const sx = toPxX(a.x);
        const sy = toPxY(a.y);
        const ex = toPxX(a.x + a.dx * (0.032 * xSpan));
        const ey = toPxY(a.y + a.dy * (0.032 * ySpan));
        ctx.beginPath();
        ctx.moveTo(sx, sy);
        ctx.lineTo(ex, ey);
        const adx = ex - sx;
        const ady = ey - sy;
        const len = Math.hypot(adx, ady);
        if (len > 3) {
          const ux = adx / len;
          const uy = ady / len;
          const head = Math.min(5, len * 0.38);
          const wing = head * 0.55;
          ctx.moveTo(ex, ey);
          ctx.lineTo(ex - ux * head - uy * wing, ey - uy * head + ux * wing);
          ctx.moveTo(ex, ey);
          ctx.lineTo(ex - ux * head + uy * wing, ey - uy * head - ux * wing);
        }
        ctx.stroke();
      }
    }

    for (const pl of scene.polylines) {
      const n = Math.min(pl.xs.length, pl.ys.length);
      if (n < 2) continue;
      ctx.strokeStyle = rgbaToCss(pl.color_rgba);
      ctx.lineWidth = Math.max(1, pl.width || 1.6);
      ctx.setLineDash(pl.dashed ? [5, 4] : []);
      ctx.beginPath();
      let started = false;
      for (let i = 0; i < n; i += 1) {
        const x = pl.xs[i];
        const y = pl.ys[i];
        if (!Number.isFinite(x) || !Number.isFinite(y)) {
          started = false;
          continue;
        }
        const px = toPxX(x);
        const py = toPxY(y);
        if (!started) {
          ctx.moveTo(px, py);
          started = true;
        } else {
          ctx.lineTo(px, py);
        }
      }
      ctx.stroke();
    }
    ctx.setLineDash([]);

    ctx.font = 'bold 10px system-ui, -apple-system, sans-serif';
    for (const m of scene.markers) {
      if (!Number.isFinite(m.x) || !Number.isFinite(m.y)) continue;
      const px = toPxX(m.x);
      const py = toPxY(m.y);
      const r = Math.max(3.5, Math.min(7, (m.size || 5) * 0.7));
      const col = rgbaToCss(m.color_rgba);
      ctx.fillStyle = col;
      ctx.strokeStyle = col;
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      if (m.shape === 'cross') {
        ctx.moveTo(px - r, py - r);
        ctx.lineTo(px + r, py + r);
        ctx.moveTo(px + r, py - r);
        ctx.lineTo(px - r, py + r);
        ctx.stroke();
      } else if (m.shape === 'diamond') {
        ctx.moveTo(px, py - r);
        ctx.lineTo(px + r, py);
        ctx.lineTo(px, py + r);
        ctx.lineTo(px - r, py);
        ctx.closePath();
        ctx.fill();
      } else if (m.shape === 'triangle') {
        ctx.moveTo(px, py - r);
        ctx.lineTo(px + r, py + r * 0.85);
        ctx.lineTo(px - r, py + r * 0.85);
        ctx.closePath();
        ctx.fill();
      } else if (m.shape === 'circle_open') {
        ctx.arc(px, py, r, 0, Math.PI * 2);
        ctx.stroke();
      } else {
        ctx.arc(px, py, r, 0, Math.PI * 2);
        ctx.fill();
      }
      if (m.label) {
        ctx.fillStyle = dark ? '#F8FAFC' : '#0F172A';
        ctx.textAlign = 'left';
        ctx.textBaseline = 'bottom';
        ctx.fillText(m.label, px + r + 3, py - 2);
      }
    }

    ctx.restore();

    ctx.strokeStyle = axisColor;
    ctx.lineWidth = 1;
    ctx.strokeRect(pad.l, pad.t, pw, ph);

    if (hasColorbar && scene.heatmap) {
      const hm = scene.heatmap;
      const barX = pad.l + pw + 8;
      const barW = 8;
      const barY = pad.t;
      const barH = ph;
      const grad = ctx.createLinearGradient(0, barY, 0, barY + barH);
      const stops = 8;
      for (let i = 0; i <= stops; i += 1) {
        const frac = i / stops;
        const [cr, cg, cb] = sampleHeatmapRgb(1 - frac, hm.diverging);
        grad.addColorStop(frac, `rgb(${cr}, ${cg}, ${cb})`);
      }
      ctx.fillStyle = grad;
      ctx.fillRect(barX, barY, barW, barH);
      ctx.strokeStyle = axisColor;
      ctx.strokeRect(barX, barY, barW, barH);
      ctx.fillStyle = textColor;
      ctx.font = '9px ui-monospace, SFMono-Regular, Menlo, monospace';
      ctx.textAlign = 'left';
      ctx.textBaseline = 'top';
      ctx.fillText(formatNum(hm.vmax), barX + barW + 4, barY);
      if (hm.diverging) {
        ctx.textBaseline = 'middle';
        ctx.fillText(formatNum((hm.vmin + hm.vmax) * 0.5), barX + barW + 4, barY + barH / 2);
      }
      ctx.textBaseline = 'bottom';
      ctx.fillText(formatNum(hm.vmin), barX + barW + 4, barY + barH);
    }

    ctx.fillStyle = textColor;
    ctx.font = '600 11px system-ui, -apple-system, sans-serif';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'top';
    ctx.fillText(scene.title || '', pad.l, 5);

    ctx.font = '10px system-ui, -apple-system, sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'bottom';
    ctx.fillText(scene.x_label || '', pad.l + pw / 2, h - 2);

    ctx.save();
    ctx.translate(11, pad.t + ph / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    ctx.fillText(scene.y_label || '', 0, -9);
    ctx.restore();

    ctx.restore();
  }, [scene, bounds, heatmapCanvas, dark, height]);

  const handlePointer = (clientX: number, clientY: number) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const pw = Math.max(20, rect.width - pad.l - pad.r);
    const ph = Math.max(20, height - pad.t - pad.b);
    const rx = (clientX - rect.left - pad.l) / pw;
    const ry = 1 - (clientY - rect.top - pad.t) / ph;
    if (rx < 0 || rx > 1 || ry < 0 || ry > 1) return;
    const dx = bounds.xMin + rx * (bounds.xMax - bounds.xMin);
    const dy = bounds.yMin + ry * (bounds.yMax - bounds.yMin);

    let msg = `(${formatNum(dx)}, ${formatNum(dy)})`;
    for (const m of scene.markers) {
      const mx = (m.x - bounds.xMin) / (bounds.xMax - bounds.xMin);
      const my = (m.y - bounds.yMin) / (bounds.yMax - bounds.yMin);
      if (Math.hypot(mx - rx, my - ry) < 0.06) {
        msg = `${m.label}: ${m.detail || `${formatNum(m.x)}, ${formatNum(m.y)}`}`;
        break;
      }
    }
    setHoverInfo(msg);
  };

  const exportPng = () => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const link = document.createElement('a');
    link.download = `${(scene.title || 'tvb_plot').replace(/[^a-z0-9_-]+/gi, '_')}.png`;
    link.href = canvas.toDataURL('image/png');
    link.click();
  };

  const exportCsv = () => {
    const lines: string[] = [];
    for (const pl of scene.polylines) {
      const n = Math.min(pl.xs.length, pl.ys.length);
      lines.push(`# ${pl.label || 'series'}`);
      lines.push('x,y');
      for (let i = 0; i < n; i += 1) {
        lines.push(`${pl.xs[i]},${pl.ys[i]}`);
      }
    }
    const blob = new Blob([lines.join('\n')], { type: 'text/csv;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = `${(scene.title || 'tvb_plot').replace(/[^a-z0-9_-]+/gi, '_')}.csv`;
    link.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 1500);
  };

  return (
    <div className="plot-card">
      <canvas
        ref={canvasRef}
        className="plot-canvas"
        style={{ width: '100%', height: `${height}px`, display: 'block', touchAction: 'none' }}
        onPointerDown={(e) => {
          try {
            e.currentTarget.setPointerCapture(e.pointerId);
          } catch {
            // ignore
          }
          pointersRef.current.set(e.pointerId, { x: e.clientX, y: e.clientY });
          if (pointersRef.current.size === 1) {
            downPosRef.current = { x: e.clientX, y: e.clientY };
          } else {
            downPosRef.current = null;
          }
          if (pointersRef.current.size === 2) {
            const pts = Array.from(pointersRef.current.values());
            pinchDistRef.current = Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y);
          } else {
            pinchDistRef.current = null;
          }
          handlePointer(e.clientX, e.clientY);
        }}
        onPointerMove={(e) => {
          const prev = pointersRef.current.get(e.pointerId);
          if (prev) {
            pointersRef.current.set(e.pointerId, { x: e.clientX, y: e.clientY });
            if (pointersRef.current.size >= 2) {
              const pts = Array.from(pointersRef.current.values());
              const dist = Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y);
              if (pinchDistRef.current && dist > 10) {
                applyZoomFactor(pinchDistRef.current / dist);
              }
              pinchDistRef.current = dist;
              return;
            }
            if (canvasRef.current) {
              const rect = canvasRef.current.getBoundingClientRect();
              const pw = Math.max(20, rect.width - pad.l - pad.r);
              const ph = Math.max(20, height - pad.t - pad.b);
              const dxPx = e.clientX - prev.x;
              const dyPx = e.clientY - prev.y;
              if (Math.hypot(dxPx, dyPx) > 1) {
                const spanX = bounds.xMax - bounds.xMin;
                const spanY = bounds.yMax - bounds.yMin;
                const shiftX = -(dxPx / pw) * spanX;
                const shiftY = (dyPx / ph) * spanY;
                setZoom({
                  xMin: bounds.xMin + shiftX,
                  xMax: bounds.xMax + shiftX,
                  yMin: bounds.yMin + shiftY,
                  yMax: bounds.yMax + shiftY,
                });
              }
            }
          }
          handlePointer(e.clientX, e.clientY);
        }}
        onPointerUp={(e) => {
          const dp = downPosRef.current;
          if (dp && onPlotClick && canvasRef.current && pointersRef.current.size === 1) {
            if (Math.hypot(e.clientX - dp.x, e.clientY - dp.y) < 6) {
              const rect = canvasRef.current.getBoundingClientRect();
              const px = e.clientX - rect.left;
              const py = e.clientY - rect.top;
              const pw = Math.max(20, rect.width - pad.l - pad.r);
              const ph = Math.max(20, height - pad.t - pad.b);
              if (px >= pad.l && px <= pad.l + pw && py >= pad.t && py <= pad.t + ph) {
                const b = boundsRef.current;
                const x = b.xMin + ((px - pad.l) / pw) * (b.xMax - b.xMin);
                const y = b.yMax - ((py - pad.t) / ph) * (b.yMax - b.yMin);
                if (Number.isFinite(x) && Number.isFinite(y)) {
                  onPlotClick(x, y);
                }
              }
            }
          }
          downPosRef.current = null;
          pointersRef.current.delete(e.pointerId);
          pinchDistRef.current = null;
        }}
        onPointerCancel={(e) => {
          pointersRef.current.delete(e.pointerId);
          pinchDistRef.current = null;
        }}
      />
      <div className="plot-footer">
        <span className="plot-readout">{hoverInfo || 'Drag to pan • Pinch/scroll to zoom'}</span>
        <div className="plot-actions">
          {zoom && (
            <button type="button" className="mini-btn" onClick={() => setZoom(null)}>
              Reset
            </button>
          )}
          <button type="button" className="mini-btn" onClick={exportPng}>
            PNG
          </button>
          {scene.polylines.length > 0 && (
            <button type="button" className="mini-btn" onClick={exportCsv}>
              CSV
            </button>
          )}
        </div>
      </div>
    </div>
  );
};
