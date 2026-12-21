import React, { useCallback, useEffect, useRef, useState } from 'react';
import { BrainMeshPayload, BuildBrainMeshOpts } from '../model/tvbModels';

interface BrainWebGL2ViewProps {
  cellId: string;
  surfGid?: string;
  rmGid?: string;
  connGid?: string;
  sensGid?: string;
  tractsGid?: string;
  tsGid?: string;
  mosaicJson?: string;
  scalarMapGid?: string;
  overlayMode?: string;
  scalarRow?: number;
  initialMode?: number;
  initialSplit?: boolean;
  buildMesh: (opts: BuildBrainMeshOpts) => Promise<BrainMeshPayload | null>;
  updateColors: (
    cellId: string,
    timeIdx: number,
    stateVarIdx: number,
    selectedRegion: number
  ) => Promise<Float32Array | null>;
  pickRegion: (
    cellId: string,
    ox: number,
    oy: number,
    oz: number,
    dx: number,
    dy: number,
    dz: number
  ) => Promise<number>;
}

const VERT_SRC = `#version 300 es
precision highp float;
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNorm;
layout(location = 2) in vec3 aCol;
uniform mat4 uMvp;
uniform mat4 uModel;
out vec3 vNormal;
out vec3 vColor;
void main() {
  gl_Position = uMvp * vec4(aPos, 1.0);
  vNormal = mat3(uModel) * aNorm;
  vColor = aCol;
}
`;

const FRAG_SRC = `#version 300 es
precision highp float;
in vec3 vNormal;
in vec3 vColor;
uniform float uFlat;
out vec4 fragColor;
void main() {
  if (uFlat > 0.5) {
    fragColor = vec4(vColor, 0.85);
    return;
  }
  vec3 n = normalize(vNormal + vec3(1e-5));
  vec3 l1 = normalize(vec3(0.45, 0.65, 0.75));
  vec3 l2 = normalize(vec3(-0.6, -0.3, -0.5));
  float d1 = max(dot(n, l1), 0.0);
  float d2 = max(dot(n, l2), 0.0);
  vec3 lit = vColor * (0.28 + 0.62 * d1 + 0.22 * d2);
  fragColor = vec4(clamp(lit, 0.0, 1.0), 1.0);
}
`;

function perspectiveMat(fovyRad: number, aspect: number, near: number, far: number): Float32Array {
  const f = 1.0 / Math.tan(fovyRad / 2);
  const nf = 1 / (near - far);
  return new Float32Array([
    f / aspect, 0, 0, 0,
    0, f, 0, 0,
    0, 0, (far + near) * nf, -1,
    0, 0, 2 * far * near * nf, 0,
  ]);
}

function mulMat4(a: Float32Array, b: Float32Array): Float32Array {
  const out = new Float32Array(16);
  for (let c = 0; c < 4; c += 1) {
    for (let r = 0; r < 4; r += 1) {
      out[c * 4 + r] =
        a[0 * 4 + r] * b[c * 4 + 0] +
        a[1 * 4 + r] * b[c * 4 + 1] +
        a[2 * 4 + r] * b[c * 4 + 2] +
        a[3 * 4 + r] * b[c * 4 + 3];
    }
  }
  return out;
}

function lookAtMat(eye: [number, number, number], target: [number, number, number]): Float32Array {
  let zx = eye[0] - target[0];
  let zy = eye[1] - target[1];
  let zz = eye[2] - target[2];
  const zlen = Math.hypot(zx, zy, zz) || 1;
  zx /= zlen; zy /= zlen; zz /= zlen;

  let xx = 0 * zz - 1 * zy;
  let xy = 1 * zx - 0 * zz;
  let xz = 0 * zy - 0 * zx;
  const xlen = Math.hypot(xx, xy, xz) || 1;
  xx /= xlen; xy /= xlen; xz /= xlen;

  const yx = zy * xz - zz * xy;
  const yy = zz * xx - zx * xz;
  const yz = zx * xy - zy * xx;

  return new Float32Array([
    xx, yx, zx, 0,
    xy, yy, zy, 0,
    xz, yz, zz, 0,
    -(xx * eye[0] + xy * eye[1] + xz * eye[2]),
    -(yx * eye[0] + yy * eye[1] + yz * eye[2]),
    -(zx * eye[0] + zy * eye[1] + zz * eye[2]),
    1,
  ]);
}

export const BrainWebGL2View: React.FC<BrainWebGL2ViewProps> = ({
  cellId,
  surfGid = '',
  rmGid = '',
  connGid = '',
  sensGid = '',
  tractsGid = '',
  tsGid = '',
  mosaicJson = '',
  scalarMapGid = '',
  overlayMode = 'Auto',
  scalarRow = 0,
  initialMode,
  initialSplit = false,
  buildMesh,
  updateColors,
  pickRegion,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const glStateRef = useRef<{
    gl: WebGL2RenderingContext;
    prog: WebGLProgram;
    uMvp: WebGLUniformLocation | null;
    uModel: WebGLUniformLocation | null;
    uFlat: WebGLUniformLocation | null;
    vbo: WebGLBuffer | null;
    ibo: WebGLBuffer | null;
    lineVbo: WebGLBuffer | null;
    vboByteLength: number;
    building: boolean;
    nIndices: number;
    nLines: number;
    center: [number, number, number];
    radius: number;
  } | null>(null);

  const [mode, setMode] = useState<number>(initialMode ?? (surfGid ? 0 : 1));
  const [splitHemi, setSplitHemi] = useState(Boolean(initialSplit));
  const [showEdges, setShowEdges] = useState(true);
  const [timeIdx, setTimeIdx] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [selectedRegion, setSelectedRegion] = useState(-1);
  const [rebuildTick, setRebuildTick] = useState(0);
  const lastColorArgsRef = useRef<{ timeIdx: number; selectedRegion: number }>({
    timeIdx: 0,
    selectedRegion: -1,
  });
  const [meta, setMeta] = useState<{
    nTime: number;
    nStateVars: number;
    samplePeriodMs: number;
    regionLabels: string[];
    scalarLabel: string;
    tsMin: number;
    tsMax: number;
    loading: boolean;
    error: string | null;
  }>({
    nTime: 0,
    nStateVars: 1,
    samplePeriodMs: 1,
    regionLabels: [],
    scalarLabel: '',
    tsMin: 0,
    tsMax: 0,
    loading: true,
    error: null,
  });

  const camRef = useRef({ yaw: 0.65, pitch: 0.35, distMul: 2.7 });
  const pointersRef = useRef<Map<number, { x: number; y: number }>>(new Map());
  const pinchDistRef = useRef<number | null>(null);
  const dragMovedRef = useRef(false);

  useEffect(() => {
    if (initialMode !== undefined) setMode(initialMode);
  }, [initialMode]);

  useEffect(() => {
    if (initialSplit !== undefined) setSplitHemi(Boolean(initialSplit));
  }, [initialSplit]);

  // Reset invalid mode / selection when scene assets change
  useEffect(() => {
    setSelectedRegion(-1);
    setPlaying(false);
    setTimeIdx(0);
  }, [connGid, surfGid]);

  useEffect(() => {
    if (mode === 2 && !sensGid) setMode(surfGid ? 0 : 1);
    else if (mode === 3 && !tractsGid) setMode(surfGid ? 0 : 1);
    else if (mode === 0 && !surfGid && connGid) setMode(1);
  }, [mode, surfGid, connGid, sensGid, tractsGid]);

  const drawFrame = useCallback(() => {
    const st = glStateRef.current;
    const canvas = canvasRef.current;
    if (!st || !canvas || st.gl.isContextLost()) return;
    const { gl, prog, uMvp, uModel, uFlat, vbo, ibo, lineVbo, nIndices, nLines, center, radius } = st;

    const rect = canvas.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    const dpr = window.devicePixelRatio || 1;
    const cw = Math.max(100, Math.floor(rect.width * dpr));
    const ch = Math.max(100, Math.floor(rect.height * dpr));
    if (canvas.width !== cw || canvas.height !== ch) {
      canvas.width = cw;
      canvas.height = ch;
    }

    gl.viewport(0, 0, cw, ch);
    gl.clearColor(0.043, 0.067, 0.125, 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST);

    const { yaw, pitch, distMul } = camRef.current;
    const dist = Math.max(20, radius * distMul);
    const cp = Math.cos(pitch);
    const eye: [number, number, number] = [
      center[0] + dist * cp * Math.cos(yaw),
      center[1] + dist * cp * Math.sin(yaw),
      center[2] + dist * Math.sin(pitch),
    ];

    const proj = perspectiveMat((42 * Math.PI) / 180, cw / ch, dist * 0.02, dist * 10);
    const view = lookAtMat(eye, center);
    const mvp = mulMat4(proj, view);
    const ident = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);

    gl.useProgram(prog);
    gl.uniformMatrix4fv(uMvp, false, mvp);
    gl.uniformMatrix4fv(uModel, false, ident);

    if (nIndices > 0 && vbo && ibo) {
      gl.uniform1f(uFlat, 0.0);
      gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 36, 0);
      gl.enableVertexAttribArray(1);
      gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 36, 12);
      gl.enableVertexAttribArray(2);
      gl.vertexAttribPointer(2, 3, gl.FLOAT, false, 36, 24);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ibo);
      gl.drawElements(gl.TRIANGLES, nIndices, gl.UNSIGNED_INT, 0);
    }

    if (nLines > 0 && lineVbo) {
      gl.uniform1f(uFlat, 1.0);
      gl.bindBuffer(gl.ARRAY_BUFFER, lineVbo);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 36, 0);
      gl.enableVertexAttribArray(1);
      gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 36, 12);
      gl.enableVertexAttribArray(2);
      gl.vertexAttribPointer(2, 3, gl.FLOAT, false, 36, 24);
      gl.drawArrays(gl.LINES, 0, nLines);
    }
  }, []);

  const initWebGl = useCallback((canvas: HTMLCanvasElement) => {
    const gl = canvas.getContext('webgl2', { antialias: true, preserveDrawingBuffer: true });
    if (!gl) {
      setMeta((m) => ({ ...m, loading: false, error: 'WebGL2 unavailable in this browser' }));
      return;
    }

    const compile = (type: number, src: string): WebGLShader => {
      const sh = gl.createShader(type);
      if (!sh) throw new Error('gl.createShader returned null');
      gl.shaderSource(sh, src);
      gl.compileShader(sh);
      if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
        const log = gl.getShaderInfoLog(sh) || 'Shader compile error';
        gl.deleteShader(sh);
        throw new Error(log);
      }
      return sh;
    };

    try {
      const vs = compile(gl.VERTEX_SHADER, VERT_SRC);
      const fs = compile(gl.FRAGMENT_SHADER, FRAG_SRC);
      const prog = gl.createProgram();
      if (!prog) throw new Error('gl.createProgram returned null');
      gl.attachShader(prog, vs);
      gl.attachShader(prog, fs);
      gl.linkProgram(prog);
      gl.deleteShader(vs);
      gl.deleteShader(fs);
      if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
        const log = gl.getProgramInfoLog(prog) || 'Program link error';
        gl.deleteProgram(prog);
        throw new Error(log);
      }

      glStateRef.current = {
        gl,
        prog,
        uMvp: gl.getUniformLocation(prog, 'uMvp'),
        uModel: gl.getUniformLocation(prog, 'uModel'),
        uFlat: gl.getUniformLocation(prog, 'uFlat'),
        vbo: gl.createBuffer(),
        ibo: gl.createBuffer(),
        lineVbo: gl.createBuffer(),
        vboByteLength: 0,
        building: false,
        nIndices: 0,
        nLines: 0,
        center: [0, 0, 0],
        radius: 100,
      };
    } catch (err) {
      setMeta((m) => ({ ...m, loading: false, error: String(err) }));
    }
  }, []);

  // Init WebGL2 program & listeners
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    initWebGl(canvas);

    const onContextLost = (e: Event) => {
      e.preventDefault();
      setPlaying(false);
    };
    const onContextRestored = () => {
      initWebGl(canvas);
      setRebuildTick((t) => t + 1);
    };
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      camRef.current.distMul = Math.max(
        1.1,
        Math.min(6.0, camRef.current.distMul * (e.deltaY > 0 ? 1.08 : 0.92))
      );
      drawFrame();
    };
    const ro = new ResizeObserver(() => drawFrame());

    canvas.addEventListener('webglcontextlost', onContextLost);
    canvas.addEventListener('webglcontextrestored', onContextRestored);
    canvas.addEventListener('wheel', onWheel, { passive: false });
    ro.observe(canvas);

    return () => {
      ro.disconnect();
      canvas.removeEventListener('webglcontextlost', onContextLost);
      canvas.removeEventListener('webglcontextrestored', onContextRestored);
      canvas.removeEventListener('wheel', onWheel);
      const st = glStateRef.current;
      if (st) {
        if (st.vbo) st.gl.deleteBuffer(st.vbo);
        if (st.ibo) st.gl.deleteBuffer(st.ibo);
        if (st.lineVbo) st.gl.deleteBuffer(st.lineVbo);
        st.gl.deleteProgram(st.prog);
        glStateRef.current = null;
      }
    };
  }, [initWebGl, drawFrame]);

  // Rebuild geometry when scene/mode/split/edges or static-highlight fallback change
  useEffect(() => {
    let cancelled = false;
    if (glStateRef.current) {
      glStateRef.current.building = true;
      glStateRef.current.nIndices = 0;
      glStateRef.current.nLines = 0;
      glStateRef.current.vboByteLength = 0;
    }
    setMeta((m) => ({ ...m, loading: true, error: null }));
    void buildMesh({
      cellId,
      surfGid,
      rmGid,
      connGid,
      sensGid,
      tractsGid,
      tsGid,
      mosaicJson,
      mode,
      splitHemi,
      showEdges,
      showBorders: true,
      edgeThresh: 0.2,
      timeIdx,
      stateVarIdx: 0,
      selectedRegion,
      scalarMapGid,
      overlayMode,
      scalarRow,
    })
      .then((mesh) => {
        if (cancelled || !mesh || !glStateRef.current) return;
        const st = glStateRef.current;
        const { gl } = st;
        gl.bindBuffer(gl.ARRAY_BUFFER, st.vbo);
        gl.bufferData(gl.ARRAY_BUFFER, mesh.triVertices, gl.DYNAMIC_DRAW);
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, st.ibo);
        gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, mesh.triIndices, gl.STATIC_DRAW);
        gl.bindBuffer(gl.ARRAY_BUFFER, st.lineVbo);
        gl.bufferData(gl.ARRAY_BUFFER, mesh.lineVertices, gl.STATIC_DRAW);

        st.vboByteLength = mesh.triVertices.byteLength;
        st.building = false;
        st.nIndices = mesh.triIndices.length;
        st.nLines = Math.floor(mesh.lineVertices.length / 9);
        st.center = mesh.center;
        st.radius = mesh.boundingRadius || 100;
        lastColorArgsRef.current = { timeIdx, selectedRegion };

        setTimeIdx((t) => (mesh.nTime > 0 ? Math.min(t, mesh.nTime - 1) : 0));
        setMeta({
          nTime: mesh.nTime,
          nStateVars: mesh.nStateVars,
          samplePeriodMs: mesh.samplePeriodMs,
          regionLabels: mesh.regionLabels,
          scalarLabel: mesh.scalarLabel || '',
          tsMin: mesh.tsMin,
          tsMax: mesh.tsMax,
          loading: false,
          error: null,
        });
        drawFrame();
      })
      .catch((err) => {
        if (!cancelled) {
          if (glStateRef.current) glStateRef.current.building = false;
          setMeta((m) => ({ ...m, loading: false, error: String(err) }));
        }
      });
    return () => {
      cancelled = true;
    };
  }, [cellId, surfGid, rmGid, connGid, sensGid, tractsGid, tsGid, mosaicJson, scalarMapGid, overlayMode, scalarRow, mode, splitHemi, showEdges, rebuildTick, buildMesh, drawFrame]);

  // Fast color refresh on timeIdx or selectedRegion (supports static ScalarMap & falls back on parcellation)
  useEffect(() => {
    const st = glStateRef.current;
    if (!st || st.building || st.nIndices === 0) return;
    if (
      lastColorArgsRef.current.timeIdx === timeIdx &&
      lastColorArgsRef.current.selectedRegion === selectedRegion
    ) {
      return;
    }
    let cancelled = false;
    void updateColors(cellId, timeIdx, 0, selectedRegion).then((verts) => {
      if (cancelled || !glStateRef.current) return;
      const cur = glStateRef.current;
      if (cur.building) return;
      if (!verts || verts.byteLength !== cur.vboByteLength) {
        if (meta.nTime <= 0) {
          setRebuildTick((t) => t + 1);
        }
        return;
      }
      lastColorArgsRef.current = { timeIdx, selectedRegion };
      const { gl, vbo } = cur;
      gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, verts);
      drawFrame();
    });
    return () => {
      cancelled = true;
    };
  }, [cellId, timeIdx, selectedRegion, meta.nTime, updateColors, drawFrame]);

  // Playback timer
  useEffect(() => {
    if (!playing || meta.nTime <= 1) return;
    const id = window.setInterval(() => {
      setTimeIdx((t) => (t + 1) % meta.nTime);
    }, 45);
    return () => window.clearInterval(id);
  }, [playing, meta.nTime]);

  const handleTapPick = async (clientX: number, clientY: number) => {
    const st = glStateRef.current;
    const canvas = canvasRef.current;
    if (!st || !canvas) return;
    const rect = canvas.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    const nx = ((clientX - rect.left) / rect.width) * 2 - 1;
    const ny = 1 - ((clientY - rect.top) / rect.height) * 2;
    const { yaw, pitch, distMul } = camRef.current;
    const dist = Math.max(20, st.radius * distMul);
    const cp = Math.cos(pitch);
    const eye: [number, number, number] = [
      st.center[0] + dist * cp * Math.cos(yaw),
      st.center[1] + dist * cp * Math.sin(yaw),
      st.center[2] + dist * Math.sin(pitch),
    ];

    let fx = st.center[0] - eye[0];
    let fy = st.center[1] - eye[1];
    let fz = st.center[2] - eye[2];
    const flen = Math.hypot(fx, fy, fz) || 1;
    fx /= flen; fy /= flen; fz /= flen;

    let rx = fy * 1 - fz * 0;
    let ry = fz * 0 - fx * 1;
    let rz = fx * 0 - fy * 0;
    const rlen = Math.hypot(rx, ry, rz) || 1;
    rx /= rlen; ry /= rlen; rz /= rlen;

    const ux = ry * fz - rz * fy;
    const uy = rz * fx - rx * fz;
    const uz = rx * fy - ry * fx;

    const tanHalf = Math.tan(((42 * Math.PI) / 180) / 2);
    const aspect = rect.width / rect.height;
    const dx = fx + rx * nx * tanHalf * aspect + ux * ny * tanHalf;
    const dy = fy + ry * nx * tanHalf * aspect + uy * ny * tanHalf;
    const dz = fz + rz * nx * tanHalf * aspect + uz * ny * tanHalf;
    const dl = Math.hypot(dx, dy, dz) || 1;

    const hit = await pickRegion(cellId, eye[0], eye[1], eye[2], dx / dl, dy / dl, dz / dl);
    setSelectedRegion(hit);
  };

  return (
    <div className="brain-card">
      <div className="brain-toolbar">
        <div className="chip-row">
          {[
            ...(surfGid ? [{ id: 0, label: 'Surface' }] : []),
            { id: 1, label: 'Connectome' },
            ...(sensGid ? [{ id: 2, label: 'Sensors' }] : []),
            ...(tractsGid ? [{ id: 3, label: 'Tracts' }] : []),
          ].map((m) => (
            <button
              key={m.id}
              type="button"
              className={`mini-chip ${mode === m.id ? 'active' : ''}`}
              onClick={() => setMode(m.id)}
            >
              {m.label}
            </button>
          ))}
        </div>
        <div className="chip-row">
          <button
            type="button"
            className={`mini-chip ${splitHemi ? 'active' : ''}`}
            onClick={() => setSplitHemi((v) => !v)}
          >
            Split
          </button>
          <button
            type="button"
            className={`mini-chip ${showEdges ? 'active' : ''}`}
            onClick={() => setShowEdges((v) => !v)}
          >
            Edges
          </button>
        </div>
      </div>

      <div className="brain-canvas-wrap">
        <canvas
          ref={canvasRef}
          className="brain-canvas"
          style={{ width: '100%', height: '250px', display: 'block', touchAction: 'none' }}
          onPointerDown={(e) => {
            try {
              e.currentTarget.setPointerCapture(e.pointerId);
            } catch {
              // ignore
            }
            pointersRef.current.set(e.pointerId, { x: e.clientX, y: e.clientY });
            dragMovedRef.current = false;
            if (pointersRef.current.size === 2) {
              const pts = Array.from(pointersRef.current.values());
              pinchDistRef.current = Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y);
            } else {
              pinchDistRef.current = null;
            }
          }}
          onPointerMove={(e) => {
            const prev = pointersRef.current.get(e.pointerId);
            if (!prev) return;
            const dx = e.clientX - prev.x;
            const dy = e.clientY - prev.y;
            if (Math.hypot(dx, dy) > 2) dragMovedRef.current = true;
            pointersRef.current.set(e.pointerId, { x: e.clientX, y: e.clientY });
            if (pointersRef.current.size >= 2) {
              const pts = Array.from(pointersRef.current.values());
              const dist = Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y);
              if (pinchDistRef.current && dist > 10) {
                camRef.current.distMul = Math.max(
                  1.1,
                  Math.min(6.0, camRef.current.distMul * (pinchDistRef.current / dist))
                );
                drawFrame();
              }
              pinchDistRef.current = dist;
              return;
            }
            camRef.current.yaw -= dx * 0.012;
            camRef.current.pitch = Math.max(-1.45, Math.min(1.45, camRef.current.pitch + dy * 0.012));
            drawFrame();
          }}
          onPointerUp={(e) => {
            const wasSingleTap = pointersRef.current.size === 1 && !dragMovedRef.current;
            pointersRef.current.delete(e.pointerId);
            pinchDistRef.current = null;
            if (wasSingleTap) {
              void handleTapPick(e.clientX, e.clientY);
            }
          }}
          onPointerCancel={(e) => {
            pointersRef.current.delete(e.pointerId);
            pinchDistRef.current = null;
          }}
        />
        {meta.loading && <div className="brain-overlay">Building 3D brain mesh...</div>}
        {meta.error && <div className="brain-overlay error">{meta.error}</div>}
        {selectedRegion >= 0 && (
          <div className="brain-region-pill">
            Region {selectedRegion}: {meta.regionLabels[selectedRegion] ?? `R${selectedRegion}`}
          </div>
        )}
        {meta.tsMax > meta.tsMin && (
          <div
            style={{
              position: 'absolute',
              right: 8,
              bottom: 8,
              background: 'rgba(10, 14, 24, 0.82)',
              border: '1px solid rgba(148, 163, 184, 0.35)',
              borderRadius: 6,
              padding: '4px 8px',
              minWidth: 118,
              pointerEvents: 'none',
            }}
          >
            <div style={{ fontSize: 10, fontWeight: 600, marginBottom: 3, opacity: 0.95 }}>
              {meta.scalarLabel || 'Activity'}
            </div>
            <div
              style={{
                height: 6,
                borderRadius: 3,
                background: 'linear-gradient(90deg, #0f2e6b, #0f85bd, #38eb61, #f2c71f, #ff4538)',
                marginBottom: 3,
              }}
            />
            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 10, opacity: 0.9 }}>
              <span>{meta.tsMin.toFixed(2)}</span>
              <span>{meta.tsMax.toFixed(2)}</span>
            </div>
          </div>
        )}
      </div>

      {meta.nTime > 1 && (
        <div className="brain-scrubber">
          <button
            type="button"
            className="mini-btn"
            onClick={() => setPlaying((p) => !p)}
          >
            {playing ? 'Pause' : 'Play'}
          </button>
          <input
            type="range"
            min={0}
            max={meta.nTime - 1}
            value={Math.min(timeIdx, meta.nTime - 1)}
            onChange={(e) => {
              setPlaying(false);
              setTimeIdx(Number(e.target.value));
            }}
          />
          <span className="mono-small">
            {(timeIdx * meta.samplePeriodMs).toFixed(0)} ms
          </span>
        </div>
      )}
    </div>
  );
};
