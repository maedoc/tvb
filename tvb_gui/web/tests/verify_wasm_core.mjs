import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

const wasmJsPath = path.resolve(process.cwd(), 'web/public/wasm/tvb_studio_wasm.js');
assert.ok(fs.existsSync(wasmJsPath), `Missing built WASM JS at ${wasmJsPath}`);

const { default: createTvbModule } = await import(pathToFileURL(wasmJsPath).href);
const Module = await createTvbModule();

const tempRoot = fs.mkdtempSync(path.join(os.tmpdir(), 'tvb_wasm_verify_'));
let lastProgress = '';
globalThis.__tvbOnJobProgress = (status, prog) => {
  lastProgress = `${status} (${Math.round(prog * 100)}%)`;
};

function pumpUntilIdle(handle, maxPumps = 64) {
  let pumped = 0;
  while (pumped < maxPumps && Module.pumpOneJob(handle)) {
    pumped += 1;
    Module.sessionPollAsync(handle);
  }
  Module.sessionPollAsync(handle);
  return pumped;
}

const t0 = performance.now();
const handle = Module.init(tempRoot);
assert.ok(handle > 0, 'Module.init must return positive handle');
const projectId = Module.defaultProjectId(handle);
assert.ok(projectId >= 1, 'defaultProjectId must be >= 1');

try {
  // 1. Catalog & Workbench Tools/Workflows
  const tools = JSON.parse(Module.workbenchToolsJson(handle));
  const workflows = JSON.parse(Module.workbenchWorkflowsJson(handle));
  assert.equal(tools.length, 43, `Expected 43 tools, got ${tools.length}`);
  assert.equal(workflows.length, 10, `Expected 10 workflows, got ${workflows.length}`);
  console.log(`[ok] Workbench loaded: ${tools.length} tools, ${workflows.length} workflows`);

  // 2. Fuzzy suggestions & datatype default tool helper
  let snap = JSON.parse(Module.sessionNew(handle, 'WASM Verify Session'));
  assert.equal(snap.title, 'WASM Verify Session');
  const sugPhase = JSON.parse(Module.sessionSuggestNextJson(handle, '', 'bifurcation'));
  assert.ok(sugPhase.length > 0, 'Fuzzy search for "bifurcation" should return hits');
  const defConnTool = JSON.parse(Module.defaultToolForDatatypeJson('Connectivity'));
  assert.ok(defConnTool.tool_id, 'defaultToolForDatatypeJson(Connectivity) should return a tool_id');
  console.log(`[ok] Fuzzy search & default tool mapping verified (${defConnTool.tool_id})`);

  // 3. AUTO-2000 1D continuation + phase plane
  const tAuto0 = performance.now();
  const cAuto = Module.sessionAddCell(
    handle,
    'dyn.continue_1d',
    JSON.stringify({ model: 'MontbrioPazoRoxin', param_name: 'eta', p_min: -10.0, p_max: 2.0 }),
    '',
    false
  );
  assert.ok(cAuto, 'dyn.continue_1d cell created');
  Module.sessionRunCell(handle, cAuto, true, false);
  pumpUntilIdle(handle);
  snap = JSON.parse(Module.sessionSnapshotJson(handle));
  const autoCell = snap.cells.find((c) => c.id === cAuto);
  assert.equal(autoCell?.state, 'clean', `dyn.continue_1d state should be clean, got ${autoCell?.state}: ${autoCell?.error}`);
  assert.ok((autoCell.scenes?.length ?? 0) >= 1, 'AUTO-2000 continuation must produce at least 1 plot scene');
  // Switching model away from MontbrioPazoRoxin must auto-update param_name & bounds cleanly
  Module.sessionSetCellParam(handle, cAuto, 'model', JSON.stringify('Generic2dOscillator'));
  pumpUntilIdle(handle);
  snap = JSON.parse(Module.sessionSnapshotJson(handle));
  const switchedAuto = snap.cells.find((c) => c.id === cAuto);
  assert.equal(switchedAuto?.state, 'clean', `dyn.continue_1d after switching to Generic2dOscillator failed: ${switchedAuto?.error}`);
  assert.notEqual(switchedAuto?.params?.param_name, 'eta', 'param_name must switch off stale eta');
  console.log(`[ok] AUTO-2000 1D continuation + model switch to ${switchedAuto.params.model} (${switchedAuto.params.param_name}) (${(performance.now() - tAuto0).toFixed(0)} ms)`);

  // 4. Synthetic connectivity + mosaic config + simulation + connectivityRegionsForCell
  const cConn = Module.sessionAddCell(
    handle,
    'conn.synthetic',
    JSON.stringify({ n_regions: 12 }),
    cAuto,
    false
  );
  Module.sessionRunCell(handle, cConn, true, false);
  pumpUntilIdle(handle);
  const regList = JSON.parse(Module.connectivityRegionsJsonForCell(handle, cConn));
  assert.equal(regList.length, 12, 'connectivityRegionsJsonForCell must return 12 regions');
  assert.equal(typeof regList[0].idx, 'number', 'region element must include numeric idx');
  assert.equal(typeof regList[0].label, 'string', 'region element must include string label');
  assert.equal(typeof regList[0].hemi, 'string', 'region element must include string hemi');
  assert.equal(typeof regList[0].selected, 'boolean', 'region element must include boolean selected');

  const cMos = Module.sessionAddCell(
    handle,
    'mosaic.configure',
    JSON.stringify({ model: 'Generic2dOscillator', length_ms: 120.0 }),
    cConn,
    false
  );
  Module.sessionRunCell(handle, cMos, true, false);
  pumpUntilIdle(handle);

  const cSim = Module.sessionAddCell(
    handle,
    'sim.run_mosaic',
    JSON.stringify({ length_ms: 120.0 }),
    cMos,
    false
  );
  Module.sessionRunCell(handle, cSim, true, false);
  pumpUntilIdle(handle);
  snap = JSON.parse(Module.sessionSnapshotJson(handle));
  const simCell = snap.cells.find((c) => c.id === cSim);
  assert.equal(simCell?.state, 'clean', `sim.run_mosaic should be clean, got ${simCell?.state}: ${simCell?.error}`);
  assert.ok((simCell.output_gids?.length ?? 0) >= 1, 'sim.run_mosaic must create output TimeSeries GID');

  // Verify sessionAvailableSweepParamsJson (Web ParamSpacePickerSheet parity)
  const sweepParams = JSON.parse(Module.sessionAvailableSweepParamsJson(handle, cMos));
  assert.ok(Array.isArray(sweepParams) && sweepParams.length > 0, 'sessionAvailableSweepParamsJson must return non-empty array');
  assert.ok(sweepParams.some((p) => p.key === 's0.intra.a'), 'sweepParams should include s0.intra.a');

  // Verify Wave 1/2 tools (kuramoto, complexity, geodesic_coupling, bayesian_posterior, ts.inspect, compare.overlay)
  const cKur = Module.sessionAddCell(handle, 'analyze.run', JSON.stringify({ kind: 'kuramoto' }), cSim, false);
  const cCplx = Module.sessionAddCell(handle, 'analyze.run', JSON.stringify({ kind: 'complexity' }), cSim, false);
  const cGeo = Module.sessionAddCell(handle, 'surface.geodesic_coupling', JSON.stringify({ max_distance_mm: 50.0, kernel_kind: 'MexicanHat' }), '', false);
  const cTsIns = Module.sessionAddCell(handle, 'ts.inspect', JSON.stringify({ view_mode: 'Stacked', max_channels: 6, zscore: true }), cSim, false);
  const cBayes = Module.sessionAddCell(
    handle,
    'fit.bayesian_posterior',
    JSON.stringify({
      model: 'Generic2dOscillator',
      method: 'Laplace',
      target_kind: 'trajectory',
      param0_key: 'model.a',
      param1_key: 'coupling_scale',
      prior_sigma: 1.5,
      n_draws: 30,
      max_iters: 15,
      n_nodes: 4,
      n_steps: 30,
      seed: 42,
    }),
    '',
    false
  );
  const cBayes2 = Module.sessionAddCell(
    handle,
    'fit.bayesian_posterior',
    JSON.stringify({
      model: 'Generic2dOscillator',
      method: 'Pathfinder',
      target_kind: 'trajectory',
      param0_key: 'model.a',
      param1_key: 'coupling_scale',
      prior_sigma: 1.5,
      n_draws: 30,
      max_iters: 15,
      n_nodes: 4,
      n_steps: 30,
      seed: 43,
    }),
    '',
    false
  );
  Module.sessionRunCell(handle, cKur, false, false);
  Module.sessionRunCell(handle, cCplx, false, false);
  Module.sessionRunCell(handle, cGeo, false, false);
  Module.sessionRunCell(handle, cTsIns, false, false);
  Module.sessionRunCell(handle, cBayes, false, false);
  Module.sessionRunCell(handle, cBayes2, false, false);
  pumpUntilIdle(handle);
  const cCmp = Module.sessionAddCell(handle, 'compare.overlay', JSON.stringify({ mode: 'Posteriors', index: 0 }), cBayes2, false);
  Module.sessionRunCell(handle, cCmp, false, false);
  pumpUntilIdle(handle);
  snap = JSON.parse(Module.sessionSnapshotJson(handle));
  for (const [cid, label] of [
    [cKur, 'kuramoto'],
    [cCplx, 'complexity'],
    [cGeo, 'geodesic_coupling'],
    [cTsIns, 'ts.inspect'],
    [cBayes, 'fit.bayesian_posterior'],
    [cBayes2, 'fit.bayesian_posterior(Pathfinder)'],
    [cCmp, 'compare.overlay'],
  ]) {
    const cell = snap.cells.find((c) => c.id === cid);
    assert.equal(cell?.state, 'clean', `${label} should be clean in WASM, got ${cell?.state}: ${cell?.error}`);
    assert.ok((cell?.scenes?.length ?? 0) >= 1, `${label} must emit >=1 Plot2DScene`);
  }
  console.log(`[ok] Mosaic simulation + sweepParams (${sweepParams.length}) + Wave 1/2 tools (kuramoto/complexity/geodesic/ts.inspect/Laplace/Pathfinder/compare.overlay) verified`);

  // Verify Wave 3 tools (mosaic.add_stimulus, mosaic.add_monitor, surface.eigenmodes, fit.sparse_ec)
  const cStimW3 = Module.sessionAddCell(
    handle,
    'mosaic.add_stimulus',
    JSON.stringify({ kind: 'DoubleGaussian', amp: 0.6, sigma_ms: 14.0, amp2: 0.25, onset: 30.0 }),
    cMos,
    false
  );
  const cMonW3 = Module.sessionAddCell(
    handle,
    'mosaic.add_monitor',
    JSON.stringify({ kind: 'EEG', period: 10.0, auto_leadfield: true, n_sensors: 12 }),
    cStimW3,
    false
  );
  const cEigW3 = Module.sessionAddCell(
    handle,
    'surface.eigenmodes',
    JSON.stringify({ source: 'Connectome', n_modes: 4, active_mode: 2 }),
    cConn,
    false
  );
  const cEcW3 = Module.sessionAddCell(
    handle,
    'fit.sparse_ec',
    JSON.stringify({ l1_lambda: 0.02, apply_homeostasis: true, max_iters: 30 }),
    cConn,
    false
  );
  Module.sessionRunCell(handle, cStimW3, false, false);
  pumpUntilIdle(handle);
  Module.sessionRunCell(handle, cMonW3, false, false);
  Module.sessionRunCell(handle, cEigW3, false, false);
  Module.sessionRunCell(handle, cEcW3, false, false);
  pumpUntilIdle(handle);
  snap = JSON.parse(Module.sessionSnapshotJson(handle));
  for (const [cid, label] of [
    [cStimW3, 'mosaic.add_stimulus(DoubleGaussian)'],
    [cMonW3, 'mosaic.add_monitor(EEG)'],
    [cEigW3, 'surface.eigenmodes'],
    [cEcW3, 'fit.sparse_ec'],
  ]) {
    const cell = snap.cells.find((c) => c.id === cid);
    assert.equal(cell?.state, 'clean', `${label} should be clean in WASM, got ${cell?.state}: ${cell?.error}`);
    assert.ok((cell?.scenes?.length ?? 0) >= 1, `${label} must emit >=1 Plot2DScene`);
  }
  console.log('[ok] Wave 3 tools (mosaic.add_stimulus/add_monitor/surface.eigenmodes/fit.sparse_ec) verified');

  // 5. Full SBI Pipeline
  const tSbi0 = performance.now();
  const sbiIds = JSON.parse(Module.sessionAddWorkflow(handle, 'workflow.full_sbi_pipeline', '', false));
  assert.ok(sbiIds.length >= 4, `Expected >=4 cells in SBI workflow, got ${sbiIds.length}`);
  Module.sessionRunStale(handle);
  pumpUntilIdle(handle);
  snap = JSON.parse(Module.sessionSnapshotJson(handle));
  for (const cid of sbiIds) {
    const cell = snap.cells.find((c) => c.id === cid);
    assert.equal(cell?.state, 'clean', `SBI stage cell ${cid} (${cell?.tool_id}) state=${cell?.state} err=${cell?.error}`);
  }
  console.log(`[ok] Full SBI pipeline completed cleanly (${(performance.now() - tSbi0).toFixed(0)} ms)`);

  // 6. Sweep-to-Adjoint Fit workflow
  const tFit0 = performance.now();
  const fitIds = JSON.parse(Module.sessionAddWorkflow(handle, 'workflow.sweep_to_adjoint_fit', '', false));
  assert.ok(fitIds.length >= 1, 'workflow.sweep_to_adjoint_fit must create >=1 cells');
  Module.sessionRunStale(handle);
  pumpUntilIdle(handle);
  snap = JSON.parse(Module.sessionSnapshotJson(handle));
  const lastFit = snap.cells.find((c) => c.id === fitIds[fitIds.length - 1]);
  assert.equal(lastFit?.state, 'clean', `Fit workflow end cell failed: ${lastFit?.error}`);
  console.log(`[ok] Sweep-to-Adjoint fit workflow verified (${(performance.now() - tFit0).toFixed(0)} ms)`);

  // 6b. Verify subnetwork node assignment ('nodes' string) + model_params object key in isolated session
  Module.sessionNew(handle, 'Subnetwork Verify Session');
  const cSub = Module.sessionAddCell(
    handle,
    'mosaic.add_subnetwork',
    JSON.stringify({
      model: 'MontbrioPazoRoxin',
      nodes: '0,1,2,3,4,5,6,7,8,9,10,11',
      model_params: { eta: -4.2 },
    }),
    '',
    false
  );
  Module.sessionRunCell(handle, cSub, true, false);
  pumpUntilIdle(handle);
  snap = JSON.parse(Module.sessionSnapshotJson(handle));
  const subCell = snap.cells.find((c) => c.id === cSub);
  assert.equal(subCell?.state, 'clean', `mosaic.add_subnetwork failed: ${subCell?.error}`);
  console.log('[ok] Subnetwork node assignment & model_params verified');

  // 7. Offline test kit + Brain 3D Mesh + live color update + picking + Zip export
  assert.equal(Module.createOfflineTestKit(handle, projectId), true, 'createOfflineTestKit must succeed');
  pumpUntilIdle(handle);
  const dts = JSON.parse(Module.listDatatypesJson(handle, projectId, ''));
  const connDt = dts.find((d) => d.type_name === 'Connectivity');
  const surfDt = dts.find((d) => d.type_name === 'Surface');
  const rmDt = dts.find((d) => d.type_name === 'RegionMapping');
  const tsDt = dts.find((d) => d.type_name === 'TimeSeries' || d.type_name === 'TimeSeriesRegion');
  assert.ok(connDt && surfDt && rmDt && tsDt, 'Offline test kit must produce Connectivity, Surface, RegionMapping, TimeSeries');

  const mesh = Module.buildBrainMesh(
    handle,
    'verify_mesh',
    surfDt.gid,
    rmDt.gid,
    connDt.gid,
    '',
    '',
    tsDt.gid,
    '',
    0,
    false,
    true,
    true,
    0.2,
    0,
    0,
    -1,
    '',
    'Auto',
    0
  );
  assert.ok(mesh && mesh.triVertices instanceof Float32Array && mesh.triVertices.length > 0, 'triVertices Float32Array missing');
  assert.ok(mesh.triIndices instanceof Uint32Array && mesh.triIndices.length > 0, 'triIndices Uint32Array missing');
  assert.ok(mesh.nTime > 1, `Expected nTime > 1, got ${mesh.nTime}`);

  const updatedVerts = Module.updateBrainMeshColors(handle, 'verify_mesh', 1, 0, 2);
  assert.ok(updatedVerts instanceof Float32Array && updatedVerts.length === mesh.triVertices.length, 'updateBrainMeshColors returned invalid buffer');

  const picked = Module.pickBrainRegion(handle, 'verify_mesh', 0, 0, 250, 0, 0, -1);
  assert.equal(typeof picked, 'number', 'pickBrainRegion must return integer');
  assert.ok(picked >= -1 && picked < 16, `Unexpected picked region index ${picked}`);

  // Verify static (no-TimeSeries) mesh build + region highlight does not crash
  const staticMesh = Module.buildBrainMesh(
    handle,
    'verify_static',
    surfDt.gid,
    rmDt.gid,
    connDt.gid,
    '',
    '',
    '',
    '',
    0,
    false,
    true,
    true,
    0.2,
    0,
    0,
    1,
    '',
    'Auto',
    0
  );
  assert.ok(staticMesh && staticMesh.nTime === 0 && staticMesh.triVertices.length > 0, 'Static mesh build failed');

  // Verify scalar_map_gid eigenmode mesh build (scalarLabel non-empty + static color update)
  const eigCellId = Module.sessionAddCell(
    handle,
    'surface.eigenmodes',
    JSON.stringify({ source: 'Connectome', n_modes: 4, active_mode: 1 }),
    '',
    false
  );
  Module.sessionRunCell(handle, eigCellId, false, false);
  pumpUntilIdle(handle);
  snap = JSON.parse(Module.sessionSnapshotJson(handle));
  const eigCell = snap.cells.find((c) => c.id === eigCellId);
  assert.equal(eigCell?.state, 'clean', `surface.eigenmodes failed: ${eigCell?.error}`);
  const scalarMapGid = eigCell?.payload?.scalar_map_gid || eigCell?.output_gids?.[0] || '';
  assert.ok(scalarMapGid, 'surface.eigenmodes must produce a scalar_map_gid');
  const scalarMesh = Module.buildBrainMesh(
    handle,
    'verify_scalar',
    surfDt.gid,
    rmDt.gid,
    connDt.gid,
    '',
    '',
    tsDt.gid,
    '',
    0,
    false,
    true,
    true,
    0.2,
    0,
    0,
    -1,
    scalarMapGid,
    'ScalarMap',
    0
  );
  assert.ok(scalarMesh && scalarMesh.nTime === 0 && scalarMesh.triVertices.length > 0, 'ScalarMap mesh build failed');
  assert.ok(typeof scalarMesh.scalarLabel === 'string' && scalarMesh.scalarLabel.length > 0, 'ScalarMap scalarLabel must be non-empty');
  const scalarUpdated = Module.updateBrainMeshColors(handle, 'verify_scalar', 0, 0, 2);
  assert.ok(scalarUpdated instanceof Float32Array && scalarUpdated.length === scalarMesh.triVertices.length, 'Static ScalarMap updateBrainMeshColors must return valid Float32Array');

  // Verify model.custom_expr runtime catalog lookup
  const customCellId = Module.sessionAddCell(
    handle,
    'model.custom_expr',
    JSON.stringify({ preset: 'FitzHughNagumo', model_name: 'CustomFHNVerify' }),
    '',
    false
  );
  Module.sessionRunCell(handle, customCellId, false, false);
  pumpUntilIdle(handle);
  snap = JSON.parse(Module.sessionSnapshotJson(handle));
  const customCell = snap.cells.find((c) => c.id === customCellId);
  assert.equal(customCell?.state, 'clean', `model.custom_expr failed: ${customCell?.error}`);
  const customCatalog = JSON.parse(Module.modelCatalogParamsJson('CustomFHNVerify'));
  assert.ok(Array.isArray(customCatalog) && customCatalog.length > 0, 'modelCatalogParamsJson must return runtime params for model.custom_expr');

  // Verify 76-region fit.sparse_ec (in fresh session so no 16-region TS auto-binds)
  const conn76Gid = Module.createSyntheticConnectivity(handle, projectId, 'Synth76', 76, 0.25);
  assert.ok(conn76Gid, 'createSyntheticConnectivity(76) must succeed');
  const ec76CellId = Module.sessionAddCell(
    handle,
    'fit.sparse_ec',
    JSON.stringify({ conn_gid: conn76Gid, target_fc_gid: '', ts_gid: '', l1_lambda: 0.02, apply_homeostasis: true, max_iters: 20 }),
    '',
    false
  );
  Module.sessionSetCellBinding(handle, ec76CellId, 'ts_gid', '');
  Module.sessionSetCellBinding(handle, ec76CellId, 'target_fc_gid', '');
  Module.sessionRunCell(handle, ec76CellId, false, false);
  pumpUntilIdle(handle);
  snap = JSON.parse(Module.sessionSnapshotJson(handle));
  const ec76Cell = snap.cells.find((c) => c.id === ec76CellId);
  assert.equal(ec76Cell?.state, 'clean', `76-region fit.sparse_ec failed: ${ec76Cell?.error}`);
  assert.ok((ec76Cell?.scenes?.length ?? 0) >= 1, '76-region fit.sparse_ec must emit >=1 Plot2DScene');

  // Verify sessionNew cancels any queued pending tasks cleanly
  Module.sessionAddCell(handle, 'sim.run_mosaic', JSON.stringify({ length_ms: 200.0 }), '', true);
  Module.sessionNew(handle, 'Cleared Queue Session');
  assert.equal(Module.pumpOneJob(handle), false, 'sessionNew must cancel pending queued jobs');

  const zipRes = Module.exportProjectZip(handle, projectId);
  assert.equal(zipRes.ok, true, `exportProjectZip failed: ${zipRes.error}`);
  assert.ok(zipRes.bytes instanceof Uint8Array && zipRes.bytes.length > 200, 'Project ZIP too small');
  console.log(`[ok] 3D Brain Mesh (${mesh.nVertices} verts, ${mesh.nTime} frames) + color update + ray pick (${picked}) + ZIP export (${zipRes.bytes.length} bytes)`);

  // 8. Queue telemetry & progress hook
  assert.ok(lastProgress.length > 0, 'Progress hook should have fired during job execution');
  console.log(`[ok] Progress hook observed: ${lastProgress}`);
  console.log(`ALL WASM VERIFICATION CHECKS PASSED in ${(performance.now() - t0).toFixed(0)} ms`);
} finally {
  Module.destroy(handle);
  fs.rmSync(tempRoot, { recursive: true, force: true });
}
