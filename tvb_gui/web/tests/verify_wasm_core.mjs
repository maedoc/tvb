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
  assert.ok(Array.isArray(tools) && tools.length >= 25, `Expected >=25 tools, got ${tools.length}`);
  assert.ok(Array.isArray(workflows) && workflows.length >= 3, `Expected >=3 workflows, got ${workflows.length}`);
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
  console.log(`[ok] Mosaic simulation + region inspection verified (${simCell.output_gids.length} outputs)`);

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
    -1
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
    1
  );
  assert.ok(staticMesh && staticMesh.nTime === 0 && staticMesh.triVertices.length > 0, 'Static mesh build failed');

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
