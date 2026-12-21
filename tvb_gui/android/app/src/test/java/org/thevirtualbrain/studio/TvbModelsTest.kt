package org.thevirtualbrain.studio

import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonPrimitive
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import org.thevirtualbrain.studio.model.AvailableParamItem
import org.thevirtualbrain.studio.model.Formatters
import org.thevirtualbrain.studio.model.MosaicSummaryInfo
import org.thevirtualbrain.studio.model.Plot2DScene
import org.thevirtualbrain.studio.model.QueueSnapshot
import org.thevirtualbrain.studio.model.SessionCellModel
import org.thevirtualbrain.studio.model.SessionSnapshot
import org.thevirtualbrain.studio.model.TVBDatatypeMatching
import org.thevirtualbrain.studio.model.ToolParamSpecModel
import org.thevirtualbrain.studio.model.ToolSpecModel
import org.thevirtualbrain.studio.model.isParamVisible
import org.thevirtualbrain.studio.ui.compressIndexRanges
import org.thevirtualbrain.studio.ui.modelParamsDictKeyForTool

class TvbModelsTest {
    private val json = Json { ignoreUnknownKeys = true; coerceInputValues = true }

    @Test
    fun compressIndexRanges_formatsContiguousAndSingles() {
        assertEquals("", compressIndexRanges(emptyList()))
        assertEquals("0-3,5,8-10", compressIndexRanges(listOf(8, 0, 1, 2, 3, 5, 9, 10, 2)))
    }

    @Test
    fun sessionSnapshot_decodesAndResolvesActiveBranch() {
        val raw = """
            {
              "version": 1,
              "session_id": "abcdef123456",
              "title": "MPR Test",
              "active_branch_id": "main",
              "branches": [{"id":"main","name":"main","forked_from_branch":"","forked_after_cell_id":""}],
              "cells": [
                {"id":"c01","seq_num":1,"branch_id":"main","tool_id":"dyn.phase_plane_2d","title":"Phase Plane","state":"clean","last_elapsed_ms":4.2}
              ],
              "active_branch_cell_ids": ["c01"],
              "stale_count": 0
            }
        """.trimIndent()
        val snap = json.decodeFromString<SessionSnapshot>(raw)
        assertEquals("#abcdef12", snap.shortHash)
        assertEquals(1, snap.activeBranchCells.size)
        assertTrue(snap.activeBranchCells[0].isClean)
        assertEquals("4ms", snap.activeBranchCells[0].formattedElapsed)
    }

    @Test
    fun datatypeMatching_stripsIndexSuffix() {
        assertEquals("CONN", TVBDatatypeMatching.shortBadge("ConnectivityIndex"))
        assertEquals("TS", TVBDatatypeMatching.shortBadge("TimeSeriesRegionIndex"))
        assertEquals("1.5 KB", Formatters.bytes(1536))
    }

    @Test
    fun modelParamsDictKey_matchesCppWorkbenchContract() {
        assertEquals("model_params", modelParamsDictKeyForTool("mosaic.add_subnetwork"))
        assertEquals("params", modelParamsDictKeyForTool("model.configure"))
        assertEquals("params", modelParamsDictKeyForTool("dyn.phase_plane_2d"))
        assertEquals("params", modelParamsDictKeyForTool("dyn.continue_1d"))
    }

    @Test
    fun mosaicSummaryInfo_parsesSubnetsProjectionsAndAbsentPayload() {
        val emptyCell = json.decodeFromString<SessionCellModel>("""{"id":"c1","tool_id":"mosaic.create"}""")
        assertNull(MosaicSummaryInfo.parse(emptyCell))

        val rawCell = """
            {
              "id": "c2",
              "tool_id": "mosaic.connect",
              "payload": {
                "mosaic_summary": {
                  "n_subnets": 2,
                  "n_projections": 1,
                  "covered_nodes": 12,
                  "n_regions": 16,
                  "unassigned_nodes": 4,
                  "has_overlap": false,
                  "subnets": [
                    {"idx": 0, "name": "Cortex", "model": "MontbrioPazoRoxin", "n_nodes": 10, "node_spec": "0-9"},
                    {"idx": 1, "name": "Thalamus", "model": "Generic2dOscillator", "n_nodes": 2, "node_spec": "10-11"}
                  ],
                  "inter_projections": [
                    {"idx": 0, "name": "Thalamocortical", "src_subnet": 1, "tgt_subnet": 0, "coupling_a": 0.25}
                  ]
                }
              }
            }
        """.trimIndent()
        val cell = json.decodeFromString<SessionCellModel>(rawCell)
        val info = MosaicSummaryInfo.parse(cell)
        assertNotNull(info)
        assertEquals(2, info!!.nSubnets)
        assertEquals(1, info.nProjections)
        assertEquals(12, info.coveredNodes)
        assertEquals(16, info.totalRegions)
        assertEquals(4, info.unassignedNodes)
        assertFalse(info.hasOverlap)
        assertEquals(2, info.subnets.size)
        assertEquals("Cortex", info.subnets[0].name)
        assertEquals("MontbrioPazoRoxin", info.subnets[0].model)
        assertEquals(10, info.subnets[0].nNodes)
        assertEquals("0-9", info.subnets[0].nodeSpec)
        assertEquals(1, info.projections.size)
        assertEquals("Thalamocortical", info.projections[0].name)
        assertEquals(1, info.projections[0].srcSubnet)
        assertEquals(0, info.projections[0].tgtSubnet)
        assertEquals(0.25, info.projections[0].couplingA, 1e-6)
    }

    @Test
    fun availableParamItem_parsesValidEntriesAndSkipsEmptyKeys() {
        val emptyCell = json.decodeFromString<SessionCellModel>("""{"id":"c1","tool_id":"param.space"}""")
        assertTrue(AvailableParamItem.parse(emptyCell).isEmpty())

        val rawCell = """
            {
              "id": "c3",
              "tool_id": "mosaic.add_subnetwork",
              "payload": {
                "available_params": [
                  {"key": "s0.J", "description": "Synaptic coupling", "default_val": 15.0, "lo": 5.0, "hi": 25.0},
                  {"key": "", "description": "Ignored invalid entry", "default_val": 0.0, "lo": 0.0, "hi": 1.0},
                  {"key": "s0.eta", "description": "Excitability", "default_val": -5.0, "lo": -10.0, "hi": 0.0}
                ]
              }
            }
        """.trimIndent()
        val cell = json.decodeFromString<SessionCellModel>(rawCell)
        val parsed = AvailableParamItem.parse(cell)
        assertEquals(2, parsed.size)
        assertEquals("s0.J", parsed[0].key)
        assertEquals(15.0, parsed[0].defaultVal, 1e-6)
        assertEquals(5.0, parsed[0].lo, 1e-6)
        assertEquals(25.0, parsed[0].hi, 1e-6)
        assertEquals("s0.eta", parsed[1].key)
        assertEquals(-5.0, parsed[1].defaultVal, 1e-6)
    }

    @Test
    fun plot2DScene_deserializesHeatmapPolylinesMarkersAndArrows() {
        val raw = """
            {
              "id": "fc_plot",
              "title": "Functional Connectivity",
              "x_label": "Region i",
              "y_label": "Region j",
              "x_min": -1.0,
              "x_max": 1.0,
              "y_min": -2.0,
              "y_max": 2.0,
              "has_heatmap": true,
              "heatmap": {
                "rows": 2,
                "cols": 2,
                "values": [1.0, 0.25, 0.25, 1.0],
                "vmin": -1.0,
                "vmax": 1.0,
                "diverging": true
              },
              "polylines": [
                {"label": "Nullcline", "xs": [0.0, 1.0], "ys": [0.5, -0.5], "color_rgba": 998440959, "dashed": true, "width": 2.5}
              ],
              "markers": [
                {"label": "Hopf", "detail": "H1", "x": 0.1, "y": 0.2, "shape": "diamond", "color_rgba": 4014212095, "size": 7.0, "tag": "bif"}
              ],
              "arrows": [
                {"x": 0.0, "y": 0.0, "dx": 0.3, "dy": -0.4}
              ]
            }
        """.trimIndent()
        val scene = json.decodeFromString<Plot2DScene>(raw)
        assertEquals("fc_plot", scene.id)
        assertEquals("Functional Connectivity", scene.title)
        assertTrue(scene.hasHeatmap)
        assertNotNull(scene.heatmap)
        assertEquals(2, scene.heatmap!!.rows)
        assertEquals(4, scene.heatmap!!.values.size)
        assertTrue(scene.heatmap!!.diverging)
        assertEquals(1, scene.polylines.size)
        assertTrue(scene.polylines[0].dashed)
        assertEquals(1, scene.markers.size)
        assertEquals("diamond", scene.markers[0].shape)
        assertEquals(1, scene.arrows.size)
        assertEquals(-0.4, scene.arrows[0].dy, 1e-6)
    }

    @Test
    fun queueSnapshot_deserializesActiveQueuedAndHistory() {
        val raw = """
            {
              "has_active": true,
              "active_id": 42,
              "active_badge": "SIM",
              "active_title": "Mosaic Simulation",
              "active_status": "Integrating",
              "active_progress_01": 0.65,
              "active_elapsed_s": 3.2,
              "active_eta_s": 1.7,
              "total_eta_s": 9.5,
              "total_eta_partial": true,
              "session_completed_count": 4,
              "session_failed_count": 1,
              "queued": [
                {"job_id": 43, "project_id": 2, "badge": "PSE", "title": "2D Sweep", "est_duration_s": 7.8}
              ],
              "recent_history": [
                {"job_id": 41, "badge": "ANA", "title": "FC Matrix", "message": "Done", "success": true, "cancelled": false, "duration_s": 0.4}
              ]
            }
        """.trimIndent()
        val snap = json.decodeFromString<QueueSnapshot>(raw)
        assertTrue(snap.hasActive)
        assertEquals(42L, snap.activeId)
        assertEquals("SIM", snap.activeBadge)
        assertEquals(0.65, snap.activeProgress01, 1e-6)
        assertTrue(snap.totalEtaPartial)
        assertEquals(4, snap.sessionCompletedCount)
        assertEquals(1, snap.sessionFailedCount)
        assertEquals(2, snap.totalPendingJobs)
        assertEquals(1, snap.queued.size)
        assertEquals(43L, snap.queued[0].jobId)
        assertEquals(1, snap.recentHistory.size)
        assertEquals("FC Matrix", snap.recentHistory[0].title)
    }

    @Test
    fun visibleWhen_andMultiline_decodeAndEvaluate() {
        val raw = """
            {
              "id": "fit.bayesian_posterior",
              "title": "Bayesian Fit",
              "params": [
                {"name": "method", "kind": "enum", "default": "Laplace", "choices": ["Laplace", "NUTS"]},
                {"name": "n_chains", "kind": "int", "default": 2, "visible_when": {"param": "method", "values": ["NUTS", "Pathfinder"], "negate": false}},
                {"name": "notes", "kind": "string", "multiline": true, "visible_when": {"param": "method", "values": ["Laplace"], "negate": true}}
              ]
            }
        """.trimIndent()
        val spec = json.decodeFromString<ToolSpecModel>(raw)
        val nChains = spec.params.first { it.name == "n_chains" }
        val notes = spec.params.first { it.name == "notes" }
        assertTrue(notes.multiline)
        assertFalse(isParamVisible(nChains, emptyMap(), spec))
        assertTrue(isParamVisible(nChains, mapOf("method" to JsonPrimitive("NUTS")), spec))
        assertFalse(isParamVisible(notes, mapOf("method" to JsonPrimitive("Laplace")), spec))
        assertTrue(isParamVisible(notes, mapOf("method" to JsonPrimitive("NUTS")), spec))
    }

    @Test
    fun plot2DScene_decodesTabLabelAndBadges() {
        val raw = """
            {
              "id": "bif",
              "title": "1D Continuation",
              "tab_label": "Bif",
              "badges": [
                {"label": "Hopf", "value": "eta=-4.8", "color_rgba": 3951198207}
              ]
            }
        """.trimIndent()
        val scene = json.decodeFromString<Plot2DScene>(raw)
        assertEquals("Bif", scene.tabLabel)
        assertEquals(1, scene.badges.size)
        assertEquals("Hopf", scene.badges[0].label)
        assertEquals("eta=-4.8", scene.badges[0].value)
        assertEquals(3951198207L, scene.badges[0].colorRgba)
    }

    @Test
    fun datatypeMatching_supportsPipeUnionsAndMatrixSubtypes() {
        assertTrue(TVBDatatypeMatching.matches("ConnectivityIndex", "Connectivity"))
        assertFalse(TVBDatatypeMatching.matches("ConnectivityMeasureIndex", "Connectivity"))
        assertTrue(TVBDatatypeMatching.matches("TimeSeriesRegionIndex", "TimeSeries|Surface"))
        assertTrue(TVBDatatypeMatching.matches("SurfaceIndex", "TimeSeries|Surface"))
        assertFalse(TVBDatatypeMatching.matches("ProjectionSurfaceEEGIndex", "Surface"))
        assertFalse(TVBDatatypeMatching.matches("TimeSeriesSurfaceIndex", "Surface"))
        assertTrue(TVBDatatypeMatching.matches("KuramotoMetastabilityIndex", "MatrixAnalysis"))
        assertTrue(TVBDatatypeMatching.matches("EvokedComplexity", "MatrixAnalysis"))
        assertTrue(TVBDatatypeMatching.matches("SurfaceScalarMap", "MatrixAnalysis"))
        assertTrue(TVBDatatypeMatching.matches("RegionalScalarMap", "MatrixAnalysis"))
        assertTrue(TVBDatatypeMatching.matches("GeometricEigenmodes", "MatrixAnalysis"))
        assertTrue(TVBDatatypeMatching.matches("DynamicalRegime", "DynamicsRange"))
        assertTrue(TVBDatatypeMatching.matches("MosaicNetwork", "MosaicConfig"))
        assertFalse(TVBDatatypeMatching.matches("Connectivity", "MatrixAnalysis|TimeSeries"))
    }
}
