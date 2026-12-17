package org.thevirtualbrain.studio

import kotlinx.serialization.json.Json
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.thevirtualbrain.studio.model.Formatters
import org.thevirtualbrain.studio.model.SessionSnapshot
import org.thevirtualbrain.studio.model.TVBDatatypeMatching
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
}
