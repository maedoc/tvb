package org.thevirtualbrain.studio.bridge

import kotlinx.serialization.json.Json

class BrainMeshNativePayload(
    val triVertices: FloatArray,
    val triIndices: IntArray,
    val lineVertices: FloatArray,
    val centerX: Float,
    val centerY: Float,
    val centerZ: Float,
    val boundingRadius: Float,
    val samplePeriodMs: Double,
    val nTimeSteps: Int,
    val nStateVars: Int,
    val triVertexCount: Int,
    regionLabelsJson: String,
    val tsMin: Float = -1f,
    val tsMax: Float = 1f,
    val scalarLabel: String = ""
) {
    val regionLabels: List<String> = runCatching {
        Json.decodeFromString<List<String>>(regionLabelsJson)
    }.getOrDefault(emptyList())

    val lineVertexCount: Int get() = lineVertices.size / 9
}

object TvbNativeBridge {
    init {
        System.loadLibrary("tvb_studio_jni")
    }

    // Queue command constants for nativeQueueAction
    const val QUEUE_CANCEL_ACTIVE = 0
    const val QUEUE_CANCEL_JOB = 1
    const val QUEUE_MOVE_JOB = 2
    const val QUEUE_CLEAR_QUEUED = 3
    const val QUEUE_CANCEL_ALL = 4
    const val QUEUE_CLEAR_HISTORY = 5

    // Lifecycle & Project Binding
    @JvmStatic external fun nativeInit(storageRoot: String): Long
    @JvmStatic external fun nativeDestroy(handle: Long)
    @JvmStatic external fun nativeDefaultProjectId(handle: Long): Long
    @JvmStatic external fun nativeBindProject(handle: Long, projectId: Long)

    // Workbench & SessionDAG
    @JvmStatic external fun nativeWorkbenchToolsJson(handle: Long): String
    @JvmStatic external fun nativeWorkbenchWorkflowsJson(handle: Long): String
    @JvmStatic external fun nativeSessionNew(handle: Long, title: String): String
    @JvmStatic external fun nativeSessionLoadLatest(handle: Long): String
    @JvmStatic external fun nativeSessionLoadById(handle: Long, idOrPrefix: String): String
    @JvmStatic external fun nativeSessionListJson(handle: Long): String
    @JvmStatic external fun nativeSessionSnapshotJson(handle: Long): String
    @JvmStatic external fun nativeSessionAddCell(
        handle: Long,
        toolId: String,
        paramsJson: String,
        afterCellId: String,
        autoRun: Boolean
    ): String
    @JvmStatic external fun nativeSessionAddWorkflow(
        handle: Long,
        workflowId: String,
        afterCellId: String,
        autoRun: Boolean
    ): String
    @JvmStatic external fun nativeSessionRemoveCell(handle: Long, cellId: String): Boolean
    @JvmStatic external fun nativeSessionSetCellParam(
        handle: Long,
        cellId: String,
        paramName: String,
        valueJson: String
    )
    @JvmStatic external fun nativeSessionSetCellParams(
        handle: Long,
        cellId: String,
        paramsJson: String
    ): Boolean
    @JvmStatic external fun nativeSessionSetCellBinding(
        handle: Long,
        cellId: String,
        portName: String,
        target: String
    )
    @JvmStatic external fun nativeSessionCompatibleSourcesJson(
        handle: Long,
        cellId: String,
        portName: String
    ): String
    @JvmStatic external fun nativeSessionAvailableSweepParamsJson(
        handle: Long,
        cellId: String
    ): String
    @JvmStatic external fun nativeSessionRunCell(
        handle: Long,
        cellId: String,
        cascade: Boolean
    ): Boolean
    @JvmStatic external fun nativeSessionRunStale(handle: Long): Int
    @JvmStatic external fun nativeSessionRunAllBlocking(handle: Long): Boolean
    @JvmStatic external fun nativeSessionPollAsync(handle: Long): Boolean
    @JvmStatic external fun nativeSessionForkBranch(
        handle: Long,
        afterCellId: String,
        name: String
    ): String
    @JvmStatic external fun nativeSessionSwitchBranch(handle: Long, branchId: String): Boolean
    @JvmStatic external fun nativeSessionSetAutoRerunPolicy(
        handle: Long,
        thresholdMs: Double,
        enabled: Boolean,
        alwaysRerunAll: Boolean
    )
    @JvmStatic external fun nativeSessionSuggestNextJson(
        handle: Long,
        anchorCellId: String,
        query: String
    ): String
    @JvmStatic external fun nativeSessionSave(handle: Long): Boolean

    // Granular Workbench Helpers
    @JvmStatic external fun nativeSetSessionTitle(handle: Long, title: String)
    @JvmStatic external fun nativeRenameBranch(
        handle: Long,
        branchId: String,
        newName: String
    ): Boolean
    @JvmStatic external fun nativeConnectivityRegionsJsonForCell(
        handle: Long,
        cellId: String
    ): String
    @JvmStatic external fun nativeModelCatalogParamsJson(modelName: String): String
    @JvmStatic external fun nativeDefaultToolForDatatypeJson(typeName: String): String
    @JvmStatic external fun nativeProjectLibraryJson(handle: Long): String
    @JvmStatic external fun nativeRenameDatatypeGid(
        handle: Long,
        gid: String,
        newTitle: String
    ): Boolean
    @JvmStatic external fun nativeDeleteDatatypeGid(handle: Long, gid: String): Boolean
    @JvmStatic external fun nativeImportFileIntoCell(
        handle: Long,
        cellId: String,
        path: String
    ): String

    // Projects, Datatypes, Catalog & Connectivity Tools
    @JvmStatic external fun nativeListProjectsJson(handle: Long): String
    @JvmStatic external fun nativeCreateProjectJson(
        handle: Long,
        name: String,
        description: String
    ): String
    @JvmStatic external fun nativeDeleteProjectJson(handle: Long, projectId: Long): String
    @JvmStatic external fun nativeListDatatypesJson(
        handle: Long,
        projectId: Long,
        typeFilter: String
    ): String
    @JvmStatic external fun nativeProvenanceEdgesJson(handle: Long, projectId: Long): String
    @JvmStatic external fun nativeImportFileJson(
        handle: Long,
        path: String,
        projectId: Long
    ): String
    @JvmStatic external fun nativeCreateOfflineTestKit(handle: Long, projectId: Long): Boolean
    @JvmStatic external fun nativeRegionLabelsJson(handle: Long, connGid: String): String
    @JvmStatic external fun nativeCloneModifiedConnectivity(
        handle: Long,
        connGid: String,
        projectId: Long,
        newTitle: String,
        normMode: Int,
        weightScale: Double,
        tractScale: Double,
        lesionedRegions: IntArray
    ): String
    @JvmStatic external fun nativeCreateSyntheticConnectivity(
        handle: Long,
        projectId: Long,
        title: String,
        nRegions: Int,
        weightScale: Double
    ): String
    @JvmStatic external fun nativeListCatalogJson(handle: Long): String
    @JvmStatic external fun nativeLaunchStarterPackDownload(handle: Long, projectId: Long): Boolean
    @JvmStatic external fun nativeLaunchCatalogDownload(
        handle: Long,
        itemId: String,
        projectId: Long
    ): Boolean

    // Queue & Telemetry
    @JvmStatic external fun nativeQueueSnapshotJson(handle: Long): String
    @JvmStatic external fun nativePollEventsAndNoticesJson(handle: Long): String
    @JvmStatic external fun nativeResourceSnapshotJson(handle: Long, projectId: Long): String
    @JvmStatic external fun nativeQueueAction(
        handle: Long,
        cmd: Int,
        jobId: Long,
        delta: Int
    ): Boolean

    // 3D Brain Mesh Binary Fast-Path (per-cell native cache)
    @JvmStatic external fun nativeBuildBrainMesh(
        handle: Long,
        cellId: String,
        surfaceGid: String,
        regionMappingGid: String,
        connectivityGid: String,
        sensorsGid: String,
        tractsGid: String,
        timeseriesGid: String,
        scalarMapGid: String,
        overlayMode: String,
        scalarRow: Int,
        mosaicJson: String,
        mode: Int,
        splitHemispheres: Boolean,
        showEdges: Boolean,
        showRegionBorders: Boolean,
        edgeThreshold: Float,
        timeIndex: Int,
        stateVarIndex: Int,
        selectedRegion: Int
    ): BrainMeshNativePayload?

    @JvmStatic external fun nativeUpdateBrainMeshColors(
        handle: Long,
        cellId: String,
        scalarMapGid: String,
        overlayMode: String,
        scalarRow: Int,
        timeIndex: Int,
        stateVarIndex: Int,
        selectedRegion: Int,
        outVertices: FloatArray
    ): Boolean

    @JvmStatic external fun nativePickBrainRegion(
        handle: Long,
        cellId: String,
        ox: Float,
        oy: Float,
        oz: Float,
        dx: Float,
        dy: Float,
        dz: Float
    ): Int
}
