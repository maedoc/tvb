package org.thevirtualbrain.studio.model

import androidx.compose.ui.graphics.Color
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.booleanOrNull
import kotlinx.serialization.json.doubleOrNull
import kotlinx.serialization.json.intOrNull
import java.util.Locale
import kotlin.math.abs

enum class AppTab(val title: String) {
    Session("Session"),
    Data("Data"),
    Queue("Queue")
}

enum class BrainVizMode(val rawValue: Int, val label: String) {
    Surface(0, "Surface"),
    Connectome(1, "Connectome"),
    Sensors(2, "Sensors"),
    Tracts(3, "Tracts");

    companion object {
        fun fromRaw(v: Int): BrainVizMode = entries.firstOrNull { it.rawValue == v } ?: Surface
        fun fromName(name: String): BrainVizMode = when (name.lowercase(Locale.US)) {
            "connectome" -> Connectome
            "sensors" -> Sensors
            "tracts" -> Tracts
            else -> Surface
        }
    }
}

// MARK: - Plot2DScene IR (1:1 with tvb::workbench::Plot2DScene)

@Serializable
data class PlotPolyline(
    val label: String = "",
    val xs: List<Double> = emptyList(),
    val ys: List<Double> = emptyList(),
    @SerialName("color_rgba") val colorRgba: Long = 0x3B82F6FFL,
    val dashed: Boolean = false,
    val width: Double = 2.0
)

@Serializable
data class PlotMarker(
    val label: String = "",
    val detail: String = "",
    val x: Double = 0.0,
    val y: Double = 0.0,
    val shape: String = "circle",
    @SerialName("color_rgba") val colorRgba: Long = 0xEF4444FFL,
    val size: Double = 6.0,
    val tag: String = ""
)

@Serializable
data class PlotArrow(
    val x: Double = 0.0,
    val y: Double = 0.0,
    val dx: Double = 0.0,
    val dy: Double = 0.0
)

@Serializable
data class PlotHeatmap(
    val rows: Int = 0,
    val cols: Int = 0,
    val values: List<Double> = emptyList(),
    val vmin: Double = 0.0,
    val vmax: Double = 1.0,
    val diverging: Boolean = false
)

@Serializable
data class PlotBadge(
    val label: String = "",
    val value: String = "",
    @SerialName("color_rgba") val colorRgba: Long = 0x38BDF8FFL
)

@Serializable
data class Plot2DScene(
    val id: String = "",
    val title: String = "",
    @SerialName("tab_label") val tabLabel: String = "",
    @SerialName("x_label") val xLabel: String = "",
    @SerialName("y_label") val yLabel: String = "",
    @SerialName("x_min") val xMin: Double = 0.0,
    @SerialName("x_max") val xMax: Double = 1.0,
    @SerialName("y_min") val yMin: Double = 0.0,
    @SerialName("y_max") val yMax: Double = 1.0,
    @SerialName("has_heatmap") val hasHeatmap: Boolean = false,
    val heatmap: PlotHeatmap? = null,
    val polylines: List<PlotPolyline> = emptyList(),
    val markers: List<PlotMarker> = emptyList(),
    val arrows: List<PlotArrow> = emptyList(),
    val badges: List<PlotBadge> = emptyList()
)

// MARK: - Reactive SessionDAG Models

@Serializable
data class SessionPolicyModel(
    @SerialName("threshold_ms") val thresholdMs: Double = 1000.0,
    @SerialName("always_rerun_all") val alwaysRerunAll: Boolean = false,
    val enabled: Boolean = true
)

@Serializable
data class SessionBranchModel(
    val id: String = "main",
    val name: String = "main",
    @SerialName("forked_from_branch") val forkedFromBranch: String = "",
    @SerialName("forked_after_cell_id") val forkedAfterCellId: String = ""
)

@Serializable
data class SessionCellModel(
    val id: String = "",
    @SerialName("seq_num") val seqNum: Int = 0,
    @SerialName("branch_id") val branchId: String = "main",
    @SerialName("tool_id") val toolId: String = "",
    val title: String = "",
    val params: Map<String, JsonElement> = emptyMap(),
    @SerialName("input_bindings") val inputBindings: Map<String, String> = emptyMap(),
    val state: String = "pending",
    @SerialName("last_elapsed_ms") val lastElapsedMs: Double = 0.0,
    @SerialName("has_run_once") val hasRunOnce: Boolean = false,
    val summary: String = "",
    val error: String = "",
    @SerialName("output_gids") val outputGids: List<String> = emptyList(),
    @SerialName("output_types") val outputTypes: List<String> = emptyList(),
    val payload: Map<String, JsonElement> = emptyMap(),
    val scenes: List<Plot2DScene> = emptyList(),
    val logs: List<String> = emptyList(),
    @SerialName("active_scene_idx") val activeSceneIdx: Int = 0,
    val collapsed: Boolean = false
) {
    val isRunningOrQueued: Boolean get() = state == "running" || state == "queued"
    val isStaleOrPending: Boolean get() = state == "stale" || state == "pending"
    val isError: Boolean get() = state == "error"
    val isClean: Boolean get() = state == "clean"

    val formattedElapsed: String
        get() = when {
            lastElapsedMs <= 0.0 -> ""
            lastElapsedMs < 1000.0 -> String.format(Locale.US, "%.0fms", lastElapsedMs)
            else -> String.format(Locale.US, "%.1fs", lastElapsedMs / 1000.0)
        }
}

@Serializable
data class SessionSnapshot(
    val version: Int = 1,
    @SerialName("session_id") val sessionId: String = "",
    val title: String = "Untitled Session",
    @SerialName("active_branch_id") val activeBranchId: String = "main",
    val policy: SessionPolicyModel = SessionPolicyModel(),
    val branches: List<SessionBranchModel> = emptyList(),
    val cells: List<SessionCellModel> = emptyList(),
    @SerialName("active_branch_cell_ids") val activeBranchCellIds: List<String> = emptyList(),
    @SerialName("stale_count") val staleCount: Int = 0,
    @SerialName("running_or_queued_count") val runningOrQueuedCount: Int = 0
) {
    val activeBranchCells: List<SessionCellModel>
        get() {
            val byId = cells.associateBy { it.id }
            return if (activeBranchCellIds.isNotEmpty()) {
                activeBranchCellIds.mapNotNull { byId[it] }
            } else {
                cells.filter { it.branchId == activeBranchId }
            }
        }

    val activeBranch: SessionBranchModel?
        get() = branches.firstOrNull { it.id == activeBranchId }

    val shortHash: String
        get() = if (sessionId.isEmpty()) "#new" else "#${sessionId.take(8)}"

    fun cell(id: String): SessionCellModel? = cells.firstOrNull { it.id == id }
}

@Serializable
data class SuggestedToolItem(
    @SerialName("is_workflow") val isWorkflow: Boolean = false,
    val id: String = "",
    val title: String = "",
    val category: String = "",
    val description: String = "",
    @SerialName("match_score") val matchScore: Int = 0,
    @SerialName("type_compatible") val typeCompatible: Boolean = false,
    @SerialName("matched_input_hint") val matchedInputHint: String = ""
)

@Serializable
data class VisibleWhenSpec(
    val param: String = "",
    val values: List<String> = emptyList(),
    val negate: Boolean = false
)

@Serializable
data class ToolParamSpecModel(
    val name: String = "",
    val label: String = "",
    val kind: String = "string",
    val description: String = "",
    @SerialName("default") val defaultValue: JsonElement? = null,
    @SerialName("has_range") val hasRange: Boolean = false,
    val min: Double = 0.0,
    val max: Double = 1.0,
    val choices: List<String>? = null,
    @SerialName("datatype_filter") val datatypeFilter: String? = null,
    val multiline: Boolean = false,
    @SerialName("visible_when") val visibleWhen: VisibleWhenSpec? = null
)

fun isParamVisible(
    param: ToolParamSpecModel,
    params: Map<String, JsonElement>,
    spec: ToolSpecModel? = null
): Boolean {
    val vw = param.visibleWhen ?: return true
    if (vw.param.isEmpty()) return true
    val cur = params[vw.param] ?: spec?.params?.firstOrNull { it.name == vw.param }?.defaultValue
    val curStr = when (cur) {
        null -> ""
        is JsonPrimitive -> when {
            cur.isString -> cur.content
            cur.booleanOrNull != null -> if (cur.booleanOrNull == true) "true" else "false"
            cur.content == "null" -> ""
            else -> cur.content
        }
        else -> cur.toString()
    }
    val matched = vw.values.any { it == curStr }
    return if (vw.negate) !matched else matched
}

@Serializable
data class ToolSpecModel(
    val id: String = "",
    val title: String = "",
    val category: String = "",
    val description: String = "",
    @SerialName("exec_mode") val execMode: String = "",
    val params: List<ToolParamSpecModel> = emptyList()
)

@Serializable
data class WorkflowSpecModel(
    val id: String = "",
    val title: String = "",
    val category: String = "",
    val description: String = ""
)

@Serializable
data class SavedSessionSummary(
    val id: String = "",
    @SerialName("project_id") val projectId: Long = 1L,
    val title: String = "",
    @SerialName("active_branch") val activeBranch: String = "main",
    @SerialName("updated_at") val updatedAt: String = ""
)

// MARK: - Granular Workbench Models

@Serializable
data class ConnectivityRegionItem(
    val idx: Int = 0,
    val label: String = "",
    val hemi: String = "",
    val cortical: Boolean = true,
    val owner: String = "",
    val selected: Boolean = false
)

@Serializable
data class ModelCatalogParamItem(
    val name: String = "",
    val label: String = "",
    @SerialName("default_val") val defaultVal: Double = 0.0,
    val lo: Double = 0.0,
    val hi: Double = 1.0,
    val step: Double = 0.01,
    val doc: String = ""
)

@Serializable
data class ProjectLibraryItem(
    val gid: String = "",
    val type: String = "",
    @SerialName("raw_type") val rawType: String? = null,
    val title: String = "",
    @SerialName("shape_summary") val shapeSummary: String = "",
    @SerialName("disk_size") val diskSize: Long = 0L,
    @SerialName("origin_session_id") val originSessionId: String = "",
    @SerialName("create_date") val createDate: String = "",
    val subject: String = ""
) {
    val displayName: String get() = title.ifBlank { type }
    val shortOriginHash: String get() = if (originSessionId.isBlank()) "" else "#${originSessionId.take(8)}"
}

data class AvailableParamItem(
    val key: String,
    val description: String,
    val defaultVal: Double,
    val lo: Double,
    val hi: Double
) {
    companion object {
        fun parse(cell: SessionCellModel): List<AvailableParamItem> {
            val arr = cell.payload["available_params"] as? JsonArray ?: return emptyList()
            return arr.mapNotNull { el ->
                val obj = el as? JsonObject ?: return@mapNotNull null
                val key = obj["key"].stringVal().orEmpty()
                if (key.isEmpty()) return@mapNotNull null
                AvailableParamItem(
                    key = key,
                    description = obj["description"].stringVal().orEmpty(),
                    defaultVal = obj["default_val"].doubleVal() ?: 0.0,
                    lo = obj["lo"].doubleVal() ?: 0.0,
                    hi = obj["hi"].doubleVal() ?: 1.0
                )
            }
        }
    }
}

data class MosaicSummaryInfo(
    val nSubnets: Int,
    val nProjections: Int,
    val coveredNodes: Int,
    val totalRegions: Int,
    val unassignedNodes: Int,
    val hasOverlap: Boolean,
    val subnets: List<SubnetInfo>,
    val projections: List<ProjInfo>
) {
    data class SubnetInfo(
        val id: Int,
        val name: String,
        val model: String,
        val nNodes: Int,
        val nodeSpec: String
    )

    data class ProjInfo(
        val id: Int,
        val name: String,
        val srcSubnet: Int,
        val tgtSubnet: Int,
        val couplingA: Double
    )

    companion object {
        fun parse(cell: SessionCellModel): MosaicSummaryInfo? {
            val ms = cell.payload["mosaic_summary"] as? JsonObject ?: return null
            val nSub = ms["n_subnets"].intVal() ?: 0
            val nProj = ms["n_projections"].intVal() ?: 0
            val cov = ms["covered_nodes"].intVal() ?: 0
            val tot = ms["n_regions"].intVal() ?: cov
            val unass = ms["unassigned_nodes"].intVal() ?: 0
            val ovlp = ms["has_overlap"].boolVal() ?: false

            val subs = (ms["subnets"] as? JsonArray)?.mapIndexedNotNull { i, item ->
                val o = item as? JsonObject ?: return@mapIndexedNotNull null
                SubnetInfo(
                    id = o["idx"].intVal() ?: i,
                    name = o["name"].stringVal() ?: "s$i",
                    model = o["model"].stringVal().orEmpty(),
                    nNodes = o["n_nodes"].intVal() ?: 0,
                    nodeSpec = o["node_spec"].stringVal().orEmpty()
                )
            } ?: emptyList()

            val projs = (ms["inter_projections"] as? JsonArray)?.mapIndexedNotNull { i, item ->
                val o = item as? JsonObject ?: return@mapIndexedNotNull null
                ProjInfo(
                    id = o["idx"].intVal() ?: i,
                    name = o["name"].stringVal() ?: "p$i",
                    srcSubnet = o["src_subnet"].intVal() ?: 0,
                    tgtSubnet = o["tgt_subnet"].intVal() ?: 0,
                    couplingA = o["coupling_a"].doubleVal() ?: 0.0
                )
            } ?: emptyList()

            return MosaicSummaryInfo(
                nSubnets = maxOf(nSub, subs.size),
                nProjections = maxOf(nProj, projs.size),
                coveredNodes = cov,
                totalRegions = tot,
                unassignedNodes = unass,
                hasOverlap = ovlp,
                subnets = subs,
                projections = projs
            )
        }
    }
}

// MARK: - Projects, Datatypes, Catalog, Provenance, Queue & Telemetry

@Serializable
data class ProjectItem(
    @SerialName("project_id") val projectId: Long = 1L,
    val name: String = "Default",
    val description: String = "",
    val gid: String = "",
    @SerialName("last_updated") val lastUpdated: String = "",
    @SerialName("datatype_count") val datatypeCount: Long = 0L,
    @SerialName("disk_bytes") val diskBytes: Long = 0L
)

@Serializable
data class DatatypeItem(
    @SerialName("datatype_id") val datatypeId: Long = 0L,
    val gid: String = "",
    @SerialName("type_name") val typeName: String = "",
    val title: String = "",
    val subject: String = "",
    val state: String = "",
    @SerialName("create_date") val createDate: String = "",
    @SerialName("shape_summary") val shapeSummary: String = "",
    @SerialName("h5_path") val h5Path: String = "",
    @SerialName("disk_size") val diskSize: Long = 0L,
    @SerialName("is_linked") val isLinked: Boolean = false
)

@Serializable
data class ProvenanceEdgeItem(
    @SerialName("op_id") val opId: Long = 0L,
    @SerialName("op_name") val opName: String = "",
    @SerialName("input_gid") val inputGid: String = "",
    @SerialName("output_gid") val outputGid: String = "",
    val role: String = ""
)

@Serializable
data class CatalogItem(
    @SerialName("item_id") val itemId: String = "",
    val name: String = "",
    val description: String = "",
    val filename: String = "",
    val category: String = "",
    @SerialName("approx_bytes") val approxBytes: Long = 0L,
    @SerialName("in_starter_pack") val inStarterPack: Boolean = false,
    val cached: Boolean = false
)

@Serializable
data class ImportSummary(
    val ok: Boolean = false,
    @SerialName("detected_kind") val detectedKind: String = "",
    @SerialName("imported_gids") val importedGids: List<String> = emptyList(),
    @SerialName("imported_types") val importedTypes: List<String> = emptyList(),
    val message: String = ""
)

@Serializable
data class QueuedJobItem(
    @SerialName("job_id") val jobId: Long = 0L,
    @SerialName("project_id") val projectId: Long = 1L,
    val badge: String = "",
    val title: String = "",
    @SerialName("est_duration_s") val estDurationSeconds: Double = 0.0
)

@Serializable
data class CompletedJobItem(
    @SerialName("job_id") val jobId: Long = 0L,
    val badge: String = "",
    val title: String = "",
    val message: String = "",
    val success: Boolean = true,
    val cancelled: Boolean = false,
    @SerialName("duration_s") val durationSeconds: Double = 0.0
)

@Serializable
data class QueueSnapshot(
    @SerialName("has_active") val hasActive: Boolean = false,
    @SerialName("active_id") val activeId: Long = 0L,
    @SerialName("active_badge") val activeBadge: String = "",
    @SerialName("active_title") val activeTitle: String = "",
    @SerialName("active_status") val activeStatus: String = "IDLE",
    @SerialName("active_progress_01") val activeProgress01: Double = 0.0,
    @SerialName("active_elapsed_s") val activeElapsedSeconds: Double = 0.0,
    @SerialName("active_eta_s") val activeEtaSeconds: Double = -1.0,
    @SerialName("total_eta_s") val totalEtaSeconds: Double = -1.0,
    @SerialName("total_eta_partial") val totalEtaPartial: Boolean = false,
    @SerialName("session_completed_count") val sessionCompletedCount: Int = 0,
    @SerialName("session_failed_count") val sessionFailedCount: Int = 0,
    val queued: List<QueuedJobItem> = emptyList(),
    @SerialName("recent_history") val recentHistory: List<CompletedJobItem> = emptyList()
) {
    val totalPendingJobs: Int get() = (if (hasActive) 1 else 0) + queued.size
}

@Serializable
data class JobCompletionItem(
    @SerialName("job_id") val jobId: Long = 0L,
    @SerialName("project_id") val projectId: Long = 1L,
    val success: Boolean = false,
    val cancelled: Boolean = false,
    val title: String = "",
    val message: String = "",
    @SerialName("created_gids") val createdGids: List<String> = emptyList(),
    @SerialName("created_types") val createdTypes: List<String> = emptyList()
)

@Serializable
data class QueueNoticeItem(
    val severity: Int = 0,
    val title: String = "",
    val body: String = "",
    val worthy: Boolean = false
)

@Serializable
data class EventsAndNoticesPayload(
    val events: List<JobCompletionItem> = emptyList(),
    val notices: List<QueueNoticeItem> = emptyList()
)

@Serializable
data class ResourceSnapshot(
    @SerialName("proc_cpu_pct") val procCpuPercent: Double = 0.0,
    @SerialName("logical_cores") val logicalCores: Int = 1,
    @SerialName("proc_rss_bytes") val procRssBytes: Long = 0L,
    @SerialName("available_memory_bytes") val availableMemoryBytes: Long = 0L,
    @SerialName("total_memory_bytes") val totalMemoryBytes: Long = 0L,
    @SerialName("active_project_disk_bytes") val activeProjectDiskBytes: Long = 0L,
    @SerialName("total_tvb_disk_bytes") val totalTvbDiskBytes: Long = 0L,
    @SerialName("volume_free_bytes") val volumeFreeBytes: Long = 0L
)

// MARK: - JsonElement Helpers

fun JsonElement?.stringVal(): String? = (this as? JsonPrimitive)?.takeIf { it.isString }?.content
    ?: (this as? JsonPrimitive)?.content?.takeIf { it != "null" }

fun JsonElement?.doubleVal(): Double? = (this as? JsonPrimitive)?.doubleOrNull

fun JsonElement?.intVal(): Int? = (this as? JsonPrimitive)?.intOrNull
    ?: (this as? JsonPrimitive)?.doubleOrNull?.takeIf { it.isFinite() }?.toInt()

fun JsonElement?.boolVal(): Boolean? = (this as? JsonPrimitive)?.booleanOrNull

fun JsonElement?.compactDisplay(): String {
    if (this == null) return "—"
    return when (this) {
        is JsonPrimitive -> when {
            !isString && content == "null" -> "null"
            booleanOrNull != null -> if (booleanOrNull == true) "ON" else "OFF"
            intOrNull != null && !content.contains('.') -> content
            doubleOrNull != null -> {
                val d = doubleOrNull!!
                if (abs(d) >= 1000.0 || (abs(d) > 0.0 && abs(d) < 0.001)) {
                    String.format(Locale.US, "%.2g", d)
                } else {
                    String.format(Locale.US, "%.3g", d)
                }
            }
            else -> if (content.length > 18) content.take(16) + "…" else content
        }
        is JsonArray -> "[${size}]"
        is JsonObject -> "{${size}}"
    }
}

// MARK: - Formatting & Datatype Badges

object TVBDatatypeMatching {
    fun stripIndex(raw: String): String =
        if (raw.length > 5 && raw.endsWith("Index")) raw.dropLast(5) else raw

    fun isMatrixAnalysisType(raw: String): Boolean = when (stripIndex(raw)) {
        "MatrixAnalysis",
        "CorrelationCoefficients",
        "FcdMatrix",
        "Fcd",
        "CrossCorrelation",
        "FourierSpectrum",
        "CoherenceSpectrum",
        "WaveletCoefficients",
        "PrincipalComponents",
        "ConnectivityMeasure",
        "MultiscaleEntropy",
        "KuramotoMetastability",
        "EvokedComplexity",
        "SurfaceScalarMap",
        "RegionalScalarMap",
        "GeometricEigenmodes" -> true
        else -> false
    }

    fun matches(actualType: String, filter: String): Boolean {
        if (filter.isEmpty()) return true
        if (actualType.isEmpty()) return false
        if (filter.contains('|')) {
            return filter.split('|').any { token ->
                val trimmed = token.trim()
                trimmed.isNotEmpty() && matches(actualType, trimmed)
            }
        }
        val a = stripIndex(actualType)
        val f = stripIndex(filter)
        if (a == f || actualType == filter) return true
        if (f == "DynamicsRange" || f == "DynamicalRegime") {
            return a == "DynamicsRange" || a == "DynamicalRegime"
        }
        if (f == "ParameterSpace" || f == "FeaturePipeline" || f == "FitWarmStart") {
            return a == f
        }
        if (f == "MosaicConfig" || f == "MosaicNetwork") {
            return a == "MosaicConfig" || a == "MosaicNetwork" || a.contains("Mosaic")
        }
        if (f == "TimeSeries") {
            return a.contains("TimeSeries")
        }
        if (f == "MatrixAnalysis") {
            return isMatrixAnalysisType(a)
        }
        if (f == "PseSweepGroup" || f == "DataTypeGroup") {
            return a == "PseSweepGroup" || a == "DataTypeGroup"
        }
        if (f == "Sensors") {
            return a.contains("Sensors")
        }
        if (f == "Surface") {
            return a.contains("Surface") && !a.contains("Projection") && !a.contains("TimeSeries")
        }
        if (f == "Connectivity") {
            return a == "Connectivity"
        }
        return a.contains(f)
    }

    fun shortBadge(raw: String): String {
        val clean = stripIndex(raw)
        return when {
            clean == "Connectivity" -> "CONN"
            clean == "Surface" -> "SURF"
            clean == "RegionMapping" -> "RMAP"
            clean == "MosaicNetwork" || clean == "MosaicConfig" -> "MOSA"
            clean == "DynamicalRegime" || clean == "DynamicsRange" -> "REGM"
            clean == "SimulationBank" -> "BANK"
            clean == "AmortizedPosterior" -> "POST"
            clean == "PosteriorCalibrationReport" -> "CAL"
            clean == "PosteriorResult" -> "INF"
            clean == "CorrelationCoefficients" -> "FC"
            clean == "FourierSpectrum" -> "PSD"
            clean == "MultiscaleEntropy" -> "MSE"
            clean == "DataTypeGroup" || clean == "PseSweepGroup" -> "PSE"
            clean.startsWith("TimeSeries") -> "TS"
            clean.startsWith("Sensors") -> "SENS"
            else -> clean.take(6).uppercase(Locale.US)
        }
    }

    fun badgeColor(raw: String): Color = when {
        raw.contains("DynamicalRegime") || raw.contains("DynamicsRange") -> Color(0xFFEC4899)
        raw.contains("Connectivity") || raw.contains("Surface") || raw.contains("RegionMapping") -> Color(0xFF3B82F6)
        raw.contains("TimeSeries") -> Color(0xFF10B981)
        raw.contains("Mosaic") -> Color(0xFF6366F1)
        raw.contains("Posterior") || raw.contains("Bank") -> Color(0xFF9333EA)
        raw.contains("DataTypeGroup") || raw.contains("Sweep") -> Color(0xFFF97316)
        else -> Color(0xFF14B8A6)
    }
}

object Formatters {
    fun bytes(count: Long): String {
        val c = count.coerceAtLeast(0L)
        return when {
            c < 1024L -> "$c B"
            c < 1024L * 1024L -> String.format(Locale.US, "%.1f KB", c / 1024.0)
            c < 1024L * 1024L * 1024L -> String.format(Locale.US, "%.1f MB", c / (1024.0 * 1024.0))
            else -> String.format(Locale.US, "%.2f GB", c / (1024.0 * 1024.0 * 1024.0))
        }
    }

    fun duration(seconds: Double): String {
        if (!seconds.isFinite() || seconds < 0.0) return "—"
        if (seconds < 1.0) return String.format(Locale.US, "%.0fms", seconds * 1000.0)
        if (seconds < 60.0) return String.format(Locale.US, "%.1fs", seconds)
        val mins = (seconds / 60.0).toInt()
        val secs = (seconds % 60.0).toInt()
        if (mins < 60) return "${mins}m ${secs}s"
        return "${mins / 60}h ${mins % 60}m"
    }

    fun colormapRGB(norm01: Double): Color {
        val t = norm01.coerceIn(0.0, 1.0)
        return when {
            t < 0.25 -> {
                val k = (t / 0.25).toFloat()
                Color(0.06f, 0.18f + 0.34f * k, 0.42f + 0.32f * k)
            }
            t < 0.5 -> {
                val k = ((t - 0.25) / 0.25).toFloat()
                Color(0.06f + 0.16f * k, 0.52f + 0.40f * k, 0.74f - 0.36f * k)
            }
            t < 0.75 -> {
                val k = ((t - 0.5) / 0.25).toFloat()
                Color(0.22f + 0.73f * k, 0.92f - 0.14f * k, 0.38f - 0.26f * k)
            }
            else -> {
                val k = ((t - 0.75) / 0.25).toFloat()
                Color((0.95f + 0.05f * k).coerceAtMost(1f), 0.78f - 0.54f * k, 0.12f + 0.06f * k)
            }
        }
    }

    fun colorFromRgba(rgba: Long): Color {
        val r = ((rgba ushr 24) and 0xFFL).toInt() / 255f
        val g = ((rgba ushr 16) and 0xFFL).toInt() / 255f
        val b = ((rgba ushr 8) and 0xFFL).toInt() / 255f
        val a = (rgba and 0xFFL).toInt() / 255f
        return Color(r, g, b, a)
    }
}
