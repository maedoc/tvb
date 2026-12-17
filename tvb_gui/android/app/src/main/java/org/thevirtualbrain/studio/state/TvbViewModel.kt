package org.thevirtualbrain.studio.state

import android.app.Application
import android.content.Context
import android.content.Intent
import android.net.Uri
import android.os.Build
import android.os.PowerManager
import android.provider.OpenableColumns
import android.util.Log
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.booleanOrNull
import kotlinx.serialization.json.jsonPrimitive
import org.thevirtualbrain.studio.bridge.BrainMeshNativePayload
import org.thevirtualbrain.studio.bridge.TvbNativeBridge
import org.thevirtualbrain.studio.model.AppTab
import org.thevirtualbrain.studio.model.CatalogItem
import org.thevirtualbrain.studio.model.ConnectivityRegionItem
import org.thevirtualbrain.studio.model.DatatypeItem
import org.thevirtualbrain.studio.model.EventsAndNoticesPayload
import org.thevirtualbrain.studio.model.ImportSummary
import org.thevirtualbrain.studio.model.ModelCatalogParamItem
import org.thevirtualbrain.studio.model.ProjectItem
import org.thevirtualbrain.studio.model.ProjectLibraryItem
import org.thevirtualbrain.studio.model.ProvenanceEdgeItem
import org.thevirtualbrain.studio.model.QueueSnapshot
import org.thevirtualbrain.studio.model.ResourceSnapshot
import org.thevirtualbrain.studio.model.SavedSessionSummary
import org.thevirtualbrain.studio.model.SessionSnapshot
import org.thevirtualbrain.studio.model.SuggestedToolItem
import org.thevirtualbrain.studio.model.ToolSpecModel
import org.thevirtualbrain.studio.model.WorkflowSpecModel
import org.thevirtualbrain.studio.service.ComputeForegroundService
import java.io.File
import java.io.FileOutputStream
import java.util.UUID
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong

data class ToastState(val message: String, val isError: Boolean = false)

data class TvbUiState(
    val initialized: Boolean = false,
    val initError: String? = null,
    val selectedTab: AppTab = AppTab.Session,
    val session: SessionSnapshot = SessionSnapshot(),
    val focusedCellId: String? = null,
    val toolSpecs: List<ToolSpecModel> = emptyList(),
    val toolSpecsById: Map<String, ToolSpecModel> = emptyMap(),
    val workflows: List<WorkflowSpecModel> = emptyList(),
    val savedSessions: List<SavedSessionSummary> = emptyList(),
    val nextSuggestions: List<SuggestedToolItem> = emptyList(),
    val projectLibrary: List<ProjectLibraryItem> = emptyList(),
    val projects: List<ProjectItem> = emptyList(),
    val activeProjectId: Long = 1L,
    val datatypes: List<DatatypeItem> = emptyList(),
    val catalogItems: List<CatalogItem> = emptyList(),
    val queue: QueueSnapshot = QueueSnapshot(),
    val resources: ResourceSnapshot = ResourceSnapshot(),
    val thermalLabel: String = "Nominal",
    val thermalSevere: Boolean = false,
    val toast: ToastState? = null
)

class TvbViewModel(application: Application) : AndroidViewModel(application) {
    private val json = Json {
        ignoreUnknownKeys = true
        isLenient = true
        coerceInputValues = true
    }

    private val _uiState = MutableStateFlow(TvbUiState())
    val uiState: StateFlow<TvbUiState> = _uiState.asStateFlow()

    private val nativeHandle = AtomicLong(0L)
    private val initReady = CompletableDeferred<Long>()
    private val coreMutex = Mutex()
    private val isAppForeground = AtomicBoolean(true)
    private val fgsRunning = AtomicBoolean(false)
    @Volatile private var lastFgsStatus: String = ""

    private var storageRoot: File = File(application.filesDir, "TVBStorage")
    private var pollJob: Job? = null
    private var toastJob: Job? = null

    init {
        viewModelScope.launch(Dispatchers.IO) {
            storageRoot.mkdirs()
            val handle = TvbNativeBridge.nativeInit(storageRoot.absolutePath)
            if (handle == 0L) {
                _uiState.update { it.copy(initError = "Failed to initialize TVB C++ core.") }
                initReady.complete(0L)
                return@launch
            }
            nativeHandle.set(handle)
            coreMutex.withLock {
                val defaultProjectId = TvbNativeBridge.nativeDefaultProjectId(handle)
                val tools = decodeOrDefault(
                    TvbNativeBridge.nativeWorkbenchToolsJson(handle),
                    emptyList<ToolSpecModel>()
                )
                val workflows = decodeOrDefault(
                    TvbNativeBridge.nativeWorkbenchWorkflowsJson(handle),
                    emptyList<WorkflowSpecModel>()
                )
                val latestSessionJson = TvbNativeBridge.nativeSessionLoadLatest(handle)
                val session = decodeOrDefault(latestSessionJson, SessionSnapshot())

                _uiState.update {
                    it.copy(
                        initialized = true,
                        activeProjectId = defaultProjectId,
                        toolSpecs = tools,
                        toolSpecsById = tools.associateBy { spec -> spec.id },
                        workflows = workflows,
                        session = session
                    )
                }
                refreshAllLocked(handle)
            }
            initReady.complete(handle)
            startPolling()
        }
    }

    override fun onCleared() {
        super.onCleared()
        pollJob?.cancel()
        toastJob?.cancel()
        updateForegroundService(false, "")
        val h = nativeHandle.getAndSet(0L)
        if (h != 0L) {
            // nativeDestroy detaches handle immediately and joins worker off the Main thread.
            TvbNativeBridge.nativeDestroy(h)
        }
    }

    fun setAppForeground(foreground: Boolean) {
        isAppForeground.set(foreground)
        if (foreground) {
            refreshAll()
        }
    }

    fun applyLaunchIntent(intent: Intent?) {
        if (intent == null) return
        val demoWorkflow = intent.getStringExtra("demo_workflow")
        val demoBrain = intent.getBooleanExtra("demo_brain_pipeline", false)
        val demoBranchDiff = intent.getBooleanExtra("demo_branch_diff", false)
        val resetSession = intent.getBooleanExtra("reset_session", false)
        val tabExtra = intent.getStringExtra("tab")

        if (demoWorkflow == null && !demoBrain && !demoBranchDiff && !resetSession && tabExtra == null) {
            return
        }
        // Consume extras so activity recreation never replays destructive demo/reset flags.
        intent.removeExtra("demo_workflow")
        intent.removeExtra("demo_brain_pipeline")
        intent.removeExtra("demo_branch_diff")
        intent.removeExtra("reset_session")
        intent.removeExtra("tab")

        viewModelScope.launch(Dispatchers.IO) {
            val h = initReady.await()
            if (h == 0L || nativeHandle.get() == 0L) return@launch

            coreMutex.withLock {
                if (resetSession || demoWorkflow != null || demoBrain || demoBranchDiff) {
                    TvbNativeBridge.nativeSessionNew(h, "Demo Session")
                }
                if (!demoWorkflow.isNullOrBlank()) {
                    TvbNativeBridge.nativeSessionAddWorkflow(h, demoWorkflow, "", false)
                    TvbNativeBridge.nativeSessionRunAllBlocking(h)
                }
                if (demoBrain) {
                    val kitId = TvbNativeBridge.nativeSessionAddCell(h, "data.create_synthetic_kit", "{}", "", false)
                    val brainId = TvbNativeBridge.nativeSessionAddCell(h, "viz.brain", """{"mode":"surface"}""", kitId, false)
                    val simId = TvbNativeBridge.nativeSessionAddCell(h, "sim.run_mosaic", """{"length_ms":200.0}""", brainId, false)
                    TvbNativeBridge.nativeSessionAddCell(h, "analyze.run", """{"kind":"fc"}""", simId, false)
                    TvbNativeBridge.nativeSessionRunAllBlocking(h)
                }
                if (demoBranchDiff) {
                    val kitId = TvbNativeBridge.nativeSessionAddCell(h, "data.create_synthetic_kit", "{}", "", false)
                    val sim1Id = TvbNativeBridge.nativeSessionAddCell(h, "sim.run_mosaic", """{"length_ms":160.0}""", kitId, false)
                    val fc1Id = TvbNativeBridge.nativeSessionAddCell(h, "analyze.run", """{"kind":"fc"}""", sim1Id, false)
                    TvbNativeBridge.nativeSessionRunAllBlocking(h)
                    TvbNativeBridge.nativeSessionForkBranch(h, kitId, "Branch 2 (Lesion)")
                    val lesionId = TvbNativeBridge.nativeSessionAddCell(h, "data.lesion_connectivity", """{"lesion_node":0,"scale":0.8}""", kitId, false)
                    val sim2Id = TvbNativeBridge.nativeSessionAddCell(h, "sim.run_mosaic", """{"length_ms":160.0}""", lesionId, false)
                    val fc2Id = TvbNativeBridge.nativeSessionAddCell(h, "analyze.run", """{"kind":"fc"}""", sim2Id, false)
                    val diffId = TvbNativeBridge.nativeSessionAddCell(h, "compare.diff", """{"label":"Lesion vs Baseline FC (B - A)"}""", fc2Id, false)
                    TvbNativeBridge.nativeSessionSetCellBinding(h, diffId, "analysis_a_gid", "cell:$fc1Id")
                    TvbNativeBridge.nativeSessionSetCellBinding(h, diffId, "analysis_b_gid", "cell:$fc2Id")
                    TvbNativeBridge.nativeSessionRunAllBlocking(h)
                }

                refreshAllLocked(h)
            }

            tabExtra?.lowercase()?.let { t ->
                val tab = when (t) {
                    "data" -> AppTab.Data
                    "queue" -> AppTab.Queue
                    else -> AppTab.Session
                }
                _uiState.update { it.copy(selectedTab = tab) }
            }
        }
    }

    private fun startPolling() {
        pollJob?.cancel()
        pollJob = viewModelScope.launch(Dispatchers.IO) {
            var tick = 0
            while (isActive) {
                val fg = isAppForeground.get()
                val activeJobs = _uiState.value.queue.totalPendingJobs > 0 || fgsRunning.get()
                delay(
                    when {
                        fg -> 250L
                        activeJobs -> 1000L
                        else -> 2500L
                    }
                )
                val h = nativeHandle.get()
                if (h == 0L) continue
                if (!fg && !activeJobs) continue
                tick++

                val queueSnap = decodeOrDefault(
                    TvbNativeBridge.nativeQueueSnapshotJson(h),
                    QueueSnapshot()
                )
                val evAndNot = decodeOrDefault(
                    TvbNativeBridge.nativePollEventsAndNoticesJson(h),
                    EventsAndNoticesPayload()
                )
                val dagChanged = TvbNativeBridge.nativeSessionPollAsync(h)

                var didMutateData = dagChanged
                for (ev in evAndNot.events) {
                    didMutateData = true
                    if (!ev.cancelled) {
                        val msg = if (ev.success) "${ev.title} finished" else "${ev.title}: ${ev.message}"
                        showToast(msg, isError = !ev.success)
                    }
                }
                for (notice in evAndNot.notices) {
                    if (notice.severity >= 2) {
                        showToast("${notice.title}: ${notice.body}", isError = notice.severity >= 3)
                    }
                }

                updateForegroundService(
                    queueSnap.hasActive,
                    if (queueSnap.hasActive) "${queueSnap.activeBadge} ${queueSnap.activeTitle}" else ""
                )

                if (didMutateData) {
                    coreMutex.withLock { refreshAllLocked(h, queueOverride = queueSnap) }
                } else if (fg && tick % 8 == 0) {
                    val res = decodeOrDefault(
                        TvbNativeBridge.nativeResourceSnapshotJson(h, _uiState.value.activeProjectId),
                        ResourceSnapshot()
                    )
                    val (tLabel, tSevere) = readThermalStatus()
                    _uiState.update {
                        it.copy(
                            queue = queueSnap,
                            resources = res,
                            thermalLabel = tLabel,
                            thermalSevere = tSevere
                        )
                    }
                } else {
                    _uiState.update { it.copy(queue = queueSnap) }
                }
            }
        }
    }

    private fun readThermalStatus(): Pair<String, Boolean> {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.Q) return "Nominal" to false
        val pm = getApplication<Application>().getSystemService(Context.POWER_SERVICE) as? PowerManager
            ?: return "Nominal" to false
        return when (pm.currentThermalStatus) {
            PowerManager.THERMAL_STATUS_NONE -> "Nominal" to false
            PowerManager.THERMAL_STATUS_LIGHT -> "Warm" to false
            PowerManager.THERMAL_STATUS_MODERATE -> "Moderate" to false
            PowerManager.THERMAL_STATUS_SEVERE -> "Severe" to true
            PowerManager.THERMAL_STATUS_CRITICAL -> "Critical" to true
            PowerManager.THERMAL_STATUS_EMERGENCY,
            PowerManager.THERMAL_STATUS_SHUTDOWN -> "Throttled" to true
            else -> "Nominal" to false
        }
    }

    private fun updateForegroundService(active: Boolean, statusText: String) {
        val ctx = getApplication<Application>()
        if (active) {
            if (!fgsRunning.get()) {
                // Android 12+ forbids startForegroundService from background.
                if (!isAppForeground.get()) return
                val started = runCatching {
                    val i = Intent(ctx, ComputeForegroundService::class.java).apply {
                        putExtra(ComputeForegroundService.EXTRA_STATUS, statusText)
                    }
                    ctx.startForegroundService(i)
                }.isSuccess
                if (started) {
                    fgsRunning.set(true)
                    lastFgsStatus = statusText
                }
            } else if (statusText != lastFgsStatus) {
                lastFgsStatus = statusText
                runCatching { ComputeForegroundService.updateNotification(ctx, statusText) }
            }
        } else if (fgsRunning.compareAndSet(true, false)) {
            lastFgsStatus = ""
            // Stop via ACTION_STOP so if onStartCommand hasn't run yet it still calls startForeground() first.
            runCatching {
                val i = Intent(ctx, ComputeForegroundService::class.java).apply {
                    action = ComputeForegroundService.ACTION_STOP
                }
                if (isAppForeground.get()) {
                    ctx.startService(i)
                } else {
                    ctx.stopService(Intent(ctx, ComputeForegroundService::class.java))
                }
            }
        }
    }

    fun selectTab(tab: AppTab) {
        _uiState.update { it.copy(selectedTab = tab) }
    }

    fun focusCell(cellId: String) {
        if (_uiState.value.focusedCellId == cellId) return
        _uiState.update { it.copy(focusedCellId = cellId) }
        viewModelScope.launch(Dispatchers.IO) {
            val h = nativeHandle.get()
            if (h == 0L) return@launch
            val suggestions = decodeOrDefault(
                TvbNativeBridge.nativeSessionSuggestNextJson(h, cellId, ""),
                emptyList<SuggestedToolItem>()
            )
            _uiState.update { it.copy(nextSuggestions = suggestions) }
        }
    }

    fun showToast(message: String, isError: Boolean = false) {
        viewModelScope.launch(Dispatchers.Main.immediate) {
            toastJob?.cancel()
            _uiState.update { it.copy(toast = ToastState(message, isError)) }
            toastJob = viewModelScope.launch {
                delay(3200)
                _uiState.update { it.copy(toast = null) }
            }
        }
    }

    fun refreshAll() {
        viewModelScope.launch(Dispatchers.IO) {
            val h = nativeHandle.get()
            if (h == 0L) return@launch
            coreMutex.withLock { refreshAllLocked(h) }
        }
    }

    private fun refreshAllLocked(h: Long, queueOverride: QueueSnapshot? = null) {
        val pid = _uiState.value.activeProjectId
        val session = decodeOrDefault(TvbNativeBridge.nativeSessionSnapshotJson(h), SessionSnapshot())
        val anchorId = _uiState.value.focusedCellId
            ?.takeIf { session.cell(it) != null }
            ?: session.activeBranchCells.lastOrNull()?.id.orEmpty()
        val suggestions = decodeOrDefault(
            TvbNativeBridge.nativeSessionSuggestNextJson(h, anchorId, ""),
            emptyList<SuggestedToolItem>()
        )
        val saved = decodeOrDefault(TvbNativeBridge.nativeSessionListJson(h), emptyList<SavedSessionSummary>())
        val library = decodeOrDefault(TvbNativeBridge.nativeProjectLibraryJson(h), emptyList<ProjectLibraryItem>())
        val projects = decodeOrDefault(TvbNativeBridge.nativeListProjectsJson(h), emptyList<ProjectItem>())
        val datatypes = decodeOrDefault(TvbNativeBridge.nativeListDatatypesJson(h, pid, ""), emptyList<DatatypeItem>())
        val catalog = decodeOrDefault(TvbNativeBridge.nativeListCatalogJson(h), emptyList<CatalogItem>())
        val queue = queueOverride ?: decodeOrDefault(TvbNativeBridge.nativeQueueSnapshotJson(h), QueueSnapshot())
        val resources = decodeOrDefault(TvbNativeBridge.nativeResourceSnapshotJson(h, pid), ResourceSnapshot())
        val (tLabel, tSevere) = readThermalStatus()

        _uiState.update {
            it.copy(
                session = session,
                focusedCellId = anchorId.ifEmpty { null },
                nextSuggestions = suggestions,
                savedSessions = saved,
                projectLibrary = library,
                projects = projects,
                datatypes = datatypes,
                catalogItems = catalog,
                queue = queue,
                resources = resources,
                thermalLabel = tLabel,
                thermalSevere = tSevere
            )
        }
    }

    // MARK: - SessionDAG Actions

    fun newSession(title: String = "Untitled Session") = runCore { h ->
        TvbNativeBridge.nativeSessionNew(h, title)
        showToast("Created new session")
    }

    fun loadSession(id: String) = runCore { h ->
        TvbNativeBridge.nativeSessionLoadById(h, id)
    }

    fun renameSession(newTitle: String) = runCore { h ->
        val trimmed = newTitle.trim()
        if (trimmed.isNotEmpty()) {
            TvbNativeBridge.nativeSetSessionTitle(h, trimmed)
        }
    }

    fun addCell(toolId: String, paramsJson: String = "{}", afterCellId: String = "", autoRun: Boolean = true) =
        runCore { h ->
            val cid = TvbNativeBridge.nativeSessionAddCell(h, toolId, paramsJson, afterCellId, autoRun)
            if (cid.isNotEmpty()) {
                _uiState.update { it.copy(focusedCellId = cid) }
            }
        }

    fun addWorkflow(workflowId: String, afterCellId: String = "", autoRun: Boolean = true) =
        runCore { h ->
            TvbNativeBridge.nativeSessionAddWorkflow(h, workflowId, afterCellId, autoRun)
            showToast("Added workflow")
        }

    fun removeCell(cellId: String) = runCore { h ->
        TvbNativeBridge.nativeSessionRemoveCell(h, cellId)
    }

    fun setCellParam(cellId: String, paramName: String, valueJson: String) = runCore { h ->
        TvbNativeBridge.nativeSessionSetCellParam(h, cellId, paramName, valueJson)
    }

    fun setCellParams(cellId: String, paramsJson: String) = runCore { h ->
        TvbNativeBridge.nativeSessionSetCellParams(h, cellId, paramsJson)
    }

    fun setCellBinding(cellId: String, portName: String, target: String) = runCore { h ->
        TvbNativeBridge.nativeSessionSetCellBinding(h, cellId, portName, target)
    }

    fun bindLibraryItemToFocusedCell(gid: String, typeName: String) = runCore { h ->
        val state = _uiState.value
        val targetCell = state.focusedCellId?.let { state.session.cell(it) }
            ?: state.session.activeBranchCells.lastOrNull()
        if (targetCell == null) {
            showToast("No active cell to bind to", isError = true)
            return@runCore
        }
        val spec = state.toolSpecsById[targetCell.toolId]
        val matchingPort = spec?.params
            ?.filter { it.kind == "datatype_ref" }
            ?.firstOrNull { p ->
                val f = p.datatypeFilter.orEmpty()
                f.isEmpty() || typeName.contains(f, ignoreCase = true) || f.contains(typeName, ignoreCase = true)
            }
        if (matchingPort == null) {
            showToast("Cell #${targetCell.seqNum} has no port accepting $typeName", isError = true)
            return@runCore
        }
        TvbNativeBridge.nativeSessionSetCellBinding(h, targetCell.id, matchingPort.name, "gid:$gid")
        showToast("Bound ${matchingPort.name} on #${targetCell.seqNum}")
    }

    fun runCell(cellId: String, cascade: Boolean = true) = runCore { h ->
        TvbNativeBridge.nativeSessionRunCell(h, cellId, cascade)
    }

    fun runStaleCells() = runCore { h ->
        val n = TvbNativeBridge.nativeSessionRunStale(h)
        if (n > 0) showToast("Running $n stale cell(s)…")
    }

    fun forkBranch(afterCellId: String, name: String = "") = runCore { h ->
        val bid = TvbNativeBridge.nativeSessionForkBranch(h, afterCellId, name)
        if (bid.isNotEmpty()) showToast("Forked new branch")
    }

    fun switchBranch(branchId: String) = runCore { h ->
        TvbNativeBridge.nativeSessionSwitchBranch(h, branchId)
    }

    fun renameBranch(branchId: String, newName: String) = runCore { h ->
        val trimmed = newName.trim()
        if (trimmed.isNotEmpty()) {
            TvbNativeBridge.nativeRenameBranch(h, branchId, trimmed)
        }
    }

    fun setAutoRerunPolicy(thresholdMs: Double, enabled: Boolean, alwaysRerunAll: Boolean) = runCore { h ->
        TvbNativeBridge.nativeSessionSetAutoRerunPolicy(h, thresholdMs, enabled, alwaysRerunAll)
    }

    suspend fun suggestNext(anchorCellId: String, query: String): List<SuggestedToolItem> =
        withContext(Dispatchers.IO) {
            val h = nativeHandle.get()
            if (h == 0L) emptyList()
            else decodeOrDefault(
                TvbNativeBridge.nativeSessionSuggestNextJson(h, anchorCellId, query),
                emptyList()
            )
        }

    suspend fun compatibleSources(cellId: String, portName: String): List<String> =
        withContext(Dispatchers.IO) {
            val h = nativeHandle.get()
            if (h == 0L) emptyList()
            else decodeOrDefault(
                TvbNativeBridge.nativeSessionCompatibleSourcesJson(h, cellId, portName),
                emptyList()
            )
        }

    // MARK: - Granular Helpers

    suspend fun connectivityRegionsForCell(cellId: String): List<ConnectivityRegionItem> =
        withContext(Dispatchers.IO) {
            val h = nativeHandle.get()
            if (h == 0L) emptyList()
            else decodeOrDefault(
                TvbNativeBridge.nativeConnectivityRegionsJsonForCell(h, cellId),
                emptyList()
            )
        }

    suspend fun modelCatalogParams(modelName: String): List<ModelCatalogParamItem> =
        withContext(Dispatchers.IO) {
            decodeOrDefault(TvbNativeBridge.nativeModelCatalogParamsJson(modelName), emptyList())
        }

    fun renameDatatype(gid: String, newTitle: String) = runCore { h ->
        val ok = TvbNativeBridge.nativeRenameDatatypeGid(h, gid, newTitle.trim())
        if (ok) showToast("Renamed datatype")
    }

    fun deleteDatatype(gid: String) = runCore { h ->
        val ok = TvbNativeBridge.nativeDeleteDatatypeGid(h, gid)
        if (ok) showToast("Deleted datatype")
    }

    // MARK: - Projects, Data, SAF Import & Catalog

    fun switchProject(projectId: Long) = runCore { h ->
        TvbNativeBridge.nativeBindProject(h, projectId)
        _uiState.update { it.copy(activeProjectId = projectId) }
        TvbNativeBridge.nativeSessionLoadLatest(h)
        showToast("Switched project")
    }

    fun createProject(name: String, description: String) = runCore { h ->
        val raw = TvbNativeBridge.nativeCreateProjectJson(h, name.trim(), description.trim())
        val obj = runCatching { json.parseToJsonElement(raw) as? JsonObject }.getOrNull()
        val ok = obj?.get("ok")?.jsonPrimitive?.booleanOrNull == true
        if (ok) {
            val pid = obj["project_id"]?.jsonPrimitive?.content?.toLongOrNull()
            if (pid != null) {
                TvbNativeBridge.nativeBindProject(h, pid)
                _uiState.update { it.copy(activeProjectId = pid) }
                TvbNativeBridge.nativeSessionNew(h, "Untitled Session")
            }
            showToast("Created project \"$name\"")
        } else {
            val err = obj?.get("error")?.jsonPrimitive?.content ?: "Failed creating project"
            showToast(err, isError = true)
        }
    }

    fun deleteProject(projectId: Long) = runCore { h ->
        val raw = TvbNativeBridge.nativeDeleteProjectJson(h, projectId)
        val obj = runCatching { json.parseToJsonElement(raw) as? JsonObject }.getOrNull()
        val ok = obj?.get("ok")?.jsonPrimitive?.booleanOrNull == true
        if (ok) {
            val remaining = decodeOrDefault(TvbNativeBridge.nativeListProjectsJson(h), emptyList<ProjectItem>())
            val nextId = remaining.firstOrNull()?.projectId ?: TvbNativeBridge.nativeDefaultProjectId(h)
            TvbNativeBridge.nativeBindProject(h, nextId)
            _uiState.update { it.copy(activeProjectId = nextId) }
            TvbNativeBridge.nativeSessionLoadLatest(h)
            showToast("Deleted project")
        } else {
            val err = obj?.get("error")?.jsonPrimitive?.content ?: "Could not delete project"
            showToast(err, isError = true)
        }
    }

    fun createOfflineTestKit() = runCore { h ->
        val ok = TvbNativeBridge.nativeCreateOfflineTestKit(h, _uiState.value.activeProjectId)
        showToast(if (ok) "Created offline kit & started demo sim" else "Failed creating offline kit", !ok)
    }

    fun launchStarterPackDownload() = runCore { h ->
        val ok = TvbNativeBridge.nativeLaunchStarterPackDownload(h, _uiState.value.activeProjectId)
        showToast(if (ok) "Queued TVB Starter Pack download" else "Download failed to queue", !ok)
    }

    fun launchCatalogDownload(itemId: String) = runCore { h ->
        val ok = TvbNativeBridge.nativeLaunchCatalogDownload(h, itemId, _uiState.value.activeProjectId)
        showToast(if (ok) "Queued dataset download" else "Download failed to queue", !ok)
    }

    suspend fun provenanceEdges(): List<ProvenanceEdgeItem> = withContext(Dispatchers.IO) {
        val h = nativeHandle.get()
        if (h == 0L) emptyList()
        else decodeOrDefault(
            TvbNativeBridge.nativeProvenanceEdgesJson(h, _uiState.value.activeProjectId),
            emptyList()
        )
    }

    suspend fun regionLabels(connGid: String): List<String> = withContext(Dispatchers.IO) {
        val h = nativeHandle.get()
        if (h == 0L) emptyList()
        else decodeOrDefault(TvbNativeBridge.nativeRegionLabelsJson(h, connGid), emptyList())
    }

    fun cloneModifiedConnectivity(
        connGid: String,
        newTitle: String,
        normMode: Int,
        weightScale: Double,
        tractScale: Double,
        lesionedRegions: IntArray
    ) = runCore { h ->
        val newGid = TvbNativeBridge.nativeCloneModifiedConnectivity(
            h, connGid, _uiState.value.activeProjectId, newTitle,
            normMode, weightScale, tractScale, lesionedRegions
        )
        showToast(
            if (newGid.isNotEmpty()) "Saved modified connectome" else "Failed saving connectome",
            isError = newGid.isEmpty()
        )
    }

    fun createSyntheticConnectivity(title: String, nRegions: Int, weightScale: Double) = runCore { h ->
        val gid = TvbNativeBridge.nativeCreateSyntheticConnectivity(
            h, _uiState.value.activeProjectId, title, nRegions, weightScale
        )
        showToast(
            if (gid.isNotEmpty()) "Created synthetic connectome ($nRegions regions)" else "Creation failed",
            isError = gid.isEmpty()
        )
    }

    fun importUri(uri: Uri, targetCellId: String? = null) {
        viewModelScope.launch(Dispatchers.IO) {
            val h = nativeHandle.get()
            if (h == 0L) return@launch
            val staged = stageUriToImports(uri)
            if (staged == null) {
                showToast("Could not read selected file", isError = true)
                return@launch
            }
            if (!targetCellId.isNullOrBlank()) {
                val raw = coreMutex.withLock {
                    TvbNativeBridge.nativeImportFileIntoCell(h, targetCellId, staged.absolutePath)
                }
                val obj = runCatching { json.parseToJsonElement(raw) as? JsonObject }.getOrNull()
                val ok = obj?.get("ok")?.jsonPrimitive?.booleanOrNull == true
                if (ok) {
                    showToast("Imported ${staged.name}")
                } else {
                    runCatching { staged.delete() }
                    showToast(obj?.get("error")?.jsonPrimitive?.content ?: "Import failed", isError = true)
                }
            } else {
                try {
                    val summary = decodeOrDefault(
                        TvbNativeBridge.nativeImportFileJson(h, staged.absolutePath, _uiState.value.activeProjectId),
                        ImportSummary()
                    )
                    showToast(
                        summary.message.ifBlank { if (summary.ok) "Imported ${staged.name}" else "Import failed" },
                        isError = !summary.ok
                    )
                } finally {
                    runCatching { staged.delete() }
                }
            }
            coreMutex.withLock { refreshAllLocked(h) }
        }
    }

    private fun stageUriToImports(uri: Uri): File? {
        val resolver = getApplication<Application>().contentResolver
        var displayName = "imported_file.dat"
        resolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { c ->
            if (c.moveToFirst()) {
                c.getString(0)?.takeIf { it.isNotBlank() }?.let { displayName = it }
            }
        }
        val cleanName = displayName.replace("/", "_").replace("\\", "_").replace("..", "_").trim()
            .ifBlank { "imported_file.dat" }
        val importsDir = File(storageRoot, "imports").apply { mkdirs() }
        val dest = File(importsDir, "${UUID.randomUUID()}_$cleanName")
        return try {
            resolver.openInputStream(uri)?.use { input ->
                FileOutputStream(dest).use { output -> input.copyTo(output) }
            } ?: return null
            dest
        } catch (ex: Exception) {
            Log.e("TvbViewModel", "Failed staging SAF URI", ex)
            dest.delete()
            null
        }
    }

    // MARK: - Queue Actions

    fun queueAction(cmd: Int, jobId: Long = 0L, delta: Int = 0) = runCore { h ->
        TvbNativeBridge.nativeQueueAction(h, cmd, jobId, delta)
    }

    // MARK: - 3D Brain Mesh Fast-Path (Per-Cell Native Cache)

    suspend fun buildBrainMesh(
        cellId: String,
        surfaceGid: String,
        regionMappingGid: String,
        connectivityGid: String,
        sensorsGid: String,
        tractsGid: String,
        timeseriesGid: String,
        mosaicJson: String,
        mode: Int,
        splitHemispheres: Boolean,
        showEdges: Boolean,
        showRegionBorders: Boolean,
        edgeThreshold: Float,
        timeIndex: Int,
        stateVarIndex: Int,
        selectedRegion: Int
    ): BrainMeshNativePayload? = withContext(Dispatchers.IO) {
        val h = nativeHandle.get()
        if (h == 0L) null
        else TvbNativeBridge.nativeBuildBrainMesh(
            h, cellId, surfaceGid, regionMappingGid, connectivityGid, sensorsGid,
            tractsGid, timeseriesGid, mosaicJson, mode, splitHemispheres,
            showEdges, showRegionBorders, edgeThreshold, timeIndex,
            stateVarIndex, selectedRegion
        )
    }

    suspend fun updateBrainMeshColorsSnapshot(
        cellId: String,
        timeIndex: Int,
        stateVarIndex: Int,
        selectedRegion: Int,
        floatCount: Int
    ): FloatArray? = withContext(Dispatchers.IO) {
        val h = nativeHandle.get()
        if (h == 0L || floatCount <= 0) return@withContext null
        val out = FloatArray(floatCount)
        if (TvbNativeBridge.nativeUpdateBrainMeshColors(h, cellId, timeIndex, stateVarIndex, selectedRegion, out)) {
            out
        } else {
            null
        }
    }

    suspend fun pickBrainRegion(
        cellId: String,
        ox: Float, oy: Float, oz: Float,
        dx: Float, dy: Float, dz: Float
    ): Int = withContext(Dispatchers.IO) {
        val h = nativeHandle.get()
        if (h == 0L) -1
        else TvbNativeBridge.nativePickBrainRegion(h, cellId, ox, oy, oz, dx, dy, dz)
    }

    // MARK: - Helpers

    private fun runCore(block: (Long) -> Unit) {
        viewModelScope.launch(Dispatchers.IO) {
            val h = nativeHandle.get()
            if (h == 0L) return@launch
            coreMutex.withLock {
                block(h)
                refreshAllLocked(h)
            }
        }
    }

    private inline fun <reified T> decodeOrDefault(raw: String, fallback: T): T =
        try {
            json.decodeFromString<T>(raw)
        } catch (ex: Exception) {
            Log.w("TvbViewModel", "JSON decode failed for ${T::class.simpleName}: ${ex.message}")
            fallback
        }
}
