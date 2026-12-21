package org.thevirtualbrain.studio.ui

import android.net.Uri
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.AccountTree
import androidx.compose.material.icons.filled.Add
import androidx.compose.material.icons.filled.Bolt
import androidx.compose.material.icons.filled.Check
import androidx.compose.material.icons.filled.Close
import androidx.compose.material.icons.filled.CollectionsBookmark
import androidx.compose.material.icons.filled.Delete
import androidx.compose.material.icons.filled.Edit
import androidx.compose.material.icons.filled.ExpandLess
import androidx.compose.material.icons.filled.ExpandMore
import androidx.compose.material.icons.filled.Info
import androidx.compose.material.icons.filled.MoreVert
import androidx.compose.material.icons.filled.OpenInFull
import androidx.compose.material.icons.filled.Pause
import androidx.compose.material.icons.filled.Place
import androidx.compose.material.icons.filled.PlayArrow
import androidx.compose.material.icons.filled.Search
import androidx.compose.material.icons.filled.Tune
import androidx.compose.material.icons.filled.UploadFile
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.AssistChip
import androidx.compose.material3.AssistChipDefaults
import androidx.compose.material3.Button
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.ElevatedCard
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilterChip
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Slider
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBar
import androidx.compose.material3.rememberModalBottomSheetState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateMapOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.serialization.encodeToString
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.buildJsonArray
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.put
import org.thevirtualbrain.studio.bridge.BrainMeshNativePayload
import org.thevirtualbrain.studio.gl.BrainGLView
import org.thevirtualbrain.studio.model.BrainVizMode
import org.thevirtualbrain.studio.model.Formatters
import org.thevirtualbrain.studio.model.MosaicSummaryInfo
import org.thevirtualbrain.studio.model.Plot2DScene
import org.thevirtualbrain.studio.model.PlotBadge
import org.thevirtualbrain.studio.model.SavedSessionSummary
import org.thevirtualbrain.studio.model.SessionCellModel
import org.thevirtualbrain.studio.model.SuggestedToolItem
import org.thevirtualbrain.studio.model.TVBDatatypeMatching
import org.thevirtualbrain.studio.model.ToolParamSpecModel
import org.thevirtualbrain.studio.model.ToolSpecModel
import org.thevirtualbrain.studio.model.boolVal
import org.thevirtualbrain.studio.model.compactDisplay
import org.thevirtualbrain.studio.model.doubleVal
import org.thevirtualbrain.studio.model.isParamVisible
import org.thevirtualbrain.studio.model.stringVal
import org.thevirtualbrain.studio.state.TvbUiState
import org.thevirtualbrain.studio.state.TvbViewModel
import java.util.Locale
import kotlin.math.roundToInt

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun SessionFeedScreen(
    state: TvbUiState,
    viewModel: TvbViewModel
) {
    var showSessionsSheet by remember { mutableStateOf(false) }
    var showBranchMenu by remember { mutableStateOf(false) }
    var showPolicyMenu by remember { mutableStateOf(false) }
    var showComposerSheet by remember { mutableStateOf(false) }
    var showLibrarySheet by remember { mutableStateOf(false) }
    var inspectorCellId by remember { mutableStateOf<String?>(null) }
    var nodeAssignerCellId by remember { mutableStateOf<String?>(null) }
    var modelParamCellId by remember { mutableStateOf<String?>(null) }
    var paramSpaceCellId by remember { mutableStateOf<String?>(null) }
    var expandedPlot by remember { mutableStateOf<Plot2DScene?>(null) }
    var importTargetCellId by remember { mutableStateOf<String?>(null) }
    var showRenameBranchDialog by remember { mutableStateOf(false) }
    val collapsedCells = remember { mutableStateMapOf<String, Boolean>() }
    val listState = rememberLazyListState()

    val cellFilePicker = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.OpenDocument()
    ) { uri: Uri? ->
        val cid = importTargetCellId
        importTargetCellId = null
        if (uri != null && cid != null) {
            viewModel.importUri(uri, targetCellId = cid)
        }
    }

    val activeCells = remember(state.session) { state.session.activeBranchCells }
    val activeBranch = state.session.activeBranch

    fun addSuggestedItem(item: SuggestedToolItem) {
        if (item.isWorkflow) {
            viewModel.addWorkflow(item.id, "", autoRun = true)
        } else if (item.id == "data.import_file") {
            viewModel.addCellAndThen("data.import_file", "{}", "", autoRun = false) { cid ->
                importTargetCellId = cid
                cellFilePicker.launch(arrayOf("*/*"))
            }
        } else {
            viewModel.addCell(item.id, "{}", "", autoRun = true)
        }
    }

    Scaffold(
        contentWindowInsets = WindowInsets(0, 0, 0, 0),
        topBar = {
            TopAppBar(
                title = {
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(6.dp)
                    ) {
                        AssistChip(
                            onClick = { showSessionsSheet = true },
                            label = {
                                Text(
                                    text = state.session.shortHash,
                                    fontFamily = FontFamily.Monospace,
                                    style = MaterialTheme.typography.labelMedium
                                )
                            }
                        )
                        Box {
                            AssistChip(
                                onClick = { showBranchMenu = true },
                                leadingIcon = {
                                    Icon(
                                        Icons.Default.AccountTree,
                                        contentDescription = null,
                                        modifier = Modifier.size(16.dp)
                                    )
                                },
                                label = {
                                    Text(
                                        text = activeBranch?.name ?: state.session.activeBranchId,
                                        maxLines = 1,
                                        overflow = TextOverflow.Ellipsis
                                    )
                                }
                            )
                            DropdownMenu(
                                expanded = showBranchMenu,
                                onDismissRequest = { showBranchMenu = false }
                            ) {
                                for (b in state.session.branches) {
                                    DropdownMenuItem(
                                        text = { Text(b.name) },
                                        leadingIcon = {
                                            if (b.id == state.session.activeBranchId) {
                                                Icon(Icons.Default.Check, contentDescription = null)
                                            }
                                        },
                                        onClick = {
                                            showBranchMenu = false
                                            viewModel.switchBranch(b.id)
                                        }
                                    )
                                }
                                HorizontalDivider()
                                DropdownMenuItem(
                                    text = { Text("Fork from latest cell") },
                                    leadingIcon = { Icon(Icons.Default.Add, contentDescription = null) },
                                    onClick = {
                                        showBranchMenu = false
                                        val lastId = activeCells.lastOrNull()?.id.orEmpty()
                                        viewModel.forkBranch(lastId)
                                    }
                                )
                                DropdownMenuItem(
                                    text = { Text("Rename branch…") },
                                    leadingIcon = { Icon(Icons.Default.Edit, contentDescription = null) },
                                    onClick = {
                                        showBranchMenu = false
                                        showRenameBranchDialog = true
                                    }
                                )
                            }
                        }
                    }
                },
                actions = {
                    if (state.session.staleCount > 0) {
                        AssistChip(
                            onClick = { viewModel.runStaleCells() },
                            colors = AssistChipDefaults.assistChipColors(
                                containerColor = Color(0xFFF59E0B).copy(alpha = 0.22f),
                                labelColor = Color(0xFFD97706)
                            ),
                            label = {
                                Text("Run ${state.session.staleCount}", fontWeight = FontWeight.Bold)
                            }
                        )
                    }
                    IconButton(onClick = { showLibrarySheet = true }) {
                        Icon(Icons.Default.CollectionsBookmark, contentDescription = "Project Library")
                    }
                    Box {
                        IconButton(onClick = { showPolicyMenu = true }) {
                            Icon(
                                Icons.Default.Bolt,
                                contentDescription = "Auto-Rerun Policy",
                                tint = when {
                                    state.session.policy.alwaysRerunAll -> Color(0xFFF59E0B)
                                    state.session.policy.enabled -> MaterialTheme.colorScheme.primary
                                    else -> MaterialTheme.colorScheme.onSurfaceVariant
                                }
                            )
                        }
                        AutoRerunPolicyMenu(
                            expanded = showPolicyMenu,
                            state = state,
                            onDismiss = { showPolicyMenu = false },
                            onUpdate = { thresh, enabled, always ->
                                showPolicyMenu = false
                                viewModel.setAutoRerunPolicy(thresh, enabled, always)
                            }
                        )
                    }
                }
            )
        },
        bottomBar = {
            BottomComposerBar(
                suggestions = state.nextSuggestions,
                onTapSuggestion = ::addSuggestedItem,
                onOpenComposer = { showComposerSheet = true }
            )
        }
    ) { innerPadding ->
        if (activeCells.isEmpty()) {
            EmptyWelcomeView(
                state = state,
                viewModel = viewModel,
                onOpenComposer = { showComposerSheet = true },
                modifier = Modifier
                    .fillMaxSize()
                    .padding(innerPadding)
            )
        } else {
            LazyColumn(
                state = listState,
                modifier = Modifier
                    .fillMaxSize()
                    .padding(innerPadding),
                contentPadding = PaddingValues(horizontal = 12.dp, vertical = 10.dp),
                verticalArrangement = Arrangement.spacedBy(12.dp)
            ) {
                if (activeBranch != null && activeBranch.forkedFromBranch.isNotBlank()) {
                    item(key = "branch_lineage") {
                        Surface(
                            shape = RoundedCornerShape(8.dp),
                            color = MaterialTheme.colorScheme.tertiaryContainer.copy(alpha = 0.55f),
                            modifier = Modifier.fillMaxWidth()
                        ) {
                            Text(
                                text = "⑂ Branch \"${activeBranch.name}\" forked from ${activeBranch.forkedFromBranch}" +
                                    if (activeBranch.forkedAfterCellId.isNotBlank()) " after #${activeBranch.forkedAfterCellId}" else "",
                                style = MaterialTheme.typography.labelSmall,
                                color = MaterialTheme.colorScheme.onTertiaryContainer,
                                modifier = Modifier.padding(horizontal = 10.dp, vertical = 6.dp)
                            )
                        }
                    }
                }

                items(activeCells, key = { it.id }) { cell ->
                    val isCollapsed = collapsedCells[cell.id] ?: cell.collapsed
                    val isFocused = state.focusedCellId == cell.id
                    SessionCellCard(
                        cell = cell,
                        activeCells = activeCells,
                        spec = state.toolSpecsById[cell.toolId],
                        isFocused = isFocused,
                        isCollapsed = isCollapsed,
                        viewModel = viewModel,
                        onFocus = { viewModel.focusCell(cell.id) },
                        onToggleCollapse = { collapsedCells[cell.id] = !isCollapsed },
                        onOpenInspector = {
                            viewModel.focusCell(cell.id)
                            inspectorCellId = cell.id
                        },
                        onOpenNodeAssigner = { nodeAssignerCellId = cell.id },
                        onOpenModelParams = { modelParamCellId = cell.id },
                        onOpenParamSpace = { paramSpaceCellId = cell.id },
                        onPickImportFile = {
                            importTargetCellId = cell.id
                            cellFilePicker.launch(arrayOf("*/*"))
                        },
                        onExpandPlot = { scene -> expandedPlot = scene }
                    )
                }
            }
        }
    }

    // Sheets & Dialogs
    inspectorCellId?.let { cid ->
        state.session.cell(cid)?.let { cell ->
            CellInspectorSheet(
                cell = cell,
                spec = state.toolSpecsById[cell.toolId],
                viewModel = viewModel,
                onDismiss = { inspectorCellId = null }
            )
        }
    }

    nodeAssignerCellId?.let { cid ->
        NodeAssignerSheet(
            cellId = cid,
            viewModel = viewModel,
            onDismiss = { nodeAssignerCellId = null }
        )
    }

    modelParamCellId?.let { cid ->
        state.session.cell(cid)?.let { cell ->
            ModelParamEditorSheet(
                cell = cell,
                viewModel = viewModel,
                onDismiss = { modelParamCellId = null }
            )
        }
    }

    paramSpaceCellId?.let { cid ->
        state.session.cell(cid)?.let { cell ->
            ParamSpacePickerSheet(
                cell = cell,
                viewModel = viewModel,
                onDismiss = { paramSpaceCellId = null }
            )
        }
    }

    if (showComposerSheet) {
        val anchorId = activeCells.lastOrNull()?.id.orEmpty()
        ToolComposerSheet(
            anchorCellId = anchorId,
            toolCount = state.toolSpecs.size,
            workflowCount = state.workflows.size,
            viewModel = viewModel,
            onSelect = { item ->
                showComposerSheet = false
                addSuggestedItem(item)
            },
            onDismiss = { showComposerSheet = false }
        )
    }

    if (showSessionsSheet) {
        SavedSessionsSheet(
            currentSessionId = state.session.sessionId,
            currentTitle = state.session.title,
            sessions = state.savedSessions,
            onSelect = { id ->
                showSessionsSheet = false
                viewModel.loadSession(id)
            },
            onNew = {
                showSessionsSheet = false
                viewModel.newSession()
            },
            onRename = { newTitle ->
                viewModel.renameSession(newTitle)
            },
            onDismiss = { showSessionsSheet = false }
        )
    }

    if (showLibrarySheet) {
        ProjectLibrarySheet(
            items = state.projectLibrary,
            viewModel = viewModel,
            onDismiss = { showLibrarySheet = false }
        )
    }

    expandedPlot?.let { scene ->
        FullScreenPlotDialog(scene = scene, onDismiss = { expandedPlot = null })
    }

    if (showRenameBranchDialog) {
        var name by remember { mutableStateOf(activeBranch?.name ?: state.session.activeBranchId) }
        AlertDialog(
            onDismissRequest = { showRenameBranchDialog = false },
            title = { Text("Rename Branch") },
            text = {
                OutlinedTextField(
                    value = name,
                    onValueChange = { name = it },
                    singleLine = true,
                    modifier = Modifier.fillMaxWidth()
                )
            },
            confirmButton = {
                TextButton(onClick = {
                    viewModel.renameBranch(state.session.activeBranchId, name)
                    showRenameBranchDialog = false
                }) { Text("Save") }
            },
            dismissButton = {
                TextButton(onClick = { showRenameBranchDialog = false }) { Text("Cancel") }
            }
        )
    }
}

@Composable
private fun AutoRerunPolicyMenu(
    expanded: Boolean,
    state: TvbUiState,
    onDismiss: () -> Unit,
    onUpdate: (Double, Boolean, Boolean) -> Unit
) {
    val pol = state.session.policy
    DropdownMenu(expanded = expanded, onDismissRequest = onDismiss) {
        val presets = listOf(
            500.0 to "Auto-rerun < 0.5s",
            1000.0 to "Auto-rerun < 1.0s",
            2000.0 to "Auto-rerun < 2.0s",
            5000.0 to "Auto-rerun < 5.0s"
        )
        for ((ms, label) in presets) {
            val active = pol.enabled && !pol.alwaysRerunAll && kotlin.math.abs(pol.thresholdMs - ms) < 1.0
            DropdownMenuItem(
                text = { Text(label) },
                leadingIcon = { if (active) Icon(Icons.Default.Check, contentDescription = null) },
                onClick = { onUpdate(ms, true, false) }
            )
        }
        DropdownMenuItem(
            text = { Text("Manual Only (OFF)") },
            leadingIcon = { if (!pol.enabled && !pol.alwaysRerunAll) Icon(Icons.Default.Check, contentDescription = null) },
            onClick = { onUpdate(pol.thresholdMs, false, false) }
        )
        HorizontalDivider()
        DropdownMenuItem(
            text = { Text("Always Rerun Everything") },
            leadingIcon = { if (pol.alwaysRerunAll) Icon(Icons.Default.Check, contentDescription = null) },
            onClick = { onUpdate(pol.thresholdMs, true, !pol.alwaysRerunAll) }
        )
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun EmptyWelcomeView(
    state: TvbUiState,
    viewModel: TvbViewModel,
    onOpenComposer: () -> Unit,
    modifier: Modifier = Modifier
) {
    var wfCategory by remember { mutableStateOf("all") }
    val filteredWorkflows = remember(state.workflows, wfCategory) {
        state.workflows.filter { wf ->
            when (wfCategory) {
                "dynamics" -> wf.category == "dynamics"
                "mosaic" -> wf.category == "mosaic" || wf.category == "simulate" || wf.category == "analyze"
                "fit" -> wf.category == "fit" || wf.category == "sbi" || wf.category == "explore"
                else -> true
            }
        }
    }

    LazyColumn(
        modifier = modifier,
        contentPadding = PaddingValues(16.dp),
        verticalArrangement = Arrangement.spacedBy(14.dp)
    ) {
        item {
            Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                Text(
                    text = "TVB Reactive Workbench",
                    style = MaterialTheme.typography.headlineSmall,
                    fontWeight = FontWeight.Bold
                )
                Text(
                    text = "Build typed, reactive computational neuroscience pipelines — ${state.toolSpecs.size} tools & ${state.workflows.size} workflows powered by native C++17.",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
            }
        }

        item {
            ElevatedCard(
                modifier = Modifier
                    .fillMaxWidth()
                    .clickable {
                        viewModel.addCellAndThen("data.create_synthetic_kit", "{}", "", autoRun = true) { kitId ->
                            viewModel.addCell("viz.brain", """{"mode":"surface"}""", kitId, autoRun = true)
                        }
                    }
            ) {
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(14.dp),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Column(modifier = Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(2.dp)) {
                        Text(
                            text = "Synthetic Brain Kit + 3D",
                            style = MaterialTheme.typography.titleSmall,
                            fontWeight = FontWeight.SemiBold,
                            color = MaterialTheme.colorScheme.primary
                        )
                        Text(
                            text = "Generate a synthetic connectome, cortical surface, and region mapping with an interactive 3D brain view.",
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant
                        )
                    }
                    Spacer(Modifier.width(8.dp))
                    Icon(
                        Icons.Default.PlayArrow,
                        contentDescription = "Launch Synthetic Brain Kit + 3D",
                        tint = MaterialTheme.colorScheme.primary
                    )
                }
            }
        }

        item {
            ElevatedCard(modifier = Modifier.fillMaxWidth()) {
                Column(
                    modifier = Modifier.padding(14.dp),
                    verticalArrangement = Arrangement.spacedBy(10.dp)
                ) {
                    Text(
                        text = "Start from Scratch",
                        style = MaterialTheme.typography.titleSmall,
                        fontWeight = FontWeight.SemiBold
                    )
                    FlowRow(
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                        verticalArrangement = Arrangement.spacedBy(6.dp)
                    ) {
                        AssistChip(
                            onClick = { viewModel.addCell("data.create_synthetic_kit") },
                            label = { Text("Synthetic Kit") }
                        )
                        AssistChip(
                            onClick = { viewModel.addCell("dyn.phase_plane_2d") },
                            label = { Text("2D Phase Plane") }
                        )
                        AssistChip(
                            onClick = { viewModel.addCell("model.configure") },
                            label = { Text("Configure Model") }
                        )
                        AssistChip(
                            onClick = { viewModel.addCell("viz.brain") },
                            label = { Text("3D Brain") }
                        )
                        AssistChip(
                            onClick = onOpenComposer,
                            label = { Text("Browse All ${state.toolSpecs.size} Tools…") }
                        )
                    }
                }
            }
        }

        item {
            Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Text(
                    text = "Template Workflows (${filteredWorkflows.size})",
                    style = MaterialTheme.typography.labelLarge,
                    color = MaterialTheme.colorScheme.primary,
                    fontWeight = FontWeight.SemiBold
                )
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .horizontalScroll(rememberScrollState()),
                    horizontalArrangement = Arrangement.spacedBy(6.dp)
                ) {
                    val cats = listOf(
                        "all" to "All",
                        "dynamics" to "Dynamics",
                        "mosaic" to "Mosaic & Sim",
                        "fit" to "Fit & SBI"
                    )
                    for ((cid, label) in cats) {
                        FilterChip(
                            selected = wfCategory == cid,
                            onClick = { wfCategory = cid },
                            label = { Text(label) }
                        )
                    }
                }
            }
        }

        items(filteredWorkflows, key = { it.id }) { wf ->
            ElevatedCard(
                modifier = Modifier
                    .fillMaxWidth()
                    .clickable { viewModel.addWorkflow(wf.id, "", autoRun = true) }
            ) {
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(14.dp),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Column(modifier = Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(2.dp)) {
                        Text(
                            text = wf.title,
                            style = MaterialTheme.typography.titleSmall,
                            fontWeight = FontWeight.SemiBold
                        )
                        Text(
                            text = wf.description,
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                            maxLines = 2,
                            overflow = TextOverflow.Ellipsis
                        )
                    }
                    Spacer(Modifier.width(8.dp))
                    Icon(
                        Icons.Default.PlayArrow,
                        contentDescription = "Run workflow",
                        tint = MaterialTheme.colorScheme.primary
                    )
                }
            }
        }
    }
}

@Composable
private fun SessionCellCard(
    cell: SessionCellModel,
    activeCells: List<SessionCellModel>,
    spec: ToolSpecModel?,
    isFocused: Boolean,
    isCollapsed: Boolean,
    viewModel: TvbViewModel,
    onFocus: () -> Unit,
    onToggleCollapse: () -> Unit,
    onOpenInspector: () -> Unit,
    onOpenNodeAssigner: () -> Unit,
    onOpenModelParams: () -> Unit,
    onOpenParamSpace: () -> Unit,
    onPickImportFile: () -> Unit,
    onExpandPlot: (Plot2DScene) -> Unit
) {
    var menuExpanded by remember { mutableStateOf(false) }
    var isTwoUp by remember(cell.id) { mutableStateOf(false) }
    var probeCoord by remember(cell.id) { mutableStateOf<Pair<Double, Double>?>(null) }
    var selectedSceneIdx by remember(cell.id, cell.scenes.size) {
        mutableIntStateOf(cell.activeSceneIdx.coerceIn(0, (cell.scenes.size - 1).coerceAtLeast(0)))
    }
    val mosaicInfo = remember(cell) { MosaicSummaryInfo.parse(cell) }

    ElevatedCard(
        modifier = Modifier.fillMaxWidth(),
        shape = RoundedCornerShape(14.dp)
    ) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .padding(12.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            // Card Header (tap focuses cell for Next: suggestions)
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .clickable { onFocus() },
                verticalAlignment = Alignment.CenterVertically
            ) {
                Box(
                    modifier = Modifier
                        .background(
                            if (isFocused) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.primaryContainer,
                            RoundedCornerShape(6.dp)
                        )
                        .padding(horizontal = 6.dp, vertical = 2.dp)
                ) {
                    Text(
                        text = "#${cell.seqNum}",
                        style = MaterialTheme.typography.labelSmall,
                        fontFamily = FontFamily.Monospace,
                        fontWeight = FontWeight.Bold,
                        color = if (isFocused) MaterialTheme.colorScheme.onPrimary else MaterialTheme.colorScheme.onPrimaryContainer
                    )
                }
                Spacer(Modifier.width(8.dp))
                Column(modifier = Modifier.weight(1f)) {
                    Text(
                        text = cell.title.ifBlank { cell.toolId },
                        style = MaterialTheme.typography.titleSmall,
                        fontWeight = FontWeight.SemiBold,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis
                    )
                    Text(
                        text = cell.toolId,
                        style = MaterialTheme.typography.labelSmall,
                        fontFamily = FontFamily.Monospace,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis
                    )
                }

                Spacer(Modifier.width(4.dp))
                StatusPill(cell = cell)

                IconButton(
                    onClick = { viewModel.runCell(cell.id, cascade = true) },
                    modifier = Modifier.size(34.dp)
                ) {
                    if (cell.isRunningOrQueued) {
                        CircularProgressIndicator(modifier = Modifier.size(16.dp), strokeWidth = 2.dp)
                    } else {
                        Icon(Icons.Default.PlayArrow, contentDescription = "Run Cell", modifier = Modifier.size(20.dp))
                    }
                }
                IconButton(
                    onClick = onOpenInspector,
                    modifier = Modifier.size(34.dp)
                ) {
                    Icon(Icons.Default.Info, contentDescription = "Inspect Cell", modifier = Modifier.size(19.dp))
                }
                Box {
                    IconButton(
                        onClick = { menuExpanded = true },
                        modifier = Modifier.size(34.dp)
                    ) {
                        Icon(Icons.Default.MoreVert, contentDescription = "Cell Actions", modifier = Modifier.size(19.dp))
                    }
                    DropdownMenu(expanded = menuExpanded, onDismissRequest = { menuExpanded = false }) {
                        DropdownMenuItem(
                            text = { Text(if (isCollapsed) "Expand Cell" else "Collapse Cell") },
                            leadingIcon = {
                                Icon(
                                    if (isCollapsed) Icons.Default.ExpandMore else Icons.Default.ExpandLess,
                                    contentDescription = null
                                )
                            },
                            onClick = {
                                menuExpanded = false
                                onToggleCollapse()
                            }
                        )
                        DropdownMenuItem(
                            text = { Text("Run Cell & Downstream") },
                            leadingIcon = { Icon(Icons.Default.PlayArrow, contentDescription = null) },
                            onClick = {
                                menuExpanded = false
                                viewModel.runCell(cell.id, cascade = true)
                            }
                        )
                        DropdownMenuItem(
                            text = { Text("Fork Branch Here") },
                            leadingIcon = { Icon(Icons.Default.AccountTree, contentDescription = null) },
                            onClick = {
                                menuExpanded = false
                                viewModel.forkBranch(cell.id)
                            }
                        )
                        DropdownMenuItem(
                            text = { Text("Remove Cell") },
                            leadingIcon = {
                                Icon(Icons.Default.Delete, contentDescription = null, tint = MaterialTheme.colorScheme.error)
                            },
                            onClick = {
                                menuExpanded = false
                                viewModel.removeCell(cell.id)
                            }
                        )
                    }
                }
            }

            if (!isCollapsed) {
                // Inline Smart Chips Strip
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .horizontalScroll(rememberScrollState()),
                    horizontalArrangement = Arrangement.spacedBy(6.dp)
                ) {
                    if (cell.toolId == "mosaic.add_subnetwork") {
                        AssistChip(
                            onClick = onOpenNodeAssigner,
                            leadingIcon = { Icon(Icons.Default.Tune, null, Modifier.size(16.dp)) },
                            label = { Text("Assign Nodes") }
                        )
                    }
                    if (cell.toolId == "model.configure" || cell.toolId == "mosaic.add_subnetwork" || cell.toolId.startsWith("dyn.")) {
                        AssistChip(
                            onClick = onOpenModelParams,
                            leadingIcon = { Icon(Icons.Default.Tune, null, Modifier.size(16.dp)) },
                            label = { Text("Model Params") }
                        )
                    }
                    if (cell.toolId == "param.space" ||
                        cell.toolId == "fit.bayesian_posterior" ||
                        cell.toolId == "fit.run_adjoint" ||
                        cell.toolId == "fit.score_sweep"
                    ) {
                        AssistChip(
                            onClick = onOpenParamSpace,
                            leadingIcon = { Icon(Icons.Default.Search, null, Modifier.size(16.dp)) },
                            label = { Text(if (cell.toolId == "param.space") "Pick Axis" else "Pick Param") }
                        )
                    }
                    if (cell.toolId == "data.import_file") {
                        AssistChip(
                            onClick = onPickImportFile,
                            leadingIcon = { Icon(Icons.Default.UploadFile, null, Modifier.size(16.dp)) },
                            label = { Text("Choose File") }
                        )
                    }

                    for ((port, target) in cell.inputBindings) {
                        if (target.isBlank()) continue
                        val shortTarget = when {
                            target.startsWith("cell:") -> "#${target.removePrefix("cell:")}"
                            target.startsWith("gid:") -> target.removePrefix("gid:").take(6)
                            else -> target.take(10)
                        }
                        AssistChip(
                            onClick = onOpenInspector,
                            label = { Text("$port ← $shortTarget", style = MaterialTheme.typography.labelSmall) }
                        )
                    }

                    val regularParams = spec?.params
                        ?.filter { it.kind != "datatype_ref" && isParamVisible(it, cell.params, spec) }
                        .orEmpty()
                    for (ps in regularParams.take(8)) {
                        val curVal = cell.params[ps.name] ?: ps.defaultValue
                        val display = curVal.compactDisplay()
                        when {
                            ps.kind == "bool" -> {
                                val b = curVal.boolVal() ?: false
                                FilterChip(
                                    selected = b,
                                    onClick = {
                                        viewModel.setCellParam(cell.id, ps.name, if (!b) "true" else "false")
                                    },
                                    label = { Text("${ps.name}: ${if (b) "ON" else "OFF"}", style = MaterialTheme.typography.labelSmall) }
                                )
                            }
                            !ps.choices.isNullOrEmpty() -> {
                                val isPreset = ps.name == "preset" && cell.toolId == "model.configure"
                                val isModel = ps.name == "model" &&
                                    (cell.toolId == "model.configure" ||
                                        cell.toolId == "mosaic.add_subnetwork" ||
                                        cell.toolId.startsWith("dyn.") ||
                                        cell.toolId.startsWith("fit."))
                                val curStr = if (isModel) {
                                    activeModelName(cell)
                                } else {
                                    curVal.stringVal() ?: ps.choices.first()
                                }
                                AssistChip(
                                    onClick = {
                                        val idx = ps.choices.indexOf(curStr)
                                        val next = ps.choices[(idx + 1) % ps.choices.size]
                                        when {
                                            isPreset -> viewModel.setCellPreset(cell.id, next)
                                            isModel -> viewModel.setCellModel(cell.id, next)
                                            else -> viewModel.setCellParam(cell.id, ps.name, Json.encodeToString(next))
                                        }
                                    },
                                    label = { Text("${ps.name}: $curStr", style = MaterialTheme.typography.labelSmall) }
                                )
                            }
                            else -> {
                                AssistChip(
                                    onClick = onOpenInspector,
                                    label = { Text("${ps.name}: $display", style = MaterialTheme.typography.labelSmall) }
                                )
                            }
                        }
                    }
                }

                if (mosaicInfo != null) {
                    MosaicPipelineBanner(info = mosaicInfo)
                }

                if (cell.toolId == "viz.brain") {
                    EmbeddedBrainCellCard(cell = cell, activeCells = activeCells, viewModel = viewModel)
                }

                if (cell.scenes.isNotEmpty()) {
                    if (cell.scenes.size > 1) {
                        Row(
                            modifier = Modifier
                                .fillMaxWidth()
                                .horizontalScroll(rememberScrollState()),
                            horizontalArrangement = Arrangement.spacedBy(6.dp),
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            FilterChip(
                                selected = isTwoUp,
                                onClick = { isTwoUp = !isTwoUp },
                                label = { Text(if (isTwoUp) "[1-Up]" else "[2-Up]", style = MaterialTheme.typography.labelSmall) }
                            )
                            if (!isTwoUp) {
                                cell.scenes.forEachIndexed { idx, sc ->
                                    FilterChip(
                                        selected = idx == selectedSceneIdx,
                                        onClick = { selectedSceneIdx = idx },
                                        label = {
                                            Text(
                                                sc.tabLabel.ifBlank { sc.title.ifBlank { "Plot ${idx + 1}" } },
                                                maxLines = 1,
                                                overflow = TextOverflow.Ellipsis
                                            )
                                        }
                                    )
                                }
                            }
                        }
                    }

                    val existingSeeds = remember(cell.params["orbit_seeds"]) {
                        (cell.params["orbit_seeds"] as? JsonArray)?.mapNotNull { el ->
                            val pair = el as? JsonArray ?: return@mapNotNull null
                            val x = pair.getOrNull(0).doubleVal() ?: return@mapNotNull null
                            val y = pair.getOrNull(1).doubleVal() ?: return@mapNotNull null
                            listOf(x, y)
                        } ?: emptyList()
                    }
                    val isPhasePlane = cell.toolId == "dyn.phase_plane_2d"
                    val isProbePlot = cell.toolId == "dyn.continue_1d" ||
                        cell.toolId == "dyn.continue_codim2" ||
                        cell.toolId == "explore.run_sweep"

                    val tapHandler: ((Double, Double) -> Unit)? = when {
                        isPhasePlane -> { x, y ->
                            val next = existingSeeds.takeLast(11) + listOf(listOf(x, y))
                            val arr = buildJsonArray {
                                for (pair in next) {
                                    add(buildJsonArray {
                                        add(JsonPrimitive(pair[0]))
                                        add(JsonPrimitive(pair[1]))
                                    })
                                }
                            }
                            viewModel.setCellParam(cell.id, "orbit_seeds", Json.encodeToString(arr))
                        }
                        isProbePlot -> { x, y -> probeCoord = x to y }
                        else -> null
                    }

                    if (isTwoUp && cell.scenes.size > 1) {
                        Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                            for (rowScenes in cell.scenes.chunked(2)) {
                                Row(
                                    modifier = Modifier.fillMaxWidth(),
                                    horizontalArrangement = Arrangement.spacedBy(8.dp)
                                ) {
                                    for (sc in rowScenes) {
                                        Column(
                                            modifier = Modifier.weight(1f),
                                            verticalArrangement = Arrangement.spacedBy(4.dp)
                                        ) {
                                            if (sc.badges.isNotEmpty()) {
                                                PlotBadgeRow(badges = sc.badges)
                                            }
                                            Box(modifier = Modifier.fillMaxWidth()) {
                                                Plot2DSceneCanvas(
                                                    scene = sc,
                                                    showLegend = false,
                                                    showTitle = sc.title.isNotBlank(),
                                                    onTapCoordinate = tapHandler,
                                                    modifier = Modifier
                                                        .fillMaxWidth()
                                                        .height(176.dp)
                                                )
                                                IconButton(
                                                    onClick = { onExpandPlot(sc) },
                                                    modifier = Modifier
                                                        .align(Alignment.TopEnd)
                                                        .size(28.dp)
                                                ) {
                                                    Icon(
                                                        Icons.Default.OpenInFull,
                                                        contentDescription = "Expand Plot",
                                                        modifier = Modifier.size(15.dp)
                                                    )
                                                }
                                            }
                                        }
                                    }
                                    if (rowScenes.size == 1) {
                                        Spacer(Modifier.weight(1f))
                                    }
                                }
                            }
                        }
                    } else {
                        val activeScene = cell.scenes[selectedSceneIdx.coerceIn(0, cell.scenes.lastIndex)]
                        if (activeScene.badges.isNotEmpty()) {
                            PlotBadgeRow(badges = activeScene.badges)
                        }
                        Box(modifier = Modifier.fillMaxWidth()) {
                            Plot2DSceneCanvas(
                                scene = activeScene,
                                showLegend = true,
                                showTitle = activeScene.title.isNotBlank(),
                                onTapCoordinate = tapHandler,
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .height(220.dp)
                            )
                            IconButton(
                                onClick = { onExpandPlot(activeScene) },
                                modifier = Modifier
                                    .align(Alignment.TopEnd)
                                    .size(32.dp)
                            ) {
                                Icon(
                                    Icons.Default.OpenInFull,
                                    contentDescription = "Expand Plot",
                                    modifier = Modifier.size(16.dp)
                                )
                            }
                        }
                    }

                    if (isPhasePlane) {
                        Row(
                            modifier = Modifier
                                .fillMaxWidth()
                                .horizontalScroll(rememberScrollState()),
                            horizontalArrangement = Arrangement.spacedBy(8.dp),
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            if (existingSeeds.isNotEmpty()) {
                                AssistChip(
                                    onClick = { viewModel.setCellParam(cell.id, "orbit_seeds", "[]") },
                                    label = { Text("Clear Orbits (${existingSeeds.size})", style = MaterialTheme.typography.labelSmall) }
                                )
                            }
                            Text(
                                text = "Tap plot to drop RK4 orbit seed",
                                style = MaterialTheme.typography.labelSmall,
                                color = MaterialTheme.colorScheme.onSurfaceVariant
                            )
                        }
                    }

                    if (isProbePlot && probeCoord != null) {
                        val (px, py) = probeCoord!!
                        Row(
                            modifier = Modifier
                                .fillMaxWidth()
                                .horizontalScroll(rememberScrollState()),
                            horizontalArrangement = Arrangement.spacedBy(8.dp),
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Text(
                                text = String.format(Locale.US, "Probe: (%.3f, %.3f)", px, py),
                                style = MaterialTheme.typography.labelSmall,
                                fontFamily = FontFamily.Monospace
                            )
                            if (cell.toolId == "dyn.continue_1d" || cell.toolId == "dyn.continue_codim2") {
                                AssistChip(
                                    onClick = {
                                        val paramOverrides = buildJsonObject {
                                            if (cell.toolId == "dyn.continue_1d") {
                                                val pName = cell.params["param_name"].stringVal().orEmpty().ifBlank { "eta" }
                                                put(pName, px)
                                            } else {
                                                val p1 = cell.params["param1"].stringVal().orEmpty().ifBlank { "eta" }
                                                val p2 = cell.params["param2"].stringVal().orEmpty().ifBlank { "J" }
                                                put(p1, px)
                                                put(p2, py)
                                            }
                                        }
                                        val payload = buildJsonObject {
                                            put("model", activeModelName(cell))
                                            put("params", paramOverrides)
                                            put("inherit_mosaic", false)
                                        }
                                        viewModel.addCell("dyn.phase_plane_2d", Json.encodeToString(payload), cell.id, autoRun = true)
                                        probeCoord = null
                                    },
                                    label = { Text("Spawn Phase Plane", style = MaterialTheme.typography.labelSmall) }
                                )
                            }
                            TextButton(onClick = { probeCoord = null }) {
                                Text("Dismiss", style = MaterialTheme.typography.labelSmall)
                            }
                        }
                    }
                }

                if (cell.isError && cell.error.isNotBlank()) {
                    Surface(
                        shape = RoundedCornerShape(8.dp),
                        color = MaterialTheme.colorScheme.errorContainer
                    ) {
                        Text(
                            text = cell.error,
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onErrorContainer,
                            modifier = Modifier.padding(8.dp)
                        )
                    }
                } else if (cell.summary.isNotBlank()) {
                    Text(
                        text = cell.summary,
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                        maxLines = 3,
                        overflow = TextOverflow.Ellipsis
                    )
                }

                if (cell.outputTypes.isNotEmpty()) {
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .horizontalScroll(rememberScrollState()),
                        horizontalArrangement = Arrangement.spacedBy(6.dp)
                    ) {
                        cell.outputTypes.forEachIndexed { i, ty ->
                            val col = TVBDatatypeMatching.badgeColor(ty)
                            val shortGid = cell.outputGids.getOrNull(i)?.take(6).orEmpty()
                            Box(
                                modifier = Modifier
                                    .background(col.copy(alpha = 0.16f), RoundedCornerShape(6.dp))
                                    .padding(horizontal = 6.dp, vertical = 2.dp)
                            ) {
                                Text(
                                    text = "${TVBDatatypeMatching.shortBadge(ty)} $shortGid",
                                    style = MaterialTheme.typography.labelSmall,
                                    fontFamily = FontFamily.Monospace,
                                    fontWeight = FontWeight.SemiBold,
                                    color = col
                                )
                            }
                        }
                    }
                }
            }
        }
    }
}

@Composable
private fun PlotBadgeRow(badges: List<PlotBadge>) {
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .horizontalScroll(rememberScrollState()),
        horizontalArrangement = Arrangement.spacedBy(6.dp)
    ) {
        for (bg in badges) {
            val col = Formatters.colorFromRgba(bg.colorRgba)
            Box(
                modifier = Modifier
                    .background(col.copy(alpha = 0.16f), RoundedCornerShape(999.dp))
                    .padding(horizontal = 8.dp, vertical = 2.dp)
            ) {
                Text(
                    text = if (bg.label.isNotBlank()) "${bg.label}: ${bg.value}" else bg.value,
                    style = MaterialTheme.typography.labelSmall,
                    fontWeight = FontWeight.SemiBold,
                    color = col,
                    maxLines = 1
                )
            }
        }
    }
}

@Composable
private fun StatusPill(cell: SessionCellModel) {
    val (bg, fg, label) = when (cell.state) {
        "clean" -> Triple(Color(0xFF10B981).copy(alpha = 0.16f), Color(0xFF059669), cell.formattedElapsed.ifBlank { "CLEAN" })
        "stale" -> Triple(Color(0xFFF59E0B).copy(alpha = 0.18f), Color(0xFFD97706), "STALE")
        "running" -> Triple(Color(0xFF3B82F6).copy(alpha = 0.18f), Color(0xFF2563EB), "RUN")
        "queued" -> Triple(Color(0xFF6366F1).copy(alpha = 0.18f), Color(0xFF4F46E5), "QUEUE")
        "error" -> Triple(Color(0xFFEF4444).copy(alpha = 0.18f), Color(0xFFDC2626), "ERR")
        else -> Triple(MaterialTheme.colorScheme.surfaceVariant, MaterialTheme.colorScheme.onSurfaceVariant, "NEW")
    }
    Box(
        modifier = Modifier
            .background(bg, RoundedCornerShape(999.dp))
            .padding(horizontal = 8.dp, vertical = 3.dp)
    ) {
        Text(
            text = label,
            style = MaterialTheme.typography.labelSmall,
            fontFamily = FontFamily.Monospace,
            fontWeight = FontWeight.Bold,
            color = fg
        )
    }
}

// MARK: - Embedded OpenGL ES 3.0 3D Brain Card (`viz.brain`)

private fun resolveMosaicJsonForBrainCell(
    cell: SessionCellModel,
    activeCells: List<SessionCellModel>,
    connGid: String
): String {
    (cell.payload["mosaic_summary"] as? JsonObject)?.let { return Json.encodeToString(it) }

    val bindingTarget = cell.inputBindings["mosaic_gid"]?.takeIf { it.isNotBlank() }
        ?: cell.payload["mosaic_gid"].stringVal()?.takeIf { it.isNotBlank() }

    if (bindingTarget != null) {
        val boundCell = if (bindingTarget.startsWith("cell:")) {
            val targetId = bindingTarget.removePrefix("cell:")
            activeCells.firstOrNull { it.id == targetId }
        } else {
            val targetGid = bindingTarget.removePrefix("gid:")
            activeCells.lastOrNull {
                it.payload["mosaic_gid"].stringVal() == targetGid || targetGid in it.outputGids
            }
        }
        (boundCell?.payload?.get("mosaic_summary") as? JsonObject)?.let { return Json.encodeToString(it) }
        if (!bindingTarget.startsWith("cell:")) {
            return bindingTarget.removePrefix("gid:")
        }
    }

    val idx = activeCells.indexOfFirst { it.id == cell.id }
    val preceding = if (idx >= 0) activeCells.subList(0, idx) else activeCells
    val mosaicCell = preceding.lastOrNull { candidate ->
        val ms = candidate.payload["mosaic_summary"] as? JsonObject ?: return@lastOrNull false
        val msConn = ms["connectivity_gid"].stringVal().orEmpty()
        connGid.isEmpty() || msConn.isEmpty() || msConn == connGid
    }
    (mosaicCell?.payload?.get("mosaic_summary") as? JsonObject)?.let { return Json.encodeToString(it) }

    return preceding.lastOrNull { candidate ->
        val mgid = candidate.payload["mosaic_gid"].stringVal().orEmpty()
        val mConn = candidate.payload["conn_gid"].stringVal().orEmpty()
        mgid.isNotEmpty() && (connGid.isEmpty() || mConn.isEmpty() || mConn == connGid)
    }?.payload?.get("mosaic_gid")?.stringVal().orEmpty()
}

@Composable
private fun EmbeddedBrainCellCard(
    cell: SessionCellModel,
    activeCells: List<SessionCellModel>,
    viewModel: TvbViewModel
) {
    val scope = rememberCoroutineScope()
    val initMode = remember(cell.payload["mode"]) {
        BrainVizMode.fromName(cell.payload["mode"].stringVal() ?: "surface")
    }
    var mode by remember(cell.id) { mutableStateOf(initMode) }
    LaunchedEffect(initMode) { mode = initMode }

    var payload by remember(cell.id) { mutableStateOf<BrainMeshNativePayload?>(null) }
    var dynamicVerts by remember(cell.id) { mutableStateOf<FloatArray?>(null) }
    var dynamicVersion by remember(cell.id) { mutableIntStateOf(0) }
    var selectedRegion by remember(cell.id) { mutableIntStateOf(-1) }
    var scrubTimeIdx by remember(cell.id) { mutableIntStateOf(0) }
    var isPlaying by remember(cell.id) { mutableStateOf(false) }

    // Conflated channel serializes all dynamic color refreshes (scrub/play/pick) without data races.
    val colorRefreshChannel = remember(cell.id) { Channel<Pair<Int, Int>>(Channel.CONFLATED) }

    val connGid = cell.payload["conn_gid"].stringVal().orEmpty()
    val surfGid = cell.payload["surf_gid"].stringVal().orEmpty()
    val rmGid = cell.payload["rm_gid"].stringVal().orEmpty()
    val sensGid = cell.payload["sensors_gid"].stringVal().orEmpty()
    val tractsGid = cell.payload["tracts_gid"].stringVal().orEmpty()
    val tsGid = cell.payload["ts_gid"].stringVal().orEmpty()
    val overlayMode = cell.params["overlay_mode"].stringVal()
        ?: cell.payload["overlay_mode"].stringVal()
        ?: "Auto"
    val scalarMapGid = cell.payload["scalar_map_gid"].stringVal().orEmpty().ifBlank {
        val bind = cell.inputBindings["scalar_map_gid"].orEmpty()
        if (bind.startsWith("gid:")) bind.removePrefix("gid:") else ""
    }
    val scalarRow = (cell.params["scalar_row"].doubleVal()
        ?: cell.payload["scalar_row"].doubleVal()
        ?: 0.0).toInt().coerceAtLeast(0)
    // Do not fall back to TimeSeries when user explicitly selects Parcellation or ScalarMap.
    val effectiveTsGid = if (overlayMode == "Parcellation" || overlayMode == "ScalarMap") "" else tsGid
    val splitHemi = cell.payload["split_hemispheres"].boolVal() ?: false
    val mosaicJson = remember(cell, activeCells, connGid) {
        resolveMosaicJsonForBrainCell(cell, activeCells, connGid)
    }

    val payloadKey = "$connGid|$surfGid|$rmGid|$sensGid|$tractsGid|$effectiveTsGid|$scalarMapGid|$overlayMode|$scalarRow|${mosaicJson.hashCode()}|${mode.rawValue}|$splitHemi|${cell.lastElapsedMs}"

    LaunchedEffect(payloadKey) {
        if (connGid.isNotEmpty() || surfGid.isNotEmpty() || sensGid.isNotEmpty() || tractsGid.isNotEmpty()) {
            val built = viewModel.buildBrainMesh(
                cellId = cell.id,
                surfaceGid = surfGid,
                regionMappingGid = rmGid,
                connectivityGid = connGid,
                sensorsGid = sensGid,
                tractsGid = tractsGid,
                timeseriesGid = effectiveTsGid,
                scalarMapGid = scalarMapGid,
                overlayMode = overlayMode,
                scalarRow = scalarRow,
                mosaicJson = mosaicJson,
                mode = mode.rawValue,
                splitHemispheres = splitHemi,
                showEdges = true,
                showRegionBorders = true,
                edgeThreshold = 0.2f,
                timeIndex = scrubTimeIdx,
                stateVarIndex = 0,
                selectedRegion = selectedRegion
            )
            payload = built
            dynamicVerts = null
        }
    }

    LaunchedEffect(cell.id, payload, scalarMapGid, overlayMode, scalarRow) {
        val floatCount = payload?.triVertices?.size ?: 0
        if (floatCount <= 0) return@LaunchedEffect
        for ((tIdx, regIdx) in colorRefreshChannel) {
            val updated = viewModel.updateBrainMeshColorsSnapshot(
                cellId = cell.id,
                scalarMapGid = scalarMapGid,
                overlayMode = overlayMode,
                scalarRow = scalarRow,
                timeIndex = tIdx,
                stateVarIndex = 0,
                selectedRegion = regIdx,
                floatCount = floatCount
            )
            if (updated != null) {
                dynamicVerts = updated
                dynamicVersion++
            }
        }
    }

    LaunchedEffect(isPlaying, payload) {
        val p = payload ?: return@LaunchedEffect
        if (!isPlaying || p.nTimeSteps <= 1) return@LaunchedEffect
        while (isPlaying) {
            delay(33L)
            val nextT = (scrubTimeIdx + 1) % p.nTimeSteps
            scrubTimeIdx = nextT
            colorRefreshChannel.trySend(nextT to selectedRegion)
        }
    }

    Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .horizontalScroll(rememberScrollState()),
            horizontalArrangement = Arrangement.spacedBy(6.dp)
        ) {
            for (m in BrainVizMode.entries) {
                FilterChip(
                    selected = mode == m,
                    onClick = { mode = m },
                    label = { Text(m.label) }
                )
            }
        }

        Box(
            modifier = Modifier
                .fillMaxWidth()
                .height(250.dp)
                .clip(RoundedCornerShape(12.dp))
                .background(MaterialTheme.colorScheme.surfaceVariant)
        ) {
            if (payload != null) {
                BrainGLView(
                    payload = payload,
                    dynamicVertices = dynamicVerts,
                    dynamicVersion = dynamicVersion,
                    onPickRay = { origin, dir ->
                        scope.launch {
                            val hit = viewModel.pickBrainRegion(
                                cell.id,
                                origin[0], origin[1], origin[2],
                                dir[0], dir[1], dir[2]
                            )
                            selectedRegion = hit
                            colorRefreshChannel.trySend(scrubTimeIdx to hit)
                        }
                    },
                    modifier = Modifier.fillMaxSize()
                )
            } else {
                Box(modifier = Modifier.fillMaxSize(), contentAlignment = Alignment.Center) {
                    Text(
                        "Run cell with a Connectome or Surface to render 3D Brain",
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant
                    )
                }
            }

            // Selected region pill at top-center (with dismiss button) so it never hides the bottom scrubber
            if (selectedRegion >= 0) {
                val p = payload
                val lbl = p?.regionLabels?.getOrNull(selectedRegion) ?: "Region $selectedRegion"
                Surface(
                    shape = RoundedCornerShape(999.dp),
                    tonalElevation = 4.dp,
                    modifier = Modifier
                        .align(Alignment.TopCenter)
                        .padding(top = 8.dp)
                ) {
                    Row(
                        modifier = Modifier.padding(start = 10.dp, end = 4.dp, top = 3.dp, bottom = 3.dp),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(4.dp)
                    ) {
                        Icon(Icons.Default.Place, null, tint = Color(0xFFF59E0B), modifier = Modifier.size(16.dp))
                        Text("$lbl (#$selectedRegion)", style = MaterialTheme.typography.labelSmall, fontWeight = FontWeight.SemiBold)
                        IconButton(
                            onClick = {
                                selectedRegion = -1
                                colorRefreshChannel.trySend(scrubTimeIdx to -1)
                            },
                            modifier = Modifier.size(22.dp)
                        ) {
                            Icon(Icons.Default.Close, contentDescription = "Clear Selection", modifier = Modifier.size(14.dp))
                        }
                    }
                }
            }

            // HUD scalar / activity colorbar legend
            val p = payload
            if (p != null && p.scalarLabel.isNotBlank() && p.tsMax > p.tsMin) {
                val stops = remember { (0..6).map { i -> Formatters.colormapRGB(i / 6.0) } }
                Surface(
                    shape = RoundedCornerShape(8.dp),
                    color = MaterialTheme.colorScheme.surface.copy(alpha = 0.82f),
                    tonalElevation = 2.dp,
                    modifier = Modifier
                        .align(Alignment.BottomCenter)
                        .padding(
                            start = 12.dp,
                            end = 12.dp,
                            bottom = if (p.nTimeSteps > 1) 52.dp else 8.dp
                        )
                ) {
                    Row(
                        modifier = Modifier.padding(horizontal = 8.dp, vertical = 4.dp),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(6.dp)
                    ) {
                        Text(
                            text = p.scalarLabel,
                            style = MaterialTheme.typography.labelSmall,
                            fontWeight = FontWeight.SemiBold,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis
                        )
                        Text(
                            text = String.format(Locale.US, "%.2g", p.tsMin),
                            style = MaterialTheme.typography.labelSmall,
                            fontFamily = FontFamily.Monospace,
                            color = MaterialTheme.colorScheme.onSurfaceVariant
                        )
                        Box(
                            modifier = Modifier
                                .width(72.dp)
                                .height(8.dp)
                                .clip(RoundedCornerShape(4.dp))
                                .background(Brush.horizontalGradient(stops))
                        )
                        Text(
                            text = String.format(Locale.US, "%.2g", p.tsMax),
                            style = MaterialTheme.typography.labelSmall,
                            fontFamily = FontFamily.Monospace,
                            color = MaterialTheme.colorScheme.onSurfaceVariant
                        )
                    }
                }
            }

            // Bottom TimeSeries playback & scrubber overlay (always accessible when TimeSeries attached)
            if (p != null && p.nTimeSteps > 1) {
                Surface(
                    shape = RoundedCornerShape(999.dp),
                    tonalElevation = 4.dp,
                    modifier = Modifier
                        .align(Alignment.BottomCenter)
                        .fillMaxWidth()
                        .padding(horizontal = 10.dp, vertical = 8.dp)
                ) {
                    Row(
                        modifier = Modifier.padding(horizontal = 8.dp, vertical = 2.dp),
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        IconButton(onClick = { isPlaying = !isPlaying }, modifier = Modifier.size(32.dp)) {
                            Icon(if (isPlaying) Icons.Default.Pause else Icons.Default.PlayArrow, contentDescription = "Play/Pause")
                        }
                        Slider(
                            value = scrubTimeIdx.toFloat(),
                            onValueChange = { v ->
                                val targetT = v.roundToInt().coerceIn(0, p.nTimeSteps - 1)
                                scrubTimeIdx = targetT
                                colorRefreshChannel.trySend(targetT to selectedRegion)
                            },
                            valueRange = 0f..(p.nTimeSteps - 1).coerceAtLeast(1).toFloat(),
                            modifier = Modifier.weight(1f)
                        )
                        Text(
                            text = String.format(Locale.US, "%.0fms", scrubTimeIdx * p.samplePeriodMs),
                            style = MaterialTheme.typography.labelSmall,
                            fontFamily = FontFamily.Monospace
                        )
                    }
                }
            }
        }
    }
}

// MARK: - Bottom Composer Bar & Tool Composer Sheet

@Composable
private fun BottomComposerBar(
    suggestions: List<SuggestedToolItem>,
    onTapSuggestion: (SuggestedToolItem) -> Unit,
    onOpenComposer: () -> Unit
) {
    Surface(tonalElevation = 3.dp, modifier = Modifier.fillMaxWidth()) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 12.dp, vertical = 8.dp),
            verticalArrangement = Arrangement.spacedBy(6.dp)
        ) {
            if (suggestions.isNotEmpty()) {
                LazyRow(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                    items(suggestions.take(6), key = { "${it.isWorkflow}_${it.id}" }) { item ->
                        AssistChip(
                            onClick = { onTapSuggestion(item) },
                            label = {
                                Text(
                                    text = "+ ${item.title}",
                                    style = MaterialTheme.typography.labelSmall,
                                    color = if (item.typeCompatible) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.onSurface
                                )
                            }
                        )
                    }
                }
            }
            OutlinedButton(
                onClick = onOpenComposer,
                modifier = Modifier.fillMaxWidth(),
                shape = RoundedCornerShape(12.dp)
            ) {
                Icon(Icons.Default.Add, contentDescription = null)
                Spacer(Modifier.width(6.dp))
                Text("Add tool or workflow…")
            }
        }
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun ToolComposerSheet(
    anchorCellId: String,
    toolCount: Int,
    workflowCount: Int,
    viewModel: TvbViewModel,
    onSelect: (SuggestedToolItem) -> Unit,
    onDismiss: () -> Unit
) {
    var query by remember { mutableStateOf("") }
    var items by remember { mutableStateOf<List<SuggestedToolItem>>(emptyList()) }

    LaunchedEffect(anchorCellId, query) {
        items = viewModel.suggestNext(anchorCellId, query)
    }

    ModalBottomSheet(onDismissRequest = onDismiss) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 16.dp)
                .padding(bottom = 24.dp),
            verticalArrangement = Arrangement.spacedBy(10.dp)
        ) {
            Text("Add Tool or Workflow", style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.SemiBold)
            OutlinedTextField(
                value = query,
                onValueChange = { query = it },
                placeholder = { Text("Fuzzy search $toolCount tools & $workflowCount workflows…") },
                leadingIcon = { Icon(Icons.Default.Search, contentDescription = null) },
                singleLine = true,
                modifier = Modifier.fillMaxWidth()
            )
            LazyColumn(modifier = Modifier.heightIn(max = 420.dp)) {
                items(items, key = { "${it.isWorkflow}_${it.id}" }) { item ->
                    Column(
                        modifier = Modifier
                            .fillMaxWidth()
                            .clickable { onSelect(item) }
                            .padding(vertical = 8.dp),
                        verticalArrangement = Arrangement.spacedBy(2.dp)
                    ) {
                        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                            Text(
                                text = item.title,
                                style = MaterialTheme.typography.bodyMedium,
                                fontWeight = FontWeight.SemiBold,
                                modifier = Modifier.weight(1f)
                            )
                            if (item.typeCompatible) {
                                Text(
                                    text = "✓ auto-wires",
                                    style = MaterialTheme.typography.labelSmall,
                                    color = Color(0xFF059669),
                                    fontWeight = FontWeight.SemiBold
                                )
                            } else if (item.isWorkflow) {
                                Text(
                                    text = "WORKFLOW",
                                    style = MaterialTheme.typography.labelSmall,
                                    color = MaterialTheme.colorScheme.primary
                                )
                            }
                        }
                        Text(
                            text = "${item.id} · ${item.description}",
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                            maxLines = 2,
                            overflow = TextOverflow.Ellipsis
                        )
                    }
                    HorizontalDivider()
                }
            }
        }
    }
}

// MARK: - Half-Sheet Cell Inspector (Docs, Bindings, Live Sliders, Logs)

@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun CellInspectorSheet(
    cell: SessionCellModel,
    spec: ToolSpecModel?,
    viewModel: TvbViewModel,
    onDismiss: () -> Unit
) {
    val sheetState = rememberModalBottomSheetState(skipPartiallyExpanded = false)

    ModalBottomSheet(
        onDismissRequest = onDismiss,
        sheetState = sheetState
    ) {
        LazyColumn(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 16.dp),
            contentPadding = PaddingValues(bottom = 28.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp)
        ) {
            item {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.SpaceBetween
                ) {
                    Column(modifier = Modifier.weight(1f)) {
                        Text(
                            text = "#${cell.seqNum} ${cell.title.ifBlank { cell.toolId }}",
                            style = MaterialTheme.typography.titleMedium,
                            fontWeight = FontWeight.Bold
                        )
                        Text(
                            text = "${cell.toolId} · ${spec?.category.orEmpty()} (${spec?.execMode.orEmpty()})",
                            style = MaterialTheme.typography.bodySmall,
                            fontFamily = FontFamily.Monospace,
                            color = MaterialTheme.colorScheme.onSurfaceVariant
                        )
                    }
                    Button(onClick = { viewModel.runCell(cell.id, cascade = true) }) {
                        Text("Run")
                    }
                }
            }

            if (!spec?.description.isNullOrBlank()) {
                item {
                    Text(
                        text = spec!!.description,
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant
                    )
                }
            }

            val bindingParams = spec?.params
                ?.filter { it.kind == "datatype_ref" && isParamVisible(it, cell.params, spec) }
                .orEmpty()
            if (bindingParams.isNotEmpty()) {
                item {
                    Text("Input Bindings", style = MaterialTheme.typography.labelLarge, color = MaterialTheme.colorScheme.primary)
                }
                items(bindingParams, key = { "bind_${it.name}" }) { bp ->
                    BindingPickerRow(cell = cell, param = bp, viewModel = viewModel)
                }
            }

            val regularParams = spec?.params
                ?.filter { it.kind != "datatype_ref" && isParamVisible(it, cell.params, spec) }
                .orEmpty()
            if (regularParams.isNotEmpty()) {
                item {
                    Text("Parameters", style = MaterialTheme.typography.labelLarge, color = MaterialTheme.colorScheme.primary)
                }
                items(regularParams, key = { "param_${it.name}" }) { ps ->
                    ParamEditorControl(cell = cell, param = ps, viewModel = viewModel)
                }
            }

            if (cell.logs.isNotEmpty()) {
                item {
                    Text(
                        text = "Execution Logs (${cell.logs.size})",
                        style = MaterialTheme.typography.labelLarge,
                        color = MaterialTheme.colorScheme.primary
                    )
                }
                item {
                    Surface(
                        shape = RoundedCornerShape(10.dp),
                        color = MaterialTheme.colorScheme.surfaceVariant,
                        modifier = Modifier.fillMaxWidth()
                    ) {
                        Column(
                            modifier = Modifier.padding(10.dp),
                            verticalArrangement = Arrangement.spacedBy(3.dp)
                        ) {
                            for (line in cell.logs.takeLast(30)) {
                                Text(
                                    text = line,
                                    style = MaterialTheme.typography.labelSmall,
                                    fontFamily = FontFamily.Monospace
                                )
                            }
                        }
                    }
                }
            }
        }
    }
}

@Composable
private fun BindingPickerRow(
    cell: SessionCellModel,
    param: ToolParamSpecModel,
    viewModel: TvbViewModel
) {
    var sources by remember { mutableStateOf<List<String>>(emptyList()) }
    var expanded by remember { mutableStateOf(false) }
    val current = cell.inputBindings[param.name].orEmpty()

    LaunchedEffect(cell.id, param.name) {
        sources = viewModel.compatibleSources(cell.id, param.name)
    }

    Row(
        modifier = Modifier.fillMaxWidth(),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.SpaceBetween
    ) {
        Column(modifier = Modifier.weight(1f)) {
            Text(param.label.ifBlank { param.name }, style = MaterialTheme.typography.bodyMedium, fontWeight = FontWeight.Medium)
            if (!param.datatypeFilter.isNullOrBlank()) {
                Text("expects ${param.datatypeFilter}", style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
            }
        }
        Box {
            OutlinedButton(onClick = { expanded = true }) {
                Text(current.ifBlank { "(auto / none)" }, maxLines = 1, overflow = TextOverflow.Ellipsis)
            }
            DropdownMenu(expanded = expanded, onDismissRequest = { expanded = false }) {
                DropdownMenuItem(
                    text = { Text("(clear)") },
                    onClick = {
                        expanded = false
                        viewModel.setCellBinding(cell.id, param.name, "")
                    }
                )
                for (src in sources) {
                    DropdownMenuItem(
                        text = { Text(src, fontFamily = FontFamily.Monospace) },
                        onClick = {
                            expanded = false
                            viewModel.setCellBinding(cell.id, param.name, src)
                        }
                    )
                }
            }
        }
    }
}

private fun activeModelName(cell: SessionCellModel): String {
    if (!cell.isClean) {
        cell.params["model"].stringVal()?.takeIf { it.isNotBlank() }?.let { return it }
        cell.params["model_name"].stringVal()?.takeIf { it.isNotBlank() }?.let { return it }
    }
    cell.payload["model"].stringVal()?.takeIf { it.isNotBlank() }?.let { return it }
    (cell.payload["dynamics_range"] as? JsonObject)?.get("model").stringVal()
        ?.takeIf { it.isNotBlank() }?.let { return it }
    val subnets = (cell.payload["mosaic_summary"] as? JsonObject)?.get("subnets") as? JsonArray
    val reqName = cell.params["name"].stringVal().orEmpty()
    if (subnets != null) {
        val objs = subnets.mapNotNull { it as? JsonObject }
        if (reqName.isNotEmpty()) {
            objs.firstOrNull { it["name"].stringVal() == reqName }
                ?.get("model").stringVal()?.takeIf { it.isNotBlank() }?.let { return it }
        }
        objs.lastOrNull()?.get("model").stringVal()?.takeIf { it.isNotBlank() }?.let { return it }
    }
    return cell.params["model"].stringVal()?.takeIf { it.isNotBlank() }
        ?: cell.params["model_name"].stringVal()?.takeIf { it.isNotBlank() }
        ?: "MontbrioPazoRoxin"
}

@Composable
private fun ParamEditorControl(
    cell: SessionCellModel,
    param: ToolParamSpecModel,
    viewModel: TvbViewModel
) {
    val rawVal = cell.params[param.name] ?: param.defaultValue
    val isPreset = param.name == "preset" && cell.toolId == "model.configure"
    val isModel = param.name == "model" &&
        (cell.toolId == "model.configure" ||
            cell.toolId == "mosaic.add_subnetwork" ||
            cell.toolId.startsWith("dyn.") ||
            cell.toolId.startsWith("fit."))

    Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
        when {
            param.kind == "bool" -> {
                val checked = rawVal.boolVal() ?: false
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Column(modifier = Modifier.weight(1f)) {
                        Text(param.label.ifBlank { param.name }, style = MaterialTheme.typography.bodyMedium, fontWeight = FontWeight.Medium)
                        if (param.description.isNotBlank()) {
                            Text(param.description, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
                        }
                    }
                    Switch(
                        checked = checked,
                        onCheckedChange = { v -> viewModel.setCellParam(cell.id, param.name, if (v) "true" else "false") }
                    )
                }
            }
            param.kind == "model_param" -> {
                val activeModel = activeModelName(cell)
                var modelParams by remember(activeModel) { mutableStateOf<List<String>>(emptyList()) }
                LaunchedEffect(activeModel) {
                    modelParams = viewModel.modelCatalogParams(activeModel).map { it.name }
                }
                val cur = rawVal.stringVal() ?: modelParams.firstOrNull().orEmpty()
                Text(param.label.ifBlank { param.name }, style = MaterialTheme.typography.bodyMedium, fontWeight = FontWeight.Medium)
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .horizontalScroll(rememberScrollState()),
                    horizontalArrangement = Arrangement.spacedBy(6.dp)
                ) {
                    for (ch in modelParams) {
                        FilterChip(
                            selected = ch == cur,
                            onClick = {
                                viewModel.setCellModelParam(cell.id, param.name, activeModel, ch)
                            },
                            label = { Text(ch) }
                        )
                    }
                }
            }
            !param.choices.isNullOrEmpty() -> {
                val cur = if (isModel) {
                    activeModelName(cell)
                } else {
                    rawVal.stringVal() ?: param.choices.first()
                }
                Text(param.label.ifBlank { param.name }, style = MaterialTheme.typography.bodyMedium, fontWeight = FontWeight.Medium)
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .horizontalScroll(rememberScrollState()),
                    horizontalArrangement = Arrangement.spacedBy(6.dp)
                ) {
                    for (ch in param.choices) {
                        FilterChip(
                            selected = ch == cur,
                            onClick = {
                                when {
                                    isPreset -> viewModel.setCellPreset(cell.id, ch)
                                    isModel -> viewModel.setCellModel(cell.id, ch)
                                    else -> viewModel.setCellParam(cell.id, param.name, Json.encodeToString(ch))
                                }
                            },
                            label = { Text(ch) }
                        )
                    }
                }
            }
            (param.kind == "float" || param.kind == "int") && param.hasRange && param.max > param.min -> {
                val num = rawVal.doubleVal() ?: param.min
                var sliderVal by remember(cell.id, param.name, num) { mutableStateOf(num.toFloat()) }
                // Cache range bounds per (cell, param) so valueRange never collapses mid-drag.
                val bounds = remember(cell.id, param.name) {
                    val lo = minOf(param.min, num).toFloat()
                    val hi = maxOf(param.max, num, lo.toDouble() + 1e-4).toFloat()
                    lo to hi
                }
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween
                ) {
                    Text(param.label.ifBlank { param.name }, style = MaterialTheme.typography.bodyMedium, fontWeight = FontWeight.Medium)
                    Text(
                        text = if (param.kind == "int") "${sliderVal.roundToInt()}" else String.format(Locale.US, "%.4g", sliderVal),
                        style = MaterialTheme.typography.labelMedium,
                        fontFamily = FontFamily.Monospace
                    )
                }
                if (param.description.isNotBlank()) {
                    Text(param.description, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
                }
                Slider(
                    value = sliderVal.coerceIn(bounds.first, bounds.second),
                    onValueChange = { sliderVal = it },
                    onValueChangeFinished = {
                        val vStr = if (param.kind == "int") "${sliderVal.roundToInt()}" else "${sliderVal.toDouble()}"
                        viewModel.setCellParam(cell.id, param.name, vStr)
                    },
                    valueRange = bounds.first..bounds.second
                )
            }
            else -> {
                var txt by remember(cell.id, param.name, rawVal) {
                    mutableStateOf(rawVal.stringVal().orEmpty())
                }
                val commit: () -> Unit = {
                    when {
                        isPreset -> viewModel.setCellPreset(cell.id, txt)
                        isModel -> viewModel.setCellModel(cell.id, txt)
                        else -> {
                            val payload = when (param.kind) {
                                "int" -> txt.toIntOrNull()?.toString() ?: Json.encodeToString(txt)
                                "float" -> txt.toDoubleOrNull()?.toString() ?: Json.encodeToString(txt)
                                else -> Json.encodeToString(txt)
                            }
                            viewModel.setCellParam(cell.id, param.name, payload)
                        }
                    }
                }
                if (param.multiline) {
                    Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                        OutlinedTextField(
                            value = txt,
                            onValueChange = { txt = it },
                            label = { Text(param.label.ifBlank { param.name }) },
                            singleLine = false,
                            minLines = 3,
                            modifier = Modifier.fillMaxWidth()
                        )
                        Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.End) {
                            TextButton(onClick = commit) { Text("Set") }
                        }
                    }
                } else {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(8.dp)
                    ) {
                        OutlinedTextField(
                            value = txt,
                            onValueChange = { txt = it },
                            label = { Text(param.label.ifBlank { param.name }) },
                            singleLine = true,
                            modifier = Modifier.weight(1f)
                        )
                        TextButton(onClick = commit) { Text("Set") }
                    }
                }
            }
        }
    }
}

// MARK: - Saved Sessions Sheet

@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun SavedSessionsSheet(
    currentSessionId: String,
    currentTitle: String,
    sessions: List<SavedSessionSummary>,
    onSelect: (String) -> Unit,
    onNew: () -> Unit,
    onRename: (String) -> Unit,
    onDismiss: () -> Unit
) {
    var titleEdit by remember(currentTitle) { mutableStateOf(currentTitle) }

    ModalBottomSheet(onDismissRequest = onDismiss) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 16.dp)
                .padding(bottom = 24.dp),
            verticalArrangement = Arrangement.spacedBy(10.dp)
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Text("Sessions", style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.SemiBold)
                Button(onClick = onNew) { Text("New Session") }
            }
            Row(
                modifier = Modifier.fillMaxWidth(),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                OutlinedTextField(
                    value = titleEdit,
                    onValueChange = { titleEdit = it },
                    label = { Text("Current Session Title") },
                    singleLine = true,
                    modifier = Modifier.weight(1f)
                )
                TextButton(onClick = { onRename(titleEdit) }) { Text("Save") }
            }
            HorizontalDivider()
            LazyColumn(modifier = Modifier.heightIn(max = 360.dp)) {
                items(sessions, key = { it.id }) { s ->
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .clickable { onSelect(s.id) }
                            .padding(vertical = 8.dp),
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Column(modifier = Modifier.weight(1f)) {
                            Text(
                                text = s.title.ifBlank { "Untitled Session" },
                                style = MaterialTheme.typography.bodyMedium,
                                fontWeight = if (s.id == currentSessionId) FontWeight.Bold else FontWeight.Normal
                            )
                            Text(
                                text = "#${s.id.take(8)} · ${s.activeBranch} · ${s.updatedAt}",
                                style = MaterialTheme.typography.bodySmall,
                                fontFamily = FontFamily.Monospace,
                                color = MaterialTheme.colorScheme.onSurfaceVariant
                            )
                        }
                        if (s.id == currentSessionId) {
                            Icon(Icons.Default.Check, contentDescription = "Active", tint = MaterialTheme.colorScheme.primary)
                        }
                    }
                    HorizontalDivider()
                }
            }
        }
    }
}
