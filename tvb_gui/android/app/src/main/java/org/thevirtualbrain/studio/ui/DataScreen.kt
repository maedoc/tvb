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
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.AccountTree
import androidx.compose.material.icons.filled.Check
import androidx.compose.material.icons.filled.CloudDownload
import androidx.compose.material.icons.filled.CreateNewFolder
import androidx.compose.material.icons.filled.Delete
import androidx.compose.material.icons.filled.Folder
import androidx.compose.material.icons.filled.Hub
import androidx.compose.material.icons.filled.Search
import androidx.compose.material.icons.filled.UploadFile
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.AssistChip
import androidx.compose.material3.Button
import androidx.compose.material3.Checkbox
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
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBar
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableDoubleStateOf
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import org.thevirtualbrain.studio.model.CatalogItem
import org.thevirtualbrain.studio.model.DatatypeItem
import org.thevirtualbrain.studio.model.Formatters
import org.thevirtualbrain.studio.model.ProvenanceEdgeItem
import org.thevirtualbrain.studio.model.TVBDatatypeMatching
import org.thevirtualbrain.studio.state.TvbUiState
import org.thevirtualbrain.studio.state.TvbViewModel
import java.util.Locale
import kotlin.math.roundToInt

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun DataScreen(
    state: TvbUiState,
    viewModel: TvbViewModel
) {
    var searchText by rememberSaveable { mutableStateOf("") }
    var showProjectMenu by remember { mutableStateOf(false) }
    var showNewProjectDialog by remember { mutableStateOf(false) }
    var showDeleteProjectConfirm by remember { mutableStateOf(false) }
    var showCatalogSheet by remember { mutableStateOf(false) }
    var showProvenanceSheet by remember { mutableStateOf(false) }
    var showSyntheticConnDialog by remember { mutableStateOf(false) }
    var editConnItem by remember { mutableStateOf<DatatypeItem?>(null) }
    var deleteDatatypeTarget by remember { mutableStateOf<DatatypeItem?>(null) }

    val filePicker = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.OpenDocument()
    ) { uri: Uri? ->
        if (uri != null) viewModel.importUri(uri)
    }

    val activeProjectName = state.projects
        .firstOrNull { it.projectId == state.activeProjectId }
        ?.name?.replace("_", " ") ?: "TVB Studio"

    val filtered = remember(state.datatypes, searchText) {
        val q = searchText.trim().lowercase(Locale.US)
        if (q.isEmpty()) state.datatypes
        else state.datatypes.filter {
            it.title.lowercase(Locale.US).contains(q) ||
                it.typeName.lowercase(Locale.US).contains(q) ||
                it.subject.lowercase(Locale.US).contains(q)
        }
    }

    val grouped = remember(filtered) {
        val anatomyTypes = setOf("Connectivity", "Surface", "RegionMapping", "StructuralMRI", "Tracts")
        val anatomy = filtered.filter {
            it.typeName in anatomyTypes || it.typeName.startsWith("Sensors") || it.typeName.startsWith("Projection")
        }
        val dynamics = filtered.filter { it.typeName.startsWith("TimeSeries") }
        val models = filtered.filter { it.typeName == "MosaicNetwork" || it.typeName == "MosaicConfig" }
        val knownGids = (anatomy + dynamics + models).map { it.gid }.toSet()
        val results = filtered.filter { it.gid !in knownGids }
        listOf(
            "Anatomy & Structure" to anatomy,
            "Simulations & TimeSeries" to dynamics,
            "Mosaic Models" to models,
            "Sweeps, SBI & Analyses" to results
        ).filter { it.second.isNotEmpty() }
    }

    Scaffold(
        contentWindowInsets = WindowInsets(0, 0, 0, 0),
        topBar = {
            TopAppBar(
                title = {
                    Text(activeProjectName, maxLines = 1, overflow = TextOverflow.Ellipsis)
                },
                navigationIcon = {
                    Box {
                        IconButton(onClick = { showProjectMenu = true }) {
                            Icon(Icons.Default.Folder, contentDescription = "Projects")
                        }
                        DropdownMenu(
                            expanded = showProjectMenu,
                            onDismissRequest = { showProjectMenu = false }
                        ) {
                            for (p in state.projects) {
                                DropdownMenuItem(
                                    text = { Text(p.name) },
                                    leadingIcon = {
                                        Icon(
                                            if (p.projectId == state.activeProjectId) Icons.Default.Check else Icons.Default.Folder,
                                            contentDescription = null
                                        )
                                    },
                                    onClick = {
                                        showProjectMenu = false
                                        viewModel.switchProject(p.projectId)
                                    }
                                )
                            }
                            HorizontalDivider()
                            DropdownMenuItem(
                                text = { Text("New Project…") },
                                leadingIcon = { Icon(Icons.Default.CreateNewFolder, contentDescription = null) },
                                onClick = {
                                    showProjectMenu = false
                                    showNewProjectDialog = true
                                }
                            )
                            DropdownMenuItem(
                                text = { Text("Provenance Lineage") },
                                leadingIcon = { Icon(Icons.Default.AccountTree, contentDescription = null) },
                                onClick = {
                                    showProjectMenu = false
                                    showProvenanceSheet = true
                                }
                            )
                            if (state.projects.size > 1) {
                                DropdownMenuItem(
                                    text = { Text("Delete Active Project", color = MaterialTheme.colorScheme.error) },
                                    leadingIcon = {
                                        Icon(Icons.Default.Delete, contentDescription = null, tint = MaterialTheme.colorScheme.error)
                                    },
                                    onClick = {
                                        showProjectMenu = false
                                        showDeleteProjectConfirm = true
                                    }
                                )
                            }
                        }
                    }
                },
                actions = {
                    IconButton(onClick = { showCatalogSheet = true }) {
                        Icon(Icons.Default.CloudDownload, contentDescription = "TVB Data Catalog")
                    }
                    IconButton(onClick = { filePicker.launch(arrayOf("*/*")) }) {
                        Icon(Icons.Default.UploadFile, contentDescription = "Import File")
                    }
                }
            )
        }
    ) { innerPadding ->
        LazyColumn(
            modifier = Modifier
                .fillMaxSize()
                .padding(innerPadding),
            contentPadding = PaddingValues(16.dp),
            verticalArrangement = Arrangement.spacedBy(10.dp)
        ) {
            item {
                OutlinedTextField(
                    value = searchText,
                    onValueChange = { searchText = it },
                    placeholder = { Text("Filter datatypes…") },
                    leadingIcon = { Icon(Icons.Default.Search, contentDescription = null) },
                    singleLine = true,
                    modifier = Modifier.fillMaxWidth()
                )
            }

            if (state.datatypes.isEmpty()) {
                item {
                    ElevatedCard(modifier = Modifier.fillMaxWidth()) {
                        Column(
                            modifier = Modifier.padding(16.dp),
                            verticalArrangement = Arrangement.spacedBy(10.dp)
                        ) {
                            Text(
                                "Get Started with Project Data",
                                style = MaterialTheme.typography.titleMedium,
                                fontWeight = FontWeight.SemiBold
                            )
                            Text(
                                "Generate an instant offline synthetic connectome + cortical sphere + demo simulation, or download the TVB 76 Starter Pack.",
                                style = MaterialTheme.typography.bodySmall,
                                color = MaterialTheme.colorScheme.onSurfaceVariant
                            )
                            Row(
                                modifier = Modifier.horizontalScroll(rememberScrollState()),
                                horizontalArrangement = Arrangement.spacedBy(8.dp)
                            ) {
                                Button(onClick = { viewModel.createOfflineTestKit() }) {
                                    Text("Create Offline Kit")
                                }
                                OutlinedButton(onClick = { showCatalogSheet = true }) {
                                    Text("TVB Catalog")
                                }
                            }
                        }
                    }
                }
            } else {
                item {
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .horizontalScroll(rememberScrollState()),
                        horizontalArrangement = Arrangement.spacedBy(8.dp)
                    ) {
                        AssistChip(
                            onClick = { viewModel.createOfflineTestKit() },
                            label = { Text("+ Offline Kit") }
                        )
                        AssistChip(
                            onClick = { showSyntheticConnDialog = true },
                            label = { Text("+ Synthetic Conn") }
                        )
                        AssistChip(
                            onClick = { showProvenanceSheet = true },
                            label = { Text("Lineage") }
                        )
                    }
                }

                for ((sectionTitle, items) in grouped) {
                    item(key = "sec_$sectionTitle") {
                        Text(
                            text = sectionTitle,
                            style = MaterialTheme.typography.labelLarge,
                            color = MaterialTheme.colorScheme.primary,
                            fontWeight = FontWeight.SemiBold,
                            modifier = Modifier.padding(top = 6.dp)
                        )
                    }
                    items(items, key = { it.gid }) { item ->
                        DatatypeCard(
                            item = item,
                            onEditConnectivity = if (item.typeName == "Connectivity") {
                                { editConnItem = item }
                            } else null,
                            onDelete = { deleteDatatypeTarget = item }
                        )
                    }
                }
            }
        }
    }

    if (showNewProjectDialog) {
        var name by remember { mutableStateOf("") }
        var desc by remember { mutableStateOf("") }
        AlertDialog(
            onDismissRequest = { showNewProjectDialog = false },
            title = { Text("New TVB Project") },
            text = {
                Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    OutlinedTextField(
                        value = name,
                        onValueChange = { name = it },
                        label = { Text("Project Name") },
                        singleLine = true
                    )
                    OutlinedTextField(
                        value = desc,
                        onValueChange = { desc = it },
                        label = { Text("Description") }
                    )
                }
            },
            confirmButton = {
                TextButton(
                    enabled = name.isNotBlank(),
                    onClick = {
                        viewModel.createProject(name, desc)
                        showNewProjectDialog = false
                    }
                ) { Text("Create") }
            },
            dismissButton = {
                TextButton(onClick = { showNewProjectDialog = false }) { Text("Cancel") }
            }
        )
    }

    if (showDeleteProjectConfirm) {
        AlertDialog(
            onDismissRequest = { showDeleteProjectConfirm = false },
            title = { Text("Delete Project?") },
            text = { Text("Permanently delete \"$activeProjectName\" and all of its stored datatypes and sessions?") },
            confirmButton = {
                TextButton(onClick = {
                    viewModel.deleteProject(state.activeProjectId)
                    showDeleteProjectConfirm = false
                }) { Text("Delete", color = MaterialTheme.colorScheme.error) }
            },
            dismissButton = {
                TextButton(onClick = { showDeleteProjectConfirm = false }) { Text("Cancel") }
            }
        )
    }

    deleteDatatypeTarget?.let { target ->
        AlertDialog(
            onDismissRequest = { deleteDatatypeTarget = null },
            title = { Text("Delete Datatype?") },
            text = { Text("Permanently delete \"${target.title.ifBlank { target.typeName }}\" from disk?") },
            confirmButton = {
                TextButton(onClick = {
                    viewModel.deleteDatatype(target.gid)
                    deleteDatatypeTarget = null
                }) { Text("Delete", color = MaterialTheme.colorScheme.error) }
            },
            dismissButton = {
                TextButton(onClick = { deleteDatatypeTarget = null }) { Text("Cancel") }
            }
        )
    }

    if (showSyntheticConnDialog) {
        var title by remember { mutableStateOf("Synthetic Connectome") }
        var nRegions by remember { mutableIntStateOf(24) }
        var scale by remember { mutableDoubleStateOf(0.25) }
        AlertDialog(
            onDismissRequest = { showSyntheticConnDialog = false },
            title = { Text("Synthetic Connectome") },
            text = {
                Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    OutlinedTextField(
                        value = title,
                        onValueChange = { title = it },
                        label = { Text("Title") },
                        singleLine = true
                    )
                    Text("Regions: $nRegions")
                    Slider(
                        value = nRegions.toFloat(),
                        onValueChange = { nRegions = it.roundToInt() },
                        valueRange = 6f..96f
                    )
                    Text("Weight scale: ${String.format(Locale.US, "%.2f", scale)}")
                    Slider(
                        value = scale.toFloat(),
                        onValueChange = { scale = it.toDouble() },
                        valueRange = 0.05f..1.0f
                    )
                }
            },
            confirmButton = {
                TextButton(onClick = {
                    viewModel.createSyntheticConnectivity(title, nRegions, scale)
                    showSyntheticConnDialog = false
                }) { Text("Generate") }
            },
            dismissButton = {
                TextButton(onClick = { showSyntheticConnDialog = false }) { Text("Cancel") }
            }
        )
    }

    if (showCatalogSheet) {
        CatalogSheet(
            items = state.catalogItems,
            onDownloadStarterPack = {
                viewModel.launchStarterPackDownload()
                showCatalogSheet = false
            },
            onDownloadItem = { id ->
                viewModel.launchCatalogDownload(id)
                showCatalogSheet = false
            },
            onDismiss = { showCatalogSheet = false }
        )
    }

    if (showProvenanceSheet) {
        ProvenanceSheet(viewModel = viewModel, onDismiss = { showProvenanceSheet = false })
    }

    editConnItem?.let { conn ->
        ConnectivityEditorSheet(
            item = conn,
            viewModel = viewModel,
            onDismiss = { editConnItem = null }
        )
    }
}

@Composable
private fun DatatypeCard(
    item: DatatypeItem,
    onEditConnectivity: (() -> Unit)?,
    onDelete: () -> Unit
) {
    ElevatedCard(modifier = Modifier.fillMaxWidth()) {
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .padding(12.dp),
            verticalAlignment = Alignment.CenterVertically
        ) {
            val badgeCol = TVBDatatypeMatching.badgeColor(item.typeName)
            Box(
                modifier = Modifier
                    .background(badgeCol.copy(alpha = 0.16f), RoundedCornerShape(6.dp))
                    .padding(horizontal = 7.dp, vertical = 4.dp)
            ) {
                Text(
                    text = TVBDatatypeMatching.shortBadge(item.typeName),
                    style = MaterialTheme.typography.labelSmall,
                    fontWeight = FontWeight.Bold,
                    color = badgeCol
                )
            }
            Spacer(Modifier.width(10.dp))
            Column(modifier = Modifier.weight(1f)) {
                Text(
                    text = item.title.ifBlank { item.typeName },
                    style = MaterialTheme.typography.bodyMedium,
                    fontWeight = FontWeight.Medium,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis
                )
                Text(
                    text = listOfNotNull(
                        item.shapeSummary.takeIf { it.isNotBlank() },
                        Formatters.bytes(item.diskSize),
                        item.subject.takeIf { it.isNotBlank() }
                    ).joinToString(" · "),
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
            }
            if (onEditConnectivity != null) {
                IconButton(onClick = onEditConnectivity) {
                    Icon(Icons.Default.Hub, contentDescription = "Edit/Lesion Connectivity")
                }
            }
            IconButton(onClick = onDelete) {
                Icon(
                    Icons.Default.Delete,
                    contentDescription = "Delete",
                    tint = MaterialTheme.colorScheme.error
                )
            }
        }
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun CatalogSheet(
    items: List<CatalogItem>,
    onDownloadStarterPack: () -> Unit,
    onDownloadItem: (String) -> Unit,
    onDismiss: () -> Unit
) {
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
                Text("TVB Data Catalog", style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.SemiBold)
                Button(onClick = onDownloadStarterPack) { Text("Starter Pack") }
            }
            LazyColumn(modifier = Modifier.heightIn(max = 420.dp)) {
                items(items, key = { it.itemId }) { item ->
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .clickable { onDownloadItem(item.itemId) }
                            .padding(vertical = 8.dp),
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Column(modifier = Modifier.weight(1f)) {
                            Text(item.name, style = MaterialTheme.typography.bodyMedium, fontWeight = FontWeight.Medium)
                            Text(
                                "${item.category} · ${Formatters.bytes(item.approxBytes)}" +
                                    if (item.cached) " · cached" else "",
                                style = MaterialTheme.typography.bodySmall,
                                color = MaterialTheme.colorScheme.onSurfaceVariant
                            )
                        }
                        Icon(Icons.Default.CloudDownload, contentDescription = "Download")
                    }
                    HorizontalDivider()
                }
            }
        }
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun ProvenanceSheet(
    viewModel: TvbViewModel,
    onDismiss: () -> Unit
) {
    var edges by remember { mutableStateOf<List<ProvenanceEdgeItem>>(emptyList()) }
    LaunchedEffect(Unit) { edges = viewModel.provenanceEdges() }

    ModalBottomSheet(onDismissRequest = onDismiss) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 16.dp)
                .padding(bottom = 24.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            Text("Provenance Lineage (${edges.size})", style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.SemiBold)
            if (edges.isEmpty()) {
                Text("No operation provenance edges recorded yet.", color = MaterialTheme.colorScheme.onSurfaceVariant)
            } else {
                LazyColumn(modifier = Modifier.heightIn(max = 380.dp)) {
                    items(edges) { e ->
                        Column(modifier = Modifier.padding(vertical = 6.dp)) {
                            Text(e.opName, style = MaterialTheme.typography.labelLarge, fontWeight = FontWeight.SemiBold)
                            Text(
                                "${e.inputGid.take(8)} → ${e.outputGid.take(8)} (${e.role.ifBlank { "input" }})",
                                style = MaterialTheme.typography.bodySmall,
                                fontFamily = FontFamily.Monospace,
                                color = MaterialTheme.colorScheme.onSurfaceVariant
                            )
                        }
                        HorizontalDivider()
                    }
                }
            }
        }
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun ConnectivityEditorSheet(
    item: DatatypeItem,
    viewModel: TvbViewModel,
    onDismiss: () -> Unit
) {
    var labels by remember { mutableStateOf<List<String>>(emptyList()) }
    var lesioned by remember { mutableStateOf<Set<Int>>(emptySet()) }
    var newTitle by remember { mutableStateOf("${item.title} (Edited)") }
    var normMode by remember { mutableIntStateOf(0) }
    var weightScale by remember { mutableDoubleStateOf(1.0) }
    var tractScale by remember { mutableDoubleStateOf(1.0) }

    LaunchedEffect(item.gid) { labels = viewModel.regionLabels(item.gid) }

    ModalBottomSheet(onDismissRequest = onDismiss) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 16.dp)
                .padding(bottom = 24.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Text("Edit / Lesion Connectome", style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.SemiBold)
                Button(onClick = {
                    viewModel.cloneModifiedConnectivity(
                        connGid = item.gid,
                        newTitle = newTitle,
                        normMode = normMode,
                        weightScale = weightScale,
                        tractScale = tractScale,
                        lesionedRegions = lesioned.toIntArray()
                    )
                    onDismiss()
                }) { Text("Save Clone") }
            }

            OutlinedTextField(
                value = newTitle,
                onValueChange = { newTitle = it },
                label = { Text("New Title") },
                singleLine = true,
                modifier = Modifier.fillMaxWidth()
            )

            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .horizontalScroll(rememberScrollState()),
                horizontalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                FilterChip(selected = normMode == 0, onClick = { normMode = 0 }, label = { Text("No Norm") })
                FilterChip(selected = normMode == 1, onClick = { normMode = 1 }, label = { Text("Max Norm") })
                FilterChip(selected = normMode == 2, onClick = { normMode = 2 }, label = { Text("Row Sum") })
            }

            Text("Weight scale: ${String.format(Locale.US, "%.2fx", weightScale)}")
            Slider(value = weightScale.toFloat(), onValueChange = { weightScale = it.toDouble() }, valueRange = 0f..3f)

            Text("Tract scale: ${String.format(Locale.US, "%.2fx", tractScale)}")
            Slider(value = tractScale.toFloat(), onValueChange = { tractScale = it.toDouble() }, valueRange = 0.25f..3f)

            Text("Lesion Regions (${lesioned.size} selected)", style = MaterialTheme.typography.labelLarge)
            LazyColumn(modifier = Modifier.heightIn(max = 200.dp)) {
                items(labels.indices.toList()) { idx ->
                    val checked = idx in lesioned
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .clickable {
                                lesioned = if (checked) lesioned - idx else lesioned + idx
                            },
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Checkbox(
                            checked = checked,
                            onCheckedChange = { c -> lesioned = if (c) lesioned + idx else lesioned - idx }
                        )
                        Text("#$idx ${labels[idx]}", style = MaterialTheme.typography.bodyMedium)
                    }
                }
            }
        }
    }
}
