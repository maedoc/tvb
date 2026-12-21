package org.thevirtualbrain.studio.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Add
import androidx.compose.material.icons.filled.Delete
import androidx.compose.material.icons.filled.Edit
import androidx.compose.material.icons.filled.History
import androidx.compose.material.icons.filled.Link
import androidx.compose.material.icons.filled.RestartAlt
import androidx.compose.material.icons.filled.Search
import androidx.compose.material.icons.filled.Warning
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.AssistChip
import androidx.compose.material3.Button
import androidx.compose.material3.Checkbox
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilterChip
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Slider
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateMapOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import kotlinx.serialization.encodeToString
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.put
import org.thevirtualbrain.studio.model.AvailableParamItem
import org.thevirtualbrain.studio.model.ConnectivityRegionItem
import org.thevirtualbrain.studio.model.Formatters
import org.thevirtualbrain.studio.model.ModelCatalogParamItem
import org.thevirtualbrain.studio.model.MosaicSummaryInfo
import org.thevirtualbrain.studio.model.ProjectLibraryItem
import org.thevirtualbrain.studio.model.SessionCellModel
import org.thevirtualbrain.studio.model.TVBDatatypeMatching
import org.thevirtualbrain.studio.model.boolVal
import org.thevirtualbrain.studio.model.doubleVal
import org.thevirtualbrain.studio.model.stringVal
import org.thevirtualbrain.studio.state.TvbViewModel
import java.util.Locale

// MARK: - 1. Live Accumulated Mosaic Pipeline Banner

@Composable
fun MosaicPipelineBanner(
    info: MosaicSummaryInfo,
    modifier: Modifier = Modifier
) {
    Surface(
        shape = RoundedCornerShape(10.dp),
        color = MaterialTheme.colorScheme.secondaryContainer.copy(alpha = 0.45f),
        modifier = modifier.fillMaxWidth()
    ) {
        Column(modifier = Modifier.padding(10.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.SpaceBetween,
                modifier = Modifier.fillMaxWidth()
            ) {
                Text(
                    text = "Mosaic: ${info.nSubnets} subnet(s), ${info.nProjections} proj, ${info.coveredNodes}/${info.totalRegions} nodes",
                    style = MaterialTheme.typography.labelMedium,
                    fontWeight = FontWeight.SemiBold
                )
                if (info.hasOverlap || info.unassignedNodes > 0) {
                    Icon(
                        Icons.Default.Warning,
                        contentDescription = "Warning",
                        tint = Color(0xFFF59E0B)
                    )
                }
            }
            for (s in info.subnets) {
                Text(
                    text = "• s${s.id} ${s.name}: ${s.model} (${s.nNodes} nodes)",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis
                )
            }
            for (p in info.projections) {
                Text(
                    text = "  ↳ ${p.name}: s${p.srcSubnet} → s${p.tgtSubnet} (a=${String.format(Locale.US, "%.3g", p.couplingA)})",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
            }
            if (info.hasOverlap) {
                Text(
                    text = "Warning: Overlapping region assignments across subnetworks.",
                    style = MaterialTheme.typography.labelSmall,
                    color = Color(0xFFD97706)
                )
            } else if (info.unassignedNodes > 0) {
                Text(
                    text = "${info.unassignedNodes} region(s) not yet assigned to a subnetwork.",
                    style = MaterialTheme.typography.labelSmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
            }
        }
    }
}

// MARK: - 2. Node Assigner Sheet (`mosaic.add_subnetwork`)

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun NodeAssignerSheet(
    cellId: String,
    viewModel: TvbViewModel,
    onDismiss: () -> Unit
) {
    var regions by remember { mutableStateOf<List<ConnectivityRegionItem>>(emptyList()) }
    var query by remember { mutableStateOf("") }
    var loaded by remember { mutableStateOf(false) }

    LaunchedEffect(cellId) {
        regions = viewModel.connectivityRegionsForCell(cellId)
        loaded = true
    }

    val filtered = remember(regions, query) {
        val q = query.trim().lowercase(Locale.US)
        if (q.isEmpty()) regions
        else regions.filter { r ->
            val hemiWords = when (r.hemi) {
                "L" -> "left lh"
                "R" -> "right rh"
                else -> ""
            }
            val cortWords = if (r.cortical) "cortical cort" else "subcortical subc"
            val ownerWords = r.owner.ifEmpty { "free unassigned" }
            "${r.idx} ${r.label} $hemiWords $cortWords $ownerWords".lowercase(Locale.US).contains(q)
        }
    }
    val selectedCount = regions.count { it.selected }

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
                Text(
                    text = "Assign Nodes ($selectedCount/${regions.size})",
                    style = MaterialTheme.typography.titleMedium,
                    fontWeight = FontWeight.SemiBold
                )
                Button(
                    enabled = selectedCount > 0,
                    onClick = {
                        val spec = compressIndexRanges(regions.filter { it.selected }.map { it.idx })
                        viewModel.setCellParam(cellId, "nodes", Json.encodeToString(spec))
                        onDismiss()
                    }
                ) {
                    Text("Apply")
                }
            }

            if (!loaded) {
                Text("Loading regions…", style = MaterialTheme.typography.bodyMedium)
            } else if (regions.isEmpty()) {
                Text(
                    "No Connectivity bound yet. Add a Synthetic Connectivity or load TVB 76 first.",
                    style = MaterialTheme.typography.bodyMedium,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
            } else {
                OutlinedTextField(
                    value = query,
                    onValueChange = { query = it },
                    placeholder = { Text("Filter name, idx, L/R, cort/subc, free…") },
                    leadingIcon = { Icon(Icons.Default.Search, contentDescription = null) },
                    singleLine = true,
                    modifier = Modifier.fillMaxWidth()
                )

                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .horizontalScroll(rememberScrollState()),
                    horizontalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    AssistChip(onClick = { regions = regions.map { it.copy(selected = true) } }, label = { Text("All") })
                    AssistChip(onClick = { regions = regions.map { it.copy(selected = it.owner.isEmpty()) } }, label = { Text("Free") })
                    AssistChip(onClick = { regions = regions.map { it.copy(selected = it.cortical) } }, label = { Text("Cortical") })
                    AssistChip(onClick = { regions = regions.map { it.copy(selected = !it.cortical) } }, label = { Text("Subcortical") })
                    AssistChip(onClick = { regions = regions.map { it.copy(selected = it.hemi == "L") } }, label = { Text("Left") })
                    AssistChip(onClick = { regions = regions.map { it.copy(selected = it.hemi == "R") } }, label = { Text("Right") })
                    AssistChip(onClick = { regions = regions.map { it.copy(selected = false) } }, label = { Text("Clear") })
                }

                LazyColumn(modifier = Modifier.heightIn(max = 380.dp)) {
                    items(filtered, key = { it.idx }) { item ->
                        Row(
                            modifier = Modifier
                                .fillMaxWidth()
                                .clickable {
                                    regions = regions.map {
                                        if (it.idx == item.idx) it.copy(selected = !it.selected) else it
                                    }
                                }
                                .padding(vertical = 6.dp),
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Checkbox(
                                checked = item.selected,
                                onCheckedChange = { checked ->
                                    regions = regions.map {
                                        if (it.idx == item.idx) it.copy(selected = checked) else it
                                    }
                                }
                            )
                            Column(modifier = Modifier.weight(1f)) {
                                Text(
                                    text = "#${item.idx} ${item.label}",
                                    style = MaterialTheme.typography.bodyMedium,
                                    fontWeight = FontWeight.Medium
                                )
                                val sub = buildList {
                                    if (item.hemi.isNotEmpty()) add(item.hemi)
                                    add(if (item.cortical) "cortical" else "subcortical")
                                    if (item.owner.isNotEmpty()) add("owner: ${item.owner}")
                                }.joinToString(" · ")
                                Text(
                                    text = sub,
                                    style = MaterialTheme.typography.bodySmall,
                                    color = MaterialTheme.colorScheme.onSurfaceVariant
                                )
                            }
                        }
                    }
                }
            }
        }
    }
}

internal fun compressIndexRanges(indices: List<Int>): String {
    if (indices.isEmpty()) return ""
    val sorted = indices.distinct().sorted()
    val parts = mutableListOf<String>()
    var start = sorted[0]
    var prev = sorted[0]
    for (i in 1 until sorted.size) {
        val cur = sorted[i]
        if (cur == prev + 1) {
            prev = cur
        } else {
            parts.add(if (start == prev) "$start" else "$start-$prev")
            start = cur
            prev = cur
        }
    }
    parts.add(if (start == prev) "$start" else "$start-$prev")
    return parts.joinToString(",")
}

// MARK: - 3. Model Parameter Editor Sheet (`model.configure`, `dyn.*`, `mosaic.add_subnetwork`)

private fun resolveModelName(cell: SessionCellModel): String {
    if (!cell.isClean) {
        cell.params["model"].stringVal()?.takeIf { it.isNotBlank() }?.let { return it }
        cell.params["model_name"].stringVal()?.takeIf { it.isNotBlank() }?.let { return it }
    }
    val dynRange = cell.payload["dynamics_range"] as? JsonObject
    return dynRange?.get("model").stringVal()?.takeIf { it.isNotBlank() }
        ?: cell.payload["model"].stringVal()?.takeIf { it.isNotBlank() }
        ?: cell.params["model"].stringVal()?.takeIf { it.isNotBlank() }
        ?: cell.params["model_name"].stringVal()?.takeIf { it.isNotBlank() }
        ?: "MontbrioPazoRoxin"
}

internal fun modelParamsDictKeyForTool(toolId: String): String =
    if (toolId == "mosaic.add_subnetwork") "model_params" else "params"

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun ModelParamEditorSheet(
    cell: SessionCellModel,
    viewModel: TvbViewModel,
    onDismiss: () -> Unit
) {
    val modelName = remember(cell) { resolveModelName(cell) }
    val dictKey = remember(cell.toolId) { modelParamsDictKeyForTool(cell.toolId) }

    var catalogParams by remember { mutableStateOf<List<ModelCatalogParamItem>>(emptyList()) }
    val editedValues = remember { mutableStateMapOf<String, Double>() }
    val editedTexts = remember { mutableStateMapOf<String, String>() }
    val sliderBounds = remember { mutableStateMapOf<String, Pair<Float, Float>>() }

    LaunchedEffect(cell.id, modelName) {
        val list = viewModel.modelCatalogParams(modelName)
        catalogParams = list

        val dynRange = cell.payload["dynamics_range"] as? JsonObject
        val dynRangeParams = dynRange?.get("params") as? JsonObject
        val payloadParams = cell.payload["params"] as? JsonObject
        val cellDictParams = cell.params[dictKey] as? JsonObject
        val mosaicSummary = cell.payload["mosaic_summary"] as? JsonObject
        val subnets = mosaicSummary?.get("subnets") as? JsonArray
        val reqName = cell.params["name"].stringVal().orEmpty()
        val subnetParams = subnets
            ?.mapNotNull { it as? JsonObject }
            ?.let { arr ->
                arr.firstOrNull { reqName.isNotEmpty() && it["name"].stringVal() == reqName }
                    ?: arr.lastOrNull()
            }
            ?.get("model_params") as? JsonObject

        editedValues.clear()
        editedTexts.clear()
        sliderBounds.clear()
        for (p in list) {
            val cur = cellDictParams?.get(p.name).doubleVal()
                ?: subnetParams?.get(p.name).doubleVal()
                ?: dynRangeParams?.get(p.name).doubleVal()
                ?: payloadParams?.get(p.name).doubleVal()
                ?: p.defaultVal
            editedValues[p.name] = cur
            editedTexts[p.name] = String.format(Locale.US, "%.4g", cur)
            val lo = minOf(p.lo, cur).toFloat()
            val hi = maxOf(p.hi, cur, lo.toDouble() + 1e-4).toFloat()
            sliderBounds[p.name] = lo to hi
        }
    }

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
                Column(modifier = Modifier.weight(1f)) {
                    Text(
                        text = "$modelName Parameters",
                        style = MaterialTheme.typography.titleMedium,
                        fontWeight = FontWeight.SemiBold
                    )
                    Text(
                        text = "Writes overrides to `$dictKey`",
                        style = MaterialTheme.typography.bodySmall,
                        fontFamily = FontFamily.Monospace,
                        color = MaterialTheme.colorScheme.onSurfaceVariant
                    )
                }
                IconButton(
                    enabled = catalogParams.isNotEmpty(),
                    onClick = {
                        for (p in catalogParams) {
                            editedValues[p.name] = p.defaultVal
                            editedTexts[p.name] = String.format(Locale.US, "%.4g", p.defaultVal)
                            sliderBounds[p.name] = p.lo.toFloat() to maxOf(p.hi, p.lo + 1e-4).toFloat()
                        }
                    }
                ) {
                    Icon(Icons.Default.RestartAlt, contentDescription = "Reset All to Defaults")
                }
                Button(
                    enabled = catalogParams.isNotEmpty(),
                    onClick = {
                        val overrides = buildJsonObject {
                            for (p in catalogParams) {
                                val v = editedValues[p.name] ?: p.defaultVal
                                put(p.name, v)
                            }
                        }
                        viewModel.setCellParam(cell.id, dictKey, Json.encodeToString(overrides))
                        onDismiss()
                    }
                ) {
                    Text("Apply")
                }
            }

            if (catalogParams.isEmpty()) {
                Text(
                    "No catalog parameters found for $modelName.",
                    style = MaterialTheme.typography.bodyMedium,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
            } else {
                LazyColumn(
                    modifier = Modifier.heightIn(max = 420.dp),
                    verticalArrangement = Arrangement.spacedBy(10.dp)
                ) {
                    items(catalogParams, key = { it.name }) { p ->
                        val v = editedValues[p.name] ?: p.defaultVal
                        val txt = editedTexts[p.name] ?: String.format(Locale.US, "%.4g", v)
                        val (lo, hi) = sliderBounds[p.name] ?: (p.lo.toFloat() to maxOf(p.hi, p.lo + 1e-4).toFloat())
                        Column(verticalArrangement = Arrangement.spacedBy(2.dp)) {
                            Row(
                                modifier = Modifier.fillMaxWidth(),
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.SpaceBetween
                            ) {
                                Text(
                                    text = "${p.label.ifBlank { p.name }} (${p.name})",
                                    style = MaterialTheme.typography.labelLarge,
                                    fontWeight = FontWeight.Medium,
                                    modifier = Modifier.weight(1f)
                                )
                                OutlinedTextField(
                                    value = txt,
                                    onValueChange = { s ->
                                        editedTexts[p.name] = s
                                        s.toDoubleOrNull()?.takeIf { it.isFinite() }?.let { d ->
                                            editedValues[p.name] = d
                                            if (d < lo || d > hi) {
                                                sliderBounds[p.name] = minOf(lo, d.toFloat()) to maxOf(hi, d.toFloat())
                                            }
                                        }
                                    },
                                    singleLine = true,
                                    keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Decimal),
                                    modifier = Modifier.width(108.dp)
                                )
                            }
                            if (p.doc.isNotBlank()) {
                                Text(
                                    text = p.doc,
                                    style = MaterialTheme.typography.bodySmall,
                                    color = MaterialTheme.colorScheme.onSurfaceVariant
                                )
                            }
                            Slider(
                                value = v.toFloat().coerceIn(lo, hi),
                                onValueChange = { f ->
                                    editedValues[p.name] = f.toDouble()
                                    editedTexts[p.name] = String.format(Locale.US, "%.4g", f.toDouble())
                                },
                                valueRange = lo..hi
                            )
                        }
                    }
                }
            }
        }
    }
}

// MARK: - 4. Fuzzy Parameter Space & Fit Parameter Picker Sheet (`param.space`, `fit.*`)

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun ParamSpacePickerSheet(
    cell: SessionCellModel,
    viewModel: TvbViewModel,
    onDismiss: () -> Unit
) {
    val isFitBayesian = cell.toolId == "fit.bayesian_posterior"
    val isFitSingle = cell.toolId == "fit.run_adjoint" || cell.toolId == "fit.score_sweep"
    val isFitTool = isFitBayesian || isFitSingle
    val isParamSpace = cell.toolId == "param.space"

    var available by remember(cell.id) { mutableStateOf(AvailableParamItem.parse(cell)) }
    var loading by remember(cell.id) { mutableStateOf(true) }
    var activeAxis by remember(cell.id) { mutableIntStateOf(0) }
    var query by remember(cell.id) { mutableStateOf("") }

    LaunchedEffect(cell.id, cell.toolId) {
        loading = true
        available = if (isFitTool) {
            val modelName = resolveModelName(cell)
            val base = mutableListOf(
                AvailableParamItem(
                    key = "coupling_scale",
                    description = "Global projection coupling multiplier",
                    defaultVal = 1.0,
                    lo = 0.1,
                    hi = 3.0
                ),
                AvailableParamItem(
                    key = "cv",
                    description = "Axonal conduction velocity (mm/ms)",
                    defaultVal = 4.0,
                    lo = 1.0,
                    hi = 12.0
                )
            )
            val cat = viewModel.modelCatalogParams(modelName)
            for (mp in cat) {
                val lo = if (mp.hi > mp.lo) mp.lo else mp.defaultVal - 2.0
                val hi = if (mp.hi > mp.lo) mp.hi else mp.defaultVal + 2.0
                base.add(
                    AvailableParamItem(
                        key = "model.${mp.name}",
                        description = mp.doc.ifBlank { mp.label },
                        defaultVal = mp.defaultVal,
                        lo = lo,
                        hi = hi
                    )
                )
            }
            base
        } else {
            val loaded = viewModel.availableSweepParams(cell.id)
            if (loaded.isNotEmpty()) loaded else AvailableParamItem.parse(cell)
        }
        loading = false
    }

    val keyField = when {
        isFitBayesian -> if (activeAxis == 0) "param0_key" else "param1_key"
        isFitSingle -> "param_path"
        else -> "axis${activeAxis}_key"
    }
    val currentKey = remember(cell, keyField) {
        cell.params[keyField].stringVal().orEmpty()
    }
    val currentDist = remember(cell, activeAxis) {
        cell.params["axis${activeAxis}_dist"].stringVal() ?: "Uniform"
    }
    val seedFromDyn = remember(cell) {
        cell.params["seed_from_dyn"].boolVal() ?: true
    }

    val filtered = remember(available, query) {
        val q = query.trim().lowercase(Locale.US)
        if (q.isEmpty()) available
        else available.filter {
            it.key.lowercase(Locale.US).contains(q) || it.description.lowercase(Locale.US).contains(q)
        }
    }

    val title = when {
        isFitBayesian -> "Pick Fit Parameter $activeAxis"
        isFitSingle -> "Pick Fit Parameter"
        else -> "Configure Parameter Space"
    }

    ModalBottomSheet(onDismissRequest = onDismiss) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 16.dp)
                .padding(bottom = 24.dp),
            verticalArrangement = Arrangement.spacedBy(10.dp)
        ) {
            Text(
                text = title,
                style = MaterialTheme.typography.titleMedium,
                fontWeight = FontWeight.SemiBold
            )

            if (isParamSpace || isFitBayesian) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    FilterChip(
                        selected = activeAxis == 0,
                        onClick = { activeAxis = 0 },
                        label = { Text(if (isFitBayesian) "Param 0" else "Axis 0") }
                    )
                    FilterChip(
                        selected = activeAxis == 1,
                        onClick = { activeAxis = 1 },
                        label = { Text(if (isFitBayesian) "Param 1" else "Axis 1") }
                    )
                    if (isParamSpace) {
                        Spacer(Modifier.weight(1f))
                        Text("Bifurcation Seed", style = MaterialTheme.typography.labelSmall)
                        Switch(
                            checked = seedFromDyn,
                            onCheckedChange = { enabled ->
                                viewModel.setCellParam(cell.id, "seed_from_dyn", if (enabled) "true" else "false")
                            }
                        )
                    }
                }
            }

            if (isParamSpace) {
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .horizontalScroll(rememberScrollState()),
                    horizontalArrangement = Arrangement.spacedBy(6.dp)
                ) {
                    for (dist in listOf("Uniform", "LogNormal", "Normal")) {
                        FilterChip(
                            selected = currentDist == dist,
                            onClick = {
                                viewModel.setCellParam(cell.id, "axis${activeAxis}_dist", Json.encodeToString(dist))
                            },
                            label = { Text(dist) }
                        )
                    }
                }
            }

            OutlinedTextField(
                value = query,
                onValueChange = { query = it },
                placeholder = { Text("Search parameter keys (e.g. coupling, cv, eta, tau)…") },
                leadingIcon = { Icon(Icons.Default.Search, contentDescription = null) },
                singleLine = true,
                modifier = Modifier.fillMaxWidth()
            )

            if ((isParamSpace || isFitBayesian) && activeAxis == 1) {
                AssistChip(
                    onClick = {
                        val patch = buildJsonObject {
                            if (isFitBayesian) {
                                put("param1_key", "none")
                            } else {
                                put("axis1_key", "none")
                                put("axis1_lo", 0.0)
                                put("axis1_hi", 0.0)
                            }
                        }
                        viewModel.setCellParams(cell.id, Json.encodeToString(patch))
                        onDismiss()
                    },
                    label = { Text(if (isFitBayesian) "Disable Param 1 (1D Fit)" else "Disable Axis 1 (1D Sweep / Prior)") }
                )
            }

            if (loading) {
                Text(
                    "Loading available parameters…",
                    style = MaterialTheme.typography.bodyMedium,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
            } else if (filtered.isEmpty()) {
                Text(
                    if (isFitTool) "No matching model parameters."
                    else "Run upstream Mosaic cell first to populate sweepable parameters.",
                    style = MaterialTheme.typography.bodyMedium,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
            } else {
                LazyColumn(modifier = Modifier.heightIn(max = 360.dp)) {
                    items(filtered, key = { it.key }) { item ->
                        val isSelected = item.key == currentKey
                        Column(
                            modifier = Modifier
                                .fillMaxWidth()
                                .clickable {
                                    val patch = buildJsonObject {
                                        when {
                                            isFitBayesian -> {
                                                put(keyField, item.key)
                                            }
                                            cell.toolId == "fit.score_sweep" -> {
                                                put("param_path", item.key)
                                                put("p_min", item.lo)
                                                put("p_max", item.hi)
                                            }
                                            cell.toolId == "fit.run_adjoint" -> {
                                                put("param_path", item.key)
                                            }
                                            else -> {
                                                // Reset lo/hi to 0.0 so C++ param.space auto-adopts physiological or bifurcation-seeded bounds.
                                                put("axis${activeAxis}_key", item.key)
                                                put("axis${activeAxis}_lo", 0.0)
                                                put("axis${activeAxis}_hi", 0.0)
                                            }
                                        }
                                    }
                                    viewModel.setCellParams(cell.id, Json.encodeToString(patch))
                                    onDismiss()
                                }
                                .padding(vertical = 8.dp)
                        ) {
                            Text(
                                text = if (isSelected) "✓ ${item.key}" else item.key,
                                style = MaterialTheme.typography.bodyMedium,
                                fontFamily = FontFamily.Monospace,
                                fontWeight = FontWeight.SemiBold,
                                color = if (isSelected) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.onSurface
                            )
                            Text(
                                text = "${item.description}  [${String.format(Locale.US, "%.3g", item.lo)} .. ${String.format(Locale.US, "%.3g", item.hi)}]",
                                style = MaterialTheme.typography.bodySmall,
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

// MARK: - 5. Cross-Session Project Library Sheet

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun ProjectLibrarySheet(
    items: List<ProjectLibraryItem>,
    viewModel: TvbViewModel,
    onDismiss: () -> Unit
) {
    var query by remember { mutableStateOf("") }
    var category by remember { mutableStateOf("All") }
    var renameTarget by remember { mutableStateOf<ProjectLibraryItem?>(null) }
    var renameText by remember { mutableStateOf("") }
    var deleteTarget by remember { mutableStateOf<ProjectLibraryItem?>(null) }

    val categories = listOf("All", "Regimes", "Connectomes", "Mosaics", "TimeSeries", "Analyses", "Sweeps", "Posteriors")

    val filtered = remember(items, query, category) {
        val catFiltered = when (category) {
            "Regimes" -> items.filter { it.type.contains("Regime") || it.type.contains("DynamicsRange") }
            "Connectomes" -> items.filter { it.type.contains("Connectivity") || it.type.contains("Surface") || it.type.contains("RegionMapping") }
            "Mosaics" -> items.filter { it.type.contains("Mosaic") }
            "TimeSeries" -> items.filter { it.type.contains("TimeSeries") }
            "Analyses" -> items.filter {
                it.type.contains("Correlation") || it.type.contains("Fourier") || it.type.contains("Entropy") ||
                    it.type.contains("Coherence") || it.type.contains("Wavelet") || it.type.contains("Principal") ||
                    it.type.contains("Graph") || it.type.contains("Fcd")
            }
            "Sweeps" -> items.filter { it.type.contains("Sweep") || it.type.contains("Pse") }
            "Posteriors" -> items.filter {
                it.type.contains("Posterior") || it.type.contains("Calibration") || it.type.contains("Bank")
            }
            else -> items
        }
        val q = query.trim().lowercase(Locale.US)
        if (q.isEmpty()) catFiltered
        else catFiltered.filter {
            it.displayName.lowercase(Locale.US).contains(q) ||
                it.type.lowercase(Locale.US).contains(q) ||
                it.shortOriginHash.lowercase(Locale.US).contains(q)
        }
    }

    ModalBottomSheet(onDismissRequest = onDismiss) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 16.dp)
                .padding(bottom = 24.dp),
            verticalArrangement = Arrangement.spacedBy(10.dp)
        ) {
            Text(
                text = "Project Data Library (${items.size})",
                style = MaterialTheme.typography.titleMedium,
                fontWeight = FontWeight.SemiBold
            )
            OutlinedTextField(
                value = query,
                onValueChange = { query = it },
                placeholder = { Text("Search datatypes across sessions…") },
                leadingIcon = { Icon(Icons.Default.Search, contentDescription = null) },
                singleLine = true,
                modifier = Modifier.fillMaxWidth()
            )
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .horizontalScroll(rememberScrollState()),
                horizontalArrangement = Arrangement.spacedBy(6.dp)
            ) {
                for (c in categories) {
                    FilterChip(
                        selected = category == c,
                        onClick = { category = c },
                        label = { Text(c) }
                    )
                }
            }

            if (filtered.isEmpty()) {
                Text(
                    "No matching datatypes stored in this project.",
                    style = MaterialTheme.typography.bodyMedium,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
            } else {
                LazyColumn(modifier = Modifier.heightIn(max = 400.dp)) {
                    items(filtered, key = { it.gid }) { item ->
                        val canSpawn = remember(item.type) { viewModel.canSpawnCellFromLibrary(item.type) }
                        Column(
                            modifier = Modifier
                                .fillMaxWidth()
                                .padding(vertical = 8.dp),
                            verticalArrangement = Arrangement.spacedBy(6.dp)
                        ) {
                            Row(
                                modifier = Modifier.fillMaxWidth(),
                                verticalAlignment = Alignment.CenterVertically
                            ) {
                                Box(
                                    modifier = Modifier
                                        .background(
                                            TVBDatatypeMatching.badgeColor(item.type).copy(alpha = 0.18f),
                                            RoundedCornerShape(6.dp)
                                        )
                                        .padding(horizontal = 6.dp, vertical = 3.dp)
                                ) {
                                    Text(
                                        text = TVBDatatypeMatching.shortBadge(item.type),
                                        style = MaterialTheme.typography.labelSmall,
                                        fontWeight = FontWeight.Bold,
                                        color = TVBDatatypeMatching.badgeColor(item.type)
                                    )
                                }
                                Spacer(Modifier.width(10.dp))
                                Column(modifier = Modifier.weight(1f)) {
                                    Text(
                                        text = item.displayName,
                                        style = MaterialTheme.typography.bodyMedium,
                                        fontWeight = FontWeight.Medium,
                                        maxLines = 1,
                                        overflow = TextOverflow.Ellipsis
                                    )
                                    Text(
                                        text = listOfNotNull(
                                            item.shapeSummary.takeIf { it.isNotBlank() },
                                            Formatters.bytes(item.diskSize),
                                            item.shortOriginHash.takeIf { it.isNotBlank() }
                                        ).joinToString(" · "),
                                        style = MaterialTheme.typography.bodySmall,
                                        color = MaterialTheme.colorScheme.onSurfaceVariant
                                    )
                                }
                            }
                            Row(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .horizontalScroll(rememberScrollState()),
                                horizontalArrangement = Arrangement.spacedBy(6.dp)
                            ) {
                                AssistChip(
                                    onClick = {
                                        viewModel.bindLibraryItemToFocusedCell(item.gid, item.type)
                                        onDismiss()
                                    },
                                    leadingIcon = { Icon(Icons.Default.Link, contentDescription = null, modifier = Modifier.size(16.dp)) },
                                    label = { Text("Bind") }
                                )
                                if (canSpawn) {
                                    AssistChip(
                                        onClick = {
                                            viewModel.spawnCellFromLibrary(item.gid, item.type, item.displayName)
                                            onDismiss()
                                        },
                                        leadingIcon = { Icon(Icons.Default.Add, contentDescription = null, modifier = Modifier.size(16.dp)) },
                                        label = { Text("+Cell") }
                                    )
                                }
                                if (item.originSessionId.isNotBlank()) {
                                    AssistChip(
                                        onClick = {
                                            viewModel.jumpToSession(item.originSessionId)
                                            onDismiss()
                                        },
                                        leadingIcon = { Icon(Icons.Default.History, contentDescription = null, modifier = Modifier.size(16.dp)) },
                                        label = { Text(item.shortOriginHash.ifBlank { "#sess" }) }
                                    )
                                }
                                AssistChip(
                                    onClick = {
                                        renameTarget = item
                                        renameText = item.displayName
                                    },
                                    leadingIcon = { Icon(Icons.Default.Edit, contentDescription = null, modifier = Modifier.size(16.dp)) },
                                    label = { Text("Rename") }
                                )
                                AssistChip(
                                    onClick = { deleteTarget = item },
                                    leadingIcon = {
                                        Icon(
                                            Icons.Default.Delete,
                                            contentDescription = null,
                                            tint = MaterialTheme.colorScheme.error,
                                            modifier = Modifier.size(16.dp)
                                        )
                                    },
                                    label = { Text("Delete", color = MaterialTheme.colorScheme.error) }
                                )
                            }
                        }
                        HorizontalDivider()
                    }
                }
            }
        }
    }

    renameTarget?.let { target ->
        AlertDialog(
            onDismissRequest = { renameTarget = null },
            title = { Text("Rename Datatype") },
            text = {
                OutlinedTextField(
                    value = renameText,
                    onValueChange = { renameText = it },
                    singleLine = true,
                    modifier = Modifier.fillMaxWidth()
                )
            },
            confirmButton = {
                TextButton(onClick = {
                    if (renameText.isNotBlank()) {
                        viewModel.renameDatatype(target.gid, renameText)
                    }
                    renameTarget = null
                }) { Text("Save") }
            },
            dismissButton = {
                TextButton(onClick = { renameTarget = null }) { Text("Cancel") }
            }
        )
    }

    deleteTarget?.let { target ->
        AlertDialog(
            onDismissRequest = { deleteTarget = null },
            title = { Text("Delete Datatype?") },
            text = { Text("Permanently remove \"${target.displayName}\" (${target.type}) from this project?") },
            confirmButton = {
                TextButton(onClick = {
                    viewModel.deleteDatatype(target.gid)
                    deleteTarget = null
                }) { Text("Delete", color = MaterialTheme.colorScheme.error) }
            },
            dismissButton = {
                TextButton(onClick = { deleteTarget = null }) { Text("Cancel") }
            }
        )
    }
}
