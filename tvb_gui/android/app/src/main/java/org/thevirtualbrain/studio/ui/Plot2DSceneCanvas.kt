package org.thevirtualbrain.studio.ui

import android.graphics.Bitmap
import android.graphics.Paint
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.systemBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Close
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.FilterQuality
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.PathEffect
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.drawscope.clipRect
import androidx.compose.ui.graphics.nativeCanvas
import androidx.compose.ui.graphics.toArgb
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.window.Dialog
import androidx.compose.ui.window.DialogProperties
import org.thevirtualbrain.studio.model.Formatters
import org.thevirtualbrain.studio.model.Plot2DScene
import org.thevirtualbrain.studio.model.PlotHeatmap
import java.util.Locale
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.roundToInt
import kotlin.math.sin

private fun fmtTick(v: Double): String {
    if (!v.isFinite() || abs(v) < 1e-10) return "0"
    return if (abs(v) >= 1000.0 || abs(v) < 0.01) {
        String.format(Locale.US, "%.1e", v)
    } else {
        String.format(Locale.US, "%.3g", v)
    }
}

private fun safeSpan(minV: Double, maxV: Double): Double {
    val diff = maxV - minV
    return if (diff.isFinite() && diff > 1e-9) diff else 1.0
}

private fun heatmapColor(t01: Double, diverging: Boolean): Color {
    val t = t01.coerceIn(0.0, 1.0)
    return if (diverging) {
        if (t < 0.5) {
            val k = (t * 2.0).toFloat()
            Color(0.14f + 0.80f * k, 0.34f + 0.60f * k, 0.86f + 0.08f * k)
        } else {
            val k = ((t - 0.5) * 2.0).toFloat()
            Color(0.94f - 0.08f * k, 0.94f - 0.76f * k, 0.94f - 0.74f * k)
        }
    } else {
        Formatters.colormapRGB(t)
    }
}

private fun rasterizeHeatmap(hm: PlotHeatmap): ImageBitmap? {
    if (hm.rows <= 0 || hm.cols <= 0) return null
    val totalLong = hm.rows.toLong() * hm.cols.toLong()
    if (totalLong > Int.MAX_VALUE || hm.values.size.toLong() < totalLong) return null
    val span = safeSpan(hm.vmin, hm.vmax)
    val pixels = IntArray(totalLong.toInt())
    for (r in 0 until hm.rows) {
        val rowOff = r * hm.cols
        for (c in 0 until hm.cols) {
            val v = hm.values[rowOff + c]
            val t = if (v.isFinite()) (v - hm.vmin) / span else 0.0
            pixels[rowOff + c] = heatmapColor(t, hm.diverging).toArgb()
        }
    }
    return Bitmap.createBitmap(pixels, hm.cols, hm.rows, Bitmap.Config.ARGB_8888).asImageBitmap()
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
fun Plot2DSceneCanvas(
    scene: Plot2DScene,
    modifier: Modifier = Modifier,
    showLegend: Boolean = true,
    showTitle: Boolean = false,
    onExpand: (() -> Unit)? = null,
    onTapCoordinate: ((Double, Double) -> Unit)? = null
) {
    val onSurface = MaterialTheme.colorScheme.onSurface
    val onSurfaceVariant = MaterialTheme.colorScheme.onSurfaceVariant
    val density = LocalDensity.current
    val dScale = density.density

    val namedPolylines = remember(scene) {
        val seen = LinkedHashSet<String>()
        buildList {
            for (pl in scene.polylines) {
                val lbl = pl.label.trim()
                if (lbl.isNotEmpty() && seen.add(lbl)) {
                    add(Triple(lbl, Formatters.colorFromRgba(pl.colorRgba), pl.dashed))
                    if (size >= 6) break
                }
            }
        }
    }

    val heatmapBitmap = remember(scene.hasHeatmap, scene.heatmap) {
        if (scene.hasHeatmap && scene.heatmap != null) rasterizeHeatmap(scene.heatmap) else null
    }

    val labelPaint = remember(onSurfaceVariant, density) {
        Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = onSurfaceVariant.toArgb()
            textSize = with(density) { 9.5.sp.toPx() }
        }
    }

    val xMinSafe = if (scene.xMin.isFinite()) scene.xMin else 0.0
    val yMinSafe = if (scene.yMin.isFinite()) scene.yMin else 0.0
    val xSpan = safeSpan(xMinSafe, if (scene.xMax.isFinite()) scene.xMax else xMinSafe + 1.0)
    val ySpan = safeSpan(yMinSafe, if (scene.yMax.isFinite()) scene.yMax else yMinSafe + 1.0)

    Column(
        modifier = modifier
            .clip(RoundedCornerShape(10.dp))
            .background(MaterialTheme.colorScheme.surfaceVariant.copy(alpha = 0.45f))
            .let { m -> if (onExpand != null && onTapCoordinate == null) m.clickable { onExpand() } else m }
            .padding(vertical = 6.dp)
    ) {
        if (showTitle && scene.title.isNotBlank()) {
            Text(
                text = scene.title,
                style = MaterialTheme.typography.labelMedium,
                fontWeight = FontWeight.SemiBold,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis,
                modifier = Modifier.padding(horizontal = 10.dp, vertical = 2.dp)
            )
        }

        val fm = labelPaint.fontMetrics
        val textH = (fm.descent - fm.ascent).coerceAtLeast(with(density) { 11.dp.toPx() })
        val hasYLabel = scene.yLabel.isNotBlank()
        val hasXLabel = scene.xLabel.isNotBlank()
        val leftPadPx = with(density) { (if (hasYLabel) 56.dp else 46.dp).toPx() }
        val rightPadPx = with(density) { 12.dp.toPx() }
        val topPadPx = with(density) { 8.dp.toPx() }
        val bottomPadPx = (textH * (if (hasXLabel) 2.2f else 1.3f)) + with(density) { 6.dp.toPx() }

        Canvas(
            modifier = Modifier
                .fillMaxWidth()
                .weight(1f)
                .let { mod ->
                    if (onTapCoordinate != null) {
                        mod.pointerInput(scene) {
                            detectTapGestures { pt ->
                                val w = (size.width - leftPadPx - rightPadPx).coerceAtLeast(1f)
                                val h = (size.height - topPadPx - bottomPadPx).coerceAtLeast(1f)
                                if (pt.x in leftPadPx..(leftPadPx + w) && pt.y in topPadPx..(topPadPx + h)) {
                                    val xn = ((pt.x - leftPadPx) / w).toDouble()
                                    val yn = (1.0 - (pt.y - topPadPx) / h).toDouble()
                                    onTapCoordinate(xMinSafe + xn * xSpan, yMinSafe + yn * ySpan)
                                }
                            }
                        }
                    } else {
                        mod
                    }
                }
        ) {
            val plotW = (size.width - leftPadPx - rightPadPx).coerceAtLeast(1f)
            val plotH = (size.height - topPadPx - bottomPadPx).coerceAtLeast(1f)

            fun toScreenX(x: Double): Float = leftPadPx + (((x - xMinSafe) / xSpan).toFloat() * plotW)
            fun toScreenY(y: Double): Float = topPadPx + ((1.0 - (y - yMinSafe) / ySpan).toFloat() * plotH)

            drawRect(
                color = onSurface.copy(alpha = 0.03f),
                topLeft = Offset(leftPadPx, topPadPx),
                size = Size(plotW, plotH)
            )

            val gridColor = onSurfaceVariant.copy(alpha = 0.14f)
            for (frac in floatArrayOf(0.25f, 0.5f, 0.75f)) {
                val gx = leftPadPx + frac * plotW
                drawLine(gridColor, Offset(gx, topPadPx), Offset(gx, topPadPx + plotH), strokeWidth = 0.75f * dScale)
                val gy = topPadPx + frac * plotH
                drawLine(gridColor, Offset(leftPadPx, gy), Offset(leftPadPx + plotW, gy), strokeWidth = 0.75f * dScale)
            }

            clipRect(leftPadPx, topPadPx, leftPadPx + plotW, topPadPx + plotH) {
                // 0. Cached Heatmap ImageBitmap (fast 60fps scroll)
                if (heatmapBitmap != null) {
                    drawImage(
                        image = heatmapBitmap,
                        dstOffset = IntOffset(leftPadPx.roundToInt(), topPadPx.roundToInt()),
                        dstSize = IntSize(plotW.roundToInt().coerceAtLeast(1), plotH.roundToInt().coerceAtLeast(1)),
                        filterQuality = FilterQuality.None
                    )
                }

                // 1. Vector field arrows
                if (scene.arrows.isNotEmpty()) {
                    val arrowColor = onSurfaceVariant.copy(alpha = 0.44f)
                    val maxLenPx = (minOf(plotW, plotH) / 20f).coerceIn(5f * dScale, 13f * dScale)
                    val head = 2.6f * dScale
                    val strokeW = 0.9f * dScale
                    for (ar in scene.arrows) {
                        if (!ar.x.isFinite() || !ar.y.isFinite() || !ar.dx.isFinite() || !ar.dy.isFinite()) continue
                        val sx = toScreenX(ar.x)
                        val sy = toScreenY(ar.y)
                        val vx = (ar.dx / xSpan * plotW).toFloat()
                        val vy = (-ar.dy / ySpan * plotH).toFloat()
                        val mag = hypot(vx, vy)
                        if (mag < 1e-6f) continue
                        val scale = maxLenPx / mag
                        val ex = sx + vx * scale
                        val ey = sy + vy * scale
                        drawLine(arrowColor, Offset(sx, sy), Offset(ex, ey), strokeWidth = strokeW)
                        val ang = atan2((ey - sy).toDouble(), (ex - sx).toDouble())
                        drawLine(
                            arrowColor,
                            Offset(ex, ey),
                            Offset(ex - (head * cos(ang - 0.55)).toFloat(), ey - (head * sin(ang - 0.55)).toFloat()),
                            strokeWidth = strokeW
                        )
                        drawLine(
                            arrowColor,
                            Offset(ex, ey),
                            Offset(ex - (head * cos(ang + 0.55)).toFloat(), ey - (head * sin(ang + 0.55)).toFloat()),
                            strokeWidth = strokeW
                        )
                    }
                }

                // 2. Polylines
                val dashEffect = PathEffect.dashPathEffect(floatArrayOf(5f * dScale, 3.5f * dScale), 0f)
                for (pl in scene.polylines) {
                    val n = minOf(pl.xs.size, pl.ys.size)
                    if (n < 2) continue
                    val path = Path()
                    var started = false
                    for (i in 0 until n) {
                        val xv = pl.xs[i]
                        val yv = pl.ys[i]
                        if (!xv.isFinite() || !yv.isFinite()) {
                            started = false
                            continue
                        }
                        val sx = toScreenX(xv)
                        val sy = toScreenY(yv)
                        if (!started) {
                            path.moveTo(sx, sy)
                            started = true
                        } else {
                            path.lineTo(sx, sy)
                        }
                    }
                    drawPath(
                        path = path,
                        color = Formatters.colorFromRgba(pl.colorRgba),
                        style = Stroke(
                            width = (pl.width.toFloat().coerceIn(1.0f, 4.0f) * 0.85f) * dScale,
                            pathEffect = if (pl.dashed) dashEffect else null
                        )
                    )
                }

                // 3. Markers (matching all tvb::workbench::PlotMarker shapes)
                for (mk in scene.markers) {
                    if (!mk.x.isFinite() || !mk.y.isFinite()) continue
                    val sx = toScreenX(mk.x)
                    val sy = toScreenY(mk.y)
                    val col = Formatters.colorFromRgba(mk.colorRgba)
                    val r = (mk.size.toFloat().coerceIn(3.5f, 8.0f) * 0.65f) * dScale
                    val sw = 1.4f * dScale
                    when (mk.shape.lowercase(Locale.US)) {
                        "square" -> drawRect(col, Offset(sx - r, sy - r), Size(2 * r, 2 * r))
                        "diamond" -> {
                            val dp = Path().apply {
                                moveTo(sx, sy - r)
                                lineTo(sx + r, sy)
                                lineTo(sx, sy + r)
                                lineTo(sx - r, sy)
                                close()
                            }
                            drawPath(dp, col)
                        }
                        "triangle" -> {
                            val tp = Path().apply {
                                moveTo(sx, sy - r)
                                lineTo(sx + r, sy + r * 0.85f)
                                lineTo(sx - r, sy + r * 0.85f)
                                close()
                            }
                            drawPath(tp, col)
                        }
                        "cross", "x" -> {
                            drawLine(col, Offset(sx - r, sy - r), Offset(sx + r, sy + r), strokeWidth = sw)
                            drawLine(col, Offset(sx - r, sy + r), Offset(sx + r, sy - r), strokeWidth = sw)
                        }
                        "circle_open", "hollow_circle" -> {
                            drawCircle(col, r, Offset(sx, sy), style = Stroke(width = sw))
                        }
                        else -> {
                            drawCircle(col, r, Offset(sx, sy))
                            drawCircle(Color.White.copy(alpha = 0.85f), r, Offset(sx, sy), style = Stroke(width = 0.8f * dScale))
                        }
                    }
                }
            }

            // Border
            drawRect(
                color = onSurfaceVariant.copy(alpha = 0.3f),
                topLeft = Offset(leftPadPx, topPadPx),
                size = Size(plotW, plotH),
                style = Stroke(width = 0.9f * dScale)
            )

            // Properly DPI-scaled axis ticks & labels using fontMetrics
            val nc = drawContext.canvas.nativeCanvas
            val gap = 4f * dScale
            labelPaint.textAlign = Paint.Align.RIGHT
            nc.drawText(fmtTick(yMinSafe + ySpan), leftPadPx - gap, topPadPx - fm.ascent, labelPaint)
            nc.drawText(fmtTick(yMinSafe), leftPadPx - gap, topPadPx + plotH - fm.descent, labelPaint)

            val xTickBase = topPadPx + plotH - fm.ascent + (2f * dScale)
            labelPaint.textAlign = Paint.Align.LEFT
            nc.drawText(fmtTick(xMinSafe), leftPadPx, xTickBase, labelPaint)
            labelPaint.textAlign = Paint.Align.RIGHT
            nc.drawText(fmtTick(xMinSafe + xSpan), leftPadPx + plotW, xTickBase, labelPaint)

            if (hasXLabel) {
                labelPaint.textAlign = Paint.Align.CENTER
                nc.drawText(scene.xLabel, leftPadPx + plotW * 0.5f, xTickBase + textH, labelPaint)
            }
            if (hasYLabel) {
                nc.save()
                nc.rotate(-90f, textH * 0.9f, topPadPx + plotH * 0.5f)
                labelPaint.textAlign = Paint.Align.CENTER
                nc.drawText(scene.yLabel, textH * 0.9f, topPadPx + plotH * 0.5f, labelPaint)
                nc.restore()
            }
        }

        // Heatmap vmin..vmax colorbar legend
        if (scene.hasHeatmap && scene.heatmap != null) {
            val hm = scene.heatmap
            val stops = remember(hm.diverging) {
                (0..6).map { i -> heatmapColor(i / 6.0, hm.diverging) }
            }
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = 10.dp, vertical = 2.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(6.dp)
            ) {
                Text(
                    fmtTick(hm.vmin),
                    style = MaterialTheme.typography.labelSmall,
                    fontFamily = FontFamily.Monospace,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
                Box(
                    modifier = Modifier
                        .weight(1f)
                        .height(8.dp)
                        .clip(RoundedCornerShape(4.dp))
                        .background(Brush.horizontalGradient(stops))
                )
                Text(
                    fmtTick(hm.vmax),
                    style = MaterialTheme.typography.labelSmall,
                    fontFamily = FontFamily.Monospace,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
            }
        }

        if (showLegend && namedPolylines.isNotEmpty()) {
            FlowRow(
                horizontalArrangement = Arrangement.spacedBy(10.dp),
                verticalArrangement = Arrangement.spacedBy(4.dp),
                modifier = Modifier.padding(horizontal = 10.dp, vertical = 2.dp)
            ) {
                for ((label, color, dashed) in namedPolylines) {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        Box(
                            modifier = Modifier
                                .width(12.dp)
                                .height(if (dashed) 2.dp else 3.dp)
                                .background(color, RoundedCornerShape(2.dp))
                        )
                        Spacer(Modifier.width(4.dp))
                        Text(
                            text = label,
                            style = MaterialTheme.typography.labelSmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                            maxLines = 1
                        )
                    }
                }
            }
        }
    }
}

@Composable
fun FullScreenPlotDialog(
    scene: Plot2DScene,
    onDismiss: () -> Unit
) {
    Dialog(
        onDismissRequest = onDismiss,
        properties = DialogProperties(
            usePlatformDefaultWidth = false,
            decorFitsSystemWindows = false
        )
    ) {
        Surface(
            modifier = Modifier
                .fillMaxSize()
                .systemBarsPadding()
                .padding(12.dp),
            shape = RoundedCornerShape(16.dp),
            tonalElevation = 4.dp
        ) {
            Column(
                modifier = Modifier
                    .fillMaxSize()
                    .padding(12.dp)
            ) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Text(
                        text = scene.title.ifBlank { "Plot Viewer" },
                        style = MaterialTheme.typography.titleMedium,
                        fontWeight = FontWeight.SemiBold,
                        modifier = Modifier.weight(1f),
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis
                    )
                    IconButton(onClick = onDismiss) {
                        Icon(Icons.Default.Close, contentDescription = "Close")
                    }
                }

                Plot2DSceneCanvas(
                    scene = scene,
                    showLegend = true,
                    showTitle = false,
                    modifier = Modifier
                        .fillMaxWidth()
                        .weight(1f)
                )

                if (scene.markers.isNotEmpty()) {
                    Spacer(Modifier.height(8.dp))
                    Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                        for (mk in scene.markers.take(6)) {
                            Row(verticalAlignment = Alignment.CenterVertically) {
                                Box(
                                    modifier = Modifier
                                        .size(8.dp)
                                        .background(Formatters.colorFromRgba(mk.colorRgba), CircleShape)
                                )
                                Spacer(Modifier.width(6.dp))
                                Text(
                                    text = buildString {
                                        append(mk.label.ifBlank { mk.tag })
                                        if (mk.detail.isNotBlank()) append(" — ${mk.detail}")
                                    },
                                    style = MaterialTheme.typography.bodySmall,
                                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                                    maxLines = 2,
                                    overflow = TextOverflow.Ellipsis
                                )
                            }
                        }
                    }
                }
            }
        }
    }
}
