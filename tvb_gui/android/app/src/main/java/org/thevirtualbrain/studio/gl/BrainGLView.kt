package org.thevirtualbrain.studio.gl

import android.annotation.SuppressLint
import android.content.Context
import android.opengl.GLSurfaceView
import android.view.GestureDetector
import android.view.MotionEvent
import android.view.ScaleGestureDetector
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.remember
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.viewinterop.AndroidView
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import androidx.lifecycle.compose.LocalLifecycleOwner
import org.thevirtualbrain.studio.bridge.BrainMeshNativePayload

@SuppressLint("ViewConstructor")
class InteractiveBrainGLSurfaceView(
    context: Context,
    val brainRenderer: BrainRenderer,
    var onPickRay: (FloatArray, FloatArray) -> Unit
) : GLSurfaceView(context) {

    private var lastX = 0f
    private var lastY = 0f
    private var lastMidX = 0f
    private var lastMidY = 0f
    private var wasPinching = false

    private val scaleDetector = ScaleGestureDetector(
        context,
        object : ScaleGestureDetector.SimpleOnScaleGestureListener() {
            override fun onScale(detector: ScaleGestureDetector): Boolean {
                brainRenderer.zoomBy(detector.scaleFactor)
                requestRender()
                return true
            }
        }
    )

    private val tapDetector = GestureDetector(
        context,
        object : GestureDetector.SimpleOnGestureListener() {
            override fun onSingleTapConfirmed(e: MotionEvent): Boolean {
                brainRenderer.computePickRay(e.x, e.y)?.let { (origin, dir) ->
                    onPickRay(origin, dir)
                }
                return true
            }

            override fun onDoubleTap(e: MotionEvent): Boolean {
                brainRenderer.resetCamera()
                requestRender()
                return true
            }
        }
    )

    init {
        setEGLContextClientVersion(3)
        preserveEGLContextOnPause = true
        setRenderer(brainRenderer)
        renderMode = RENDERMODE_WHEN_DIRTY
    }

    @SuppressLint("ClickableViewAccessibility")
    override fun onTouchEvent(event: MotionEvent): Boolean {
        parent?.requestDisallowInterceptTouchEvent(true)
        scaleDetector.onTouchEvent(event)
        tapDetector.onTouchEvent(event)

        when (event.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                lastX = event.x
                lastY = event.y
                wasPinching = false
            }
            MotionEvent.ACTION_POINTER_DOWN -> {
                if (event.pointerCount >= 2) {
                    lastMidX = (event.getX(0) + event.getX(1)) * 0.5f
                    lastMidY = (event.getY(0) + event.getY(1)) * 0.5f
                    wasPinching = true
                }
            }
            MotionEvent.ACTION_MOVE -> {
                if (event.pointerCount >= 2) {
                    val midX = (event.getX(0) + event.getX(1)) * 0.5f
                    val midY = (event.getY(0) + event.getY(1)) * 0.5f
                    if (wasPinching) {
                        brainRenderer.panBy(midX - lastMidX, midY - lastMidY)
                        requestRender()
                    }
                    lastMidX = midX
                    lastMidY = midY
                    wasPinching = true
                } else if (!wasPinching && !scaleDetector.isInProgress) {
                    val dx = event.x - lastX
                    val dy = event.y - lastY
                    brainRenderer.orbitBy(dx, dy)
                    requestRender()
                    lastX = event.x
                    lastY = event.y
                }
            }
            MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                wasPinching = false
                parent?.requestDisallowInterceptTouchEvent(false)
            }
        }
        return true
    }
}

@Composable
fun BrainGLView(
    payload: BrainMeshNativePayload?,
    dynamicVertices: FloatArray?,
    dynamicVersion: Int,
    onPickRay: (FloatArray, FloatArray) -> Unit,
    modifier: Modifier = Modifier
) {
    val context = LocalContext.current
    val darkTheme = isSystemInDarkTheme()
    val lifecycleOwner = LocalLifecycleOwner.current

    val renderer = remember { BrainRenderer(darkMode = darkTheme) }
    val glView = remember {
        InteractiveBrainGLSurfaceView(context, renderer, onPickRay)
    }

    LaunchedEffect(darkTheme) {
        renderer.setDarkMode(darkTheme)
        glView.requestRender()
    }

    LaunchedEffect(payload) {
        if (payload != null) {
            renderer.submitPayload(payload)
            glView.requestRender()
        }
    }

    LaunchedEffect(dynamicVersion) {
        if (dynamicVertices != null && dynamicVersion > 0) {
            renderer.submitDynamicVertices(dynamicVertices)
            glView.requestRender()
        }
    }

    DisposableEffect(lifecycleOwner, glView) {
        val obs = LifecycleEventObserver { _, event ->
            when (event) {
                Lifecycle.Event.ON_RESUME -> glView.onResume()
                Lifecycle.Event.ON_PAUSE -> glView.onPause()
                else -> {}
            }
        }
        lifecycleOwner.lifecycle.addObserver(obs)
        onDispose {
            lifecycleOwner.lifecycle.removeObserver(obs)
            glView.onPause()
        }
    }

    AndroidView(
        factory = { glView },
        update = { view -> view.onPickRay = onPickRay },
        modifier = modifier
    )
}
