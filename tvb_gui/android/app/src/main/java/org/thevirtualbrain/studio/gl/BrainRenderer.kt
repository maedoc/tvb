package org.thevirtualbrain.studio.gl

import android.opengl.GLES30
import android.opengl.GLSurfaceView
import android.opengl.Matrix
import android.util.Log
import org.thevirtualbrain.studio.bridge.BrainMeshNativePayload
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.nio.IntBuffer
import javax.microedition.khronos.egl.EGLConfig
import javax.microedition.khronos.opengles.GL10
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.sin
import kotlin.math.sqrt

class BrainRenderer(
    private var darkMode: Boolean = false
) : GLSurfaceView.Renderer {

    private val lock = Any()

    // Anatomical Z-up camera orbit state (RAS/MNI: +X Right, +Y Anterior, +Z Superior)
    private var centerX = 0f
    private var centerY = 0f
    private var centerZ = 0f
    private var defaultDistance = 260f
    private var hasFramedOnce = false
    private var yaw = 0.65f
    private var pitch = 0.25f
    private var distance = 260f
    private var panX = 0f
    private var panY = 0f
    private var panZ = 0f
    private var viewportW = 1
    private var viewportH = 1

    private val projMatrix = FloatArray(16)
    private val viewMatrix = FloatArray(16)
    private val mvpMatrix = FloatArray(16)
    private val invMvpMatrix = FloatArray(16)
    private val glMvpCopy = FloatArray(16)

    // GL handles
    private var program = 0
    private var uMvpLoc = -1
    private var uLightDirLoc = -1
    private var uViewDirLoc = -1
    private var uTintAlphaLoc = -1

    private var triVbo = 0
    private var triIbo = 0
    private var lineVbo = 0
    private var triIndexCount = 0
    private var lineVertexCount = 0
    private var uploadedTriFloatCount = 0

    // Retained payload state for lossless EGL context recreation
    private var lastPayload: BrainMeshNativePayload? = null
    private var lastDynamicVertices: FloatArray? = null
    private var pendingPayload: BrainMeshNativePayload? = null
    private var pendingDynamicVertices: FloatArray? = null

    fun setDarkMode(dark: Boolean) {
        synchronized(lock) { darkMode = dark }
    }

    fun submitPayload(payload: BrainMeshNativePayload) {
        synchronized(lock) {
            lastPayload = payload
            lastDynamicVertices = null
            pendingPayload = payload
            pendingDynamicVertices = null
            centerX = payload.centerX
            centerY = payload.centerY
            centerZ = payload.centerZ
            defaultDistance = max(60f, payload.boundingRadius * 2.55f)
            if (!hasFramedOnce) {
                hasFramedOnce = true
                distance = defaultDistance
                panX = 0f
                panY = 0f
                panZ = 0f
            }
        }
    }

    fun submitDynamicVertices(vertices: FloatArray) {
        val copy = vertices.copyOf()
        synchronized(lock) {
            lastDynamicVertices = copy
            pendingDynamicVertices = copy
        }
    }

    fun orbitBy(dx: Float, dy: Float) {
        synchronized(lock) {
            yaw -= dx * 0.0085f
            pitch = (pitch + dy * 0.0085f).coerceIn(-1.45f, 1.45f)
        }
    }

    fun zoomBy(scaleFactor: Float) {
        synchronized(lock) {
            if (scaleFactor > 0.01f) {
                distance = (distance / scaleFactor).coerceIn(
                    max(20f, defaultDistance * 0.28f),
                    defaultDistance * 3.5f
                )
            }
        }
    }

    fun panBy(dx: Float, dy: Float) {
        synchronized(lock) {
            val scale = distance * 0.0014f
            // Z-up camera basis: right = (-sin(yaw), cos(yaw), 0), up = (-sin(pitch)*cos(yaw), -sin(pitch)*sin(yaw), cos(pitch))
            val rx = -sin(yaw)
            val ry = cos(yaw)
            val ux = -sin(pitch) * cos(yaw)
            val uy = -sin(pitch) * sin(yaw)
            val uz = cos(pitch)
            panX += (-dx * rx + dy * ux) * scale
            panY += (-dx * ry + dy * uy) * scale
            panZ += (dy * uz) * scale
        }
    }

    fun resetCamera() {
        synchronized(lock) {
            yaw = 0.65f
            pitch = 0.25f
            distance = defaultDistance
            panX = 0f
            panY = 0f
            panZ = 0f
        }
    }

    fun computePickRay(screenX: Float, screenY: Float): Pair<FloatArray, FloatArray>? {
        synchronized(lock) {
            if (viewportW <= 1 || viewportH <= 1) return null
            updateMatricesLocked()
            if (!Matrix.invertM(invMvpMatrix, 0, mvpMatrix, 0)) return null
            val ndcX = (2f * screenX / viewportW) - 1f
            val ndcY = 1f - (2f * screenY / viewportH)

            val nearClip = floatArrayOf(ndcX, ndcY, -1f, 1f)
            val farClip = floatArrayOf(ndcX, ndcY, 1f, 1f)
            val nearWorld = FloatArray(4)
            val farWorld = FloatArray(4)
            Matrix.multiplyMV(nearWorld, 0, invMvpMatrix, 0, nearClip, 0)
            Matrix.multiplyMV(farWorld, 0, invMvpMatrix, 0, farClip, 0)
            if (nearWorld[3] == 0f || farWorld[3] == 0f) return null

            val ox = nearWorld[0] / nearWorld[3]
            val oy = nearWorld[1] / nearWorld[3]
            val oz = nearWorld[2] / nearWorld[3]
            val fx = farWorld[0] / farWorld[3]
            val fy = farWorld[1] / farWorld[3]
            val fz = farWorld[2] / farWorld[3]

            var dx = fx - ox
            var dy = fy - oy
            var dz = fz - oz
            val len = sqrt(dx * dx + dy * dy + dz * dz)
            if (len < 1e-6f) return null
            dx /= len
            dy /= len
            dz /= len
            return floatArrayOf(ox, oy, oz) to floatArrayOf(dx, dy, dz)
        }
    }

    override fun onSurfaceCreated(gl: GL10?, config: EGLConfig?) {
        GLES30.glEnable(GLES30.GL_DEPTH_TEST)
        GLES30.glDepthFunc(GLES30.GL_LESS)
        GLES30.glEnable(GLES30.GL_BLEND)
        GLES30.glBlendFunc(GLES30.GL_SRC_ALPHA, GLES30.GL_ONE_MINUS_SRC_ALPHA)

        program = buildProgram(VERTEX_SHADER, FRAGMENT_SHADER)
        uMvpLoc = GLES30.glGetUniformLocation(program, "uMvp")
        uLightDirLoc = GLES30.glGetUniformLocation(program, "uLightDir")
        uViewDirLoc = GLES30.glGetUniformLocation(program, "uViewDir")
        uTintAlphaLoc = GLES30.glGetUniformLocation(program, "uTintAndAlpha")

        val bufs = IntArray(3)
        GLES30.glGenBuffers(3, bufs, 0)
        triVbo = bufs[0]
        triIbo = bufs[1]
        lineVbo = bufs[2]

        // Reset stale buffer counts & re-arm geometry upload after EGL context loss/recreation.
        triIndexCount = 0
        lineVertexCount = 0
        uploadedTriFloatCount = 0
        synchronized(lock) {
            if (lastPayload != null) {
                pendingPayload = lastPayload
                pendingDynamicVertices = lastDynamicVertices
            }
        }
    }

    override fun onSurfaceChanged(gl: GL10?, width: Int, height: Int) {
        synchronized(lock) {
            viewportW = max(1, width)
            viewportH = max(1, height)
        }
        GLES30.glViewport(0, 0, max(1, width), max(1, height))
    }

    override fun onDrawFrame(gl: GL10?) {
        val payloadToUpload: BrainMeshNativePayload?
        val dynToUpload: FloatArray?
        val isDark: Boolean
        val eyeDir: FloatArray

        synchronized(lock) {
            payloadToUpload = pendingPayload
            pendingPayload = null
            dynToUpload = pendingDynamicVertices
            pendingDynamicVertices = null
            isDark = darkMode
            eyeDir = updateMatricesLocked()
            System.arraycopy(mvpMatrix, 0, glMvpCopy, 0, 16)
        }

        if (payloadToUpload != null) {
            uploadPayloadGl(payloadToUpload)
        }
        if (dynToUpload != null && triVbo != 0 &&
            dynToUpload.isNotEmpty() && dynToUpload.size == uploadedTriFloatCount
        ) {
            val fb = makeFloatBuffer(dynToUpload)
            GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, triVbo)
            GLES30.glBufferSubData(GLES30.GL_ARRAY_BUFFER, 0, dynToUpload.size * 4, fb)
            GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, 0)
        }

        if (isDark) {
            GLES30.glClearColor(0.06f, 0.09f, 0.14f, 1.0f)
        } else {
            GLES30.glClearColor(0.94f, 0.96f, 0.98f, 1.0f)
        }
        GLES30.glClear(GLES30.GL_COLOR_BUFFER_BIT or GLES30.GL_DEPTH_BUFFER_BIT)

        if (program == 0) return
        GLES30.glUseProgram(program)
        GLES30.glUniformMatrix4fv(uMvpLoc, 1, false, glMvpCopy, 0)
        GLES30.glUniform4f(uViewDirLoc, eyeDir[0], eyeDir[1], eyeDir[2], 0f)

        // Camera-relative headlight matching iOS BrainMetalView
        var lx = eyeDir[0] + 0.30f
        var ly = eyeDir[1] + 0.20f
        var lz = eyeDir[2] + 0.60f
        val lLen = max(1e-5f, sqrt(lx * lx + ly * ly + lz * lz))
        lx /= lLen
        ly /= lLen
        lz /= lLen

        val stride = 9 * 4

        if (triIndexCount > 0 && triVbo != 0 && triIbo != 0) {
            GLES30.glUniform4f(uLightDirLoc, lx, ly, lz, 1.0f)
            GLES30.glUniform4f(uTintAlphaLoc, 0.35f, 0.65f, 1.0f, 1.0f)

            GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, triVbo)
            GLES30.glBindBuffer(GLES30.GL_ELEMENT_ARRAY_BUFFER, triIbo)
            enableVertexAttribs(stride)
            GLES30.glDrawElements(GLES30.GL_TRIANGLES, triIndexCount, GLES30.GL_UNSIGNED_INT, 0)
            disableVertexAttribs()
            GLES30.glBindBuffer(GLES30.GL_ELEMENT_ARRAY_BUFFER, 0)
            GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, 0)
        }

        if (lineVertexCount > 0 && lineVbo != 0) {
            GLES30.glUniform4f(uLightDirLoc, lx, ly, lz, 0.0f)
            GLES30.glUniform4f(uTintAlphaLoc, 0f, 0f, 0f, 0.82f)
            GLES30.glLineWidth(2.0f)

            GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, lineVbo)
            enableVertexAttribs(stride)
            GLES30.glDrawArrays(GLES30.GL_LINES, 0, lineVertexCount)
            disableVertexAttribs()
            GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, 0)
        }
    }

    private fun enableVertexAttribs(stride: Int) {
        GLES30.glEnableVertexAttribArray(0)
        GLES30.glVertexAttribPointer(0, 3, GLES30.GL_FLOAT, false, stride, 0)
        GLES30.glEnableVertexAttribArray(1)
        GLES30.glVertexAttribPointer(1, 3, GLES30.GL_FLOAT, false, stride, 3 * 4)
        GLES30.glEnableVertexAttribArray(2)
        GLES30.glVertexAttribPointer(2, 3, GLES30.GL_FLOAT, false, stride, 6 * 4)
    }

    private fun disableVertexAttribs() {
        GLES30.glDisableVertexAttribArray(0)
        GLES30.glDisableVertexAttribArray(1)
        GLES30.glDisableVertexAttribArray(2)
    }

    private fun uploadPayloadGl(p: BrainMeshNativePayload) {
        if (p.triVertices.isNotEmpty() && p.triIndices.isNotEmpty()) {
            val vb = makeFloatBuffer(p.triVertices)
            GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, triVbo)
            GLES30.glBufferData(GLES30.GL_ARRAY_BUFFER, p.triVertices.size * 4, vb, GLES30.GL_DYNAMIC_DRAW)
            GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, 0)

            val ib = makeIntBuffer(p.triIndices)
            GLES30.glBindBuffer(GLES30.GL_ELEMENT_ARRAY_BUFFER, triIbo)
            GLES30.glBufferData(GLES30.GL_ELEMENT_ARRAY_BUFFER, p.triIndices.size * 4, ib, GLES30.GL_STATIC_DRAW)
            GLES30.glBindBuffer(GLES30.GL_ELEMENT_ARRAY_BUFFER, 0)

            triIndexCount = p.triIndices.size
            uploadedTriFloatCount = p.triVertices.size
        } else {
            if (triVbo != 0) {
                GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, triVbo)
                GLES30.glBufferData(GLES30.GL_ARRAY_BUFFER, 0, null, GLES30.GL_DYNAMIC_DRAW)
                GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, 0)
            }
            if (triIbo != 0) {
                GLES30.glBindBuffer(GLES30.GL_ELEMENT_ARRAY_BUFFER, triIbo)
                GLES30.glBufferData(GLES30.GL_ELEMENT_ARRAY_BUFFER, 0, null, GLES30.GL_STATIC_DRAW)
                GLES30.glBindBuffer(GLES30.GL_ELEMENT_ARRAY_BUFFER, 0)
            }
            triIndexCount = 0
            uploadedTriFloatCount = 0
        }

        if (p.lineVertices.isNotEmpty()) {
            val lb = makeFloatBuffer(p.lineVertices)
            GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, lineVbo)
            GLES30.glBufferData(GLES30.GL_ARRAY_BUFFER, p.lineVertices.size * 4, lb, GLES30.GL_STATIC_DRAW)
            GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, 0)
            lineVertexCount = p.lineVertices.size / 9
        } else {
            if (lineVbo != 0) {
                GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, lineVbo)
                GLES30.glBufferData(GLES30.GL_ARRAY_BUFFER, 0, null, GLES30.GL_STATIC_DRAW)
                GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, 0)
            }
            lineVertexCount = 0
        }
    }

    private fun updateMatricesLocked(): FloatArray {
        val aspect = viewportW.toFloat() / max(1, viewportH).toFloat()
        Matrix.perspectiveM(projMatrix, 0, 42f, aspect, 1f, max(2000f, defaultDistance * 12f))

        val tx = centerX + panX
        val ty = centerY + panY
        val tz = centerZ + panZ

        // Z-up spherical orbit matching tvb_gui/src/viz/gl_viewport.cpp and BrainMetalView.swift
        val cp = cos(pitch)
        val eyeX = tx + distance * cp * cos(yaw)
        val eyeY = ty + distance * cp * sin(yaw)
        val eyeZ = tz + distance * sin(pitch)

        Matrix.setLookAtM(viewMatrix, 0, eyeX, eyeY, eyeZ, tx, ty, tz, 0f, 0f, 1f)
        Matrix.multiplyMM(mvpMatrix, 0, projMatrix, 0, viewMatrix, 0)

        val vx = eyeX - tx
        val vy = eyeY - ty
        val vz = eyeZ - tz
        val len = max(1e-6f, sqrt(vx * vx + vy * vy + vz * vz))
        return floatArrayOf(vx / len, vy / len, vz / len)
    }

    private fun makeFloatBuffer(data: FloatArray): FloatBuffer =
        ByteBuffer.allocateDirect(data.size * 4)
            .order(ByteOrder.nativeOrder())
            .asFloatBuffer()
            .apply {
                put(data)
                position(0)
            }

    private fun makeIntBuffer(data: IntArray): IntBuffer =
        ByteBuffer.allocateDirect(data.size * 4)
            .order(ByteOrder.nativeOrder())
            .asIntBuffer()
            .apply {
                put(data)
                position(0)
            }

    private fun compileShader(type: Int, src: String): Int {
        val shader = GLES30.glCreateShader(type)
        GLES30.glShaderSource(shader, src)
        GLES30.glCompileShader(shader)
        val status = IntArray(1)
        GLES30.glGetShaderiv(shader, GLES30.GL_COMPILE_STATUS, status, 0)
        if (status[0] == 0) {
            Log.e("BrainRenderer", "Shader compile error: ${GLES30.glGetShaderInfoLog(shader)}")
            GLES30.glDeleteShader(shader)
            return 0
        }
        return shader
    }

    private fun buildProgram(vsSrc: String, fsSrc: String): Int {
        val vs = compileShader(GLES30.GL_VERTEX_SHADER, vsSrc)
        val fs = compileShader(GLES30.GL_FRAGMENT_SHADER, fsSrc)
        if (vs == 0 || fs == 0) {
            if (vs != 0) GLES30.glDeleteShader(vs)
            if (fs != 0) GLES30.glDeleteShader(fs)
            return 0
        }
        val prog = GLES30.glCreateProgram()
        GLES30.glAttachShader(prog, vs)
        GLES30.glAttachShader(prog, fs)
        GLES30.glLinkProgram(prog)
        val status = IntArray(1)
        GLES30.glGetProgramiv(prog, GLES30.GL_LINK_STATUS, status, 0)
        GLES30.glDeleteShader(vs)
        GLES30.glDeleteShader(fs)
        if (status[0] == 0) {
            Log.e("BrainRenderer", "Program link error: ${GLES30.glGetProgramInfoLog(prog)}")
            GLES30.glDeleteProgram(prog)
            return 0
        }
        return prog
    }

    companion object {
        private const val VERTEX_SHADER = """#version 300 es
layout(location = 0) in vec3 aPosition;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec3 aColor;

uniform mat4 uMvp;

out vec3 vNormal;
out vec3 vColor;

void main() {
    gl_Position = uMvp * vec4(aPosition, 1.0);
    vNormal = aNormal;
    vColor = aColor;
}
"""

        private const val FRAGMENT_SHADER = """#version 300 es
precision mediump float;

in vec3 vNormal;
in vec3 vColor;

uniform vec4 uLightDir;      // xyz = light dir, w = lit flag (1 = lit, 0 = unlit)
uniform vec4 uViewDir;       // xyz = eye dir
uniform vec4 uTintAndAlpha;  // rgb = rim tint, a = alpha

out vec4 fragColor;

void main() {
    if (uLightDir.w < 0.5) {
        fragColor = vec4(vColor, uTintAndAlpha.a);
        return;
    }
    float nLen = length(vNormal);
    vec3 n = (nLen > 1e-5) ? (vNormal / nLen) : vec3(0.0, 0.0, 1.0);
    vec3 l = normalize(uLightDir.xyz);
    vec3 v = normalize(uViewDir.xyz);

    float ndl = abs(dot(n, l));
    vec3 lv = l + v;
    float lvLen = length(lv);
    vec3 h = (lvLen > 1e-5) ? (lv / lvLen) : v;
    float spec = pow(max(abs(dot(n, h)), 0.0), 28.0) * 0.16;
    float rim = pow(1.0 - max(abs(dot(n, v)), 0.0), 2.4) * 0.22;

    vec3 lit = vColor * (0.34 + 0.68 * ndl) + vec3(spec) + uTintAndAlpha.rgb * rim;
    fragColor = vec4(clamp(lit, 0.0, 1.0), uTintAndAlpha.a);
}
"""
    }
}
