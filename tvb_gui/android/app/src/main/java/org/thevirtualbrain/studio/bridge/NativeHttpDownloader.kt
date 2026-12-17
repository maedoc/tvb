package org.thevirtualbrain.studio.bridge

import kotlinx.serialization.encodeToString
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.put
import java.io.File
import java.io.FileOutputStream
import java.net.HttpURLConnection
import java.net.SocketTimeoutException
import java.net.URL

object NativeHttpDownloader {
    private const val CONNECT_TIMEOUT_MS = 10_000
    private const val READ_TIMEOUT_MS = 5_000
    private const val MAX_IDLE_TIMEOUTS = 6
    private const val MAX_REDIRECTS = 5
    private const val BUFFER_SIZE = 16 * 1024
    private const val PROGRESS_INTERVAL_MS = 150L

    @JvmStatic
    private external fun nativeIsCancelled(cancelPtr: Long): Boolean

    @JvmStatic
    private external fun nativeReportProgress(progressPtr: Long, downloaded: Long, total: Long)

    @JvmStatic
    fun downloadToFile(
        urlStr: String,
        destPartPath: String,
        cancelPtr: Long,
        progressPtr: Long
    ): String {
        if (!urlStr.startsWith("https://")) {
            return errorJson("Only HTTPS URLs are permitted.")
        }
        var currentUrl = urlStr
        var redirects = 0
        var conn: HttpURLConnection? = null
        try {
            while (true) {
                if (cancelPtr != 0L && nativeIsCancelled(cancelPtr)) {
                    return errorJson("Download cancelled.")
                }
                val parsed = URL(currentUrl)
                if (!parsed.protocol.equals("https", ignoreCase = true)) {
                    return errorJson("Redirected to non-HTTPS protocol.")
                }
                conn = (parsed.openConnection() as HttpURLConnection).apply {
                    instanceFollowRedirects = false
                    connectTimeout = CONNECT_TIMEOUT_MS
                    readTimeout = READ_TIMEOUT_MS
                    requestMethod = "GET"
                    setRequestProperty("User-Agent", "TVBStudioAndroid/1.0")
                }
                val code = conn.responseCode
                if (code in 300..399) {
                    val loc = conn.getHeaderField("Location")
                    conn.disconnect()
                    conn = null
                    if (loc.isNullOrBlank()) {
                        return errorJson("HTTP $code redirect without Location header.")
                    }
                    if (++redirects > MAX_REDIRECTS) {
                        return errorJson("Too many HTTP redirects.")
                    }
                    currentUrl = URL(parsed, loc).toString()
                    continue
                }
                if (code !in 200..299) {
                    return errorJson("HTTP $code")
                }

                val expectedTotal = conn.contentLengthLong.coerceAtLeast(0L)
                val outFile = File(destPartPath)
                outFile.parentFile?.mkdirs()
                var totalBytes = 0L
                var lastReportMs = 0L
                var consecutiveTimeouts = 0
                val buf = ByteArray(BUFFER_SIZE)

                conn.inputStream.use { input ->
                    FileOutputStream(outFile, false).use { output ->
                        while (true) {
                            if (cancelPtr != 0L && nativeIsCancelled(cancelPtr)) {
                                outFile.delete()
                                return errorJson("Download cancelled.")
                            }
                            val n = try {
                                input.read(buf).also { consecutiveTimeouts = 0 }
                            } catch (e: SocketTimeoutException) {
                                if (cancelPtr != 0L && nativeIsCancelled(cancelPtr)) {
                                    outFile.delete()
                                    return errorJson("Download cancelled.")
                                }
                                if (++consecutiveTimeouts >= MAX_IDLE_TIMEOUTS) throw e
                                continue
                            }
                            if (n < 0) break
                            if (n > 0) {
                                output.write(buf, 0, n)
                                totalBytes += n
                                if (progressPtr != 0L) {
                                    val now = System.currentTimeMillis()
                                    if (now - lastReportMs >= PROGRESS_INTERVAL_MS) {
                                        lastReportMs = now
                                        nativeReportProgress(progressPtr, totalBytes, expectedTotal)
                                    }
                                }
                            }
                        }
                        output.flush()
                    }
                }
                if (progressPtr != 0L) {
                    nativeReportProgress(progressPtr, totalBytes, if (expectedTotal > 0L) expectedTotal else totalBytes)
                }
                return Json.encodeToString(
                    buildJsonObject {
                        put("ok", true)
                        put("bytes", totalBytes)
                    }
                )
            }
        } catch (ex: Exception) {
            runCatching { File(destPartPath).delete() }
            return errorJson(ex.message ?: ex.javaClass.simpleName)
        } finally {
            conn?.disconnect()
        }
    }

    private fun errorJson(msg: String): String =
        Json.encodeToString(
            buildJsonObject {
                put("ok", false)
                put("bytes", 0L)
                put("error", msg)
            }
        )
}
