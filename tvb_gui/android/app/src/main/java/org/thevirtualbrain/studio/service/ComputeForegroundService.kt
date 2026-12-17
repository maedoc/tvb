package org.thevirtualbrain.studio.service

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.Build
import android.os.IBinder
import android.os.PowerManager
import org.thevirtualbrain.studio.MainActivity
import org.thevirtualbrain.studio.R

class ComputeForegroundService : Service() {
    companion object {
        const val CHANNEL_ID = "tvb_compute_channel"
        const val NOTIF_ID = 1001
        const val EXTRA_STATUS = "extra_status"
        const val ACTION_STOP = "org.thevirtualbrain.studio.action.STOP_COMPUTE_FGS"
        private const val WAKELOCK_TIMEOUT_MS = 6L * 60L * 60L * 1000L

        @Volatile
        var onTimeoutListener: (() -> Unit)? = null

        fun createNotificationChannel(context: Context) {
            val nm = context.getSystemService(NotificationManager::class.java) ?: return
            if (nm.getNotificationChannel(CHANNEL_ID) != null) return
            val channel = NotificationChannel(
                CHANNEL_ID,
                "TVB Compute Queue",
                NotificationManager.IMPORTANCE_LOW
            ).apply {
                description = "Keeps long-running TVB simulations and sweeps active"
            }
            nm.createNotificationChannel(channel)
        }

        fun updateNotification(context: Context, status: String) {
            val nm = context.getSystemService(NotificationManager::class.java) ?: return
            nm.notify(NOTIF_ID, buildNotification(context, status))
        }

        fun buildNotification(context: Context, status: String): Notification {
            createNotificationChannel(context)
            val launchIntent = Intent(context, MainActivity::class.java).apply {
                flags = Intent.FLAG_ACTIVITY_SINGLE_TOP
            }
            val pi = PendingIntent.getActivity(
                context, 0, launchIntent,
                PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT
            )
            return Notification.Builder(context, CHANNEL_ID)
                .setContentTitle("TVB Studio")
                .setContentText(status.ifBlank { "Running TVB computation…" })
                .setSmallIcon(R.drawable.ic_stat_tvb)
                .setContentIntent(pi)
                .setOngoing(true)
                .build()
        }
    }

    private var wakeLock: PowerManager.WakeLock? = null

    private fun acquireWakeLock() {
        val wl = wakeLock ?: run {
            val pm = getSystemService(Context.POWER_SERVICE) as? PowerManager ?: return
            pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "TVBStudio::ComputeWakeLock").apply {
                setReferenceCounted(false)
            }.also { wakeLock = it }
        }
        if (!wl.isHeld) {
            runCatching { wl.acquire(WAKELOCK_TIMEOUT_MS) }
        }
    }

    private fun releaseWakeLock() {
        val wl = wakeLock ?: return
        runCatching {
            if (wl.isHeld) wl.release()
        }
    }

    override fun onCreate() {
        super.onCreate()
        createNotificationChannel(this)
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        val status = intent?.getStringExtra(EXTRA_STATUS).orEmpty()
        val notif = buildNotification(this, status)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            startForeground(NOTIF_ID, notif, ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC)
        } else {
            startForeground(NOTIF_ID, notif)
        }
        if (intent?.action == ACTION_STOP) {
            try {
                stopForeground(STOP_FOREGROUND_REMOVE)
                stopSelf(startId)
            } finally {
                releaseWakeLock()
            }
        } else {
            acquireWakeLock()
        }
        return START_NOT_STICKY
    }

    override fun onTimeout(startId: Int, fgsType: Int) {
        try {
            onTimeoutListener?.invoke()
            stopForeground(STOP_FOREGROUND_REMOVE)
            stopSelf(startId)
        } finally {
            releaseWakeLock()
        }
    }

    override fun onDestroy() {
        try {
            super.onDestroy()
        } finally {
            releaseWakeLock()
        }
    }

    override fun onBind(intent: Intent?): IBinder? = null
}
