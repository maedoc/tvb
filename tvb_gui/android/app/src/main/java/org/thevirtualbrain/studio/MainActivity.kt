package org.thevirtualbrain.studio

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.os.Build
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.activity.viewModels
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.consumeWindowInsets
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.FormatListBulleted
import androidx.compose.material.icons.filled.CheckCircle
import androidx.compose.material.icons.filled.Error
import androidx.compose.material.icons.filled.Layers
import androidx.compose.material.icons.filled.Storage
import androidx.compose.material3.Badge
import androidx.compose.material3.BadgedBox
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.NavigationBar
import androidx.compose.material3.NavigationBarItem
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.saveable.rememberSaveableStateHolder
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.unit.dp
import androidx.core.content.ContextCompat
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import org.thevirtualbrain.studio.model.AppTab
import org.thevirtualbrain.studio.state.TvbViewModel
import org.thevirtualbrain.studio.ui.DataScreen
import org.thevirtualbrain.studio.ui.QueueScreen
import org.thevirtualbrain.studio.ui.SessionFeedScreen
import org.thevirtualbrain.studio.ui.TvbStudioTheme

class MainActivity : ComponentActivity() {
    private val viewModel: TvbViewModel by viewModels()

    private val requestNotifPermission = registerForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { /* User may decline; foreground compute still works silently */ }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        if (savedInstanceState == null) {
            viewModel.applyLaunchIntent(intent)
        }
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU &&
            ContextCompat.checkSelfPermission(this, Manifest.permission.POST_NOTIFICATIONS) !=
            PackageManager.PERMISSION_GRANTED
        ) {
            val prefs = getSharedPreferences("tvb_prefs", MODE_PRIVATE)
            if (!prefs.getBoolean("notif_prompted_once", false)) {
                prefs.edit().putBoolean("notif_prompted_once", true).apply()
                requestNotifPermission.launch(Manifest.permission.POST_NOTIFICATIONS)
            }
        }
        setContent {
            TvbStudioTheme {
                TvbStudioRoot(viewModel = viewModel)
            }
        }
    }

    override fun onStart() {
        super.onStart()
        viewModel.setAppForeground(true)
    }

    override fun onStop() {
        viewModel.setAppForeground(false)
        super.onStop()
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        setIntent(intent)
        viewModel.applyLaunchIntent(intent)
    }
}

@Composable
private fun TvbStudioRoot(viewModel: TvbViewModel) {
    val state by viewModel.uiState.collectAsStateWithLifecycle()
    val tabStateHolder = rememberSaveableStateHolder()

    if (!state.initialized) {
        Surface(modifier = Modifier.fillMaxSize()) {
            Box(modifier = Modifier.fillMaxSize(), contentAlignment = Alignment.Center) {
                Column(
                    horizontalAlignment = Alignment.CenterHorizontally,
                    verticalArrangement = Arrangement.spacedBy(12.dp)
                ) {
                    if (state.initError != null) {
                        Icon(
                            Icons.Default.Error,
                            contentDescription = null,
                            tint = MaterialTheme.colorScheme.error
                        )
                        Text(state.initError!!, color = MaterialTheme.colorScheme.error)
                    } else {
                        CircularProgressIndicator()
                        Text("Initializing TVB C++17 Core…", style = MaterialTheme.typography.bodyMedium)
                    }
                }
            }
        }
        return
    }

    Box(modifier = Modifier.fillMaxSize()) {
        // Outer Scaffold handles bottom NavigationBar only; inner screens handle statusBars via TopAppBar once.
        Scaffold(
            contentWindowInsets = WindowInsets(0, 0, 0, 0),
            bottomBar = {
                NavigationBar {
                    NavigationBarItem(
                        selected = state.selectedTab == AppTab.Session,
                        onClick = { viewModel.selectTab(AppTab.Session) },
                        icon = { Icon(Icons.Default.Layers, contentDescription = "Session") },
                        label = { Text(AppTab.Session.title) }
                    )
                    NavigationBarItem(
                        selected = state.selectedTab == AppTab.Data,
                        onClick = { viewModel.selectTab(AppTab.Data) },
                        icon = { Icon(Icons.Default.Storage, contentDescription = "Data") },
                        label = { Text(AppTab.Data.title) }
                    )
                    NavigationBarItem(
                        selected = state.selectedTab == AppTab.Queue,
                        onClick = { viewModel.selectTab(AppTab.Queue) },
                        icon = {
                            BadgedBox(
                                badge = {
                                    if (state.queue.totalPendingJobs > 0) {
                                        Badge { Text("${state.queue.totalPendingJobs}") }
                                    }
                                }
                            ) {
                                Icon(Icons.AutoMirrored.Filled.FormatListBulleted, contentDescription = "Queue")
                            }
                        },
                        label = { Text(AppTab.Queue.title) }
                    )
                }
            }
        ) { innerPadding ->
            Box(
                modifier = Modifier
                    .fillMaxSize()
                    .padding(innerPadding)
                    .consumeWindowInsets(innerPadding)
            ) {
                tabStateHolder.SaveableStateProvider(state.selectedTab.name) {
                    when (state.selectedTab) {
                        AppTab.Session -> SessionFeedScreen(state = state, viewModel = viewModel)
                        AppTab.Data -> DataScreen(state = state, viewModel = viewModel)
                        AppTab.Queue -> QueueScreen(state = state, viewModel = viewModel)
                    }
                }
            }
        }

        AnimatedVisibility(
            visible = state.toast != null,
            enter = fadeIn(),
            exit = fadeOut(),
            modifier = Modifier
                .align(Alignment.TopCenter)
                .statusBarsPadding()
                .padding(top = 62.dp, start = 16.dp, end = 16.dp)
        ) {
            state.toast?.let { toast ->
                Surface(
                    shape = RoundedCornerShape(999.dp),
                    tonalElevation = 6.dp,
                    shadowElevation = 6.dp
                ) {
                    Row(
                        modifier = Modifier.padding(horizontal = 14.dp, vertical = 10.dp),
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Icon(
                            imageVector = if (toast.isError) Icons.Default.Error else Icons.Default.CheckCircle,
                            contentDescription = null,
                            tint = if (toast.isError) MaterialTheme.colorScheme.error else Color(0xFF10B981)
                        )
                        Spacer(Modifier.width(8.dp))
                        Text(toast.message, style = MaterialTheme.typography.bodySmall)
                    }
                }
            }
        }
    }
}
