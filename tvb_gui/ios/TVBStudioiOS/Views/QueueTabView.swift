//
//  QueueTabView.swift
//  TVBStudioiOS
//

import SwiftUI

struct QueueTabView: View {
    @Environment(TVBStore.self) private var store

    @State private var showStopAllConfirm = false

    var body: some View {
        NavigationStack {
            List {
                if let ckpt = store.resumableCheckpoint {
                    checkpointResumeSection(ckpt)
                }

                activeJobSection

                if !store.queue.queued.isEmpty {
                    queuedJobsSection
                }

                telemetrySection

                if !store.queue.recentHistory.isEmpty {
                    historySection
                }
            }
            .listStyle(.insetGrouped)
            .navigationTitle("Work Queue")
            .toolbar {
                if store.totalPendingJobs > 0 {
                    ToolbarItem(placement: .topBarTrailing) {
                        Button(role: .destructive) {
                            showStopAllConfirm = true
                        } label: {
                            Text("Stop All").foregroundStyle(.red)
                        }
                    }
                }
            }
            .confirmationDialog(
                "Stop All Active & Queued Jobs?",
                isPresented: $showStopAllConfirm,
                titleVisibility: .visible
            ) {
                Button("Stop All Jobs", role: .destructive) {
                    store.bridge.cancelAllJobs()
                    Haptics.warning()
                    store.pollOnce()
                }
                Button("Keep Running", role: .cancel) {}
            } message: {
                Text("This cancels the running job and clears \(store.queue.queued.count) queued item(s).")
            }
        }
    }

    private func checkpointResumeSection(_ ckpt: SavedSweepCheckpointMeta) -> some View {
        Section {
            VStack(alignment: .leading, spacing: 8) {
                Label("Interrupted Sweep Saved", systemImage: "arrow.clockwise.circle.fill")
                    .font(.headline)
                    .foregroundStyle(.orange)
                Text(ckpt.summaryTitle)
                    .font(.subheadline)
                Text("Progress was checkpointed when the app moved to the background.")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                HStack(spacing: 10) {
                    Button {
                        store.resumeSavedSweepCheckpoint()
                    } label: {
                        Label("Resume Sweep", systemImage: "play.fill")
                            .frame(maxWidth: .infinity)
                    }
                    .buttonStyle(.borderedProminent)

                    Button(role: .destructive) {
                        store.discardSavedSweepCheckpoint()
                    } label: {
                        Text("Discard")
                    }
                    .buttonStyle(.bordered)
                }
            }
            .padding(.vertical, 4)
        }
    }

    private var activeJobSection: some View {
        Section {
            if store.queue.hasActive {
                VStack(alignment: .leading, spacing: 10) {
                    HStack {
                        Text(store.queue.activeBadge)
                            .font(.caption2.weight(.bold))
                            .padding(.horizontal, 7)
                            .padding(.vertical, 3)
                            .background(.tint.opacity(0.18), in: Capsule())
                        Text(store.queue.activeTitle)
                            .font(.subheadline.weight(.semibold))
                            .lineLimit(1)
                        Spacer()
                        Button(role: .destructive) {
                            store.bridge.cancelActiveJob()
                            Haptics.warning()
                        } label: {
                            Image(systemName: "stop.circle.fill")
                                .font(.title3)
                                .foregroundStyle(.red)
                        }
                        .buttonStyle(.plain)
                    }

                    ProgressView(value: min(1.0, max(0.0, store.queue.activeProgress01)))
                        .tint(.accentColor)

                    HStack {
                        Text(store.queue.activeStatus)
                            .font(.caption)
                            .foregroundStyle(.secondary)
                            .lineLimit(1)
                        Spacer()
                        Text("ETA \(Formatters.duration(store.queue.activeEtaSeconds))")
                            .font(.caption.monospacedDigit().weight(.medium))
                            .foregroundStyle(.secondary)
                    }

                    if !store.queue.queued.isEmpty {
                        HStack {
                            Text("Total Queue ETA")
                                .font(.caption)
                                .foregroundStyle(.secondary)
                            Spacer()
                            Text((store.queue.totalEtaPartial ? "≥ " : "") + Formatters.duration(store.queue.totalEtaSeconds))
                                .font(.caption.monospacedDigit().weight(.semibold))
                        }
                    }
                }
                .padding(.vertical, 4)
            } else {
                HStack(spacing: 12) {
                    Image(systemName: "checkmark.circle.fill")
                        .font(.title2)
                        .foregroundStyle(.green)
                    VStack(alignment: .leading, spacing: 2) {
                        Text("Queue Idle").font(.subheadline.weight(.semibold))
                        Text("Completed \(store.queue.sessionCompletedCount) job(s) this session.")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                }
                .padding(.vertical, 4)
            }
        } header: {
            Text("Active Job")
        }
    }

    private var queuedJobsSection: some View {
        Section {
            ForEach(store.queue.queued, id: \.jobId) { item in
                HStack(spacing: 10) {
                    Text(item.badge)
                        .font(.caption2.weight(.bold))
                        .padding(.horizontal, 6)
                        .padding(.vertical, 2)
                        .background(Color(.tertiarySystemFill), in: Capsule())
                    VStack(alignment: .leading, spacing: 2) {
                        Text(item.title).font(.subheadline).lineLimit(1)
                        if item.estDurationSeconds >= 0 {
                            Text("Est. \(Formatters.duration(item.estDurationSeconds))")
                                .font(.caption2.monospacedDigit())
                                .foregroundStyle(.secondary)
                        }
                    }
                    Spacer()
                }
            }
            .onDelete { offsets in
                for idx in offsets where idx < store.queue.queued.count {
                    store.bridge.cancelQueuedJob(store.queue.queued[idx].jobId)
                }
                Haptics.light()
                store.pollOnce()
            }
            .onMove { from, to in
                guard let src = from.first, src < store.queue.queued.count else { return }
                let id = store.queue.queued[src].jobId
                let delta: Int32 = (to > src) ? 1 : -1
                store.bridge.moveQueuedJob(id, delta: delta)
                Haptics.selection()
                store.pollOnce()
            }

            Button(role: .destructive) {
                store.bridge.clearQueuedJobs()
                Haptics.light()
                store.pollOnce()
            } label: {
                Label("Clear Queued (\(store.queue.queued.count))", systemImage: "trash")
            }
        } header: {
            HStack {
                Text("Up Next (\(store.queue.queued.count))")
                Spacer()
                EditButton().font(.caption)
            }
        }
    }

    private var telemetrySection: some View {
        Section("Device Telemetry & Alerts") {
            LabeledContent("Available RAM (Jetsam)", value: "\(store.availableMemoryMB) MB")
                .foregroundStyle(store.isMemoryTight ? .orange : .primary)
            LabeledContent("App Footprint (RSS)", value: Formatters.bytes(store.resources.procRssBytes))
            LabeledContent("Thermal State", value: thermalLabel)
                .foregroundStyle(thermalColor)
            LabeledContent("TVB Storage Used", value: Formatters.bytes(store.resources.totalTvbDiskBytes))

            if !store.notificationsEnabled {
                Button {
                    store.requestNotificationPermission()
                } label: {
                    Label("Enable Queue Completion Notifications", systemImage: "bell.badge")
                }
            } else {
                LabeledContent("Queue Alerts", value: "Enabled")
            }
        }
    }

    private var historySection: some View {
        Section {
            ForEach(store.queue.recentHistory.reversed(), id: \.jobId) { h in
                HStack(spacing: 10) {
                    Image(systemName: h.success ? "checkmark.circle.fill" : (h.cancelled ? "minus.circle.fill" : "xmark.circle.fill"))
                        .foregroundStyle(h.success ? .green : (h.cancelled ? .orange : .red))
                    VStack(alignment: .leading, spacing: 2) {
                        Text(h.title).font(.subheadline).lineLimit(1)
                        Text(h.message).font(.caption2).foregroundStyle(.secondary).lineLimit(2)
                    }
                    Spacer()
                    Text(Formatters.duration(h.durationSeconds))
                        .font(.caption2.monospacedDigit())
                        .foregroundStyle(.tertiary)
                }
            }
            Button("Clear History") {
                store.bridge.clearJobHistory()
                store.pollOnce()
            }
            .font(.caption)
        } header: {
            Text("Recent History")
        }
    }

    private var thermalLabel: String {
        switch store.thermalState {
        case .nominal: return "Nominal"
        case .fair: return "Fair"
        case .serious: return "Serious (Throttled)"
        case .critical: return "Critical (1 Thread)"
        @unknown default: return "Unknown"
        }
    }

    private var thermalColor: Color {
        switch store.thermalState {
        case .nominal: return .green
        case .fair: return .primary
        case .serious: return .orange
        case .critical: return .red
        @unknown default: return .secondary
        }
    }
}
