//
//  SessionFeedView.swift
//  TVBStudioiOS
//
//  Touch-native Reactive Session Feed over tvb::workbench::SessionDAG.
//

import SwiftUI

// MARK: - Main Reactive Session Feed Tab

struct SessionFeedView: View {
    @Environment(TVBStore.self) private var store

    @State private var inspectingCellId: String? = nil
    @State private var showComposerSheet = false
    @State private var composerQuery = ""
    @State private var showSavedSessionsSheet = false
    @State private var expandedScene: ExpandedPlotItem? = nil
    @State private var foldedCells: Set<String> = []
    @State private var activeSceneByCell: [String: Int] = [:]

    private var activeCells: [SessionCellModel] {
        store.sessionSnapshot.activeBranchCells
    }

    private var shortSessionHash: String {
        let sid = store.sessionSnapshot.session_id
        return sid.isEmpty ? "#session" : "#\(sid.prefix(8))"
    }

    private var activeBranchName: String {
        store.sessionSnapshot.activeBranch?.name ?? store.sessionSnapshot.active_branch_id
    }

    var body: some View {
        NavigationStack {
            ScrollViewReader { proxy in
                ScrollView {
                    LazyVStack(spacing: 14) {
                        if activeCells.isEmpty {
                            emptySessionHero
                        } else {
                            if store.sessionSnapshot.branches.count > 1,
                               let br = store.sessionSnapshot.activeBranch,
                               !br.forked_after_cell_id.isEmpty {
                                branchLineageBanner(branch: br)
                            }

                            ForEach(activeCells) { cell in
                                SessionCellCard(
                                    cell: cell,
                                    spec: store.toolSpecsById[cell.tool_id],
                                    isFocused: store.focusedCellId == cell.id,
                                    isFolded: foldedCells.contains(cell.id),
                                    activeSceneIndex: Binding(
                                        get: { activeSceneByCell[cell.id] ?? cell.active_scene_idx },
                                        set: { activeSceneByCell[cell.id] = $0 }
                                    ),
                                    onSelect: {
                                        store.focusedCellId = cell.id
                                        store.refreshNextSuggestions(anchorCellId: cell.id)
                                    },
                                    onRun: {
                                        store.runCell(cellId: cell.id, cascade: true)
                                    },
                                    onFork: {
                                        store.forkBranch(afterCellId: cell.id)
                                    },
                                    onInspect: {
                                        store.focusedCellId = cell.id
                                        inspectingCellId = cell.id
                                    },
                                    onToggleFold: {
                                        if foldedCells.contains(cell.id) {
                                            foldedCells.remove(cell.id)
                                        } else {
                                            foldedCells.insert(cell.id)
                                        }
                                        Haptics.light()
                                    },
                                    onDelete: {
                                        store.removeCell(cellId: cell.id)
                                    },
                                    onExpandScene: { scene in
                                        expandedScene = ExpandedPlotItem(
                                            title: "#\(cell.seq_num) \(cell.title)",
                                            scene: scene
                                        )
                                    }
                                )
                                .id(cell.id)
                            }
                        }
                    }
                    .padding(.horizontal, 14)
                    .padding(.top, 10)
                    .padding(.bottom, 20)
                }
                .background(Color(.systemGroupedBackground))
                .onChange(of: store.focusedCellId) { _, newId in
                    if let target = newId {
                        withAnimation(.easeOut(duration: 0.25)) {
                            proxy.scrollTo(target, anchor: .center)
                        }
                    }
                }
                .onAppear {
                    if let target = store.focusedCellId {
                        DispatchQueue.main.asyncAfter(deadline: .now() + 0.15) {
                            proxy.scrollTo(target, anchor: .center)
                        }
                    }
                }
            }
            .safeAreaInset(edge: .bottom, spacing: 0) {
                dockedComposerBar
            }
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .topBarLeading) {
                    Button {
                        store.refreshSavedSessions()
                        showSavedSessionsSheet = true
                    } label: {
                        HStack(spacing: 4) {
                            Text(shortSessionHash)
                                .font(.caption.weight(.semibold).monospaced())
                            Image(systemName: "chevron.down")
                                .font(.system(size: 9, weight: .bold))
                        }
                        .padding(.horizontal, 9)
                        .padding(.vertical, 5)
                        .background(Color(.secondarySystemFill), in: Capsule())
                        .foregroundStyle(.primary)
                    }
                    .buttonStyle(.plain)
                    .accessibilityLabel("Saved Sessions")
                }

                ToolbarItem(placement: .principal) {
                    Menu {
                        Section("Branches") {
                            ForEach(store.sessionSnapshot.branches) { br in
                                Button {
                                    store.switchBranch(branchId: br.id)
                                } label: {
                                    Label(
                                        br.name,
                                        systemImage: br.id == store.sessionSnapshot.active_branch_id
                                            ? "checkmark" : "arrow.triangle.branch"
                                    )
                                }
                            }
                        }
                        Divider()
                        Button {
                            let anchor = store.focusedCellId ?? activeCells.last?.id ?? ""
                            store.forkBranch(afterCellId: anchor)
                        } label: {
                            Label("Fork Branch Here", systemImage: "arrow.triangle.branch")
                        }
                    } label: {
                        HStack(spacing: 5) {
                            Image(systemName: "arrow.triangle.branch")
                                .font(.caption.weight(.semibold))
                            Text(activeBranchName)
                                .font(.subheadline.weight(.semibold))
                                .lineLimit(1)
                            Image(systemName: "chevron.down")
                                .font(.system(size: 9, weight: .bold))
                                .foregroundStyle(.secondary)
                        }
                        .padding(.horizontal, 10)
                        .padding(.vertical, 5)
                        .background(Color(.tertiarySystemFill), in: Capsule())
                    }
                }

                ToolbarItemGroup(placement: .topBarTrailing) {
                    if store.sessionSnapshot.stale_count > 0 {
                        Button {
                            store.runStaleCells()
                        } label: {
                            HStack(spacing: 4) {
                                Image(systemName: "play.fill")
                                    .font(.system(size: 10, weight: .bold))
                                Text("Run Stale (\(store.sessionSnapshot.stale_count))")
                                    .font(.caption.weight(.bold))
                            }
                            .foregroundStyle(.white)
                            .padding(.horizontal, 10)
                            .padding(.vertical, 5)
                            .background(Color.orange.gradient, in: Capsule())
                        }
                        .buttonStyle(.plain)
                    }

                    autoRerunPolicyMenu
                }
            }
            .sheet(item: Binding(
                get: { inspectingCellId.map { CellInspectorSelection(id: $0) } },
                set: { inspectingCellId = $0?.id }
            )) { sel in
                CellInspectorSheet(cellId: sel.id)
                    .presentationDetents([.medium, .large])
                    .presentationDragIndicator(.visible)
            }
            .sheet(isPresented: $showComposerSheet) {
                ToolComposerSheet(
                    initialQuery: composerQuery,
                    anchorCellId: store.focusedCellId ?? activeCells.last?.id ?? ""
                ) { item in
                    insertSuggestedItem(item)
                }
            }
            .sheet(isPresented: $showSavedSessionsSheet) {
                SavedSessionsSheet()
                    .presentationDetents([.medium, .large])
                    .presentationDragIndicator(.visible)
            }
            .sheet(item: $expandedScene) { item in
                FullScreenPlotSheet(item: item)
            }
            .onAppear {
                if let cid = store.inspectorCellIdOnLaunch {
                    store.inspectorCellIdOnLaunch = nil
                    DispatchQueue.main.asyncAfter(deadline: .now() + 0.25) {
                        inspectingCellId = cid
                    }
                }
                if store.openComposerOnLaunch {
                    store.openComposerOnLaunch = false
                    composerQuery = store.initialComposerQuery
                    store.initialComposerQuery = ""
                    DispatchQueue.main.asyncAfter(deadline: .now() + 0.25) {
                        showComposerSheet = true
                    }
                }
            }
        }
    }

    // MARK: - Auto-Rerun Policy Menu

    private var autoRerunPolicyMenu: some View {
        let pol = store.sessionSnapshot.policy
        return Menu {
            Section("Reactive Auto-Rerun Policy") {
                policyThresholdButton(label: "Auto < 0.5s", ms: 500)
                policyThresholdButton(label: "Auto < 1.0s (Default)", ms: 1000)
                policyThresholdButton(label: "Auto < 2.0s", ms: 2000)
                policyThresholdButton(label: "Auto < 5.0s", ms: 5000)

                Button {
                    store.setAutoRerunPolicy(thresholdMs: pol.threshold_ms, enabled: false, alwaysRerunAll: false)
                } label: {
                    Label("Auto OFF (Manual Only)",
                          systemImage: !pol.enabled ? "checkmark" : "hand.raised")
                }
            }
            Divider()
            Section {
                Button {
                    let next = !pol.always_rerun_all
                    store.setAutoRerunPolicy(
                        thresholdMs: pol.threshold_ms,
                        enabled: true,
                        alwaysRerunAll: next
                    )
                } label: {
                    Label(
                        pol.always_rerun_all ? "✓ Always Rerun Everything" : "Always Rerun Everything",
                        systemImage: pol.always_rerun_all ? "bolt.circle.fill" : "bolt.trianglebadge.exclamationmark"
                    )
                }
            }
        } label: {
            Image(systemName: pol.always_rerun_all ? "bolt.circle.fill" : (pol.enabled ? "bolt.fill" : "bolt.slash"))
                .font(.subheadline.weight(.semibold))
                .foregroundStyle(pol.always_rerun_all ? .orange : (pol.enabled ? Color.accentColor : .secondary))
        }
        .accessibilityLabel("Auto-Rerun Policy")
    }

    private func policyThresholdButton(label: String, ms: Double) -> some View {
        let pol = store.sessionSnapshot.policy
        let isSelected = pol.enabled && !pol.always_rerun_all && abs(pol.threshold_ms - ms) < 1.0
        return Button {
            store.setAutoRerunPolicy(thresholdMs: ms, enabled: true, alwaysRerunAll: false)
        } label: {
            Label(label, systemImage: isSelected ? "checkmark" : "bolt")
        }
    }

    // MARK: - Empty State Hero & Quick-Start Templates

    private var emptySessionHero: some View {
        VStack(alignment: .leading, spacing: 16) {
            VStack(alignment: .leading, spacing: 8) {
                HStack(spacing: 10) {
                    Image(systemName: "sparkles.rectangle.stack.fill")
                        .font(.title2)
                        .foregroundStyle(.tint)
                    Text("Reactive TVB Session")
                        .font(.title3.weight(.bold))
                }
                Text("Chain phase-plane dynamics, 3D brain visualization, whole-brain simulations, analyzers, adjoint fitting, and SBI in a live branched timeline.")
                    .font(.subheadline)
                    .foregroundStyle(.secondary)
            }
            .padding(16)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(Color(.secondarySystemGroupedBackground), in: RoundedRectangle(cornerRadius: 18))

            Text("Quick-Start Templates")
                .font(.footnote.weight(.semibold))
                .foregroundStyle(.secondary)
                .textCase(.uppercase)
                .padding(.horizontal, 4)

            quickStartCard(
                title: "MPR Bifurcation Map",
                subtitle: "Phase Portrait, 1D S-Curve Continuation & 2D Fold/Cusp Map (PRX 2015)",
                icon: "waveform.path.ecg.rectangle",
                tint: .indigo,
                badge: "3 Cells · < 0.2s"
            ) {
                store.addWorkflow(workflowId: "workflow.mpr_bifurcation_map", autoRun: true)
            }

            quickStartCard(
                title: "Synthetic Brain Kit + 3D Brain",
                subtitle: "Create 16-region connectome, cortical sphere & interactive Metal 3D Brain",
                icon: "brain.head.profile",
                tint: .blue,
                badge: "2 Cells · Metal 3D"
            ) {
                let kitId = store.addCell(toolId: "data.create_synthetic_kit", autoRun: true)
                store.addCell(toolId: "viz.brain", params: ["mode": "surface"], afterCellId: kitId, autoRun: true)
            }

            quickStartCard(
                title: "Simulate & Analyze Pipeline",
                subtitle: "Generate connectome kit, run Mosaic simulation, then compute FC, PSD & MSE",
                icon: "chart.xyaxis.line",
                tint: .teal,
                badge: "5 Cells · End-to-End"
            ) {
                let anchor: String
                if store.connectivities.isEmpty {
                    anchor = store.addCell(toolId: "data.create_synthetic_kit", autoRun: true)
                } else {
                    anchor = ""
                }
                store.addWorkflow(workflowId: "workflow.simulate_and_analyze", afterCellId: anchor, autoRun: true)
            }
        }
        .padding(.top, 4)
    }

    private func quickStartCard(
        title: String,
        subtitle: String,
        icon: String,
        tint: Color,
        badge: String,
        action: @escaping () -> Void
    ) -> some View {
        Button(action: action) {
            HStack(spacing: 14) {
                Image(systemName: icon)
                    .font(.title2.weight(.semibold))
                    .foregroundStyle(.white)
                    .frame(width: 48, height: 48)
                    .background(tint.gradient, in: RoundedRectangle(cornerRadius: 13))

                VStack(alignment: .leading, spacing: 4) {
                    HStack {
                        Text(title)
                            .font(.subheadline.weight(.semibold))
                            .foregroundStyle(.primary)
                        Spacer()
                        Text(badge)
                            .font(.caption2.weight(.medium))
                            .foregroundStyle(tint)
                            .padding(.horizontal, 7)
                            .padding(.vertical, 2)
                            .background(tint.opacity(0.14), in: Capsule())
                    }
                    Text(subtitle)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .multilineTextAlignment(.leading)
                        .lineLimit(2)
                }
            }
            .padding(14)
            .background(Color(.secondarySystemGroupedBackground), in: RoundedRectangle(cornerRadius: 16))
        }
        .buttonStyle(.plain)
    }

    private func branchLineageBanner(branch: SessionBranchModel) -> some View {
        HStack(spacing: 8) {
            Image(systemName: "arrow.triangle.branch")
                .font(.caption.weight(.semibold))
                .foregroundStyle(.purple)
            Text("Branch \(branch.name)")
                .font(.caption.weight(.semibold))
            Text("forked from \(branch.forked_from_branch) after \(branch.forked_after_cell_id)")
                .font(.caption)
                .foregroundStyle(.secondary)
            Spacer()
            Button("main") {
                store.switchBranch(branchId: "main")
            }
            .font(.caption.weight(.semibold))
            .buttonStyle(.bordered)
            .controlSize(.mini)
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 8)
        .background(Color.purple.opacity(0.10), in: RoundedRectangle(cornerRadius: 12))
    }

    // MARK: - Docked Bottom Chat-like Composer Bar

    private var dockedComposerBar: some View {
        VStack(spacing: 8) {
            if !store.nextSuggestions.isEmpty {
                ScrollView(.horizontal, showsIndicators: false) {
                    HStack(spacing: 7) {
                        Text("Next:")
                            .font(.caption2.weight(.semibold))
                            .foregroundStyle(.secondary)
                            .padding(.leading, 14)

                        ForEach(store.nextSuggestions.prefix(8)) { item in
                            Button {
                                insertSuggestedItem(item)
                            } label: {
                                HStack(spacing: 4) {
                                    if item.type_compatible {
                                        Image(systemName: "checkmark.circle.fill")
                                            .font(.system(size: 10))
                                    } else if item.is_workflow {
                                        Image(systemName: "square.stack.3d.up.fill")
                                            .font(.system(size: 10))
                                    } else {
                                        Image(systemName: "plus")
                                            .font(.system(size: 10, weight: .bold))
                                    }
                                    Text(shortSuggestionTitle(item))
                                        .font(.caption.weight(.medium))
                                        .lineLimit(1)
                                }
                                .padding(.horizontal, 10)
                                .padding(.vertical, 6)
                                .background(
                                    item.type_compatible
                                        ? Color.accentColor.opacity(0.16)
                                        : Color(.secondarySystemFill),
                                    in: Capsule()
                                )
                                .overlay(
                                    Capsule().stroke(
                                        item.type_compatible ? Color.accentColor.opacity(0.45) : .clear,
                                        lineWidth: 1
                                    )
                                )
                                .foregroundStyle(item.type_compatible ? Color.accentColor : .primary)
                            }
                            .buttonStyle(.plain)
                        }
                    }
                    .padding(.trailing, 14)
                }
            }

            HStack(spacing: 8) {
                Button {
                    composerQuery = ""
                    showComposerSheet = true
                } label: {
                    HStack(spacing: 8) {
                        Image(systemName: "plus.circle.fill")
                            .font(.title3)
                            .foregroundStyle(.tint)
                        Text("Add tool or workflow...")
                            .font(.subheadline)
                            .foregroundStyle(.secondary)
                        Spacer()
                        Text("23 tools · 6 flows")
                            .font(.caption2.weight(.medium))
                            .foregroundStyle(.tertiary)
                    }
                    .padding(.horizontal, 12)
                    .padding(.vertical, 9)
                    .background(Color(.secondarySystemBackground), in: Capsule())
                    .overlay(Capsule().stroke(Color(.separator).opacity(0.5), lineWidth: 0.5))
                }
                .buttonStyle(.plain)
            }
            .padding(.horizontal, 14)
            .padding(.bottom, 8)
        }
        .padding(.top, 8)
        .background(.bar)
        .overlay(alignment: .top) {
            Divider()
        }
    }

    private func shortSuggestionTitle(_ item: SuggestedToolItem) -> String {
        if item.title.count <= 22 { return item.title }
        return String(item.title.prefix(20)) + "…"
    }

    private func insertSuggestedItem(_ item: SuggestedToolItem) {
        let anchor = store.focusedCellId ?? activeCells.last?.id ?? ""
        if item.is_workflow {
            store.addWorkflow(workflowId: item.id, afterCellId: anchor, autoRun: true)
        } else {
            store.addCell(toolId: item.id, afterCellId: anchor, autoRun: true)
        }
    }
}

private struct CellInspectorSelection: Identifiable {
    let id: String
}

private struct ExpandedPlotItem: Identifiable {
    let id = UUID()
    let title: String
    let scene: WBPlot2DScene
}

// MARK: - Reactive Session Cell Card

private struct SessionCellCard: View {
    @Environment(TVBStore.self) private var store

    let cell: SessionCellModel
    let spec: ToolSpecModel?
    let isFocused: Bool
    let isFolded: Bool
    @Binding var activeSceneIndex: Int

    let onSelect: () -> Void
    let onRun: () -> Void
    let onFork: () -> Void
    let onInspect: () -> Void
    let onToggleFold: () -> Void
    let onDelete: () -> Void
    let onExpandScene: (WBPlot2DScene) -> Void

    private var statusInfo: (text: String, color: Color) {
        switch cell.state {
        case "clean":
            let t = cell.formattedElapsed
            return (t.isEmpty ? "CLEAN" : "CLEAN \(t)", .green)
        case "stale":
            return ("STALE", .orange)
        case "pending":
            return ("PENDING", .orange)
        case "running":
            return ("RUN", .blue)
        case "queued":
            return ("QUEUE", .blue)
        case "error":
            return ("ERR", .red)
        default:
            return (cell.state.uppercased(), .secondary)
        }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            headerRow

            if !isFolded {
                parameterChipsStrip

                if !cell.error.isEmpty {
                    HStack(alignment: .top, spacing: 6) {
                        Image(systemName: "exclamationmark.triangle.fill")
                            .font(.caption)
                            .foregroundStyle(.red)
                        Text(cell.error)
                            .font(.caption)
                            .foregroundStyle(.red)
                    }
                    .padding(10)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(Color.red.opacity(0.10), in: RoundedRectangle(cornerRadius: 10))
                }

                if cell.tool_id == "viz.brain" {
                    EmbeddedBrainCellView(cell: cell)
                } else if !cell.scenes.isEmpty {
                    plotScenesBody
                }

                if !cell.summary.isEmpty || !cell.output_types.isEmpty {
                    footerSummaryRow
                }
            }
        }
        .padding(12)
        .background(Color(.secondarySystemGroupedBackground), in: RoundedRectangle(cornerRadius: 16))
        .overlay(
            RoundedRectangle(cornerRadius: 16)
                .stroke(
                    isFocused ? Color.accentColor.opacity(0.6) : Color(.separator).opacity(0.35),
                    lineWidth: isFocused ? 1.5 : 0.5
                )
        )
        .contentShape(RoundedRectangle(cornerRadius: 16))
        .onTapGesture {
            onSelect()
        }
        .contextMenu {
            Button(action: onRun) {
                Label("Run Cell", systemImage: "play.fill")
            }
            Button(action: onInspect) {
                Label("Inspect Parameters & Logs", systemImage: "slider.horizontal.3")
            }
            Button(action: onFork) {
                Label("Fork Branch After #\(cell.seq_num)", systemImage: "arrow.triangle.branch")
            }
            Button(action: onToggleFold) {
                Label(isFolded ? "Unfold Card" : "Fold Card",
                      systemImage: isFolded ? "chevron.down.circle" : "chevron.up.circle")
            }
            Divider()
            Button(role: .destructive, action: onDelete) {
                Label("Delete Cell", systemImage: "trash")
            }
        }
    }

    // MARK: Card Header

    private var headerRow: some View {
        HStack(spacing: 8) {
            VStack(alignment: .leading, spacing: 2) {
                HStack(spacing: 6) {
                    Text("#\(cell.seq_num)")
                        .font(.caption.weight(.bold).monospacedDigit())
                        .foregroundStyle(.white)
                        .padding(.horizontal, 6)
                        .padding(.vertical, 2)
                        .background(Color.accentColor, in: Capsule())

                    Text(cell.title)
                        .font(.subheadline.weight(.semibold))
                        .lineLimit(1)
                }
                Text(cell.tool_id)
                    .font(.system(size: 11, design: .monospaced))
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
            }

            Spacer(minLength: 4)

            HStack(spacing: 4) {
                if cell.isRunningOrQueued {
                    ProgressView()
                        .controlSize(.mini)
                        .scaleEffect(0.8)
                }
                Text(statusInfo.text)
                    .font(.system(size: 10, weight: .bold, design: .monospaced))
            }
            .foregroundStyle(statusInfo.color)
            .padding(.horizontal, 8)
            .padding(.vertical, 4)
            .background(statusInfo.color.opacity(0.14), in: Capsule())

            HStack(spacing: 2) {
                iconButton(systemImage: "play.fill", tint: .accentColor, label: "Run", action: onRun)
                iconButton(systemImage: "arrow.triangle.branch", tint: .purple, label: "Fork", action: onFork)
                iconButton(systemImage: "info.circle", tint: .secondary, label: "Inspect", action: onInspect)
            }
        }
    }

    private func iconButton(systemImage: String, tint: Color, label: String, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Image(systemName: systemImage)
                .font(.system(size: 13, weight: .semibold))
                .foregroundStyle(tint)
                .frame(width: 28, height: 28)
                .background(Color(.tertiarySystemFill), in: Circle())
        }
        .buttonStyle(.plain)
        .accessibilityLabel(label)
    }

    // MARK: Inline Smart Parameter Chips Strip

    private var parameterChipsStrip: some View {
        let chips = buildInlineChips()
        return Group {
            if !chips.isEmpty {
                ScrollView(.horizontal, showsIndicators: false) {
                    HStack(spacing: 6) {
                        ForEach(chips) { chip in
                            Button {
                                handleChipTap(chip)
                            } label: {
                                HStack(spacing: 3) {
                                    Text(chip.label)
                                        .font(.system(size: 11, weight: .medium, design: .monospaced))
                                    if chip.isToggleable {
                                        Image(systemName: "arrow.left.arrow.right")
                                            .font(.system(size: 8, weight: .bold))
                                            .opacity(0.7)
                                    }
                                }
                                .padding(.horizontal, 9)
                                .padding(.vertical, 5)
                                .background(chip.tint.opacity(0.13), in: Capsule())
                                .foregroundStyle(chip.tint)
                            }
                            .buttonStyle(.plain)
                        }
                    }
                }
            }
        }
    }

    private struct ParamChip: Identifiable {
        let id: String
        let label: String
        let tint: Color
        let isToggleable: Bool
        let action: ChipAction

        enum ChipAction {
            case openInspector
            case toggleBool(paramName: String, current: Bool)
            case cycleEnum(paramName: String, current: String, choices: [String])
        }
    }

    private func buildInlineChips() -> [ParamChip] {
        var out: [ParamChip] = []

        // 1. Input bindings first (e.g. [mosaic ← #1])
        for (port, target) in cell.input_bindings.sorted(by: { $0.key < $1.key }) {
            let shortPort = port.replacingOccurrences(of: "_gid", with: "")
            let targetDisplay: String
            if target.hasPrefix("cell:") {
                let cid = String(target.dropFirst(5))
                if let src = store.sessionSnapshot.cell(id: cid) {
                    targetDisplay = "#\(src.seq_num)"
                } else {
                    targetDisplay = cid
                }
            } else if target.hasPrefix("gid:") {
                targetDisplay = String(target.dropFirst(4).prefix(6))
            } else {
                targetDisplay = target
            }
            out.append(ParamChip(
                id: "bind_\(port)",
                label: "\(shortPort) ← \(targetDisplay)",
                tint: .indigo,
                isToggleable: false,
                action: .openInspector
            ))
        }

        // 2. Nested model sub-params (e.g. eta: -5.0, J: 15.0)
        if let sub = cell.params["params"]?.objectValue {
            for key in sub.keys.sorted() {
                guard let val = sub[key] else { continue }
                out.append(ParamChip(
                    id: "mparam_\(key)",
                    label: "\(key): \(val.compactDisplay)",
                    tint: .teal,
                    isToggleable: false,
                    action: .openInspector
                ))
            }
        }

        // 3. ToolSpec parameters (non-binding, non-empty)
        if let spec {
            for p in spec.params where p.kind != "datatype_ref" {
                let rawVal = cell.params[p.name] ?? p.defaultValue
                guard let val = rawVal else { continue }
                if case .object = val { continue }
                if case .array = val { continue }
                if case .string(let s) = val, s.isEmpty { continue }

                if p.kind == "bool", let b = val.boolValue {
                    out.append(ParamChip(
                        id: "p_\(p.name)",
                        label: "\(p.name): \(b ? "ON" : "OFF")",
                        tint: b ? .green : .secondary,
                        isToggleable: true,
                        action: .toggleBool(paramName: p.name, current: b)
                    ))
                } else if p.kind == "enum", let choices = p.choices, !choices.isEmpty,
                          let cur = val.stringValue {
                    out.append(ParamChip(
                        id: "p_\(p.name)",
                        label: "\(p.name): \(cur)",
                        tint: .blue,
                        isToggleable: true,
                        action: .cycleEnum(paramName: p.name, current: cur, choices: choices)
                    ))
                } else {
                    out.append(ParamChip(
                        id: "p_\(p.name)",
                        label: "\(p.name): \(val.compactDisplay)",
                        tint: .primary,
                        isToggleable: false,
                        action: .openInspector
                    ))
                }
                if out.count >= 8 { break }
            }
        }

        return out
    }

    private func handleChipTap(_ chip: ParamChip) {
        switch chip.action {
        case .openInspector:
            onInspect()
        case .toggleBool(let name, let cur):
            Haptics.selection()
            store.setCellParam(cellId: cell.id, paramName: name, value: .bool(!cur))
        case .cycleEnum(let name, let cur, let choices):
            Haptics.selection()
            let idx = choices.firstIndex(of: cur) ?? -1
            let next = choices[(idx + 1) % choices.count]
            store.setCellParam(cellId: cell.id, paramName: name, value: .string(next))
        }
    }

    // MARK: Plot2DScene Body

    private var plotScenesBody: some View {
        let clampedIdx = min(max(0, activeSceneIndex), max(0, cell.scenes.count - 1))
        let scene = cell.scenes[clampedIdx]

        return VStack(alignment: .leading, spacing: 8) {
            if cell.scenes.count > 1 {
                Picker("Scene", selection: $activeSceneIndex) {
                    ForEach(0..<cell.scenes.count, id: \.self) { i in
                        let sc = cell.scenes[i]
                        Text(sc.title.isEmpty ? "Plot \(i + 1)" : shortTabLabel(sc.title)).tag(i)
                    }
                }
                .pickerStyle(.segmented)
            }

            ZStack(alignment: .topTrailing) {
                Plot2DSceneView(scene: scene, showLegend: true, showTitle: !scene.title.isEmpty)
                    .frame(height: 230)
                    .background(Color(.tertiarySystemBackground), in: RoundedRectangle(cornerRadius: 12))
                    .overlay(RoundedRectangle(cornerRadius: 12).stroke(Color(.separator).opacity(0.4), lineWidth: 0.5))
                    .onTapGesture {
                        onExpandScene(scene)
                    }

                Button {
                    onExpandScene(scene)
                } label: {
                    Image(systemName: "arrow.up.left.and.arrow.down.right")
                        .font(.system(size: 11, weight: .semibold))
                        .foregroundStyle(.secondary)
                        .padding(6)
                        .background(.ultraThinMaterial, in: Circle())
                }
                .buttonStyle(.plain)
                .padding(8)
                .accessibilityLabel("Expand Plot")
            }

            if !scene.markers.isEmpty {
                ScrollView(.horizontal, showsIndicators: false) {
                    HStack(spacing: 6) {
                        ForEach(scene.markers) { m in
                            let col = Plot2DSceneView.colorFromRGBA(m.color_rgba)
                            HStack(spacing: 4) {
                                Circle()
                                    .fill(col)
                                    .frame(width: 6, height: 6)
                                Text(m.detail.isEmpty ? m.label : "\(m.label): \(m.detail)")
                                    .font(.caption2)
                                    .lineLimit(1)
                            }
                            .padding(.horizontal, 8)
                            .padding(.vertical, 4)
                            .background(Color(.tertiarySystemFill), in: Capsule())
                        }
                    }
                }
            }
        }
    }

    private func shortTabLabel(_ title: String) -> String {
        if title.count <= 18 { return title }
        return String(title.prefix(16)) + "…"
    }

    // MARK: Footer Summary & Output Badges

    private var footerSummaryRow: some View {
        VStack(alignment: .leading, spacing: 6) {
            if !cell.summary.isEmpty {
                Text(cell.summary)
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .lineLimit(2)
            }
            if !cell.output_types.isEmpty {
                ScrollView(.horizontal, showsIndicators: false) {
                    HStack(spacing: 6) {
                        ForEach(Array(cell.output_types.enumerated()), id: \.offset) { idx, ty in
                            let badge = shortTypeBadge(ty)
                            let gidSuffix = idx < cell.output_gids.count ? " \(cell.output_gids[idx].prefix(6))" : ""
                            Text("\(badge)\(gidSuffix)")
                                .font(.system(size: 10, weight: .bold, design: .monospaced))
                                .foregroundStyle(badgeColor(ty))
                                .padding(.horizontal, 7)
                                .padding(.vertical, 3)
                                .background(badgeColor(ty).opacity(0.14), in: Capsule())
                        }
                    }
                }
            }
        }
    }

    private func shortTypeBadge(_ raw: String) -> String {
        let clean = raw.replacingOccurrences(of: "Index", with: "")
        switch clean {
        case "Connectivity": return "CONN"
        case "Surface": return "SURF"
        case "RegionMapping": return "RMAP"
        case "MosaicNetwork", "MosaicConfig": return "MOSA"
        case "SimulationBank": return "BANK"
        case "AmortizedPosterior": return "POST"
        case "PosteriorCalibrationReport": return "CAL"
        case "PosteriorResult": return "INF"
        case "CorrelationCoefficients": return "FC"
        case "FourierSpectrum": return "PSD"
        case "MultiscaleEntropy": return "MSE"
        case "DataTypeGroup": return "PSE"
        default:
            if clean.hasPrefix("TimeSeries") { return "TS" }
            if clean.hasPrefix("Sensors") { return "SENS" }
            return String(clean.prefix(6)).uppercased()
        }
    }

    private func badgeColor(_ raw: String) -> Color {
        if raw.contains("Connectivity") || raw.contains("Surface") || raw.contains("RegionMapping") { return .blue }
        if raw.contains("TimeSeries") { return .green }
        if raw.contains("Mosaic") { return .indigo }
        if raw.contains("Posterior") || raw.contains("Bank") { return .purple }
        return .teal
    }
}

// MARK: - Embedded Metal 3D Brain Cell View (`viz.brain`)

private struct EmbeddedBrainCellView: View {
    @Environment(TVBStore.self) private var store
    @Environment(\.colorScheme) private var colorScheme

    let cell: SessionCellModel

    @State private var brainMode: BrainVizMode = .surface
    @State private var meshPayload: TVBBrainMeshPayload? = nil
    @State private var dynamicVertexData: Data? = nil
    @State private var selectedRegion: Int32 = -1
    @State private var scrubTimeIdx: Int32 = 0
    @State private var isPlaying = false
    @State private var playbackTimer: Timer? = nil

    private var payloadKey: String {
        let c = cell.payload["conn_gid"]?.stringValue ?? ""
        let s = cell.payload["surf_gid"]?.stringValue ?? ""
        let t = cell.payload["ts_gid"]?.stringValue ?? ""
        let m = cell.payload["mode"]?.stringValue ?? ""
        let split = cell.payload["split_hemispheres"]?.boolValue ?? false
        return "\(c)|\(s)|\(t)|\(m)|\(split)|\(cell.last_elapsed_ms)"
    }

    var body: some View {
        VStack(spacing: 8) {
            Picker("Mode", selection: $brainMode) {
                ForEach(BrainVizMode.allCases) { m in
                    Text(m.label).tag(m)
                }
            }
            .pickerStyle(.segmented)
            .onChange(of: brainMode) { _, newMode in
                Haptics.selection()
                rebuildMesh(overrideMode: newMode)
            }

            ZStack(alignment: .bottom) {
                if meshPayload != nil {
                    BrainMetalView(
                        payload: meshPayload,
                        dynamicVertexData: dynamicVertexData,
                        wireframe: false,
                        isPlaying: isPlaying,
                        colorScheme: colorScheme,
                        onPickRay: { origin, dir in
                            let hit = store.bridge.pickBrainRegion(
                                withRayOriginX: origin.x, y: origin.y, z: origin.z,
                                dirX: dir.x, dirY: dir.y, dirZ: dir.z
                            )
                            selectedRegion = Int32(hit)
                            Haptics.selection()
                            if let fast = store.bridge.updateBrainMeshColors(
                                atTime: scrubTimeIdx, stateVarIndex: 0, selectedRegion: selectedRegion
                            ) {
                                dynamicVertexData = fast
                            } else {
                                rebuildMesh(overrideMode: brainMode)
                            }
                        }
                    )
                    .frame(height: 260)
                    .clipShape(RoundedRectangle(cornerRadius: 12))
                } else {
                    RoundedRectangle(cornerRadius: 12)
                        .fill(Color(.tertiarySystemBackground))
                        .frame(height: 260)
                        .overlay {
                            VStack(spacing: 6) {
                                Image(systemName: "brain.head.profile")
                                    .font(.title2)
                                    .foregroundStyle(.secondary)
                                Text("Run cell or create a Synthetic Kit to render 3D Brain")
                                    .font(.caption)
                                    .foregroundStyle(.secondary)
                            }
                        }
                }

                if selectedRegion >= 0, let p = meshPayload {
                    let lbl = Int(selectedRegion) < p.regionLabels.count
                        ? p.regionLabels[Int(selectedRegion)] : "Region \(selectedRegion)"
                    HStack(spacing: 6) {
                        Image(systemName: "mappin.circle.fill").foregroundStyle(.yellow)
                        Text("\(lbl) (#\(selectedRegion))")
                            .font(.caption2.weight(.semibold))
                    }
                    .padding(.horizontal, 10)
                    .padding(.vertical, 5)
                    .background(.ultraThinMaterial, in: Capsule())
                    .padding(.bottom, 8)
                } else if let p = meshPayload, p.nTimeSteps > 1 {
                    HStack(spacing: 8) {
                        Button {
                            togglePlayback()
                        } label: {
                            Image(systemName: isPlaying ? "pause.fill" : "play.fill")
                                .font(.caption.weight(.bold))
                                .frame(width: 26, height: 26)
                        }
                        .buttonStyle(.borderedProminent)
                        .clipShape(Circle())

                        Slider(value: Binding(
                            get: { Double(scrubTimeIdx) },
                            set: { v in
                                scrubTimeIdx = Int32(v)
                                updateColorsFast()
                            }
                        ), in: 0...Double(max(1, p.nTimeSteps - 1)), step: 1)

                        Text(String(format: "%.0fms", Double(scrubTimeIdx) * p.samplePeriodMs))
                            .font(.caption2.monospacedDigit())
                            .frame(width: 44, alignment: .trailing)
                    }
                    .padding(.horizontal, 10)
                    .padding(.vertical, 6)
                    .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 12))
                    .padding(8)
                }
            }
            .overlay(RoundedRectangle(cornerRadius: 12).stroke(Color(.separator).opacity(0.4), lineWidth: 0.5))
        }
        .onAppear {
            syncModeFromCell()
            rebuildMesh(overrideMode: brainMode)
        }
        .onChange(of: payloadKey) { _, _ in
            syncModeFromCell()
            rebuildMesh(overrideMode: brainMode)
        }
        .onDisappear {
            stopPlayback()
        }
    }

    private func syncModeFromCell() {
        let modeStr = (cell.payload["mode"]?.stringValue ?? cell.params["mode"]?.stringValue ?? "surface").lowercased()
        switch modeStr {
        case "connectome": brainMode = .connectome
        case "sensors": brainMode = .sensors
        case "tracts": brainMode = .tracts
        default: brainMode = .surface
        }
    }

    private func rebuildMesh(overrideMode: BrainVizMode) {
        let connGid = nonEmpty(cell.payload["conn_gid"]?.stringValue) ?? nonEmpty(store.selectedConnectivityGid)
        let surfGid = nonEmpty(cell.payload["surf_gid"]?.stringValue) ?? nonEmpty(store.selectedSurfaceGid)
        let rmGid = nonEmpty(cell.payload["rm_gid"]?.stringValue) ?? nonEmpty(store.selectedRegionMappingGid)
        let sensorsGid = nonEmpty(cell.payload["sensors_gid"]?.stringValue) ?? nonEmpty(store.selectedSensorsGid)
        let tractsGid = nonEmpty(cell.payload["tracts_gid"]?.stringValue) ?? nonEmpty(store.selectedTractsGid)
        let tsGid = nonEmpty(cell.payload["ts_gid"]?.stringValue) ?? nonEmpty(store.selectedTimeSeriesGid)
        let splitHemi = cell.payload["split_hemispheres"]?.boolValue ?? cell.params["split_hemispheres"]?.boolValue ?? false

        guard connGid != nil || surfGid != nil else {
            meshPayload = nil
            return
        }
        dynamicVertexData = nil
        meshPayload = store.bridge.buildBrainMesh(
            withSurfaceGid: surfGid,
            regionMappingGid: rmGid,
            connectivityGid: connGid,
            sensorsGid: sensorsGid,
            tractsGid: tractsGid,
            timeseriesGid: tsGid,
            mosaicJSON: store.mosaic.toJSONString(),
            mode: overrideMode.rawValue,
            splitHemispheres: splitHemi,
            showEdges: true,
            showRegionBorders: true,
            edgeThreshold: 0.2,
            time: scrubTimeIdx,
            stateVarIndex: 0,
            selectedRegion: selectedRegion
        )
    }

    private func nonEmpty(_ s: String?) -> String? {
        guard let s, !s.isEmpty else { return nil }
        return s
    }

    private func updateColorsFast() {
        if let fast = store.bridge.updateBrainMeshColors(
            atTime: scrubTimeIdx, stateVarIndex: 0, selectedRegion: selectedRegion
        ) {
            dynamicVertexData = fast
        }
    }

    private func togglePlayback() {
        if isPlaying {
            stopPlayback()
        } else {
            guard let p = meshPayload, p.nTimeSteps > 1 else { return }
            isPlaying = true
            playbackTimer = Timer.scheduledTimer(withTimeInterval: 1.0 / 30.0, repeats: true) { _ in
                Task { @MainActor in
                    guard let cur = meshPayload, cur.nTimeSteps > 1 else { return }
                    scrubTimeIdx = (scrubTimeIdx + 1) % cur.nTimeSteps
                    updateColorsFast()
                }
            }
        }
    }

    private func stopPlayback() {
        isPlaying = false
        playbackTimer?.invalidate()
        playbackTimer = nil
    }
}

// MARK: - Cell Inspector Sheet

private struct CellInspectorSheet: View {
    @Environment(TVBStore.self) private var store
    @Environment(\.dismiss) private var dismiss

    let cellId: String

    private var cell: SessionCellModel? {
        store.sessionSnapshot.cell(id: cellId)
    }

    private var spec: ToolSpecModel? {
        guard let cell else { return nil }
        return store.toolSpecsById[cell.tool_id]
    }

    private var modelMeta: TVBModelMetaInfo? {
        guard let modelName = cell?.params["model"]?.stringValue else { return nil }
        return store.modelCatalog.first(where: { $0.name == modelName })
    }

    var body: some View {
        NavigationStack {
            if let cell {
                Form {
                    headerSection(cell)

                    if let desc = spec?.description, !desc.isEmpty {
                        Section("Tool Documentation") {
                            Text(desc)
                                .font(.footnote)
                                .foregroundStyle(.secondary)
                        }
                    }

                    let bindingParams = (spec?.params ?? []).filter { $0.kind == "datatype_ref" }
                    if !bindingParams.isEmpty {
                        Section("Input Bindings") {
                            ForEach(bindingParams) { p in
                                bindingPickerRow(cell: cell, param: p)
                            }
                        }
                    }

                    if let meta = modelMeta, !meta.params.isEmpty {
                        Section("\(meta.name) Physiological Parameters") {
                            ForEach(meta.params, id: \.name) { mp in
                                modelParamSliderRow(cell: cell, param: mp)
                            }
                        }
                    }

                    let regularParams = (spec?.params ?? []).filter { $0.kind != "datatype_ref" }
                    if !regularParams.isEmpty {
                        Section("Parameters") {
                            ForEach(regularParams) { p in
                                toolParamControl(cell: cell, param: p)
                            }
                        }
                    }

                    if !cell.output_gids.isEmpty || !cell.scenes.isEmpty {
                        Section("Outputs & Plots") {
                            if !cell.scenes.isEmpty {
                                LabeledContent("2D Plot Scenes", value: "\(cell.scenes.count)")
                            }
                            ForEach(Array(zip(cell.output_types, cell.output_gids).enumerated()), id: \.offset) { _, pair in
                                LabeledContent(pair.0.replacingOccurrences(of: "Index", with: "")) {
                                    Text(String(pair.1.prefix(12)))
                                        .font(.caption.monospaced())
                                        .foregroundStyle(.secondary)
                                }
                            }
                        }
                    }

                    Section("Execution Logs (\(cell.logs.count))") {
                        if cell.logs.isEmpty {
                            Text("No logs yet. Tap Run to execute this cell.")
                                .font(.caption)
                                .foregroundStyle(.secondary)
                        } else {
                            ForEach(Array(cell.logs.enumerated()), id: \.offset) { _, line in
                                Text(line)
                                    .font(.system(size: 11, design: .monospaced))
                                    .foregroundStyle(logColor(for: line))
                                    .textSelection(.enabled)
                            }
                        }
                    }
                }
                .navigationTitle("#\(cell.seq_num) \(cell.title)")
                .navigationBarTitleDisplayMode(.inline)
                .toolbar {
                    ToolbarItem(placement: .topBarLeading) {
                        Button {
                            store.runCell(cellId: cell.id, cascade: true)
                        } label: {
                            Label("Run", systemImage: "play.fill")
                        }
                    }
                    ToolbarItem(placement: .confirmationAction) {
                        Button("Done") { dismiss() }
                    }
                }
            } else {
                ContentUnavailableView("Cell Removed", systemImage: "trash")
            }
        }
    }

    private func headerSection(_ cell: SessionCellModel) -> some View {
        let pol = store.sessionSnapshot.policy
        let execMode = (spec?.exec_mode == "queued") ? "Queued" : "Interactive"
        let category = spec?.category.capitalized ?? "Tool"
        let willAutoRerun: String = {
            if !pol.enabled { return "Manual rerun (Auto OFF)" }
            if pol.always_rerun_all { return "Always auto-reruns" }
            if cell.has_run_once && cell.last_elapsed_ms <= pol.threshold_ms {
                return "Auto-reruns (< \(Int(pol.threshold_ms))ms)"
            }
            if spec?.exec_mode == "interactive" && !cell.has_run_once {
                return "Auto-reruns (Interactive)"
            }
            return "Manual rerun (> \(Int(pol.threshold_ms))ms)"
        }()

        return Section {
            VStack(alignment: .leading, spacing: 8) {
                HStack(spacing: 6) {
                    Text(cell.tool_id)
                        .font(.caption.weight(.semibold).monospaced())
                        .foregroundStyle(.secondary)
                    Spacer()
                    Text("\(category) · \(execMode)")
                        .font(.caption2.weight(.semibold))
                        .padding(.horizontal, 8)
                        .padding(.vertical, 3)
                        .background(Color.accentColor.opacity(0.14), in: Capsule())
                        .foregroundStyle(.tint)
                }
                HStack(spacing: 10) {
                    Label("Branch: \(cell.branch_id)", systemImage: "arrow.triangle.branch")
                    Spacer()
                    if cell.last_elapsed_ms > 0 {
                        Label(cell.formattedElapsed, systemImage: "clock")
                    }
                }
                .font(.caption)
                .foregroundStyle(.secondary)

                HStack(spacing: 6) {
                    Image(systemName: "bolt.fill")
                        .font(.caption2)
                        .foregroundStyle(.orange)
                    Text(willAutoRerun)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            }
            .padding(.vertical, 2)
        }
    }

    private func bindingPickerRow(cell: SessionCellModel, param: ToolParamSpecModel) -> some View {
        let sources = store.compatibleSources(forCell: cell.id, portName: param.name)
        let current = cell.input_bindings[param.name] ?? ""
        return VStack(alignment: .leading, spacing: 4) {
            Picker(param.label, selection: Binding(
                get: { current },
                set: { newTarget in
                    store.setCellBinding(cellId: cell.id, portName: param.name, target: newTarget)
                }
            )) {
                Text("Auto / Latest").tag("")
                ForEach(sources, id: \.self) { src in
                    Text(friendlyBindingLabel(src)).tag(src)
                }
                if !current.isEmpty && !sources.contains(current) {
                    Text(friendlyBindingLabel(current)).tag(current)
                }
            }
            if !param.description.isEmpty {
                Text(param.description)
                    .font(.caption2)
                    .foregroundStyle(.secondary)
            }
        }
    }

    private func friendlyBindingLabel(_ target: String) -> String {
        if target.hasPrefix("cell:") {
            let cid = String(target.dropFirst(5))
            if let src = store.sessionSnapshot.cell(id: cid) {
                return "#\(src.seq_num) \(src.title) (\(src.branch_id))"
            }
            return "Cell \(cid)"
        }
        if target.hasPrefix("gid:") {
            let gid = String(target.dropFirst(4))
            if let dt = store.datatypes.first(where: { $0.gid == gid }) {
                let title = dt.title.isEmpty ? dt.typeName : dt.title
                return "Project: \(title)"
            }
            return "GID \(gid.prefix(8))"
        }
        return target
    }

    private func modelParamSliderRow(cell: SessionCellModel, param: TVBModelParamInfo) -> some View {
        let lo = min(param.lo, param.hi)
        let hi = max(lo + 1e-4, param.hi)
        let subDict = cell.params["params"]?.objectValue ?? [:]
        let cur = subDict[param.name]?.doubleValue ?? param.defaultVal

        return VStack(alignment: .leading, spacing: 4) {
            HStack {
                Text(param.label.isEmpty ? param.name : "\(param.name) (\(param.label))")
                    .font(.subheadline.weight(.medium))
                Spacer()
                Text(String(format: "%.3g", cur))
                    .font(.caption.monospacedDigit())
                    .foregroundStyle(.tint)
            }
            Slider(
                value: Binding(
                    get: { max(lo, min(hi, cur)) },
                    set: { newVal in
                        store.setCellModelSubparam(cellId: cell.id, key: param.name, value: newVal)
                    }
                ),
                in: lo...hi
            )
            HStack {
                Text(String(format: "%.3g", lo))
                Spacer()
                Text(String(format: "%.3g", hi))
            }
            .font(.system(size: 10, design: .monospaced))
            .foregroundStyle(.tertiary)

            if !param.doc.isEmpty {
                Text(param.doc)
                    .font(.caption2)
                    .foregroundStyle(.secondary)
            }
        }
        .padding(.vertical, 2)
    }

    @ViewBuilder
    private func toolParamControl(cell: SessionCellModel, param: ToolParamSpecModel) -> some View {
        let current = cell.params[param.name] ?? param.defaultValue ?? .null

        if param.kind == "bool" {
            VStack(alignment: .leading, spacing: 4) {
                Toggle(param.label, isOn: Binding(
                    get: { current.boolValue ?? false },
                    set: { store.setCellParam(cellId: cell.id, paramName: param.name, value: .bool($0)) }
                ))
                if !param.description.isEmpty {
                    Text(param.description).font(.caption2).foregroundStyle(.secondary)
                }
            }
        } else if param.kind == "enum", let choices = param.choices, !choices.isEmpty {
            VStack(alignment: .leading, spacing: 4) {
                Picker(param.label, selection: Binding(
                    get: { current.stringValue ?? choices[0] },
                    set: { store.setCellParam(cellId: cell.id, paramName: param.name, value: .string($0)) }
                )) {
                    ForEach(choices, id: \.self) { ch in
                        Text(ch).tag(ch)
                    }
                }
                if !param.description.isEmpty {
                    Text(param.description).font(.caption2).foregroundStyle(.secondary)
                }
            }
        } else if param.kind == "float" {
            let cur = current.doubleValue ?? param.defaultValue?.doubleValue ?? 0.0
            let lo = param.has_range ? min(param.min, param.max) : min(cur - 5.0, 0.0)
            let hi = param.has_range ? max(lo + 1e-4, param.max) : max(cur + 5.0, 1.0)
            VStack(alignment: .leading, spacing: 4) {
                HStack {
                    Text(param.label).font(.subheadline.weight(.medium))
                    Spacer()
                    Text(String(format: "%.3g", cur))
                        .font(.caption.monospacedDigit())
                        .foregroundStyle(.tint)
                }
                Slider(
                    value: Binding(
                        get: { max(lo, min(hi, cur)) },
                        set: { store.setCellParam(cellId: cell.id, paramName: param.name, value: .double($0)) }
                    ),
                    in: lo...hi
                )
                HStack {
                    Text(String(format: "%.3g", lo))
                    Spacer()
                    Text(String(format: "%.3g", hi))
                }
                .font(.system(size: 10, design: .monospaced))
                .foregroundStyle(.tertiary)
                if !param.description.isEmpty {
                    Text(param.description).font(.caption2).foregroundStyle(.secondary)
                }
            }
            .padding(.vertical, 2)
        } else if param.kind == "int" {
            let cur = current.intValue ?? param.defaultValue?.intValue ?? 0
            let lo = param.has_range ? Int(min(param.min, param.max)) : min(cur - 10, 0)
            let hi = param.has_range ? max(lo + 1, Int(param.max)) : max(cur + 10, 10)
            VStack(alignment: .leading, spacing: 4) {
                HStack {
                    Text(param.label).font(.subheadline.weight(.medium))
                    Spacer()
                    Text("\(cur)")
                        .font(.caption.monospacedDigit())
                        .foregroundStyle(.tint)
                }
                if hi - lo <= 512 {
                    Slider(
                        value: Binding(
                            get: { Double(max(lo, min(hi, cur))) },
                            set: { store.setCellParam(cellId: cell.id, paramName: param.name, value: .int(Int($0.rounded()))) }
                        ),
                        in: Double(lo)...Double(hi),
                        step: 1
                    )
                } else {
                    Stepper("\(cur)", value: Binding(
                        get: { cur },
                        set: { store.setCellParam(cellId: cell.id, paramName: param.name, value: .int($0)) }
                    ), in: lo...hi)
                }
                if !param.description.isEmpty {
                    Text(param.description).font(.caption2).foregroundStyle(.secondary)
                }
            }
            .padding(.vertical, 2)
        } else if param.kind == "string" {
            VStack(alignment: .leading, spacing: 4) {
                HStack {
                    Text(param.label).font(.subheadline.weight(.medium))
                    Spacer()
                    TextField(param.name, text: Binding(
                        get: { current.stringValue ?? "" },
                        set: { store.setCellParam(cellId: cell.id, paramName: param.name, value: .string($0)) }
                    ))
                    .multilineTextAlignment(.trailing)
                    .font(.subheadline)
                    .foregroundStyle(.secondary)
                }
                if !param.description.isEmpty {
                    Text(param.description).font(.caption2).foregroundStyle(.secondary)
                }
            }
        }
    }

    private func logColor(for line: String) -> Color {
        if line.contains("ERROR") { return .red }
        if line.contains("OK ") || line.contains("OK(") { return .green }
        if line.contains("STALE") || line.contains("CANCELLED") { return .orange }
        if line.contains("Run ") || line.contains("Queued ") { return .blue }
        return .secondary
    }
}

// MARK: - Fuzzy Tool & Workflow Composer Sheet

private struct ToolComposerSheet: View {
    @Environment(TVBStore.self) private var store
    @Environment(\.dismiss) private var dismiss

    let initialQuery: String
    let anchorCellId: String
    let onSelect: (SuggestedToolItem) -> Void

    @State private var query: String = ""
    @State private var filterKind: Int = 0 // 0=All, 1=Tools, 2=Workflows

    private var results: [SuggestedToolItem] {
        let all = store.suggestNext(anchorCellId: anchorCellId, query: query)
        switch filterKind {
        case 1: return all.filter { !$0.is_workflow }
        case 2: return all.filter { $0.is_workflow }
        default: return all
        }
    }

    var body: some View {
        NavigationStack {
            VStack(spacing: 0) {
                Picker("Filter", selection: $filterKind) {
                    Text("All").tag(0)
                    Text("Tools (23)").tag(1)
                    Text("Workflows (6)").tag(2)
                }
                .pickerStyle(.segmented)
                .padding(.horizontal)
                .padding(.vertical, 8)

                List {
                    if results.isEmpty {
                        ContentUnavailableView.search(text: query)
                    } else {
                        ForEach(results) { item in
                            Button {
                                onSelect(item)
                                dismiss()
                            } label: {
                                VStack(alignment: .leading, spacing: 5) {
                                    HStack(spacing: 6) {
                                        Text(item.is_workflow ? "FLOW" : "TOOL")
                                            .font(.system(size: 10, weight: .bold, design: .monospaced))
                                            .foregroundStyle(.white)
                                            .padding(.horizontal, 6)
                                            .padding(.vertical, 2)
                                            .background(item.is_workflow ? Color.purple : Color.accentColor, in: Capsule())

                                        Text(item.title)
                                            .font(.subheadline.weight(.semibold))
                                            .foregroundStyle(.primary)
                                            .lineLimit(1)

                                        Spacer()

                                        if item.type_compatible {
                                            HStack(spacing: 3) {
                                                Image(systemName: "checkmark")
                                                    .font(.system(size: 9, weight: .bold))
                                                Text("auto-wires")
                                                    .font(.system(size: 10, weight: .semibold))
                                            }
                                            .foregroundStyle(.green)
                                            .padding(.horizontal, 7)
                                            .padding(.vertical, 2)
                                            .background(Color.green.opacity(0.14), in: Capsule())
                                        }
                                    }

                                    HStack(spacing: 6) {
                                        Text(item.id)
                                            .font(.system(size: 11, design: .monospaced))
                                            .foregroundStyle(.secondary)
                                        if !item.matched_input_hint.isEmpty {
                                            Text("· \(item.matched_input_hint)")
                                                .font(.system(size: 10, design: .monospaced))
                                                .foregroundStyle(.green)
                                                .lineLimit(1)
                                        }
                                    }

                                    if !item.description.isEmpty {
                                        Text(item.description)
                                            .font(.caption)
                                            .foregroundStyle(.secondary)
                                            .lineLimit(2)
                                    }
                                }
                                .padding(.vertical, 3)
                                .contentShape(Rectangle())
                            }
                            .buttonStyle(.plain)
                        }
                    }
                }
                .listStyle(.insetGrouped)
            }
            .navigationTitle("Add Tool or Workflow")
            .navigationBarTitleDisplayMode(.inline)
            .searchable(text: $query, placement: .navigationBarDrawer(displayMode: .always),
                        prompt: "Search 23 tools & 6 workflows (e.g. phase, sbi, fc)")
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("Close") { dismiss() }
                }
            }
            .onAppear {
                if !initialQuery.isEmpty {
                    query = initialQuery
                }
            }
        }
    }
}

// MARK: - Saved Sessions Sheet

private struct SavedSessionsSheet: View {
    @Environment(TVBStore.self) private var store
    @Environment(\.dismiss) private var dismiss

    @State private var newTitle = ""

    var body: some View {
        NavigationStack {
            List {
                Section {
                    HStack(spacing: 8) {
                        TextField("New session title (optional)", text: $newTitle)
                        Button {
                            let title = newTitle.trimmingCharacters(in: .whitespacesAndNewlines)
                            store.newSession(title: title.isEmpty ? "Untitled Session" : title)
                            newTitle = ""
                            dismiss()
                        } label: {
                            Label("New", systemImage: "plus")
                                .font(.subheadline.weight(.semibold))
                        }
                        .buttonStyle(.borderedProminent)
                        .controlSize(.small)
                    }
                }

                Section("Saved Sessions in Project (\(store.savedSessions.count))") {
                    if store.savedSessions.isEmpty {
                        Text("No saved sessions yet.")
                            .font(.subheadline)
                            .foregroundStyle(.secondary)
                    } else {
                        ForEach(store.savedSessions) { sess in
                            let isCurrent = sess.id == store.sessionSnapshot.session_id
                            Button {
                                store.loadSession(id: sess.id)
                                dismiss()
                            } label: {
                                HStack(spacing: 10) {
                                    VStack(alignment: .leading, spacing: 3) {
                                        HStack(spacing: 6) {
                                            Text("#\(sess.id.prefix(8))")
                                                .font(.caption.weight(.bold).monospaced())
                                                .foregroundStyle(.tint)
                                            Text(sess.title.isEmpty ? "Untitled Session" : sess.title)
                                                .font(.subheadline.weight(.semibold))
                                                .foregroundStyle(.primary)
                                                .lineLimit(1)
                                        }
                                        HStack(spacing: 8) {
                                            Label(sess.active_branch, systemImage: "arrow.triangle.branch")
                                            if !sess.updated_at.isEmpty {
                                                Text("· \(sess.updated_at)")
                                            }
                                        }
                                        .font(.caption2)
                                        .foregroundStyle(.secondary)
                                    }
                                    Spacer()
                                    if isCurrent {
                                        Image(systemName: "checkmark.circle.fill")
                                            .foregroundStyle(.tint)
                                    }
                                }
                                .contentShape(Rectangle())
                            }
                            .buttonStyle(.plain)
                        }
                    }
                }
            }
            .listStyle(.insetGrouped)
            .navigationTitle("Sessions")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button("Done") { dismiss() }
                }
            }
        }
    }
}

// MARK: - Full-Screen Interactive Plot Viewer Sheet

private struct FullScreenPlotSheet: View {
    @Environment(\.dismiss) private var dismiss
    let item: ExpandedPlotItem

    var body: some View {
        NavigationStack {
            VStack(spacing: 12) {
                Plot2DSceneView(scene: item.scene, showLegend: true, showTitle: true)
                    .padding(10)
                    .background(Color(.secondarySystemBackground), in: RoundedRectangle(cornerRadius: 16))
                    .padding(.horizontal, 14)

                if !item.scene.markers.isEmpty {
                    List(item.scene.markers) { m in
                        HStack(spacing: 10) {
                            Circle()
                                .fill(Plot2DSceneView.colorFromRGBA(m.color_rgba))
                                .frame(width: 10, height: 10)
                            VStack(alignment: .leading, spacing: 2) {
                                Text(m.label)
                                    .font(.subheadline.weight(.semibold))
                                if !m.detail.isEmpty {
                                    Text(m.detail)
                                        .font(.caption)
                                        .foregroundStyle(.secondary)
                                }
                            }
                            Spacer()
                            Text(String(format: "(%.3g, %.3g)", m.x, m.y))
                                .font(.caption.monospacedDigit())
                                .foregroundStyle(.tertiary)
                        }
                    }
                    .listStyle(.insetGrouped)
                    .frame(maxHeight: 220)
                }
            }
            .padding(.top, 8)
            .navigationTitle(item.title)
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button("Done") { dismiss() }
                }
            }
        }
    }
}
