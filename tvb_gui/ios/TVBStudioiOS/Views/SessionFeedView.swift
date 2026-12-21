//
//  SessionFeedView.swift
//  TVBStudioiOS
//
//  Touch-native Reactive Session Feed over tvb::workbench::SessionDAG.
//

import SwiftUI
import UniformTypeIdentifiers

// MARK: - Main Reactive Session Feed Tab

struct SessionFeedView: View {
    @Environment(TVBStore.self) private var store

    @State private var activeSheet: ActiveSheet? = nil
    @State private var activeAlert: ActiveAlert? = nil
    @State private var pendingPresentation: PendingPresentation? = nil
    @State private var alertTextBuffer: String = ""

    @State private var foldedCells: Set<String> = []
    @State private var twoUpCells: Set<String> = []
    @State private var activeSceneByCell: [String: Int] = [:]
    @State private var workflowCategory: WorkflowCategoryFilter = .all

    private enum WorkflowCategoryFilter: String, CaseIterable, Identifiable {
        case all = "All"
        case dynamics = "Dynamics"
        case mosaicSim = "Mosaic & Sim"
        case fitSBI = "Fit & SBI"
        var id: String { rawValue }

        func matches(_ wf: WorkflowSpecModel) -> Bool {
            switch self {
            case .all: return true
            case .dynamics: return wf.category == "dynamics"
            case .mosaicSim: return wf.category == "mosaic" || wf.category == "simulate"
            case .fitSBI: return wf.category == "fit" || wf.category == "sbi"
            }
        }
    }

    @State private var showFileImporter = false
    @State private var fileImportTargetCellId: String? = nil

    private enum ActiveSheet: Identifiable {
        case inspector(cellId: String)
        case composer(query: String)
        case savedSessions
        case projectLibrary
        case nodeAssigner(cellId: String)
        case modelParams(cellId: String)
        case paramSpace(cellId: String, axisIndex: Int)
        case expandedPlot(ExpandedPlotItem)

        var id: String {
            switch self {
            case .inspector(let cid): return "inspector:\(cid)"
            case .composer(let q): return "composer:\(q)"
            case .savedSessions: return "savedSessions"
            case .projectLibrary: return "projectLibrary"
            case .nodeAssigner(let cid): return "nodeAssigner:\(cid)"
            case .modelParams(let cid): return "modelParams:\(cid)"
            case .paramSpace(let cid, let ax): return "paramSpace:\(cid):\(ax)"
            case .expandedPlot(let item): return "plot:\(item.id.uuidString)"
            }
        }
    }

    private enum ActiveAlert: Identifiable {
        case renameSession(initial: String)
        case renameBranch(branchId: String, initial: String)
        case inlineTextEdit(InlineTextEditTarget, initial: String)

        var id: String {
            switch self {
            case .renameSession: return "renameSession"
            case .renameBranch(let bid, _): return "renameBranch:\(bid)"
            case .inlineTextEdit(let t, _): return "inlineEdit:\(t.id)"
            }
        }

        var title: String {
            switch self {
            case .renameSession: return "Rename Session"
            case .renameBranch: return "Rename Branch"
            case .inlineTextEdit(let t, _): return t.title
            }
        }

        var initialText: String {
            switch self {
            case .renameSession(let s): return s
            case .renameBranch(_, let s): return s
            case .inlineTextEdit(_, let s): return s
            }
        }

        var placeholder: String {
            switch self {
            case .renameSession: return "Session Title"
            case .renameBranch: return "Branch Name"
            case .inlineTextEdit: return "Name or label"
            }
        }
    }

    private enum PendingPresentation {
        case sheet(ActiveSheet)
        case fileImporter(targetCellId: String?)
        case alert(ActiveAlert)
    }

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
            feedScrollView
                .safeAreaInset(edge: .bottom, spacing: 0) {
                    dockedComposerBar
                }
                .navigationBarTitleDisplayMode(.inline)
                .toolbar {
                    sessionToolbarContent
                }
                .sheet(item: $activeSheet, onDismiss: handlePendingPresentation) { sheet in
                    sheetContent(for: sheet)
                }
                .fileImporter(
                    isPresented: $showFileImporter,
                    allowedContentTypes: [.data, .archive, .zip, .commaSeparatedText, .plainText, .gzip],
                    allowsMultipleSelection: false
                ) { result in
                    let targetCell = fileImportTargetCellId
                    fileImportTargetCellId = nil
                    switch result {
                    case .success(let urls):
                        if let url = urls.first {
                            store.importFileIntoCell(cellId: targetCell, url: url)
                        }
                    case .failure(let err):
                        Haptics.warning()
                        store.showToast("Could not open file: \(err.localizedDescription)", isError: true)
                    }
                }
                .alert(
                    activeAlert?.title ?? "",
                    isPresented: Binding(
                        get: { activeAlert != nil },
                        set: { if !$0 { activeAlert = nil } }
                    ),
                    presenting: activeAlert
                ) { alert in
                    TextField(alert.placeholder, text: $alertTextBuffer)
                    Button("Save") {
                        commitAlert(alert)
                        activeAlert = nil
                    }
                    Button("Cancel", role: .cancel) {
                        activeAlert = nil
                    }
                } message: { alert in
                    alertMessage(for: alert)
                }
                .onChange(of: store.sessionSnapshot.session_id) { _, _ in
                    foldedCells.removeAll()
                    twoUpCells.removeAll()
                    activeSceneByCell.removeAll()
                }
                .onAppear(perform: handleLaunchTriggers)
        }
    }

    private func presentAlert(_ alert: ActiveAlert) {
        alertTextBuffer = alert.initialText
        activeAlert = alert
    }

    private func transitionFromSheet(to next: PendingPresentation) {
        pendingPresentation = next
        activeSheet = nil
    }

    private func handlePendingPresentation() {
        guard let next = pendingPresentation else { return }
        pendingPresentation = nil
        switch next {
        case .sheet(let sheet):
            activeSheet = sheet
        case .fileImporter(let targetCellId):
            fileImportTargetCellId = targetCellId
            showFileImporter = true
        case .alert(let alert):
            presentAlert(alert)
        }
    }

    @ViewBuilder
    private func sheetContent(for sheet: ActiveSheet) -> some View {
        switch sheet {
        case .inspector(let cellId):
            CellInspectorSheet(
                cellId: cellId,
                onOpenNodeAssigner: {
                    transitionFromSheet(to: .sheet(.nodeAssigner(cellId: cellId)))
                },
                onOpenModelParams: {
                    transitionFromSheet(to: .sheet(.modelParams(cellId: cellId)))
                },
                onOpenParamSpace: { axisIdx in
                    transitionFromSheet(to: .sheet(.paramSpace(cellId: cellId, axisIndex: axisIdx)))
                },
                onOpenFileImporter: {
                    transitionFromSheet(to: .fileImporter(targetCellId: cellId))
                }
            )
            .presentationDetents([.medium, .large])
            .presentationDragIndicator(.visible)

        case .composer(let query):
            ToolComposerSheet(
                initialQuery: query,
                anchorCellId: activeCells.last?.id ?? ""
            ) { item in
                if item.id == "data.import_file" {
                    insertSuggestedItem(item, fromSheet: true)
                } else {
                    activeSheet = nil
                    insertSuggestedItem(item, fromSheet: false)
                }
            }
            .presentationDetents([.large])
            .presentationDragIndicator(.visible)

        case .savedSessions:
            SavedSessionsSheet(onRequestRenameCurrent: {
                transitionFromSheet(to: .alert(.renameSession(initial: store.sessionSnapshot.title)))
            })
            .presentationDetents([.medium, .large])
            .presentationDragIndicator(.visible)

        case .projectLibrary:
            ProjectLibrarySheet()
                .presentationDetents([.medium, .large])
                .presentationDragIndicator(.visible)

        case .nodeAssigner(let cellId):
            NodeAssignerSheet(cellId: cellId)
                .presentationDetents([.large])
                .presentationDragIndicator(.visible)

        case .modelParams(let cellId):
            ModelParamEditorSheet(cellId: cellId)
                .presentationDetents([.medium, .large])
                .presentationDragIndicator(.visible)

        case .paramSpace(let cellId, let axisIndex):
            ParamSpacePickerSheet(cellId: cellId, axisIndex: axisIndex)
                .presentationDetents([.medium, .large])
                .presentationDragIndicator(.visible)

        case .expandedPlot(let item):
            FullScreenPlotSheet(item: item)
        }
    }

    @ViewBuilder
    private func alertMessage(for alert: ActiveAlert) -> some View {
        switch alert {
        case .renameSession:
            Text("Update the human title for session \(shortSessionHash).")
        case .renameBranch:
            Text("Rename branch '\(activeBranchName)'.")
        case .inlineTextEdit:
            EmptyView()
        }
    }

    private func commitAlert(_ alert: ActiveAlert) {
        let trimmed = alertTextBuffer.trimmingCharacters(in: .whitespacesAndNewlines)
        switch alert {
        case .renameSession:
            store.setSessionTitle(trimmed)
        case .renameBranch(let branchId, _):
            store.renameBranch(branchId: branchId, name: trimmed)
        case .inlineTextEdit(let target, _):
            store.setCellParam(
                cellId: target.cellId,
                paramName: target.paramName,
                value: .string(trimmed)
            )
            Haptics.success()
        }
    }

    private var feedScrollView: some View {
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
                            cellCardView(for: cell)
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
    }

    private func cellCardView(for cell: SessionCellModel) -> some View {
        SessionCellCard(
            cell: cell,
            spec: store.toolSpecsById[cell.tool_id],
            isFocused: store.focusedCellId == cell.id,
            isFolded: foldedCells.contains(cell.id),
            isTwoUp: twoUpCells.contains(cell.id),
            activeSceneIndex: Binding(
                get: { activeSceneByCell[cell.id] ?? cell.active_scene_idx },
                set: { activeSceneByCell[cell.id] = $0 }
            ),
            onSelect: {
                store.focusedCellId = cell.id
            },
            onRun: {
                store.runCell(cellId: cell.id, cascade: true)
            },
            onFork: {
                store.forkBranch(afterCellId: cell.id)
            },
            onInspect: {
                store.focusedCellId = cell.id
                activeSheet = .inspector(cellId: cell.id)
            },
            onToggleFold: {
                if foldedCells.contains(cell.id) {
                    foldedCells.remove(cell.id)
                } else {
                    foldedCells.insert(cell.id)
                }
                Haptics.light()
            },
            onToggleTwoUp: {
                if twoUpCells.contains(cell.id) {
                    twoUpCells.remove(cell.id)
                } else {
                    twoUpCells.insert(cell.id)
                }
                Haptics.selection()
            },
            onDelete: {
                store.removeCell(cellId: cell.id)
            },
            onExpandScene: { scene, onTap in
                activeSheet = .expandedPlot(ExpandedPlotItem(
                    title: "#\(cell.seq_num) \(cell.title)",
                    scene: scene,
                    onTapCoordinate: onTap
                ))
            },
            onOpenNodeAssigner: {
                store.focusedCellId = cell.id
                activeSheet = .nodeAssigner(cellId: cell.id)
            },
            onOpenModelParams: {
                store.focusedCellId = cell.id
                activeSheet = .modelParams(cellId: cell.id)
            },
            onOpenParamSpace: { axisIdx in
                store.focusedCellId = cell.id
                activeSheet = .paramSpace(cellId: cell.id, axisIndex: axisIdx)
            },
            onOpenFileImporter: {
                store.focusedCellId = cell.id
                fileImportTargetCellId = cell.id
                showFileImporter = true
            },
            onEditTextParam: { paramName, title, currentVal in
                store.focusedCellId = cell.id
                presentAlert(.inlineTextEdit(
                    InlineTextEditTarget(
                        cellId: cell.id,
                        paramName: paramName,
                        title: title
                    ),
                    initial: currentVal
                ))
            }
        )
    }

    @ToolbarContentBuilder
    private var sessionToolbarContent: some ToolbarContent {
        ToolbarItem(placement: .topBarLeading) {
            Button {
                store.refreshSavedSessions()
                activeSheet = .savedSessions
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
                Button {
                    presentAlert(.renameBranch(
                        branchId: store.sessionSnapshot.active_branch_id,
                        initial: activeBranchName
                    ))
                } label: {
                    Label("Rename Branch...", systemImage: "pencil")
                }
                Button {
                    presentAlert(.renameSession(initial: store.sessionSnapshot.title))
                } label: {
                    Label("Rename Session...", systemImage: "text.cursor")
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

            Button {
                store.refreshProjectLibrary()
                activeSheet = .projectLibrary
            } label: {
                Image(systemName: "books.vertical")
                    .font(.subheadline.weight(.semibold))
            }
            .accessibilityLabel("Project Library")

            autoRerunPolicyMenu
        }
    }

    private func handleLaunchTriggers() {
        if let cid = store.inspectorCellIdOnLaunch {
            store.inspectorCellIdOnLaunch = nil
            activeSheet = .inspector(cellId: cid)
            return
        }
        if store.openComposerOnLaunch {
            store.openComposerOnLaunch = false
            let q = store.initialComposerQuery
            store.initialComposerQuery = ""
            activeSheet = .composer(query: q)
            return
        }
        if store.openLibraryOnLaunch {
            store.openLibraryOnLaunch = false
            store.refreshProjectLibrary()
            activeSheet = .projectLibrary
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

    // MARK: - Two-Zone Empty Welcome (Start from Scratch + Template Workflows)

    private var emptySessionHero: some View {
        VStack(alignment: .leading, spacing: 16) {
            VStack(alignment: .leading, spacing: 6) {
                HStack(spacing: 10) {
                    Image(systemName: "sparkles.rectangle.stack.fill")
                        .font(.title2)
                        .foregroundStyle(.tint)
                    VStack(alignment: .leading, spacing: 1) {
                        Text(store.sessionSnapshot.title.isEmpty ? "Reactive TVB Session" : store.sessionSnapshot.title)
                            .font(.title3.weight(.bold))
                            .lineLimit(1)
                        Text("Granular Workbench · \(store.toolSpecs.count) tools · \(store.workflowCount) flows")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                }
                Text("Assemble custom connectomes, named neural mass regimes, multi-subnetwork Mosaics, bifurcation maps, sweeps & SBI.")
                    .font(.subheadline)
                    .foregroundStyle(.secondary)
            }
            .padding(16)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(Color(.secondarySystemGroupedBackground), in: RoundedRectangle(cornerRadius: 18))

            // Zone 1 — Start from Scratch
            Text("Start from Scratch")
                .font(.footnote.weight(.semibold))
                .foregroundStyle(.secondary)
                .textCase(.uppercase)
                .padding(.horizontal, 4)

            LazyVGrid(columns: [GridItem(.flexible(), spacing: 10), GridItem(.flexible(), spacing: 10)], spacing: 10) {
                scratchCard(
                    title: "Load TVB 76",
                    subtitle: "76-region human connectome",
                    icon: "icloud.and.arrow.down.fill",
                    tint: .blue
                ) {
                    store.addCell(toolId: "data.load_tvb_dataset", params: ["dataset": "conn_76"], afterCellId: "", autoRun: true)
                }

                scratchCard(
                    title: "Import File",
                    subtitle: ".npz · .zip · .h5",
                    icon: "doc.badge.plus",
                    tint: .green
                ) {
                    fileImportTargetCellId = nil
                    showFileImporter = true
                }

                scratchCard(
                    title: "Neural Regime",
                    subtitle: "Configure mass model",
                    icon: "waveform.path.ecg",
                    tint: .pink
                ) {
                    store.addCell(toolId: "model.configure", params: ["preset": "MPR_Bistable"], afterCellId: "", autoRun: true)
                }

                scratchCard(
                    title: "New Connectome",
                    subtitle: "Synthetic N-region graph",
                    icon: "circle.grid.cross.fill",
                    tint: .teal
                ) {
                    store.addCell(toolId: "conn.synthetic", params: [:], afterCellId: "", autoRun: true)
                }
            }

            // Zone 2 — Template Workflows (dynamic from store.workflows)
            VStack(alignment: .leading, spacing: 8) {
                HStack {
                    Text("Template Workflows")
                        .font(.footnote.weight(.semibold))
                        .foregroundStyle(.secondary)
                        .textCase(.uppercase)
                    Spacer()
                    Text("\(filteredWorkflows.count)/\(store.workflows.count)")
                        .font(.caption2.monospacedDigit())
                        .foregroundStyle(.tertiary)
                }
                .padding(.horizontal, 4)

                ScrollView(.horizontal, showsIndicators: false) {
                    HStack(spacing: 7) {
                        ForEach(WorkflowCategoryFilter.allCases) { cat in
                            let selected = (workflowCategory == cat)
                            Button {
                                workflowCategory = cat
                                Haptics.selection()
                            } label: {
                                Text(cat.rawValue)
                                    .font(.caption.weight(selected ? .semibold : .medium))
                                    .foregroundStyle(selected ? .white : .primary)
                                    .padding(.horizontal, 11)
                                    .padding(.vertical, 6)
                                    .background(
                                        selected ? Color.accentColor : Color(.secondarySystemFill),
                                        in: Capsule()
                                    )
                            }
                            .buttonStyle(.plain)
                        }
                    }
                    .padding(.horizontal, 2)
                }
            }
            .padding(.top, 2)

            ForEach(filteredWorkflows) { wf in
                let style = workflowVisualStyle(for: wf.category)
                quickStartCard(
                    title: wf.title,
                    subtitle: wf.description,
                    icon: style.icon,
                    tint: style.tint,
                    badge: "\(wf.steps.count) Cells · \(wf.category.capitalized)"
                ) {
                    store.addWorkflow(workflowId: wf.id, afterCellId: "", autoRun: true)
                }
            }

            quickStartCard(
                title: "Synthetic Brain Kit + 3D",
                subtitle: "Create 16-region connectome, cortical sphere & interactive Metal 3D Brain",
                icon: "brain.head.profile",
                tint: .blue,
                badge: "2 Cells · Metal 3D"
            ) {
                _ = store.addCell(toolId: "data.create_synthetic_kit", afterCellId: "", autoRun: true)
                store.addCell(toolId: "viz.brain", params: ["mode": "surface"], afterCellId: "", autoRun: true)
            }
        }
        .padding(.top, 4)
    }

    private var filteredWorkflows: [WorkflowSpecModel] {
        store.workflows.filter { workflowCategory.matches($0) }
    }

    private func workflowVisualStyle(for category: String) -> (icon: String, tint: Color) {
        switch category {
        case "dynamics": return ("waveform.path.ecg.rectangle", .indigo)
        case "mosaic": return ("square.grid.2x2.fill", .purple)
        case "simulate": return ("waveform.path", .blue)
        case "fit": return ("scope", .orange)
        case "sbi": return ("sparkles", .pink)
        default: return ("square.stack.3d.up.fill", .teal)
        }
    }

    private func scratchCard(
        title: String,
        subtitle: String,
        icon: String,
        tint: Color,
        action: @escaping () -> Void
    ) -> some View {
        Button(action: action) {
            VStack(alignment: .leading, spacing: 8) {
                Image(systemName: icon)
                    .font(.title3.weight(.semibold))
                    .foregroundStyle(.white)
                    .frame(width: 38, height: 38)
                    .background(tint.gradient, in: RoundedRectangle(cornerRadius: 10))

                VStack(alignment: .leading, spacing: 2) {
                    Text(title)
                        .font(.subheadline.weight(.semibold))
                        .foregroundStyle(.primary)
                        .lineLimit(1)
                    Text(subtitle)
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                        .lineLimit(2)
                        .multilineTextAlignment(.leading)
                }
            }
            .padding(12)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(Color(.secondarySystemGroupedBackground), in: RoundedRectangle(cornerRadius: 15))
        }
        .buttonStyle(.plain)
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
                    activeSheet = .composer(query: "")
                } label: {
                    HStack(spacing: 8) {
                        Image(systemName: "plus.circle.fill")
                            .font(.title3)
                            .foregroundStyle(.tint)
                        Text("Add tool or workflow...")
                            .font(.subheadline)
                            .foregroundStyle(.secondary)
                        Spacer()
                        Text("\(store.toolSpecs.count) tools · \(store.workflowCount) flows")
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

    private func insertSuggestedItem(_ item: SuggestedToolItem, fromSheet: Bool = false) {
        // Always append to tail (`afterCellId: ""`) so incremental Mosaic pipes never accidentally split.
        if item.is_workflow {
            store.addWorkflow(workflowId: item.id, afterCellId: "", autoRun: true)
        } else if item.id == "data.import_file" {
            let cid = store.addCell(toolId: item.id, afterCellId: "", autoRun: false)
            if fromSheet {
                transitionFromSheet(to: .fileImporter(targetCellId: cid))
            } else {
                fileImportTargetCellId = cid
                showFileImporter = true
            }
        } else {
            store.addCell(toolId: item.id, afterCellId: "", autoRun: true)
        }
    }
}

private struct InlineTextEditTarget: Identifiable {
    var id: String { "\(cellId)-\(paramName)" }
    let cellId: String
    let paramName: String
    let title: String
}

private struct ExpandedPlotItem: Identifiable {
    let id = UUID()
    let title: String
    let scene: WBPlot2DScene
    let onTapCoordinate: ((Double, Double) -> Void)?
}

private struct PlotProbe: Equatable {
    let x: Double
    let y: Double
    let sceneIdx: Int
}

// MARK: - Reactive Session Cell Card

private struct SessionCellCard: View {
    @Environment(TVBStore.self) private var store

    let cell: SessionCellModel
    let spec: ToolSpecModel?
    let isFocused: Bool
    let isFolded: Bool
    let isTwoUp: Bool
    @Binding var activeSceneIndex: Int

    let onSelect: () -> Void
    let onRun: () -> Void
    let onFork: () -> Void
    let onInspect: () -> Void
    let onToggleFold: () -> Void
    let onToggleTwoUp: () -> Void
    let onDelete: () -> Void
    let onExpandScene: (WBPlot2DScene, ((Double, Double) -> Void)?) -> Void
    let onOpenNodeAssigner: () -> Void
    let onOpenModelParams: () -> Void
    let onOpenParamSpace: (Int) -> Void
    let onOpenFileImporter: () -> Void
    let onEditTextParam: (String, String, String) -> Void

    @State private var plotProbe: PlotProbe? = nil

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

                if let mosaicSummary = MosaicSummaryInfo.parse(from: cell) {
                    MosaicPipelineBannerView(
                        cell: cell,
                        summary: mosaicSummary,
                        onOpenNodeAssigner: onOpenNodeAssigner
                    )
                }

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
            .disabled(cell.isRunningOrQueued)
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
                iconButton(systemImage: "play.fill", tint: .accentColor, label: "Run", disabled: cell.isRunningOrQueued, action: onRun)
                iconButton(systemImage: "arrow.triangle.branch", tint: .purple, label: "Fork", action: onFork)
                iconButton(systemImage: "info.circle", tint: .secondary, label: "Inspect", action: onInspect)
            }
        }
    }

    private func iconButton(
        systemImage: String,
        tint: Color,
        label: String,
        disabled: Bool = false,
        action: @escaping () -> Void
    ) -> some View {
        Button(action: action) {
            Image(systemName: systemImage)
                .font(.system(size: 13, weight: .semibold))
                .foregroundStyle(disabled ? tint.opacity(0.35) : tint)
                .frame(width: 28, height: 28)
                .background(Color(.tertiarySystemFill), in: Circle())
        }
        .buttonStyle(.plain)
        .disabled(disabled)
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
            case openNodeAssigner
            case openModelParams
            case openParamSpace(axisIndex: Int)
            case openFileImporter
            case editText(paramName: String, title: String, current: String)
            case toggleBool(paramName: String, current: Bool)
            case cycleEnum(paramName: String, current: String, choices: [String])
            case cyclePreset(current: String, choices: [String])
            case cycleModel(current: String, choices: [String])
        }
    }

    private func formatBindingTarget(_ target: String) -> String {
        if target.isEmpty { return "auto" }
        if target.hasPrefix("cell:") {
            let cid = String(target.dropFirst(5))
            if let src = store.sessionSnapshot.cell(id: cid) {
                return "#\(src.seq_num)"
            }
            return cid
        }
        if target.hasPrefix("gid:") {
            let g = String(target.dropFirst(4))
            if let lib = store.projectLibrary.first(where: { $0.gid == g }) {
                return String(lib.displayName.prefix(12))
            }
            return String(g.prefix(6))
        }
        return target
    }

    private func stripUUIDPrefix(_ filename: String) -> String {
        // Strip either full 36-char UUID_ prefix or legacy 8-hex-char_ prefix
        if let underIdx = filename.firstIndex(of: "_") {
            let prefix = String(filename[..<underIdx])
            let remainder = String(filename[filename.index(after: underIdx)...])
            if !remainder.isEmpty {
                if UUID(uuidString: prefix) != nil {
                    return remainder
                }
                if prefix.count == 8 && prefix.allSatisfy({ $0.isHexDigit }) {
                    return remainder
                }
            }
        }
        return filename
    }

    private func buildInlineChips() -> [ParamChip] {
        var out: [ParamChip] = []
        var consumedParams: Set<String> = []
        var consumedBindings: Set<String> = []

        // 0. Specialized Granular Action Chips per Tool
        if cell.tool_id == "mosaic.add_subnetwork" {
            let nameVal = cell.params["name"]?.stringValue ?? ""
            out.append(ParamChip(
                id: "sn_name",
                label: "Name: \(nameVal.isEmpty ? "auto" : nameVal)",
                tint: .purple,
                isToggleable: false,
                action: .editText(paramName: "name", title: "Subnetwork Name", current: nameVal)
            ))
            consumedParams.insert("name")

            let nodesDisplay: String = {
                if let explicit = cell.params["nodes"]?.stringValue, !explicit.isEmpty {
                    return explicit.count > 14 ? String(explicit.prefix(12)) + "…" : explicit
                }
                if let ms = MosaicSummaryInfo.parse(from: cell), let last = ms.subnets.last {
                    return "\(last.nNodes)n"
                }
                return "auto"
            }()
            out.append(ParamChip(
                id: "sn_nodes",
                label: "Nodes: \(nodesDisplay)",
                tint: .orange,
                isToggleable: false,
                action: .openNodeAssigner
            ))
            consumedParams.insert("nodes")
            consumedParams.insert("node_start")
            consumedParams.insert("node_end")

            out.append(ParamChip(
                id: "sn_mparams",
                label: "Params (\(store.activeModelName(for: cell).prefix(6)))",
                tint: .teal,
                isToggleable: false,
                action: .openModelParams
            ))
        } else if cell.tool_id == "model.configure" {
            let lblVal = cell.params["label"]?.stringValue ?? ""
            out.append(ParamChip(
                id: "mc_label",
                label: "Label: \(lblVal.isEmpty ? "auto" : lblVal)",
                tint: .pink,
                isToggleable: false,
                action: .editText(paramName: "label", title: "Regime Label", current: lblVal)
            ))
            consumedParams.insert("label")

            let regimeTarget = cell.input_bindings["dyn_range"] ?? ""
            out.append(ParamChip(
                id: "mc_regime",
                label: "regime ← \(formatBindingTarget(regimeTarget))",
                tint: .indigo,
                isToggleable: false,
                action: .openInspector
            ))
            consumedBindings.insert("dyn_range")

            out.append(ParamChip(
                id: "mc_mparams",
                label: "Params",
                tint: .teal,
                isToggleable: false,
                action: .openModelParams
            ))
        } else if cell.tool_id.hasPrefix("dyn.") {
            let regimeTarget = cell.input_bindings["dyn_range"] ?? ""
            out.append(ParamChip(
                id: "dyn_regime",
                label: "regime ← \(formatBindingTarget(regimeTarget))",
                tint: .indigo,
                isToggleable: false,
                action: .openInspector
            ))
            consumedBindings.insert("dyn_range")

            out.append(ParamChip(
                id: "dyn_mparams",
                label: "Params",
                tint: .teal,
                isToggleable: false,
                action: .openModelParams
            ))
            if cell.tool_id == "dyn.phase_plane_2d" {
                let lblVal = cell.params["label"]?.stringValue ?? ""
                out.append(ParamChip(
                    id: "dyn_label",
                    label: "Label: \(lblVal.isEmpty ? "auto" : lblVal)",
                    tint: .pink,
                    isToggleable: false,
                    action: .editText(paramName: "label", title: "Regime Label", current: lblVal)
                ))
                consumedParams.insert("label")
            }
        } else if cell.tool_id == "mosaic.add_projection" {
            let bidir = cell.params["bidirectional"]?.boolValue ?? false
            out.append(ParamChip(
                id: "proj_bidir",
                label: bidir ? "Bidirectional: ON" : "Bidirectional: OFF",
                tint: bidir ? .green : .secondary,
                isToggleable: true,
                action: .toggleBool(paramName: "bidirectional", current: bidir)
            ))
            consumedParams.insert("bidirectional")

            let nameVal = cell.params["name"]?.stringValue ?? ""
            out.append(ParamChip(
                id: "proj_name",
                label: "Name: \(nameVal.isEmpty ? "auto" : nameVal)",
                tint: .purple,
                isToggleable: false,
                action: .editText(paramName: "name", title: "Projection Name", current: nameVal)
            ))
            consumedParams.insert("name")
        } else if cell.tool_id == "param.space" {
            let axes = cell.payload["parameter_space"]?.objectValue?["axes"]?.arrayValue ?? []
            let k0 = cell.params["axis0_key"]?.stringValue
                ?? (axes.first?.objectValue?["key"]?.stringValue ?? "auto")
            let k1Raw = cell.params["axis1_key"]?.stringValue
                ?? (axes.count > 1 ? axes[1].objectValue?["key"]?.stringValue : nil)
                ?? (axes.count == 1 ? "none" : "auto")
            out.append(ParamChip(
                id: "ps_ax0",
                label: "Axis 0: \(k0.isEmpty ? "auto" : k0)",
                tint: .blue,
                isToggleable: false,
                action: .openParamSpace(axisIndex: 0)
            ))
            out.append(ParamChip(
                id: "ps_ax1",
                label: "Axis 1: \(k1Raw.isEmpty ? "auto" : k1Raw)",
                tint: .indigo,
                isToggleable: false,
                action: .openParamSpace(axisIndex: 1)
            ))
            let seedDyn = cell.params["seed_from_dyn"]?.boolValue ?? true
            out.append(ParamChip(
                id: "ps_seed",
                label: "Seed Dyn: \(seedDyn ? "ON" : "OFF")",
                tint: seedDyn ? .green : .secondary,
                isToggleable: true,
                action: .toggleBool(paramName: "seed_from_dyn", current: seedDyn)
            ))
            consumedParams.formUnion(["axis0_key", "axis1_key", "seed_from_dyn"])
        } else if cell.tool_id == "data.import_file" {
            let p = cell.params["path"]?.stringValue ?? ""
            let rawName = p.isEmpty ? "Choose File..." : URL(fileURLWithPath: p).lastPathComponent
            let fname = p.isEmpty ? rawName : stripUUIDPrefix(rawName)
            out.append(ParamChip(
                id: "imp_file",
                label: "File: \(fname.count > 18 ? String(fname.prefix(16)) + "…" : fname)",
                tint: .green,
                isToggleable: false,
                action: .openFileImporter
            ))
            consumedParams.insert("path")
        } else if cell.tool_id == "fit.bayesian_posterior" {
            let p0 = cell.params["param0_key"]?.stringValue ?? "model.a"
            let p1 = cell.params["param1_key"]?.stringValue ?? "coupling_scale"
            out.append(ParamChip(
                id: "fit_p0",
                label: "P0: \(p0)",
                tint: .blue,
                isToggleable: false,
                action: .openParamSpace(axisIndex: 0)
            ))
            out.append(ParamChip(
                id: "fit_p1",
                label: "P1: \(p1)",
                tint: .indigo,
                isToggleable: false,
                action: .openParamSpace(axisIndex: 1)
            ))
            consumedParams.formUnion(["param0_key", "param1_key"])
        } else if cell.tool_id == "fit.run_adjoint" || cell.tool_id == "fit.score_sweep" {
            let pp = cell.params["param_path"]?.stringValue ?? "model.I"
            out.append(ParamChip(
                id: "fit_pp",
                label: "Param: \(pp)",
                tint: .blue,
                isToggleable: false,
                action: .openParamSpace(axisIndex: 2)
            ))
            consumedParams.insert("param_path")
        }

        // 1. Input bindings (e.g. [mosaic ← #1])
        for (port, target) in cell.input_bindings.sorted(by: { $0.key < $1.key }) {
            if consumedBindings.contains(port) { continue }
            let shortPort = port.replacingOccurrences(of: "_gid", with: "")
            let targetDisplay = formatBindingTarget(target)
            out.append(ParamChip(
                id: "bind_\(port)",
                label: "\(shortPort) ← \(targetDisplay)",
                tint: .indigo,
                isToggleable: false,
                action: .openInspector
            ))
        }

        // 2. Nested model sub-params (e.g. eta: -5.0, J: 15.0)
        let subDict = cell.params["params"]?.objectValue ?? cell.params["model_params"]?.objectValue
        if let sub = subDict {
            for key in sub.keys.sorted().prefix(4) {
                guard let val = sub[key] else { continue }
                out.append(ParamChip(
                    id: "mparam_\(key)",
                    label: "\(key): \(val.compactDisplay)",
                    tint: .teal,
                    isToggleable: false,
                    action: .openModelParams
                ))
            }
        }

        // 3. ToolSpec parameters (non-binding, non-empty, visible_when filtered)
        if let spec {
            for p in spec.params where p.kind != "datatype_ref"
                && !consumedParams.contains(p.name)
                && isParamVisible(p, params: cell.params, spec: spec) {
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
                    if p.name == "preset" && cell.tool_id == "model.configure" {
                        out.append(ParamChip(
                            id: "p_\(p.name)",
                            label: "preset: \(cur)",
                            tint: .blue,
                            isToggleable: true,
                            action: .cyclePreset(current: cur, choices: choices)
                        ))
                    } else if p.name == "model" &&
                                (cell.tool_id == "model.configure" ||
                                 cell.tool_id == "mosaic.add_subnetwork" ||
                                 cell.tool_id.hasPrefix("dyn.") ||
                                 cell.tool_id.hasPrefix("fit.")) {
                        let displayedModel = store.activeModelName(for: cell)
                        out.append(ParamChip(
                            id: "p_\(p.name)",
                            label: "model: \(displayedModel)",
                            tint: .blue,
                            isToggleable: true,
                            action: .cycleModel(current: displayedModel, choices: choices)
                        ))
                    } else {
                        out.append(ParamChip(
                            id: "p_\(p.name)",
                            label: "\(p.name): \(cur)",
                            tint: .blue,
                            isToggleable: true,
                            action: .cycleEnum(paramName: p.name, current: cur, choices: choices)
                        ))
                    }
                } else {
                    out.append(ParamChip(
                        id: "p_\(p.name)",
                        label: "\(p.name): \(val.compactDisplay)",
                        tint: .primary,
                        isToggleable: false,
                        action: .openInspector
                    ))
                }
                if out.count >= 10 { break }
            }
        }

        return out
    }

    private func handleChipTap(_ chip: ParamChip) {
        switch chip.action {
        case .openInspector:
            onInspect()
        case .openNodeAssigner:
            Haptics.selection()
            onOpenNodeAssigner()
        case .openModelParams:
            Haptics.selection()
            onOpenModelParams()
        case .openParamSpace(let axisIdx):
            Haptics.selection()
            onOpenParamSpace(axisIdx)
        case .openFileImporter:
            Haptics.selection()
            onOpenFileImporter()
        case .editText(let paramName, let title, let current):
            Haptics.selection()
            onEditTextParam(paramName, title, current)
        case .toggleBool(let name, let cur):
            Haptics.selection()
            store.setCellParam(cellId: cell.id, paramName: name, value: .bool(!cur))
        case .cycleEnum(let name, let cur, let choices):
            Haptics.selection()
            let idx = choices.firstIndex(of: cur) ?? -1
            let next = choices[(idx + 1) % choices.count]
            store.setCellParam(cellId: cell.id, paramName: name, value: .string(next))
        case .cyclePreset(let cur, let choices):
            Haptics.selection()
            let idx = choices.firstIndex(of: cur) ?? -1
            let next = choices[(idx + 1) % choices.count]
            store.setCellPreset(cellId: cell.id, preset: next)
        case .cycleModel(let cur, let choices):
            Haptics.selection()
            let idx = choices.firstIndex(of: cur) ?? -1
            let next = choices[(idx + 1) % choices.count]
            store.setCellModel(cellId: cell.id, model: next)
        }
    }

    // MARK: Plot2DScene Body

    private func sceneTabTitle(_ sc: WBPlot2DScene, index: Int) -> String {
        if let tl = sc.tab_label, !tl.isEmpty { return shortTabLabel(tl) }
        if !sc.title.isEmpty { return shortTabLabel(sc.title) }
        return "Plot \(index + 1)"
    }

    private func makePlotTapHandler(sceneIdx: Int) -> ((Double, Double) -> Void)? {
        if cell.tool_id == "dyn.phase_plane_2d" {
            return { x, y in
                var seeds = cell.params["orbit_seeds"]?.arrayValue ?? []
                if seeds.count >= 12 {
                    seeds.removeFirst(seeds.count - 11)
                }
                seeds.append(.array([.double(x), .double(y)]))
                Haptics.light()
                store.setCellParams(cellId: cell.id, patch: ["orbit_seeds": .array(seeds)])
            }
        }
        if cell.tool_id == "dyn.continue_1d" ||
            cell.tool_id == "dyn.continue_codim2" ||
            cell.tool_id == "explore.run_sweep" {
            return { x, y in
                Haptics.light()
                plotProbe = PlotProbe(x: x, y: y, sceneIdx: sceneIdx)
            }
        }
        return nil
    }

    @ViewBuilder
    private func sceneBadgesStrip(_ badges: [WBPlotBadge]?) -> some View {
        if let badges, !badges.isEmpty {
            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 6) {
                    ForEach(badges) { b in
                        let col = Plot2DSceneView.colorFromRGBA(b.color_rgba ?? 0x38BDF8FF)
                        HStack(spacing: 3) {
                            Text(b.label)
                                .font(.system(size: 10, weight: .medium))
                                .foregroundStyle(.secondary)
                            Text(b.value)
                                .font(.system(size: 10, weight: .bold, design: .monospaced))
                                .foregroundStyle(col)
                        }
                        .padding(.horizontal, 8)
                        .padding(.vertical, 3)
                        .background(col.opacity(0.14), in: Capsule())
                        .overlay(Capsule().stroke(col.opacity(0.32), lineWidth: 0.5))
                    }
                }
            }
        }
    }

    @ViewBuilder
    private func singleSceneCard(_ sc: WBPlot2DScene, index: Int, height: CGFloat) -> some View {
        let tapHandler = makePlotTapHandler(sceneIdx: index)
        ZStack(alignment: .topTrailing) {
            Plot2DSceneView(
                scene: sc,
                showLegend: true,
                showTitle: !sc.title.isEmpty,
                onTapCoordinate: tapHandler
            )
            .frame(height: height)
            .background(Color(.tertiarySystemBackground), in: RoundedRectangle(cornerRadius: 12))
            .overlay(RoundedRectangle(cornerRadius: 12).stroke(Color(.separator).opacity(0.4), lineWidth: 0.5))

            Button {
                onExpandScene(sc, tapHandler)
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
    }

    private var plotScenesBody: some View {
        let clampedIdx = min(max(0, activeSceneIndex), max(0, cell.scenes.count - 1))
        let scene = cell.scenes[clampedIdx]
        let effectiveTwoUp = isTwoUp && cell.scenes.count >= 2

        return VStack(alignment: .leading, spacing: 8) {
            if cell.scenes.count > 1 {
                HStack(spacing: 8) {
                    Picker("Scene", selection: Binding(
                        get: { clampedIdx },
                        set: { newIdx in
                            activeSceneIndex = min(max(0, newIdx), max(0, cell.scenes.count - 1))
                        }
                    )) {
                        ForEach(0..<cell.scenes.count, id: \.self) { i in
                            Text(sceneTabTitle(cell.scenes[i], index: i)).tag(i)
                        }
                    }
                    .pickerStyle(.segmented)

                    Button(action: onToggleTwoUp) {
                        Text("2-Up")
                            .font(.system(size: 10, weight: .bold))
                            .foregroundStyle(effectiveTwoUp ? .white : .primary)
                            .padding(.horizontal, 8)
                            .padding(.vertical, 5)
                            .background(
                                effectiveTwoUp ? Color.accentColor : Color(.tertiarySystemFill),
                                in: Capsule()
                            )
                    }
                    .buttonStyle(.plain)
                    .accessibilityLabel("Toggle 2-Up Side-by-Side Plots")
                }
            }

            if effectiveTwoUp {
                let secondIdx = (clampedIdx + 1) % cell.scenes.count
                HStack(spacing: 8) {
                    VStack(alignment: .leading, spacing: 4) {
                        sceneBadgesStrip(cell.scenes[clampedIdx].badges)
                        singleSceneCard(cell.scenes[clampedIdx], index: clampedIdx, height: 195)
                    }
                    VStack(alignment: .leading, spacing: 4) {
                        sceneBadgesStrip(cell.scenes[secondIdx].badges)
                        singleSceneCard(cell.scenes[secondIdx], index: secondIdx, height: 195)
                    }
                }
            } else {
                sceneBadgesStrip(scene.badges)
                singleSceneCard(scene, index: clampedIdx, height: 230)
            }

            // Direct manipulation bar: Clear Orbits (phase plane) or Probed Coordinate readout
            if cell.tool_id == "dyn.phase_plane_2d" {
                let seedCount = cell.params["orbit_seeds"]?.arrayValue?.count ?? 0
                HStack(spacing: 8) {
                    if seedCount > 0 {
                        Button {
                            Haptics.light()
                            store.setCellParams(cellId: cell.id, patch: ["orbit_seeds": .array([])])
                        } label: {
                            Label("Clear Orbits (\(seedCount))", systemImage: "xmark.circle.fill")
                                .font(.caption2.weight(.semibold))
                                .foregroundStyle(.orange)
                                .padding(.horizontal, 9)
                                .padding(.vertical, 4)
                                .background(Color.orange.opacity(0.14), in: Capsule())
                        }
                        .buttonStyle(.plain)
                    }
                    Text("Tap plot to drop orbit seed")
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                    Spacer()
                }
            } else if let pr = plotProbe {
                probeReadoutBar(pr, fallbackScene: scene)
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

    @ViewBuilder
    private func probeReadoutBar(_ pr: PlotProbe, fallbackScene: WBPlot2DScene) -> some View {
        let sc = (pr.sceneIdx >= 0 && pr.sceneIdx < cell.scenes.count) ? cell.scenes[pr.sceneIdx] : fallbackScene
        HStack(spacing: 8) {
            if cell.tool_id == "dyn.continue_1d" {
                let pname = cell.params["param_name"]?.stringValue ?? "eta"
                Text(String(format: "Probe: %@=%.4g", pname, pr.x))
                    .font(.caption2.weight(.medium).monospacedDigit())
                    .foregroundStyle(.primary)
                Spacer()
                Button {
                    let ppParams: [String: Any] = [
                        "model": store.activeModelName(for: cell),
                        "params": [pname: pr.x],
                        "inherit_mosaic": false
                    ]
                    store.addCell(toolId: "dyn.phase_plane_2d", params: ppParams, afterCellId: cell.id, autoRun: true)
                    plotProbe = nil
                } label: {
                    Text("Spawn Phase Plane")
                        .font(.caption2.weight(.semibold))
                }
                .buttonStyle(.borderedProminent)
                .controlSize(.mini)
            } else if cell.tool_id == "dyn.continue_codim2" {
                let p1 = cell.params["param1"]?.stringValue ?? "eta"
                let p2 = cell.params["param2"]?.stringValue ?? "J"
                Text(String(format: "Probe: %@=%.3g, %@=%.3g", p1, pr.x, p2, pr.y))
                    .font(.caption2.weight(.medium).monospacedDigit())
                    .foregroundStyle(.primary)
                    .lineLimit(1)
                Spacer()
                Button {
                    let ppParams: [String: Any] = [
                        "model": store.activeModelName(for: cell),
                        "params": [p1: pr.x, p2: pr.y],
                        "inherit_mosaic": false
                    ]
                    store.addCell(toolId: "dyn.phase_plane_2d", params: ppParams, afterCellId: cell.id, autoRun: true)
                    plotProbe = nil
                } label: {
                    Text("Spawn Phase Plane")
                        .font(.caption2.weight(.semibold))
                }
                .buttonStyle(.borderedProminent)
                .controlSize(.mini)
            } else if cell.tool_id == "explore.run_sweep" {
                let valAt: Double? = {
                    guard sc.has_heatmap == true, let hm = sc.heatmap,
                          hm.rows > 0, hm.cols > 0 else { return nil }
                    let ux = (sc.x_max > sc.x_min)
                        ? min(0.9999, max(0.0, (pr.x - sc.x_min) / (sc.x_max - sc.x_min))) : 0.0
                    let uy = (sc.y_max > sc.y_min)
                        ? min(0.9999, max(0.0, (pr.y - sc.y_min) / (sc.y_max - sc.y_min))) : 0.0
                    let colIdx = min(max(0, Int(ux * Double(hm.cols))), hm.cols - 1)
                    // Heatmap row 0 corresponds to top (y_max).
                    let rowIdx = min(max(0, Int((1.0 - uy) * Double(hm.rows))), hm.rows - 1)
                    let idx = rowIdx * hm.cols + colIdx
                    guard idx >= 0 && idx < hm.values.count else { return nil }
                    return hm.values[idx].isFinite ? hm.values[idx] : nil
                }()
                if let v = valAt {
                    Text(String(format: "Probe: (%.3g, %.3g) → %.4g", pr.x, pr.y, v))
                        .font(.caption2.weight(.medium).monospacedDigit())
                        .foregroundStyle(.primary)
                } else {
                    Text(String(format: "Probe: (%.3g, %.3g)", pr.x, pr.y))
                        .font(.caption2.weight(.medium).monospacedDigit())
                        .foregroundStyle(.primary)
                }
                Spacer()
            }

            Button {
                plotProbe = nil
            } label: {
                Image(systemName: "xmark.circle.fill")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
            .buttonStyle(.plain)
            .accessibilityLabel("Dismiss Probe")
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 6)
        .background(Color(.tertiarySystemFill), in: RoundedRectangle(cornerRadius: 10))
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
        TVBDatatypeMatching.shortBadge(raw)
    }

    private func badgeColor(_ raw: String) -> Color {
        TVBDatatypeMatching.badgeColor(raw)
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
        let om = cell.payload["overlay_mode"]?.stringValue ?? cell.params["overlay_mode"]?.stringValue ?? "Auto"
        let sm = cell.payload["scalar_map_gid"]?.stringValue ?? cell.params["scalar_map_gid"]?.stringValue ?? ""
        let sr = cell.payload["scalar_row"]?.intValue ?? cell.params["scalar_row"]?.intValue ?? 0
        let split = cell.payload["split_hemispheres"]?.boolValue ?? false
        return "\(c)|\(s)|\(t)|\(m)|\(om)|\(sm)|\(sr)|\(split)|\(cell.last_elapsed_ms)"
    }

    var body: some View {
        VStack(spacing: 8) {
            Picker("Mode", selection: Binding(
                get: { brainMode },
                set: { newMode in
                    guard newMode != brainMode else { return }
                    brainMode = newMode
                    Haptics.selection()
                    rebuildMesh(overrideMode: newMode)
                }
            )) {
                ForEach(BrainVizMode.allCases) { m in
                    Text(m.label).tag(m)
                }
            }
            .pickerStyle(.segmented)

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

                VStack(spacing: 6) {
                    if selectedRegion >= 0, let p = meshPayload {
                        let lbl = Int(selectedRegion) < p.regionLabels.count
                            ? p.regionLabels[Int(selectedRegion)] : "Region \(selectedRegion)"
                        HStack(spacing: 6) {
                            Image(systemName: "mappin.circle.fill").foregroundStyle(.yellow)
                            Text("\(lbl) (#\(selectedRegion))")
                                .font(.caption2.weight(.semibold))
                            Button {
                                selectedRegion = -1
                                Haptics.light()
                                updateColorsFast()
                            } label: {
                                Image(systemName: "xmark.circle.fill")
                                    .font(.caption2)
                                    .foregroundStyle(.secondary)
                            }
                            .buttonStyle(.plain)
                            .accessibilityLabel("Dismiss Selected Region")
                        }
                        .padding(.horizontal, 10)
                        .padding(.vertical, 5)
                        .background(.ultraThinMaterial, in: Capsule())
                    }

                    if let p = meshPayload, p.tsMax > p.tsMin, (p.nTimeSteps > 1 || !p.scalarLabel.isEmpty) {
                        HStack(spacing: 6) {
                            if !p.scalarLabel.isEmpty {
                                Text(p.scalarLabel)
                                    .font(.system(size: 9, weight: .semibold))
                                    .foregroundStyle(.primary)
                                    .lineLimit(1)
                            }
                            Text(String(format: "%.2g", p.tsMin))
                                .font(.system(size: 9, design: .monospaced))
                                .foregroundStyle(.secondary)
                            LinearGradient(
                                colors: (0...6).map { Formatters.colormapRGB(Double($0) / 6.0) },
                                startPoint: .leading,
                                endPoint: .trailing
                            )
                            .frame(width: 72, height: 6)
                            .clipShape(Capsule())
                            Text(String(format: "%.2g", p.tsMax))
                                .font(.system(size: 9, design: .monospaced))
                                .foregroundStyle(.secondary)
                        }
                        .padding(.horizontal, 10)
                        .padding(.vertical, 4)
                        .background(.ultraThinMaterial, in: Capsule())
                    }

                    if let p = meshPayload, p.nTimeSteps > 1 {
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
                    }
                }
                .padding(8)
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
        let overlayMode = cell.payload["overlay_mode"]?.stringValue
            ?? cell.params["overlay_mode"]?.stringValue
            ?? "Auto"
        let connGid = nonEmpty(cell.payload["conn_gid"]?.stringValue) ?? nonEmpty(store.selectedConnectivityGid)
        let surfGid = nonEmpty(cell.payload["surf_gid"]?.stringValue) ?? nonEmpty(store.selectedSurfaceGid)
        let rmGid = nonEmpty(cell.payload["rm_gid"]?.stringValue) ?? nonEmpty(store.selectedRegionMappingGid)
        let sensorsGid = nonEmpty(cell.payload["sensors_gid"]?.stringValue) ?? nonEmpty(store.selectedSensorsGid)
        let tractsGid = nonEmpty(cell.payload["tracts_gid"]?.stringValue) ?? nonEmpty(store.selectedTractsGid)
        // NEVER fall back to store.selectedTimeSeriesGid when overlay_mode is Parcellation or ScalarMap.
        let tsGid: String? = (overlayMode == "Parcellation" || overlayMode == "ScalarMap")
            ? nil
            : (nonEmpty(cell.payload["ts_gid"]?.stringValue) ?? nonEmpty(store.selectedTimeSeriesGid))
        let scalarMapGid: String? = (overlayMode == "Parcellation")
            ? nil
            : (nonEmpty(cell.payload["scalar_map_gid"]?.stringValue)
               ?? nonEmpty(cell.params["scalar_map_gid"]?.stringValue))
        let scalarRow = cell.payload["scalar_row"]?.intValue ?? cell.params["scalar_row"]?.intValue ?? 0
        let splitHemi = cell.payload["split_hemispheres"]?.boolValue ?? cell.params["split_hemispheres"]?.boolValue ?? false

        guard connGid != nil || surfGid != nil else {
            stopPlayback()
            scrubTimeIdx = 0
            meshPayload = nil
            return
        }
        dynamicVertexData = nil
        let built = store.buildBrainMesh(
            surfaceGid: surfGid,
            regionMappingGid: rmGid,
            connectivityGid: connGid,
            sensorsGid: sensorsGid,
            tractsGid: tractsGid,
            timeseriesGid: tsGid,
            scalarMapGid: scalarMapGid,
            overlayMode: overlayMode,
            scalarRow: scalarRow,
            mosaicJSON: store.mosaic.toJSONString(),
            mode: overrideMode.rawValue,
            splitHemispheres: splitHemi,
            showEdges: true,
            showRegionBorders: true,
            edgeThreshold: 0.2,
            timeIndex: scrubTimeIdx,
            stateVarIndex: 0,
            selectedRegion: selectedRegion
        )
        meshPayload = built
        if built.nTimeSteps <= 1 {
            stopPlayback()
            scrubTimeIdx = 0
        } else if scrubTimeIdx < 0 || scrubTimeIdx >= built.nTimeSteps {
            scrubTimeIdx = min(max(0, scrubTimeIdx), built.nTimeSteps - 1)
            updateColorsFast()
        }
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
    let onOpenNodeAssigner: () -> Void
    let onOpenModelParams: () -> Void
    let onOpenParamSpace: (Int) -> Void
    let onOpenFileImporter: () -> Void

    @State private var modelSliderDrafts: [String: Double] = [:]
    @State private var floatSliderDrafts: [String: Double] = [:]
    @State private var intSliderDrafts: [String: Int] = [:]
    @State private var stringDrafts: [String: String] = [:]
    @FocusState private var focusedStringParam: String?

    private var cell: SessionCellModel? {
        store.sessionSnapshot.cell(id: cellId)
    }

    private var spec: ToolSpecModel? {
        guard let cell else { return nil }
        return store.toolSpecsById[cell.tool_id]
    }

    private var modelMeta: TVBModelMetaInfo? {
        guard let cell else { return nil }
        let mname = store.activeModelName(for: cell)
        if cell.tool_id == "model.configure" || cell.tool_id == "mosaic.add_subnetwork" || cell.tool_id.hasPrefix("dyn.") {
            return store.modelCatalog.first(where: { $0.name == mname })
        }
        return nil
    }

    var body: some View {
        NavigationStack {
            if let cell {
                Form {
                    headerSection(cell)

                    if cell.tool_id == "mosaic.add_subnetwork" ||
                       cell.tool_id == "model.configure" ||
                       cell.tool_id.hasPrefix("dyn.") ||
                       cell.tool_id == "param.space" ||
                       cell.tool_id.hasPrefix("fit.") ||
                       cell.tool_id == "data.import_file" {
                        Section("Granular Editors") {
                            if cell.tool_id == "mosaic.add_subnetwork" {
                                Button(action: onOpenNodeAssigner) {
                                    Label("Assign Regions / Nodes...", systemImage: "checklist")
                                }
                            }
                            if cell.tool_id == "model.configure" ||
                               cell.tool_id == "mosaic.add_subnetwork" ||
                               cell.tool_id.hasPrefix("dyn.") {
                                Button(action: onOpenModelParams) {
                                    Label("Edit Model Parameters (\(store.activeModelName(for: cell)))...",
                                          systemImage: "slider.horizontal.3")
                                }
                            }
                            if cell.tool_id == "param.space" {
                                Button { onOpenParamSpace(0) } label: {
                                    Label("Pick Axis 0 Parameter & Prior...", systemImage: "arrow.left.and.right")
                                }
                                Button { onOpenParamSpace(1) } label: {
                                    Label("Pick Axis 1 Parameter / 1D...", systemImage: "arrow.up.and.down")
                                }
                            }
                            if cell.tool_id == "fit.bayesian_posterior" {
                                Button { onOpenParamSpace(0) } label: {
                                    Label("Pick Parameter 0...", systemImage: "arrow.left.and.right")
                                }
                                Button { onOpenParamSpace(1) } label: {
                                    Label("Pick Parameter 1 (or None)...", systemImage: "arrow.up.and.down")
                                }
                            } else if cell.tool_id == "fit.run_adjoint" || cell.tool_id == "fit.score_sweep" {
                                Button { onOpenParamSpace(2) } label: {
                                    Label("Pick Fit Parameter...", systemImage: "slider.horizontal.below.rectangle")
                                }
                            }
                            if cell.tool_id == "data.import_file" {
                                Button(action: onOpenFileImporter) {
                                    Label("Choose File (.npz / .zip / .h5)...", systemImage: "doc.badge.plus")
                                }
                            }
                        }
                    }

                    if let desc = spec?.description, !desc.isEmpty {
                        Section("Tool Documentation") {
                            Text(desc)
                                .font(.footnote)
                                .foregroundStyle(.secondary)
                        }
                    }

                    let bindingParams = (spec?.params ?? []).filter {
                        $0.kind == "datatype_ref" && isParamVisible($0, params: cell.params, spec: spec)
                    }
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

                    let regularParams = (spec?.params ?? []).filter {
                        $0.kind != "datatype_ref" && isParamVisible($0, params: cell.params, spec: spec)
                    }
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
                .onChange(of: focusedStringParam) { oldParam, _ in
                    if let prev = oldParam {
                        commitStringDraft(paramName: prev)
                    }
                }
                .toolbar {
                    ToolbarItem(placement: .topBarLeading) {
                        Button {
                            flushAllStringDrafts()
                            store.runCell(cellId: cell.id, cascade: true)
                        } label: {
                            Label("Run", systemImage: "play.fill")
                        }
                        .disabled(cell.isRunningOrQueued)
                    }
                    ToolbarItem(placement: .confirmationAction) {
                        Button("Done") {
                            flushAllStringDrafts()
                            dismiss()
                        }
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
        let dictKey = (cell.tool_id == "mosaic.add_subnetwork") ? "model_params" : "params"
        let subDict = cell.params[dictKey]?.objectValue ?? [:]
        let storedVal = subDict[param.name]?.doubleValue ?? param.defaultVal
        let cur = modelSliderDrafts[param.name] ?? storedVal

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
                    get: { max(lo, min(hi, modelSliderDrafts[param.name] ?? storedVal)) },
                    set: { newVal in
                        modelSliderDrafts[param.name] = newVal
                    }
                ),
                in: lo...hi,
                onEditingChanged: { editing in
                    if !editing, let finalVal = modelSliderDrafts.removeValue(forKey: param.name) {
                        store.setCellModelParamValue(cellId: cell.id, dictKey: dictKey, key: param.name, value: finalVal)
                    }
                }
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
            let isPreset = (param.name == "preset" && cell.tool_id == "model.configure")
            let isModel = (param.name == "model" &&
                           (cell.tool_id == "model.configure" ||
                            cell.tool_id == "mosaic.add_subnetwork" ||
                            cell.tool_id.hasPrefix("dyn.") ||
                            cell.tool_id.hasPrefix("fit.")))
            let selectedChoice: String = {
                if isModel { return store.activeModelName(for: cell) }
                return current.stringValue ?? choices[0]
            }()
            VStack(alignment: .leading, spacing: 4) {
                Picker(param.label, selection: Binding(
                    get: { selectedChoice },
                    set: { newChoice in
                        if isPreset {
                            store.setCellPreset(cellId: cell.id, preset: newChoice)
                        } else if isModel {
                            store.setCellModel(cellId: cell.id, model: newChoice)
                        } else {
                            store.setCellParam(cellId: cell.id, paramName: param.name, value: .string(newChoice))
                        }
                    }
                )) {
                    ForEach(choices, id: \.self) { ch in
                        Text(ch).tag(ch)
                    }
                    if !choices.contains(selectedChoice) {
                        Text(selectedChoice).tag(selectedChoice)
                    }
                }
                if !param.description.isEmpty {
                    Text(param.description).font(.caption2).foregroundStyle(.secondary)
                }
            }
        } else if param.kind == "model_param" {
            let modelName = store.activeModelName(for: cell)
            let choices = store.modelCatalogParams(forModel: modelName).map { $0.name }
            let selectedChoice = current.stringValue ?? choices.first ?? ""
            VStack(alignment: .leading, spacing: 4) {
                if !choices.isEmpty {
                    Picker(param.label, selection: Binding(
                        get: { selectedChoice },
                        set: { newChoice in
                            store.setCellParam(cellId: cell.id, paramName: param.name, value: .string(newChoice))
                        }
                    )) {
                        ForEach(choices, id: \.self) { ch in
                            Text(ch).tag(ch)
                        }
                        if !selectedChoice.isEmpty && !choices.contains(selectedChoice) {
                            Text(selectedChoice).tag(selectedChoice)
                        }
                    }
                } else {
                    Text(param.label).font(.subheadline.weight(.medium))
                    Text(selectedChoice).font(.caption.monospaced()).foregroundStyle(.secondary)
                }
                if !param.description.isEmpty {
                    Text(param.description).font(.caption2).foregroundStyle(.secondary)
                }
            }
        } else if param.kind == "float" {
            let storedVal = current.doubleValue ?? param.defaultValue?.doubleValue ?? 0.0
            let cur = floatSliderDrafts[param.name] ?? storedVal
            let lo = param.has_range ? min(param.min, param.max) : min(storedVal - 5.0, 0.0)
            let hi = param.has_range ? max(lo + 1e-4, param.max) : max(storedVal + 5.0, 1.0)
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
                        get: { max(lo, min(hi, floatSliderDrafts[param.name] ?? storedVal)) },
                        set: { floatSliderDrafts[param.name] = $0 }
                    ),
                    in: lo...hi,
                    onEditingChanged: { editing in
                        if !editing, let finalVal = floatSliderDrafts.removeValue(forKey: param.name) {
                            store.setCellParam(cellId: cell.id, paramName: param.name, value: .double(finalVal))
                        }
                    }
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
            let storedVal = current.intValue ?? param.defaultValue?.intValue ?? 0
            let cur = intSliderDrafts[param.name] ?? storedVal
            let lo = param.has_range ? Int(min(param.min, param.max)) : min(storedVal - 10, 0)
            let hi = param.has_range ? max(lo + 1, Int(param.max)) : max(storedVal + 10, 10)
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
                            get: { Double(max(lo, min(hi, intSliderDrafts[param.name] ?? storedVal))) },
                            set: { intSliderDrafts[param.name] = Int($0.rounded()) }
                        ),
                        in: Double(lo)...Double(hi),
                        step: 1,
                        onEditingChanged: { editing in
                            if !editing, let finalVal = intSliderDrafts.removeValue(forKey: param.name) {
                                store.setCellParam(cellId: cell.id, paramName: param.name, value: .int(finalVal))
                            }
                        }
                    )
                } else {
                    Stepper("\(cur)", value: Binding(
                        get: { storedVal },
                        set: { store.setCellParam(cellId: cell.id, paramName: param.name, value: .int($0)) }
                    ), in: lo...hi)
                }
                if !param.description.isEmpty {
                    Text(param.description).font(.caption2).foregroundStyle(.secondary)
                }
            }
            .padding(.vertical, 2)
        } else if param.kind == "string" {
            let storedStr = current.stringValue ?? ""
            VStack(alignment: .leading, spacing: 4) {
                if param.multiline {
                    HStack {
                        Text(param.label).font(.subheadline.weight(.medium))
                        Spacer()
                        if stringDrafts[param.name] != nil {
                            Button("Apply") {
                                commitStringDraft(paramName: param.name)
                            }
                            .font(.caption.weight(.semibold))
                            .buttonStyle(.bordered)
                            .controlSize(.mini)
                        }
                    }
                    TextEditor(text: Binding(
                        get: { stringDrafts[param.name] ?? storedStr },
                        set: { stringDrafts[param.name] = $0 }
                    ))
                    .focused($focusedStringParam, equals: param.name)
                    .font(.system(size: 12, design: .monospaced))
                    .frame(minHeight: 88)
                    .padding(4)
                    .background(Color(.tertiarySystemBackground), in: RoundedRectangle(cornerRadius: 8))
                    .overlay(RoundedRectangle(cornerRadius: 8).stroke(Color(.separator).opacity(0.5), lineWidth: 0.5))
                } else {
                    HStack {
                        Text(param.label).font(.subheadline.weight(.medium))
                        Spacer()
                        TextField(param.name, text: Binding(
                            get: { stringDrafts[param.name] ?? storedStr },
                            set: { stringDrafts[param.name] = $0 }
                        ))
                        .focused($focusedStringParam, equals: param.name)
                        .multilineTextAlignment(.trailing)
                        .font(.subheadline)
                        .foregroundStyle(.secondary)
                        .onSubmit {
                            commitStringDraft(paramName: param.name)
                        }
                    }
                }
                if !param.description.isEmpty {
                    Text(param.description).font(.caption2).foregroundStyle(.secondary)
                }
            }
        }
    }

    private func commitStringDraft(paramName: String) {
        guard let draft = stringDrafts.removeValue(forKey: paramName),
              let c = cell else { return }
        let existing = c.params[paramName]?.stringValue ?? ""
        if draft != existing {
            store.setCellParam(cellId: c.id, paramName: paramName, value: .string(draft))
        }
    }

    private func flushAllStringDrafts() {
        focusedStringParam = nil
        guard let c = cell, !stringDrafts.isEmpty else { return }
        var patch: [String: JSONValue] = [:]
        for (k, v) in stringDrafts {
            let existing = c.params[k]?.stringValue ?? ""
            if v != existing {
                patch[k] = .string(v)
            }
        }
        stringDrafts.removeAll()
        if !patch.isEmpty {
            store.setCellParams(cellId: c.id, patch: patch)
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
    @State private var allSuggestions: [SuggestedToolItem] = []

    private var cellStateSignature: String {
        store.sessionSnapshot.cells
            .map { "\($0.id):\($0.state):\($0.output_types.joined(separator: ","))" }
            .joined(separator: "|")
    }

    private var results: [SuggestedToolItem] {
        switch filterKind {
        case 1: return allSuggestions.filter { !$0.is_workflow }
        case 2: return allSuggestions.filter { $0.is_workflow }
        default: return allSuggestions
        }
    }

    private func refreshSuggestions(queryOverride: String? = nil) {
        allSuggestions = store.suggestNext(anchorCellId: anchorCellId, query: queryOverride ?? query)
    }

    var body: some View {
        NavigationStack {
            VStack(spacing: 0) {
                Picker("Filter", selection: $filterKind) {
                    Text("All").tag(0)
                    Text("Tools (\(store.toolSpecs.count))").tag(1)
                    Text("Workflows (\(store.workflowCount))").tag(2)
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
                        prompt: "Search \(store.toolSpecs.count) tools & \(store.workflowCount) workflows (e.g. mosaic, regime, phase)")
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("Close") { dismiss() }
                }
            }
            .onAppear {
                let targetQuery = !initialQuery.isEmpty ? initialQuery : query
                if !initialQuery.isEmpty {
                    query = initialQuery
                }
                refreshSuggestions(queryOverride: targetQuery)
            }
            .onChange(of: query) { _, newQuery in
                refreshSuggestions(queryOverride: newQuery)
            }
            .onChange(of: anchorCellId) { _, _ in
                refreshSuggestions()
            }
            .onChange(of: store.sessionSnapshot.cells.count) { _, _ in
                refreshSuggestions()
            }
            .onChange(of: cellStateSignature) { _, _ in
                refreshSuggestions()
            }
        }
    }
}

// MARK: - Saved Sessions Sheet

private struct SavedSessionsSheet: View {
    @Environment(TVBStore.self) private var store
    @Environment(\.dismiss) private var dismiss

    let onRequestRenameCurrent: () -> Void
    @State private var newTitle = ""

    var body: some View {
        NavigationStack {
            List {
                Section("Current Session") {
                    HStack {
                        VStack(alignment: .leading, spacing: 2) {
                            Text(store.sessionSnapshot.title.isEmpty ? "Untitled Session" : store.sessionSnapshot.title)
                                .font(.subheadline.weight(.semibold))
                            Text("#\(store.sessionSnapshot.session_id.prefix(8)) · Branch: \(store.sessionSnapshot.activeBranch?.name ?? store.sessionSnapshot.active_branch_id)")
                                .font(.caption2.monospaced())
                                .foregroundStyle(.secondary)
                        }
                        Spacer()
                        Button("Rename") {
                            onRequestRenameCurrent()
                        }
                        .font(.caption.weight(.semibold))
                        .buttonStyle(.bordered)
                        .controlSize(.small)
                    }
                }

                Section("Create New Session") {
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
                Plot2DSceneView(
                    scene: item.scene,
                    showLegend: true,
                    showTitle: true,
                    onTapCoordinate: item.onTapCoordinate
                )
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
