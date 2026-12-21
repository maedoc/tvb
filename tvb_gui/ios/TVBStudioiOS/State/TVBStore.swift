//
//  TVBStore.swift
//  TVBStudioiOS
//

import Foundation
import Observation
import OSLog
import SwiftUI
import UIKit
import UserNotifications

@MainActor
@Observable
final class TVBStore {
    let bridge: TVBCoreBridge

    // Navigation & Global Banner
    var selectedTab: AppTab = .session
    var visualizeSubview: Int = 0 // 0=3D Brain, 1=Traces, 2=Matrices, 3=MRI
    var visualizeBrainMode: BrainVizMode = .surface
    var exploreMode: Int = 0 // 0=PSE, 1=SBI
    var presentPhasePlaneOnLaunch: Bool = false
    var toastMessage: String?
    var toastIsError: Bool = false

    // Reactive SessionDAG State
    var sessionSnapshot: SessionSnapshot = SessionSnapshot()
    var focusedCellId: String? = nil
    var toolSpecs: [ToolSpecModel] = []
    var toolSpecsById: [String: ToolSpecModel] = [:]
    var workflows: [WorkflowSpecModel] = []
    var workflowCount: Int { workflows.count }
    var savedSessions: [SavedSessionSummary] = []
    var nextSuggestions: [SuggestedToolItem] = []
    var projectLibrary: [ProjectLibraryItem] = []

    // Launch-arg sheet presentation triggers (for Simulator walkthroughs)
    var inspectorCellIdOnLaunch: String? = nil
    var openComposerOnLaunch: Bool = false
    var initialComposerQuery: String = ""
    var openLibraryOnLaunch: Bool = false

    // Active Project & Catalog
    var projects: [TVBProjectItem] = []
    var activeProjectId: Int64 = 1
    var datatypes: [TVBDatatypeItem] = []
    var catalogItems: [TVBCatalogItem] = []
    var modelCatalog: [TVBModelMetaInfo] = []

    // Active Scene / Selection GIDs
    var selectedConnectivityGid: String = ""
    var selectedSurfaceGid: String = ""
    var selectedRegionMappingGid: String = ""
    var selectedSensorsGid: String = ""
    var selectedTractsGid: String = ""
    var selectedTimeSeriesGid: String = ""
    var selectedMatrixGid: String = ""
    var selectedPseGid: String = ""
    var selectedVolumeGid: String = ""
    var selectedBankGid: String = ""
    var selectedPosteriorGid: String = ""
    var selectedCalibrationGid: String = ""
    var selectedPosteriorResultGid: String = ""

    // Active Editable Mosaic Model
    var mosaic: MosaicSpec = MosaicSpec()
    var sweepTargets: [TVBSweepTargetItem] = []

    // Queue, Telemetry & Thermal / Memory State
    var queue: TVBQueueSnapshot
    var resources: TVBResourceSnapshot
    var thermalState: ProcessInfo.ThermalState = ProcessInfo.processInfo.thermalState
    var notificationsEnabled: Bool = false

    // Interrupted Sweep Checkpoint (for iOS backgrounding save/resume)
    var activeSweepDraftMeta: SavedSweepCheckpointMeta?
    var resumableCheckpoint: SavedSweepCheckpointMeta?

    @ObservationIgnored private nonisolated(unsafe) var pollTimer: Timer?
    @ObservationIgnored private nonisolated(unsafe) var toastDismissTask: Task<Void, Never>?
    @ObservationIgnored private nonisolated(unsafe) var thermalObserver: NSObjectProtocol?
    @ObservationIgnored private nonisolated(unsafe) var backgroundEndTask: Task<Void, Never>?
    @ObservationIgnored private var backgroundTaskId: UIBackgroundTaskIdentifier = .invalid
    @ObservationIgnored private var pollTickCount: Int = 0
    @ObservationIgnored private let logger = Logger(subsystem: "org.thevirtualbrain.studio.ios", category: "TVBStore")

    init() {
        let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first
            ?? FileManager.default.temporaryDirectory
        let storageURL = docs.appendingPathComponent("TVBStorage", isDirectory: true)
        try? FileManager.default.createDirectory(at: storageURL, withIntermediateDirectories: true)

        do {
            let b = try TVBCoreBridge(storageRoot: storageURL.path)
            self.bridge = b
            self.activeProjectId = b.defaultProjectId
            self.queue = b.queueSnapshot()
            self.resources = b.resourceSnapshot(forProject: b.defaultProjectId)
            self.modelCatalog = b.modelCatalog()
        } catch {
            fatalError("Failed to initialize TVBCoreBridge: \(error.localizedDescription)")
        }

        loadResumableCheckpointMetadata()
        loadToolSpecs()
        refreshAll()
        let latestJSON = bridge.sessionLoadLatest()
        reloadSessionSnapshot(from: latestJSON)
        refreshSavedSessions()
        startPolling()
        observeThermalState()
        checkNotificationStatus()
        applyLaunchArgumentsIfPresent()
    }

    deinit {
        pollTimer?.invalidate()
        toastDismissTask?.cancel()
        backgroundEndTask?.cancel()
        if let obs = thermalObserver {
            NotificationCenter.default.removeObserver(obs)
        }
    }

    private func decodeJSON<T: Decodable>(_ type: T.Type, from raw: String, context: String) -> T? {
        guard let data = raw.data(using: .utf8) else {
            logger.error("Failed to encode UTF-8 data while decoding \(context, privacy: .public)")
            return nil
        }
        do {
            return try JSONDecoder().decode(type, from: data)
        } catch {
            logger.error("JSON decode failed for \(context, privacy: .public): \(error.localizedDescription, privacy: .public)")
            return nil
        }
    }

    private func applyLaunchArgumentsIfPresent() {
        let args = ProcessInfo.processInfo.arguments
        if args.contains("--reset-session") {
            newSession(title: "Untitled Session")
        }
        if args.contains("--demo-seed") {
            if datatypes.isEmpty {
                createOfflineTestKit()
            }
        }
        if let idx = args.firstIndex(of: "--demo-workflow"), idx + 1 < args.count {
            let wfId = args[idx + 1]
            if !wfId.hasPrefix("--") {
                _ = bridge.sessionAddWorkflow(wfId, afterCellId: "", autoRun: false)
                _ = bridge.sessionRunAllBlocking()
                refreshAll()
                reloadSessionSnapshot()
                refreshSavedSessions()
            }
        }
        if args.contains("--demo-kit-sbi") {
            _ = bridge.sessionAddCell("data.create_synthetic_kit", paramsJSON: "{}", afterCellId: "", autoRun: false)
            _ = bridge.sessionAddWorkflow("workflow.full_sbi_pipeline", afterCellId: "", autoRun: false)
            _ = bridge.sessionRunAllBlocking()
            refreshAll()
            reloadSessionSnapshot()
            refreshSavedSessions()
        }
        if args.contains("--demo-brain-pipeline") {
            let kitId = bridge.sessionAddCell("data.create_synthetic_kit", paramsJSON: "{}", afterCellId: "", autoRun: false)
            let brainId = bridge.sessionAddCell("viz.brain", paramsJSON: "{\"mode\":\"surface\"}", afterCellId: kitId, autoRun: false)
            let simId = bridge.sessionAddCell("sim.run_mosaic", paramsJSON: "{\"length_ms\":200.0}", afterCellId: brainId, autoRun: false)
            _ = bridge.sessionAddCell("analyze.run", paramsJSON: "{\"kind\":\"fc\"}", afterCellId: simId, autoRun: false)
            _ = bridge.sessionRunAllBlocking()
            refreshAll()
            reloadSessionSnapshot()
            refreshSavedSessions()
        }
        if args.contains("--demo-corticothalamic") {
            _ = bridge.sessionAddWorkflow("workflow.corticothalamic_sweep", afterCellId: "", autoRun: false)
            _ = bridge.sessionRunAllBlocking()
            refreshAll()
            reloadSessionSnapshot()
            refreshSavedSessions()
        }
        if args.contains("--open-library") {
            openLibraryOnLaunch = true
        }
        if args.contains("--demo-branch-diff") {
            // Branch 1 (main): kit -> sim -> baseline FC
            let kitId = bridge.sessionAddCell("data.create_synthetic_kit", paramsJSON: "{}", afterCellId: "", autoRun: false)
            let sim1Id = bridge.sessionAddCell("sim.run_mosaic", paramsJSON: "{\"length_ms\":160.0}", afterCellId: kitId, autoRun: false)
            let fc1Id = bridge.sessionAddCell("analyze.run", paramsJSON: "{\"kind\":\"fc\"}", afterCellId: sim1Id, autoRun: false)
            _ = bridge.sessionRunAllBlocking()
            // Fork Branch 2 after kit cell -> lesion -> sim -> lesioned FC -> diff(B - A)
            _ = bridge.sessionForkBranch(afterCell: kitId, name: "Branch 2 (Lesion)")
            let lesionId = bridge.sessionAddCell("data.lesion_connectivity", paramsJSON: "{\"lesion_node\":0,\"scale\":0.8}", afterCellId: kitId, autoRun: false)
            let sim2Id = bridge.sessionAddCell("sim.run_mosaic", paramsJSON: "{\"length_ms\":160.0}", afterCellId: lesionId, autoRun: false)
            let fc2Id = bridge.sessionAddCell("analyze.run", paramsJSON: "{\"kind\":\"fc\"}", afterCellId: sim2Id, autoRun: false)
            let diffId = bridge.sessionAddCell("compare.diff", paramsJSON: "{\"label\":\"Lesion vs Baseline FC (B - A)\"}", afterCellId: fc2Id, autoRun: false)
            bridge.sessionSetCellBinding(diffId, portName: "analysis_a_gid", target: "cell:\(fc1Id)")
            bridge.sessionSetCellBinding(diffId, portName: "analysis_b_gid", target: "cell:\(fc2Id)")
            _ = bridge.sessionRunAllBlocking()
            refreshAll()
            reloadSessionSnapshot()
            refreshSavedSessions()
        }
        if args.contains("--demo-fc"), !selectedTimeSeriesGid.isEmpty {
            launchAnalyzer(.pearsonFC)
        }
        if args.contains("--demo-psd"), !selectedTimeSeriesGid.isEmpty {
            launchAnalyzer(.fourierPSD)
        }
        if args.contains("--demo-pca"), !selectedTimeSeriesGid.isEmpty {
            launchAnalyzer(.pca)
        }
        if args.contains("--demo-mse"), !selectedTimeSeriesGid.isEmpty {
            launchAnalyzer(.multiscaleEntropy)
        }
        if args.contains("--demo-pse"), !sweepTargets.isEmpty {
            let ax = sweepTargets.prefix(2).map {
                SweepAxisDraft(key: $0.key, lo: $0.lo, hi: max($0.lo + 0.05, $0.hi), steps: 4)
            }
            launchParameterSweep(axes: ax)
        }
        if let idx = args.firstIndex(of: "--tab"), idx + 1 < args.count {
            let val = args[idx + 1].lowercased()
            if let raw = Int(val), let tab = AppTab(rawValue: raw) {
                selectedTab = tab
            } else if val == "session" {
                selectedTab = .session
            } else if val == "data" {
                selectedTab = .data
            } else if val == "queue" {
                selectedTab = .queue
            }
        }
        if let idx = args.firstIndex(of: "--viz"), idx + 1 < args.count,
           let raw = Int(args[idx + 1]) {
            visualizeSubview = raw
        }
        if let idx = args.firstIndex(of: "--brain-mode"), idx + 1 < args.count,
           let raw = Int32(args[idx + 1]), let m = BrainVizMode(rawValue: raw) {
            visualizeBrainMode = m
        }
        if let idx = args.firstIndex(of: "--explore"), idx + 1 < args.count,
           let raw = Int(args[idx + 1]) {
            exploreMode = raw
        }
        if args.contains("--phase-plane") {
            presentPhasePlaneOnLaunch = true
        }
        if let idx = args.firstIndex(of: "--focus-cell"), idx + 1 < args.count,
           let cellIdx = Int(args[idx + 1]) {
            let active = sessionSnapshot.activeBranchCells
            if cellIdx >= 0 && cellIdx < active.count {
                focusedCellId = active[cellIdx].id
            }
        }
        if let idx = args.firstIndex(of: "--open-inspector"), idx + 1 < args.count,
           let cellIdx = Int(args[idx + 1]) {
            let active = sessionSnapshot.activeBranchCells
            if cellIdx >= 0 && cellIdx < active.count {
                let cid = active[cellIdx].id
                focusedCellId = cid
                inspectorCellIdOnLaunch = cid
            }
        }
        if let idx = args.firstIndex(of: "--open-composer") {
            openComposerOnLaunch = true
            if idx + 1 < args.count && !args[idx + 1].hasPrefix("--") {
                initialComposerQuery = args[idx + 1]
            }
        }
        if args.contains("--verify-manual-workflows") {
            Task { @MainActor [weak self] in
                await self?.runManualWorkflowVerification()
            }
        }
    }

    // MARK: - Derived Conveniences

    var activeProject: TVBProjectItem? {
        projects.first(where: { $0.projectId == activeProjectId })
    }

    var totalPendingJobs: Int {
        (queue.hasActive ? 1 : 0) + queue.queued.count
    }

    var connectivities: [TVBDatatypeItem] { datatypes.filter { $0.typeName == "Connectivity" } }
    var surfaces: [TVBDatatypeItem] { datatypes.filter { $0.typeName == "Surface" } }
    var regionMappings: [TVBDatatypeItem] { datatypes.filter { $0.typeName == "RegionMapping" } }
    var sensorsList: [TVBDatatypeItem] { datatypes.filter { $0.typeName.hasPrefix("Sensors") } }
    var projectionsList: [TVBDatatypeItem] { datatypes.filter { $0.typeName.hasPrefix("Projection") } }
    var tractsList: [TVBDatatypeItem] { datatypes.filter { $0.typeName == "Tracts" } }
    var timeSeriesList: [TVBDatatypeItem] { datatypes.filter { $0.typeName.hasPrefix("TimeSeries") } }
    var mosaicList: [TVBDatatypeItem] { datatypes.filter { $0.typeName == "MosaicNetwork" } }
    var pseList: [TVBDatatypeItem] { datatypes.filter { $0.typeName == "DataTypeGroup" } }
    var volumeList: [TVBDatatypeItem] { datatypes.filter { $0.typeName == "StructuralMRI" } }
    var bankList: [TVBDatatypeItem] { datatypes.filter { $0.typeName == "SimulationBank" } }
    var posteriorList: [TVBDatatypeItem] { datatypes.filter { $0.typeName == "AmortizedPosterior" } }
    var calibrationList: [TVBDatatypeItem] { datatypes.filter { $0.typeName == "PosteriorCalibrationReport" } }
    var posteriorResultList: [TVBDatatypeItem] { datatypes.filter { $0.typeName == "PosteriorResult" } }
    var matrixAnalyses: [TVBDatatypeItem] {
        datatypes.filter { TVBDatatypeMatching.matches(actualType: $0.typeName, filter: "MatrixAnalysis") }
    }

    /// Adaptive thread cap respecting iOS thermal state.
    var recommendedMaxThreads: Int32 {
        switch thermalState {
        case .nominal, .fair:
            return 0 // Auto (Apple Silicon P-core aware in tvb_sweep)
        case .serious:
            return 2
        case .critical:
            return 1
        @unknown default:
            return 2
        }
    }

    var availableMemoryMB: Int {
        Int(resources.availableMemoryBytes / (1024 * 1024))
    }

    var isMemoryTight: Bool {
        resources.availableMemoryBytes > 0 && resources.availableMemoryBytes < 260 * 1024 * 1024
    }

    // MARK: - Refresh & Selection Sync

    func refreshAll() {
        projects = bridge.listProjects()
        if !projects.contains(where: { $0.projectId == activeProjectId }), let first = projects.first {
            activeProjectId = first.projectId
        }
        bridge.bindWorkbenchProjectId(activeProjectId)
        datatypes = bridge.listDatatypes(forProject: activeProjectId, typeFilter: nil)
        refreshProjectLibrary()
        catalogItems = bridge.listCatalogDatasets()
        resources = bridge.resourceSnapshot(forProject: activeProjectId)
        syncDefaultSelections()
    }

    private func syncDefaultSelections() {
        func ensureValid(_ current: inout String, from list: [TVBDatatypeItem]) {
            if current.isEmpty || !list.contains(where: { $0.gid == current }) {
                current = list.first?.gid ?? ""
            }
        }
        let oldConn = selectedConnectivityGid
        ensureValid(&selectedConnectivityGid, from: connectivities)
        ensureValid(&selectedSurfaceGid, from: surfaces)
        ensureValid(&selectedRegionMappingGid, from: regionMappings)
        ensureValid(&selectedSensorsGid, from: sensorsList)
        ensureValid(&selectedTractsGid, from: tractsList)
        ensureValid(&selectedTimeSeriesGid, from: timeSeriesList)
        ensureValid(&selectedMatrixGid, from: matrixAnalyses)
        ensureValid(&selectedPseGid, from: pseList)
        ensureValid(&selectedVolumeGid, from: volumeList)
        ensureValid(&selectedBankGid, from: bankList)
        ensureValid(&selectedPosteriorGid, from: posteriorList)
        ensureValid(&selectedCalibrationGid, from: calibrationList)
        ensureValid(&selectedPosteriorResultGid, from: posteriorResultList)

        if mosaic.subnets.isEmpty || (oldConn != selectedConnectivityGid && !selectedConnectivityGid.isEmpty) {
            if let existingMosaic = mosaicList.first,
               let json = bridge.loadMosaicJSON(forGid: existingMosaic.gid),
               let parsed = MosaicSpec.fromJSONString(json) {
                mosaic = parsed
            } else if !selectedConnectivityGid.isEmpty,
                      let json = bridge.defaultMosaicJSON(forConnectivityGid: selectedConnectivityGid,
                                                          modelName: "Generic2dOscillator"),
                      let parsed = MosaicSpec.fromJSONString(json) {
                mosaic = parsed
            }
            refreshSweepTargets()
        }
    }

    func refreshSweepTargets() {
        if let json = mosaic.toJSONString() {
            sweepTargets = bridge.availableSweepTargets(forMosaicJSON: json)
        } else {
            sweepTargets = []
        }
    }

    // MARK: - User Actions

    func showToast(_ message: String, isError: Bool = false) {
        toastMessage = message
        toastIsError = isError
        toastDismissTask?.cancel()
        toastDismissTask = Task { [weak self] in
            try? await Task.sleep(for: .seconds(3.5))
            guard !Task.isCancelled else { return }
            self?.toastMessage = nil
        }
    }

    func switchProject(to projectId: Int64) {
        activeProjectId = projectId
        mosaic = MosaicSpec()
        refreshAll()
        let latestJSON = bridge.sessionLoadLatest()
        reloadSessionSnapshot(from: latestJSON)
        refreshSavedSessions()
    }

    func createProject(name: String, description: String) {
        let trimmed = name.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        do {
            let created = try bridge.createProject(withName: trimmed, description: description)
            activeProjectId = created.projectId
            mosaic = MosaicSpec()
            refreshAll()
            let latestJSON = bridge.sessionLoadLatest()
            reloadSessionSnapshot(from: latestJSON)
            refreshSavedSessions()
            Haptics.success()
            showToast("Created project \"\(created.name)\"")
        } catch {
            Haptics.warning()
            showToast(error.localizedDescription, isError: true)
        }
    }

    func createOfflineTestKit() {
        do {
            try bridge.createOfflineTestKit(inProject: activeProjectId)
            refreshAll()
            Haptics.success()
            showToast("Offline Demo Kit created & simulation queued")
        } catch {
            Haptics.warning()
            showToast(error.localizedDescription, isError: true)
        }
    }

    private nonisolated static func copySecurityScopedFile(url: URL, toDirectory destDir: URL) throws -> URL {
        let accessed = url.startAccessingSecurityScopedResource()
        defer { if accessed { url.stopAccessingSecurityScopedResource() } }

        var coordError: NSError?
        var innerResult: Result<URL, Error>?
        let coordinator = NSFileCoordinator()
        coordinator.coordinate(readingItemAt: url, options: [], error: &coordError) { readableURL in
            do {
                let fm = FileManager.default
                var isDir: ObjCBool = false
                guard fm.fileExists(atPath: readableURL.path, isDirectory: &isDir), !isDir.boolValue else {
                    throw NSError(
                        domain: "org.thevirtualbrain.studio.ios",
                        code: 2001,
                        userInfo: [NSLocalizedDescriptionKey: "Selected item is not a readable regular file."]
                    )
                }
                let rawBase = readableURL.lastPathComponent
                    .trimmingCharacters(in: .whitespacesAndNewlines)
                    .replacingOccurrences(of: "/", with: "")
                    .replacingOccurrences(of: "\\", with: "")
                guard !rawBase.isEmpty, rawBase != ".", rawBase != ".." else {
                    throw NSError(
                        domain: "org.thevirtualbrain.studio.ios",
                        code: 2002,
                        userInfo: [NSLocalizedDescriptionKey: "Invalid filename for import."]
                    )
                }
                try fm.createDirectory(at: destDir, withIntermediateDirectories: true)
                let uniqueName = "\(UUID().uuidString)_\(rawBase)"
                let destURL = destDir.appendingPathComponent(uniqueName)
                if fm.fileExists(atPath: destURL.path) {
                    try fm.removeItem(at: destURL)
                }
                try fm.copyItem(at: readableURL, to: destURL)
                innerResult = .success(destURL)
            } catch {
                innerResult = .failure(error)
            }
        }
        if let coordError { throw coordError }
        switch innerResult {
        case .success(let copied): return copied
        case .failure(let err): throw err
        case .none:
            throw NSError(
                domain: "org.thevirtualbrain.studio.ios",
                code: 2003,
                userInfo: [NSLocalizedDescriptionKey: "File coordination did not complete."]
            )
        }
    }

    func importFile(url: URL) {
        let importsDir = URL(fileURLWithPath: bridge.storageRoot).appendingPathComponent("imports", isDirectory: true)
        let targetProjectId = activeProjectId
        Task { [weak self] in
            do {
                let stagedURL = try await Task.detached(priority: .userInitiated) {
                    try Self.copySecurityScopedFile(url: url, toDirectory: importsDir)
                }.value
                defer { try? FileManager.default.removeItem(at: stagedURL) }
                guard let self else { return }
                let summary = self.bridge.importFile(atPath: stagedURL.path, intoProject: targetProjectId)
                if summary.ok {
                    self.refreshAll()
                    Haptics.success()
                    self.showToast("Imported \(summary.detectedKind): \(summary.importedGids.count) item(s)")
                } else {
                    Haptics.warning()
                    self.showToast(summary.message.isEmpty ? "Import failed" : summary.message, isError: true)
                }
            } catch {
                guard let self else { return }
                Haptics.warning()
                self.showToast("Import error: \(error.localizedDescription)", isError: true)
            }
        }
    }

    func deleteDatatype(gid: String) {
        do {
            try bridge.deleteDatatype(withGid: gid, fromProject: activeProjectId)
            refreshAll()
            Haptics.light()
        } catch {
            showToast(error.localizedDescription, isError: true)
        }
    }

    func loadMosaic(gid: String) {
        if let json = bridge.loadMosaicJSON(forGid: gid), let parsed = MosaicSpec.fromJSONString(json) {
            mosaic = parsed
            if !parsed.connectivity_gid.isEmpty {
                selectedConnectivityGid = parsed.connectivity_gid
            }
            refreshSweepTargets()
            selectedTab = .session
            Haptics.selection()
        }
    }

    func saveCurrentMosaic() {
        guard let json = mosaic.toJSONString() else { return }
        do {
            _ = try bridge.saveMosaicJSON(json, inProject: activeProjectId,
                                          connectivityGid: selectedConnectivityGid)
            refreshAll()
            Haptics.success()
            showToast("Saved Mosaic \"\(mosaic.title)\"")
        } catch {
            showToast(error.localizedDescription, isError: true)
        }
    }

    func resetMosaicForSelectedConnectivity(preserveModelName: Bool = false) {
        guard !selectedConnectivityGid.isEmpty else { return }
        let modelName = (preserveModelName ? mosaic.subnets.first?.model_name : nil) ?? "Generic2dOscillator"
        guard let json = bridge.defaultMosaicJSON(forConnectivityGid: selectedConnectivityGid,
                                                  modelName: modelName),
              var parsed = MosaicSpec.fromJSONString(json) else {
            showToast("Could not build default Mosaic for connectivity", isError: true)
            return
        }
        parsed.connectivity_gid = selectedConnectivityGid
        if !selectedSurfaceGid.isEmpty { parsed.surface_gid = selectedSurfaceGid }
        if !selectedRegionMappingGid.isEmpty { parsed.region_mapping_gid = selectedRegionMappingGid }
        mosaic = parsed
        refreshSweepTargets()
        Haptics.medium()
        let connTitle = connectivities.first(where: { $0.gid == selectedConnectivityGid })?.title ?? "Connectome"
        showToast("Reset model for \(connTitle)")
    }

    func mergeSubnetworksInMosaic() {
        guard !selectedConnectivityGid.isEmpty else { return }
        resetMosaicForSelectedConnectivity(preserveModelName: true)
    }

    func activeRegionLabels() -> [String] {
        guard !selectedConnectivityGid.isEmpty else { return [] }
        return bridge.regionLabels(forConnectivityGid: selectedConnectivityGid)
    }

    /// Moves a subset of nodes out of existing subnetworks into a new subnetwork (e.g., Epileptogenic Zone).
    func addCustomSubnetwork(name: String, nodes: [Int32], modelName: String) {
        let nodeSet = Set(nodes)
        guard !nodeSet.isEmpty else { return }
        var updated: [MosaicSubnetworkSpec] = []
        for var sn in mosaic.subnets {
            sn.node_indices.removeAll { nodeSet.contains($0) }
            if !sn.node_indices.isEmpty {
                updated.append(sn)
            }
        }
        var newSn = mosaic.subnets.first ?? MosaicSubnetworkSpec()
        newSn.name = name.trimmingCharacters(in: .whitespaces).isEmpty ? "Subnetwork \(updated.count)" : name
        newSn.node_indices = nodes.sorted()
        newSn.model_name = modelName
        newSn.model_params = [:]
        updated.append(newSn)
        mosaic.subnets = updated

        let newIdx = updated.count - 1
        if newIdx > 0 {
            mosaic.inter_projections.append(
                MosaicInterProjectionSpec(name: "S0_to_S\(newIdx)", src_subnet: 0, tgt_subnet: newIdx)
            )
            mosaic.inter_projections.append(
                MosaicInterProjectionSpec(name: "S\(newIdx)_to_S0", src_subnet: newIdx, tgt_subnet: 0)
            )
        }
        refreshSweepTargets()
        Haptics.success()
        showToast("Added \"\(newSn.name)\" (\(newSn.node_indices.count) nodes)")
    }

    func cloneModifiedConnectivity(newTitle: String, normalizeMode: Int32,
                                   weightScale: Double, tractScale: Double,
                                   lesionedRegions: [Int32]) {
        guard !selectedConnectivityGid.isEmpty else { return }
        let nums = lesionedRegions.map { NSNumber(value: $0) }
        do {
            let newGid = try bridge.cloneModifiedConnectivityGid(
                selectedConnectivityGid,
                inProject: activeProjectId,
                newTitle: newTitle,
                normalizeMode: normalizeMode,
                weightScale: weightScale,
                tractScale: tractScale,
                lesionedRegions: nums
            )
            refreshAll()
            selectedConnectivityGid = newGid
            Haptics.success()
            showToast("Saved modified connectome \"\(newTitle)\"")
        } catch {
            Haptics.warning()
            showToast(error.localizedDescription, isError: true)
        }
    }

    func createSyntheticConnectivity(title: String, nRegions: Int32, weightScale: Double) {
        do {
            let newGid = try bridge.createSyntheticConnectivity(
                inProject: activeProjectId,
                title: title,
                nRegions: nRegions,
                weightScale: weightScale
            )
            refreshAll()
            selectedConnectivityGid = newGid
            Haptics.success()
            showToast("Created \(nRegions)-region connectome")
        } catch {
            Haptics.warning()
            showToast(error.localizedDescription, isError: true)
        }
    }

    func addInterProjection() {
        let nSub = mosaic.subnets.count
        guard nSub >= 1 else { return }
        let src = 0
        let tgt = (nSub >= 2) ? 1 : 0
        let idx = mosaic.inter_projections.count
        mosaic.inter_projections.append(
            MosaicInterProjectionSpec(
                name: "proj_\(idx)",
                src_subnet: src,
                tgt_subnet: tgt,
                src_cvar: 0,
                tgt_cvar: 0,
                coupling_kind: "Linear",
                coupling_a: 0.15,
                coupling_b: 0.0,
                scale: 1.0
            )
        )
        refreshSweepTargets()
        Haptics.light()
    }

    func splitHemispheresInMosaic() {
        guard let first = mosaic.subnets.first, first.node_indices.count >= 2 else { return }
        let half = first.node_indices.count / 2
        var lh = first
        lh.name = "Left Hemisphere"
        lh.node_indices = Array(first.node_indices.prefix(half))

        var rh = first
        rh.name = "Right Hemisphere"
        rh.node_indices = Array(first.node_indices.dropFirst(half))

        mosaic.subnets = [lh, rh]
        mosaic.inter_projections = [
            MosaicInterProjectionSpec(name: "LH_to_RH", src_subnet: 0, tgt_subnet: 1),
            MosaicInterProjectionSpec(name: "RH_to_LH", src_subnet: 1, tgt_subnet: 0)
        ]
        refreshSweepTargets()
        Haptics.medium()
        showToast("Split into LH (\(lh.node_indices.count)) + RH (\(rh.node_indices.count)) subnetworks")
    }

    func launchSingleSimulation() {
        guard !selectedConnectivityGid.isEmpty, let json = mosaic.toJSONString() else {
            showToast("Select or create a Connectivity first", isError: true)
            return
        }
        let ok = bridge.launchSimulation(
            inProject: activeProjectId,
            mosaicJSON: json,
            connectivityGid: selectedConnectivityGid,
            surfaceGid: selectedSurfaceGid.isEmpty ? nil : selectedSurfaceGid,
            regionMappingGid: selectedRegionMappingGid.isEmpty ? nil : selectedRegionMappingGid
        )
        if ok {
            Haptics.medium()
            showToast("Simulation queued")
            pollOnce()
        } else {
            Haptics.warning()
            showToast("Failed to launch simulation", isError: true)
        }
    }

    func launchParameterSweep(axes: [SweepAxisDraft]) {
        guard !selectedConnectivityGid.isEmpty, let mosaicJSON = mosaic.toJSONString() else {
            showToast("Select a Connectivity and Model first", isError: true)
            return
        }
        let payload = axes.map { ["key": $0.key, "lo": $0.lo, "hi": $0.hi, "steps": $0.steps] as [String: Any] }
        guard let data = try? JSONSerialization.data(withJSONObject: payload),
              let axesJSON = String(data: data, encoding: .utf8) else { return }

        let ckptPath = checkpointFileURL().path
        try? FileManager.default.removeItem(atPath: ckptPath)

        let dimsLabel = axes.map { "\($0.steps)" }.joined(separator: "×")
        let meta = SavedSweepCheckpointMeta(
            projectId: activeProjectId,
            connectivityGid: selectedConnectivityGid,
            mosaicJSON: mosaicJSON,
            axesJSON: axesJSON,
            checkpointPath: ckptPath,
            summaryTitle: "Sweep \(dimsLabel) — \(mosaic.title)",
            savedAt: Date()
        )
        activeSweepDraftMeta = meta
        resumableCheckpoint = nil
        clearCheckpointMetaDisk()

        let ok = bridge.launchParameterSweep(
            inProject: activeProjectId,
            mosaicJSON: mosaicJSON,
            connectivityGid: selectedConnectivityGid,
            axesJSON: axesJSON,
            maxThreads: recommendedMaxThreads,
            checkpointPath: ckptPath
        )
        if ok {
            Haptics.medium()
            showToast("Parameter Sweep (\(dimsLabel)) queued")
            pollOnce()
        } else {
            activeSweepDraftMeta = nil
            Haptics.warning()
            showToast("Could not queue sweep", isError: true)
        }
    }

    func resumeSavedSweepCheckpoint() {
        guard let meta = resumableCheckpoint else { return }
        activeSweepDraftMeta = meta
        resumableCheckpoint = nil
        clearCheckpointMetaDisk()

        let ok = bridge.launchParameterSweep(
            inProject: meta.projectId,
            mosaicJSON: meta.mosaicJSON,
            connectivityGid: meta.connectivityGid,
            axesJSON: meta.axesJSON,
            maxThreads: recommendedMaxThreads,
            checkpointPath: meta.checkpointPath
        )
        if ok {
            Haptics.success()
            showToast("Resuming sweep from checkpoint")
            pollOnce()
        } else {
            showToast("Could not resume sweep checkpoint", isError: true)
        }
    }

    func discardSavedSweepCheckpoint() {
        if let path = resumableCheckpoint?.checkpointPath {
            try? FileManager.default.removeItem(atPath: path)
        }
        resumableCheckpoint = nil
        clearCheckpointMetaDisk()
    }

    func launchMonteCarloBank(priors: [PriorDimDraft], nSims: Int, burnInMs: Double, features: [String]) {
        guard !selectedConnectivityGid.isEmpty, let mosaicJSON = mosaic.toJSONString() else {
            showToast("Select a Connectivity first", isError: true)
            return
        }
        let cfg: [String: Any] = [
            "n_sims": nSims,
            "burn_in_ms": burnInMs,
            "seed": 42,
            "features": features,
            "priors": priors.map { ["key": $0.key, "kind": $0.kind, "lo": $0.lo, "hi": $0.hi] }
        ]
        guard let data = try? JSONSerialization.data(withJSONObject: cfg),
              let cfgJSON = String(data: data, encoding: .utf8) else { return }

        let ok = bridge.launchMonteCarloBank(
            inProject: activeProjectId,
            mosaicJSON: mosaicJSON,
            connectivityGid: selectedConnectivityGid,
            configJSON: cfgJSON,
            maxThreads: recommendedMaxThreads
        )
        if ok {
            Haptics.medium()
            showToast("MC Bank (\(nSims) sims) queued")
            pollOnce()
        } else {
            showToast("Failed to queue MC Bank", isError: true)
        }
    }

    func launchCdeTraining(estimator: String, epochs: Int, hiddenDim: Int) {
        guard !selectedBankGid.isEmpty else {
            showToast("Generate a SimulationBank first", isError: true)
            return
        }
        if bridge.launchCdeTraining(inProject: activeProjectId, bankGid: selectedBankGid,
                                    estimatorKind: estimator, epochs: Int32(epochs), hiddenDim: Int32(hiddenDim)) {
            Haptics.medium()
            showToast("CDE Training (\(estimator)) queued")
            pollOnce()
        } else {
            showToast("Failed to queue CDE Training", isError: true)
        }
    }

    func launchCalibration(nCal: Int, nPostSamples: Int) {
        guard !selectedPosteriorGid.isEmpty, !selectedBankGid.isEmpty else {
            showToast("Requires trained Posterior + SimulationBank", isError: true)
            return
        }
        if bridge.launchCalibration(inProject: activeProjectId, posteriorGid: selectedPosteriorGid,
                                    bankGid: selectedBankGid, nCal: Int32(nCal), nPostSamples: Int32(nPostSamples)) {
            Haptics.medium()
            showToast("SBC Calibration queued")
            pollOnce()
        } else {
            showToast("Failed to queue calibration", isError: true)
        }
    }

    func launchInference(nSamples: Int) {
        guard !selectedPosteriorGid.isEmpty else {
            showToast("Train an AmortizedPosterior first", isError: true)
            return
        }
        let ok = bridge.launchInference(
            inProject: activeProjectId,
            posteriorGid: selectedPosteriorGid,
            obsTimeseriesGid: selectedTimeSeriesGid.isEmpty ? nil : selectedTimeSeriesGid,
            bankGid: selectedBankGid.isEmpty ? nil : selectedBankGid,
            nSamples: Int32(nSamples)
        )
        if ok {
            Haptics.medium()
            showToast("Posterior Inference queued")
            pollOnce()
        } else {
            showToast("Inference requires compatible observation or bank", isError: true)
        }
    }

    func launchAnalyzer(_ kind: TVBAnalyzerKind) {
        let sourceGid = kind.requiresConnectivity ? selectedConnectivityGid : selectedTimeSeriesGid
        guard !sourceGid.isEmpty else {
            showToast(kind.requiresConnectivity ? "Select a Connectivity first" : "Select a TimeSeries first",
                      isError: true)
            return
        }
        if bridge.launchAnalyzer(inProject: activeProjectId, analyzerKind: kind.rawValue,
                                 sourceGid: sourceGid, windowSamples: 20, stepSamples: 4, maxLag: 20) {
            Haptics.light()
            showToast("\(kind.title) queued")
            pollOnce()
        } else {
            showToast("Could not queue \(kind.title)", isError: true)
        }
    }

    func launchStarterPackDownload() {
        if bridge.launchStarterPackDownload(inProject: activeProjectId) {
            Haptics.medium()
            showToast("Downloading TVB Starter Pack...")
            pollOnce()
        }
    }

    func launchCatalogDownload(itemId: String) {
        if bridge.launchCatalogDownload(withItemId: itemId, inProject: activeProjectId) {
            Haptics.light()
            showToast("Dataset download queued")
            pollOnce()
        }
    }

    // MARK: - iOS Backgrounding & SweepCheckpoint Persistence

    private func endBackgroundTaskIfNeeded() {
        backgroundEndTask?.cancel()
        backgroundEndTask = nil
        if backgroundTaskId != .invalid {
            let taskId = backgroundTaskId
            backgroundTaskId = .invalid
            UIApplication.shared.endBackgroundTask(taskId)
        }
    }

    func handleScenePhaseChange(_ phase: ScenePhase) {
        switch phase {
        case .background:
            guard queue.hasActive else { return }
            endBackgroundTaskIfNeeded()
            backgroundTaskId = UIApplication.shared.beginBackgroundTask(withName: "TVBSweepCheckpoint") { [weak self] in
                Task { @MainActor [weak self] in
                    self?.endBackgroundTaskIfNeeded()
                }
            }
            if queue.activeBadge == "SWEEP", let meta = activeSweepDraftMeta {
                // Trigger cooperative cancellation so JobManager saves SweepCheckpoint atomically.
                saveCheckpointMetaDisk(meta)
                resumableCheckpoint = meta
                bridge.cancelActiveJob()
            }
            backgroundEndTask = Task { @MainActor [weak self] in
                try? await Task.sleep(for: .seconds(2.0))
                guard !Task.isCancelled else { return }
                self?.endBackgroundTaskIfNeeded()
            }
        case .active:
            endBackgroundTaskIfNeeded()
            loadResumableCheckpointMetadata()
            pollOnce()
        default:
            break
        }
    }

    private func checkpointFileURL() -> URL {
        URL(fileURLWithPath: bridge.storageRoot).appendingPathComponent("active_sweep.tvbs")
    }

    private func checkpointMetaURL() -> URL {
        URL(fileURLWithPath: bridge.storageRoot).appendingPathComponent("active_sweep_meta.json")
    }

    private func saveCheckpointMetaDisk(_ meta: SavedSweepCheckpointMeta) {
        if let data = try? JSONEncoder().encode(meta) {
            try? data.write(to: checkpointMetaURL(), options: .atomic)
        }
    }

    private func clearCheckpointMetaDisk() {
        try? FileManager.default.removeItem(at: checkpointMetaURL())
    }

    private func loadResumableCheckpointMetadata() {
        guard FileManager.default.fileExists(atPath: checkpointFileURL().path),
              let data = try? Data(contentsOf: checkpointMetaURL()),
              let meta = try? JSONDecoder().decode(SavedSweepCheckpointMeta.self, from: data) else {
            resumableCheckpoint = nil
            return
        }
        resumableCheckpoint = meta
    }

    // MARK: - Reactive SessionDAG Actions

    private func loadToolSpecs() {
        let raw = bridge.workbenchToolsJSON()
        if let decoded = decodeJSON([ToolSpecModel].self, from: raw, context: "workbenchToolsJSON") {
            toolSpecs = decoded
            toolSpecsById = Dictionary(decoded.map { ($0.id, $0) }, uniquingKeysWith: { _, latest in latest })
        }
        let wfRaw = bridge.workbenchWorkflowsJSON()
        if let decodedWf = decodeJSON([WorkflowSpecModel].self, from: wfRaw, context: "workbenchWorkflowsJSON") {
            workflows = decodedWf
        }
    }

    func refreshProjectLibrary() {
        let raw = bridge.projectLibraryJson()
        if let decoded = decodeJSON([ProjectLibraryItem].self, from: raw, context: "projectLibraryJson") {
            projectLibrary = decoded
        }
    }

    func setSessionTitle(_ title: String) {
        let trimmed = title.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        bridge.setSessionTitle(trimmed)
        reloadSessionSnapshot()
        refreshSavedSessions()
        Haptics.success()
        showToast("Renamed session to \"\(trimmed)\"")
    }

    func renameBranch(branchId: String, name: String) {
        let trimmed = name.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        if bridge.renameBranch(branchId, name: trimmed) {
            reloadSessionSnapshot()
            refreshSavedSessions()
            Haptics.success()
            showToast("Renamed branch to \"\(trimmed)\"")
        }
    }

    func connectivityRegions(forCell cellId: String) -> [ConnectivityRegionItem] {
        let raw = bridge.connectivityRegionsJson(forCell: cellId)
        return decodeJSON([ConnectivityRegionItem].self, from: raw, context: "connectivityRegionsJson") ?? []
    }

    func modelCatalogParams(forModel modelName: String) -> [ModelCatalogParamItem] {
        let raw = bridge.modelCatalogParamsJson(forModel: modelName)
        return decodeJSON([ModelCatalogParamItem].self, from: raw, context: "modelCatalogParamsJson") ?? []
    }

    func renameDatatype(gid: String, title: String) {
        let trimmed = title.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        if bridge.renameDatatypeGid(gid, title: trimmed) {
            refreshAll()
            Haptics.success()
            showToast("Renamed to \"\(trimmed)\"")
        } else {
            Haptics.warning()
            showToast("Could not rename item", isError: true)
        }
    }

    func deleteProjectLibraryItem(gid: String) {
        if bridge.deleteDatatypeGid(gid) {
            refreshAll()
            Haptics.light()
            showToast("Deleted item from Project Library")
        } else {
            Haptics.warning()
            showToast("Delete failed", isError: true)
        }
    }

    /// Import a security-scoped URL into a specific `data.import_file` cell (or create one at tail).
    /// Performs the NSFileCoordinator-wrapped copy off the main thread while holding security-scoped access.
    func importFileIntoCell(cellId: String?, url: URL) {
        let importsDir = URL(fileURLWithPath: bridge.storageRoot).appendingPathComponent("imports", isDirectory: true)
        let displayName = url.lastPathComponent
        Task { [weak self] in
            do {
                let stagedURL = try await Task.detached(priority: .userInitiated) {
                    try Self.copySecurityScopedFile(url: url, toDirectory: importsDir)
                }.value
                guard let self else { return }
                let targetCellId: String
                if let cid = cellId, !cid.isEmpty, self.sessionSnapshot.cell(id: cid) != nil {
                    targetCellId = cid
                } else {
                    targetCellId = self.addCell(toolId: "data.import_file", params: [:], afterCellId: "", autoRun: false)
                }
                guard !targetCellId.isEmpty else {
                    Haptics.warning()
                    self.showToast("Could not create import cell for \(displayName)", isError: true)
                    return
                }
                try self.bridge.importFile(intoCell: targetCellId, path: stagedURL.path)
                self.reloadSessionSnapshot()
                self.refreshAll()
                self.refreshSavedSessions()
                Haptics.success()
                self.showToast("Imported \(displayName)")
            } catch {
                guard let self else { return }
                self.reloadSessionSnapshot()
                self.refreshAll()
                Haptics.warning()
                self.showToast("Import failed (\(displayName)): \(error.localizedDescription)", isError: true)
            }
        }
    }

    func setCellModelParamValue(cellId: String, dictKey: String, key: String, value: Double) {
        guard let cell = sessionSnapshot.cell(id: cellId) else { return }
        var obj = cell.params[dictKey]?.objectValue ?? [:]
        obj[key] = .double(value)
        setCellParam(cellId: cellId, paramName: dictKey, value: .object(obj))
    }

    func setCellModelParamDict(cellId: String, dictKey: String, values: [String: Double]) {
        var obj: [String: JSONValue] = [:]
        for (k, v) in values {
            obj[k] = .double(v)
        }
        setCellParam(cellId: cellId, paramName: dictKey, value: .object(obj))
    }

    /// Resolve active neural mass model name for a cell (`model.configure`, `dyn.*`, `mosaic.add_subnetwork`).
    func activeModelName(for cell: SessionCellModel) -> String {
        let paramModel = [
            cell.params["model"]?.stringValue,
            cell.params["model_name"]?.stringValue
        ]
        .compactMap { $0 }
        .first(where: { !$0.isEmpty })

        if cell.state != "clean", let paramModel {
            return paramModel
        }
        if let m = cell.payload["model"]?.stringValue, !m.isEmpty { return m }
        if let dm = cell.payload["dynamics_range"]?.objectValue?["model"]?.stringValue, !dm.isEmpty {
            return dm
        }
        if let subs = cell.payload["mosaic_summary"]?.objectValue?["subnets"]?.arrayValue {
            let reqName = cell.params["name"]?.stringValue ?? ""
            if !reqName.isEmpty {
                for sn in subs {
                    if sn.objectValue?["name"]?.stringValue == reqName,
                       let m = sn.objectValue?["model"]?.stringValue, !m.isEmpty {
                        return m
                    }
                }
            }
            if let lastM = subs.last?.objectValue?["model"]?.stringValue, !lastM.isEmpty {
                return lastM
            }
        }
        if let paramModel { return paramModel }
        return "MontbrioPazoRoxin"
    }

    /// Find the first compatible `datatype_ref` port on `cellId` for `item` and bind it to `gid:<gid>`.
    @discardableResult
    func bindLibraryItem(_ item: ProjectLibraryItem, toCellId cellId: String) -> Bool {
        guard let cell = sessionSnapshot.cell(id: cellId),
              let spec = toolSpecsById[cell.tool_id] else {
            return false
        }
        for p in spec.params where p.kind == "datatype_ref" {
            let filter = p.datatype_filter ?? ""
            if TVBDatatypeMatching.matches(actualType: item.type, filter: filter) {
                setCellBinding(cellId: cellId, portName: p.name, target: "gid:\(item.gid)")
                showToast("Bound \"\(item.displayName)\" → #\(cell.seq_num) \(p.name)")
                return true
            }
        }
        showToast("Cell #\(cell.seq_num) (\(cell.tool_id)) has no port accepting \(item.type)", isError: true)
        return false
    }

    /// Resolve (toolId, portName) for spawning a new cell from a ProjectLibraryItem, or nil for terminal report types.
    private func spawnTarget(for item: ProjectLibraryItem) -> (toolId: String, portName: String)? {
        if let d = bridge.defaultTool(forDatatype: item.type),
           let tid = d["tool_id"], !tid.isEmpty,
           let port = d["port_name"], !port.isEmpty {
            return (tid, port)
        }
        return nil
    }

    func canSpawnCell(for item: ProjectLibraryItem) -> Bool {
        spawnTarget(for: item) != nil
    }

    /// Spawn a new downstream cell at the tail of the active branch wired directly to `item`.
    @discardableResult
    func spawnCellForLibraryItem(_ item: ProjectLibraryItem) -> Bool {
        guard let target = spawnTarget(for: item) else {
            return false
        }
        let cid = addCell(toolId: target.toolId, params: [:], afterCellId: "", autoRun: false)
        guard !cid.isEmpty else { return false }
        setCellBinding(cellId: cid, portName: target.portName, target: "gid:\(item.gid)")
        runCell(cellId: cid, cascade: false)
        showToast("Added \(target.toolId) bound to \"\(item.displayName)\"")
        return true
    }

    func buildBrainMesh(
        surfaceGid: String?,
        regionMappingGid: String?,
        connectivityGid: String?,
        sensorsGid: String?,
        tractsGid: String?,
        timeseriesGid: String?,
        scalarMapGid: String? = nil,
        overlayMode: String = "Auto",
        scalarRow: Int = 0,
        mosaicJSON: String? = nil,
        mode: Int32,
        splitHemispheres: Bool,
        showEdges: Bool = true,
        showRegionBorders: Bool = true,
        edgeThreshold: Float = 0.2,
        timeIndex: Int32 = 0,
        stateVarIndex: Int32 = 0,
        selectedRegion: Int32 = -1
    ) -> TVBBrainMeshPayload {
        let suppressTs = (overlayMode == "Parcellation" || overlayMode == "ScalarMap")
        return bridge.buildBrainMesh(
            withSurfaceGid: surfaceGid,
            regionMappingGid: regionMappingGid,
            connectivityGid: connectivityGid,
            sensorsGid: sensorsGid,
            tractsGid: tractsGid,
            timeseriesGid: suppressTs ? nil : timeseriesGid,
            scalarMapGid: overlayMode == "Parcellation" ? nil : scalarMapGid,
            overlayMode: overlayMode,
            scalarRow: scalarRow,
            mosaicJSON: mosaicJSON,
            mode: mode,
            splitHemispheres: splitHemispheres,
            showEdges: showEdges,
            showRegionBorders: showRegionBorders,
            edgeThreshold: edgeThreshold,
            time: timeIndex,
            stateVarIndex: stateVarIndex,
            selectedRegion: selectedRegion
        )
    }

    /// Resolve available sweepable params for a `param.space` or `fit.*` cell.
    func availableParamsForCell(_ cell: SessionCellModel) -> [AvailableParamItem] {
        let fromPayload = AvailableParamItem.parse(from: cell)
        if !fromPayload.isEmpty { return fromPayload }

        if cell.tool_id.hasPrefix("fit.") {
            let modelName = activeModelName(for: cell)
            var out = modelCatalogParams(forModel: modelName).map {
                AvailableParamItem(key: "model.\($0.name)", description: $0.doc, defaultVal: $0.default_val, lo: $0.lo, hi: $0.hi)
            }
            out.append(AvailableParamItem(key: "coupling_scale", description: "Global long-range coupling scale", defaultVal: 1.0, lo: 0.0, hi: 5.0))
            out.append(AvailableParamItem(key: "cv", description: "Axonal conduction velocity (mm/ms)", defaultVal: 4.0, lo: 0.5, hi: 20.0))
            return out
        }

        // Fallback: load bound or latest MosaicNetwork and query availableSweepTargets
        var mosGid = ""
        if let tgt = cell.input_bindings["mosaic_gid"] {
            if tgt.hasPrefix("gid:") {
                mosGid = String(tgt.dropFirst(4))
            } else if tgt.hasPrefix("cell:") {
                let srcId = String(tgt.dropFirst(5))
                if let src = sessionSnapshot.cell(id: srcId) {
                    mosGid = src.output_gids.first ?? ""
                }
            }
        }
        if mosGid.isEmpty {
            mosGid = mosaicList.first?.gid ?? ""
        }
        if !mosGid.isEmpty, let mosJSON = bridge.loadMosaicJSON(forGid: mosGid) {
            let targets = bridge.availableSweepTargets(forMosaicJSON: mosJSON)
            return targets.map {
                AvailableParamItem(key: $0.key, description: $0.targetDescription, defaultVal: $0.defaultVal, lo: $0.lo, hi: $0.hi)
            }
        }
        return []
    }

    func reloadSessionSnapshot(from explicitJSON: String? = nil) {
        let raw = explicitJSON ?? bridge.sessionSnapshotJSON()
        if let decoded = decodeJSON(SessionSnapshot.self, from: raw, context: "sessionSnapshotJSON") {
            sessionSnapshot = decoded
            if let fid = focusedCellId, !decoded.active_branch_cell_ids.contains(fid) {
                focusedCellId = decoded.active_branch_cell_ids.last
            } else if focusedCellId == nil {
                focusedCellId = decoded.active_branch_cell_ids.last
            }
            refreshNextSuggestions()
        }
    }

    func refreshSavedSessions() {
        let raw = bridge.sessionListJSON()
        if let decoded = decodeJSON([SavedSessionSummary].self, from: raw, context: "sessionListJSON") {
            savedSessions = decoded
        }
    }

    func refreshNextSuggestions(anchorCellId: String? = nil) {
        let tailId = sessionSnapshot.active_branch_cell_ids.last
            ?? sessionSnapshot.activeBranchCells.last?.id
            ?? ""
        let anchor = anchorCellId ?? tailId
        nextSuggestions = suggestNext(anchorCellId: anchor, query: "")
    }

    func suggestNext(anchorCellId: String = "", query: String = "") -> [SuggestedToolItem] {
        let raw = bridge.sessionSuggestNextJSON(anchorCellId, query: query)
        return decodeJSON([SuggestedToolItem].self, from: raw, context: "sessionSuggestNextJSON") ?? []
    }

    func sessionPoll() {
        if bridge.sessionPollAsyncCompletions() {
            reloadSessionSnapshot()
            refreshAll()
            refreshSavedSessions()
        }
    }

    func newSession(title: String = "Untitled Session") {
        let json = bridge.sessionNew(withTitle: title)
        focusedCellId = nil
        reloadSessionSnapshot(from: json)
        refreshSavedSessions()
        Haptics.medium()
    }

    func loadSession(id: String) {
        let json = bridge.sessionLoad(byId: id)
        focusedCellId = nil
        reloadSessionSnapshot(from: json)
        refreshSavedSessions()
        Haptics.selection()
    }

    @discardableResult
    func addCell(toolId: String,
                 params: [String: Any] = [:],
                 afterCellId: String = "",
                 autoRun: Bool = true) -> String {
        var paramsStr = "{}"
        if !params.isEmpty,
           let data = try? JSONSerialization.data(withJSONObject: params),
           let s = String(data: data, encoding: .utf8) {
            paramsStr = s
        }
        let cid = bridge.sessionAddCell(toolId, paramsJSON: paramsStr, afterCellId: afterCellId, autoRun: autoRun)
        if !cid.isEmpty {
            focusedCellId = cid
        }
        reloadSessionSnapshot()
        refreshAll()
        refreshSavedSessions()
        Haptics.light()
        return cid
    }

    @discardableResult
    func addWorkflow(workflowId: String,
                     afterCellId: String = "",
                     autoRun: Bool = true) -> [String] {
        let ids = bridge.sessionAddWorkflow(workflowId, afterCellId: afterCellId, autoRun: autoRun)
        if let last = ids.last {
            focusedCellId = last
        }
        reloadSessionSnapshot()
        refreshAll()
        refreshSavedSessions()
        Haptics.medium()
        return ids
    }

    func removeCell(cellId: String) {
        if bridge.sessionRemoveCell(cellId) {
            if focusedCellId == cellId {
                focusedCellId = nil
            }
            reloadSessionSnapshot()
            refreshSavedSessions()
            Haptics.light()
        }
    }

    func setCellParam(cellId: String, paramName: String, value: JSONValue) {
        // Auto-sync [p_min, p_max] (or p1/p2 bounds) when a `model_param` picker changes.
        if let cell = sessionSnapshot.cell(id: cellId),
           let spec = toolSpecsById[cell.tool_id],
           let pSpec = spec.params.first(where: { $0.name == paramName }),
           pSpec.kind == "model_param",
           let newParamName = value.stringValue, !newParamName.isEmpty {
            let modelName = activeModelName(for: cell)
            if let meta = modelCatalogParams(forModel: modelName).first(where: { $0.name == newParamName }) {
                var patch: [String: JSONValue] = [paramName: value]
                if paramName == "param_name" {
                    patch["p_min"] = .double(meta.lo)
                    patch["p_max"] = .double(meta.hi)
                } else if paramName == "param1" {
                    patch["p1_min"] = .double(meta.lo)
                    patch["p1_max"] = .double(meta.hi)
                } else if paramName == "param2" {
                    patch["p2_min"] = .double(meta.lo)
                    patch["p2_max"] = .double(meta.hi)
                }
                setCellParams(cellId: cellId, patch: patch)
                return
            }
        }
        bridge.sessionSetCellParam(cellId, paramName: paramName, valueJSON: value.toJSONString())
        reloadSessionSnapshot()
        refreshAll()
    }

    @discardableResult
    func setCellParams(cellId: String, patch: [String: JSONValue]) -> Bool {
        guard !patch.isEmpty else { return false }
        let patchJSON = JSONValue.object(patch).toJSONString()
        let ok = bridge.sessionSetCellParams(cellId, paramsJSON: patchJSON)
        reloadSessionSnapshot()
        refreshAll()
        return ok
    }

    func setCellPreset(cellId: String, preset: String) {
        var patch: [String: JSONValue] = ["preset": .string(preset)]
        if preset != "custom" {
            patch["label"] = .string("")
            patch["params"] = .object([:])
        }
        setCellParams(cellId: cellId, patch: patch)
    }

    func setCellModel(cellId: String, model: String) {
        let toolId = sessionSnapshot.cell(id: cellId)?.tool_id ?? ""
        var patch: [String: JSONValue] = ["model": .string(model)]
        if toolId == "model.configure" {
            patch["preset"] = .string("custom")
            patch["params"] = .object([:])
            patch["dyn_range"] = .string("")
        } else if toolId == "mosaic.add_subnetwork" {
            patch["model_params"] = .object([:])
            patch["apply_dyn"] = .bool(false)
        } else if toolId.hasPrefix("dyn.") {
            patch["params"] = .object([:])
            patch["dyn_range"] = .string("")
            patch["inherit_mosaic"] = .bool(false)
            let catalogParams = modelCatalogParams(forModel: model)
            if toolId == "dyn.continue_1d" {
                if let p1 = catalogParams.first {
                    patch["param_name"] = .string(p1.name)
                    patch["p_min"] = .double(p1.lo)
                    patch["p_max"] = .double(p1.hi)
                } else {
                    patch["param_name"] = .string("")
                }
            } else if toolId == "dyn.continue_codim2" {
                if let p1 = catalogParams.first {
                    patch["param1"] = .string(p1.name)
                    patch["p1_min"] = .double(p1.lo)
                    patch["p1_max"] = .double(p1.hi)
                }
                if catalogParams.count >= 2 {
                    let p2 = catalogParams[1]
                    patch["param2"] = .string(p2.name)
                    patch["p2_min"] = .double(p2.lo)
                    patch["p2_max"] = .double(p2.hi)
                } else if let p1 = catalogParams.first {
                    patch["param2"] = .string(p1.name)
                    patch["p2_min"] = .double(p1.lo)
                    patch["p2_max"] = .double(p1.hi)
                }
            }
        } else if toolId.hasPrefix("fit.") {
            let catalogParams = modelCatalogParams(forModel: model)
            if let first = catalogParams.first, let cell = sessionSnapshot.cell(id: cellId) {
                let names = Set(catalogParams.map(\.name))
                for k in ["param0_key", "param1_key", "param_path"] {
                    if let cur = cell.params[k]?.stringValue, cur.hasPrefix("model.") {
                        let sub = String(cur.dropFirst(6))
                        if !names.contains(sub) {
                            patch[k] = .string("model.\(first.name)")
                        }
                    }
                }
            }
        } else {
            patch["params"] = .object([:])
        }
        setCellParams(cellId: cellId, patch: patch)
    }

    func setCellModelSubparam(cellId: String, key: String, value: Double) {
        guard let cell = sessionSnapshot.cell(id: cellId) else { return }
        var obj = cell.params["params"]?.objectValue ?? [:]
        obj[key] = .double(value)
        setCellParam(cellId: cellId, paramName: "params", value: .object(obj))
    }

    func setCellBinding(cellId: String, portName: String, target: String) {
        bridge.sessionSetCellBinding(cellId, portName: portName, target: target)
        reloadSessionSnapshot()
        refreshAll()
        Haptics.selection()
    }

    func compatibleSources(forCell cellId: String, portName: String) -> [String] {
        bridge.sessionCompatibleSources(forCell: cellId, portName: portName)
    }

    func runCell(cellId: String, cascade: Bool = true) {
        if let cell = sessionSnapshot.cell(id: cellId), cell.isRunningOrQueued {
            return
        }
        _ = bridge.sessionRunCell(cellId, cascade: cascade)
        reloadSessionSnapshot()
        refreshAll()
        refreshSavedSessions()
        Haptics.light()
    }

    func runStaleCells() {
        let count = bridge.sessionRunStaleCells()
        reloadSessionSnapshot()
        refreshAll()
        refreshSavedSessions()
        Haptics.medium()
        if count > 0 {
            showToast("Running \(count) stale cell(s)")
        }
    }

    func forkBranch(afterCellId: String, name: String = "") {
        let newBranchId = bridge.sessionForkBranch(afterCell: afterCellId, name: name)
        reloadSessionSnapshot()
        refreshSavedSessions()
        Haptics.success()
        if let br = sessionSnapshot.branches.first(where: { $0.id == newBranchId }) {
            showToast("Forked \(br.name)")
        }
    }

    func switchBranch(branchId: String) {
        if bridge.sessionSwitchBranch(branchId) {
            focusedCellId = nil
            reloadSessionSnapshot()
            refreshSavedSessions()
            Haptics.selection()
        }
    }

    func setAutoRerunPolicy(thresholdMs: Double, enabled: Bool, alwaysRerunAll: Bool) {
        bridge.sessionSetAutoRerunThresholdMs(thresholdMs, enabled: enabled, alwaysRerunAll: alwaysRerunAll)
        reloadSessionSnapshot()
        Haptics.selection()
    }

    // MARK: - Polling, Notifications & Thermal State

    private func startPolling() {
        pollTimer?.invalidate()
        pollTimer = Timer.scheduledTimer(withTimeInterval: 0.2, repeats: true) { [weak self] _ in
            Task { @MainActor in
                self?.pollOnce()
            }
        }
    }

    func pollOnce() {
        sessionPoll()
        queue = bridge.queueSnapshot()
        let completed = bridge.pollCompletedEvents()
        if !completed.isEmpty {
            refreshAll()
            for ev in completed {
                if ev.success {
                    Haptics.success()
                    for (gid, type) in zip(ev.createdGids, ev.createdTypes) {
                        if type.hasPrefix("TimeSeries") { selectedTimeSeriesGid = gid }
                        else if type == "DataTypeGroup" {
                            selectedPseGid = gid
                            activeSweepDraftMeta = nil
                            resumableCheckpoint = nil
                            clearCheckpointMetaDisk()
                        } else if type == "SimulationBank" { selectedBankGid = gid }
                        else if type == "AmortizedPosterior" { selectedPosteriorGid = gid }
                        else if type == "PosteriorCalibrationReport" { selectedCalibrationGid = gid }
                        else if type == "PosteriorResult" { selectedPosteriorResultGid = gid }
                        else if TVBDatatypeMatching.matches(actualType: type, filter: "MatrixAnalysis") {
                            selectedMatrixGid = gid
                        }
                    }
                } else if !ev.cancelled {
                    Haptics.warning()
                }
            }
        }

        let notices = bridge.pollNotices()
        for n in notices {
            showToast("\(n.title): \(n.body)", isError: n.severity >= 3)
            if n.worthyOfNotification && notificationsEnabled {
                postLocalNotification(title: n.title, body: n.body)
            }
        }

        pollTickCount += 1
        if pollTickCount % 5 == 0 {
            resources = bridge.resourceSnapshot(forProject: activeProjectId)
        }
    }

    private func observeThermalState() {
        thermalObserver = NotificationCenter.default.addObserver(
            forName: ProcessInfo.thermalStateDidChangeNotification,
            object: nil,
            queue: .main
        ) { [weak self] _ in
            Task { @MainActor [weak self] in
                self?.thermalState = ProcessInfo.processInfo.thermalState
            }
        }
    }

    func requestNotificationPermission() {
        UNUserNotificationCenter.current().requestAuthorization(options: [.alert, .sound, .badge]) { [weak self] granted, _ in
            Task { @MainActor [weak self] in
                guard let self else { return }
                self.notificationsEnabled = granted
                self.showToast(granted ? "Queue alerts enabled" : "Notifications denied in Settings", isError: !granted)
            }
        }
    }

    private func checkNotificationStatus() {
        UNUserNotificationCenter.current().getNotificationSettings { [weak self] settings in
            Task { @MainActor [weak self] in
                self?.notificationsEnabled = (settings.authorizationStatus == .authorized)
            }
        }
    }

    private func postLocalNotification(title: String, body: String) {
        let content = UNMutableNotificationContent()
        content.title = title
        content.body = body
        content.sound = .default
        let req = UNNotificationRequest(identifier: UUID().uuidString, content: content, trigger: nil)
        UNUserNotificationCenter.current().add(req)
    }

    // MARK: - Headless Manual Workflow Verification (--verify-manual-workflows)

    private func waitForCellCompletion(_ cellId: String, timeoutSeconds: Double = 60.0) async -> SessionCellModel? {
        let deadline = ContinuousClock.now + .seconds(timeoutSeconds)
        while ContinuousClock.now < deadline {
            if bridge.sessionPollAsyncCompletions() {
                reloadSessionSnapshot()
                refreshAll()
            }
            if let c = sessionSnapshot.cell(id: cellId) {
                if c.state == "clean" || c.state == "error" {
                    return c
                }
                if c.state == "pending" || c.state == "stale" || c.state == "queued" {
                    for binding in c.input_bindings.values where binding.hasPrefix("cell:") {
                        let upId = String(binding.dropFirst(5))
                        if sessionSnapshot.cell(id: upId)?.state == "error" {
                            logger.error("verify_fail_fast cell=\(cellId, privacy: .public) upstream_error=\(upId, privacy: .public)")
                            return c
                        }
                    }
                }
            }
            try? await Task.sleep(nanoseconds: 50_000_000)
        }
        _ = bridge.sessionPollAsyncCompletions()
        reloadSessionSnapshot()
        refreshAll()
        return sessionSnapshot.cell(id: cellId)
    }

    func runManualWorkflowVerification() async {
        struct VerifyCheck {
            let name: String
            let passed: Bool
            let detail: String
        }
        var checks: [VerifyCheck] = []
        func record(_ name: String, _ passed: Bool, _ detail: String) {
            checks.append(VerifyCheck(name: name, passed: passed, detail: detail))
            logger.info("verify[\(name, privacy: .public)] passed=\(passed) \(detail, privacy: .public)")
        }

        // 1) Multi-token & SBI fuzzy search + post-bank ranking
        newSession(title: "Verify Manual Workflows")
        let connCid = addCell(toolId: "conn.synthetic", params: ["n_regions": 8], afterCellId: "", autoRun: true)
        let mosCid = addCell(toolId: "mosaic.add_subnetwork", params: [:], afterCellId: connCid, autoRun: true)
        let psCid = addCell(toolId: "param.space", params: [:], afterCellId: mosCid, autoRun: true)
        let bankCid = addCell(
            toolId: "sbi.sample_bank",
            params: ["n_sims": 24, "length_ms": 60.0, "burn_in_ms": 10.0],
            afterCellId: psCid,
            autoRun: false
        )

        let queryExpectations: [(String, [String])] = [
            ("stage 2 ", ["sbi.train_posterior"]),
            ("sbi nsf", ["sbi.train_posterior"]),
            ("posterior ", ["sbi.train_posterior", "sbi.calibrate_posterior", "sbi.infer_observation"]),
            ("sbi2", ["sbi.train_posterior"]),
            ("bold monitor", ["mosaic.add_monitor"]),
            ("warmstart fit", ["fit.score_sweep"]),
            ("fcd analyze", ["analyze.run"]),
        ]
        var fuzzyOk = true
        var fuzzyDetails: [String] = []
        for (q, expectedIds) in queryExpectations {
            let ids = suggestNext(anchorCellId: bankCid, query: q).map(\.id)
            let missing = expectedIds.filter { !ids.contains($0) }
            if !missing.isEmpty {
                fuzzyOk = false
                fuzzyDetails.append("'\(q)' missing \(missing.joined(separator: ","))")
            }
        }
        record("fuzzy_multi_token_search", fuzzyOk, fuzzyOk ? "All 7 fuzzy queries matched expected tool IDs" : fuzzyDetails.joined(separator: "; "))

        // After sbi.sample_bank (even before it runs, expected_output_types has SimulationBank),
        // suggestNext(anchorCellId: bankCid, query: "") must rank sbi.train_posterior ahead of calibrate/infer.
        let nextAfterBank = suggestNext(anchorCellId: bankCid, query: "").map(\.id)
        let idxTrain = nextAfterBank.firstIndex(of: "sbi.train_posterior")
        let idxCal = nextAfterBank.firstIndex(of: "sbi.calibrate_posterior")
        let idxInfer = nextAfterBank.firstIndex(of: "sbi.infer_observation")
        let rankOk = (idxTrain != nil)
            && (idxCal == nil || idxTrain! < idxCal!)
            && (idxInfer == nil || idxTrain! < idxInfer!)
        record(
            "sbi_post_bank_ranking",
            rankOk,
            "train=\(idxTrain.map(String.init) ?? "nil"), cal=\(idxCal.map(String.init) ?? "nil"), infer=\(idxInfer.map(String.init) ?? "nil")"
        )

        // 2) Queued async SBI Stage 1 -> 2 -> 3 -> 4 + TimeSeries inference
        runCell(cellId: bankCid, cascade: true)
        let stage1During = sessionSnapshot.cell(id: bankCid)?.state ?? "missing"
        let trainCid = addCell(toolId: "sbi.train_posterior", params: [:], afterCellId: bankCid, autoRun: false)
        setCellParam(cellId: trainCid, paramName: "n_epochs", value: .int(10))
        runCell(cellId: trainCid, cascade: true)

        let trainDone = await waitForCellCompletion(trainCid, timeoutSeconds: 60.0)
        let bankDone = sessionSnapshot.cell(id: bankCid)
        let queuedStage12Ok = (bankDone?.state == "clean")
            && (trainDone?.state == "clean")
            && !(trainDone?.output_gids.isEmpty ?? true)
        record(
            "queued_async_sbi_stage1_to_stage2",
            queuedStage12Ok,
            "stage1_initial=\(stage1During), bank=\(bankDone?.state ?? "nil"), train=\(trainDone?.state ?? "nil") (\(trainDone?.error ?? ""))"
        )

        let calCid = addCell(
            toolId: "sbi.calibrate_posterior",
            params: ["n_cal": 6],
            afterCellId: trainCid,
            autoRun: false
        )
        runCell(cellId: calCid, cascade: true)
        let calDone = await waitForCellCompletion(calCid, timeoutSeconds: 60.0)
        let stage3Ok = (calDone?.state == "clean") && !(calDone?.output_gids.isEmpty ?? true)
        record("sbi_stage3_calibrate", stage3Ok, "state=\(calDone?.state ?? "nil") \(calDone?.error ?? "")")

        let infBankCid = addCell(
            toolId: "sbi.infer_observation",
            params: ["obs_row": 0, "n_samples": 100],
            afterCellId: calCid,
            autoRun: false
        )
        runCell(cellId: infBankCid, cascade: true)
        let infBankDone = await waitForCellCompletion(infBankCid, timeoutSeconds: 60.0)
        let stage4BankOk = (infBankDone?.state == "clean") && !(infBankDone?.output_gids.isEmpty ?? true)
        record("sbi_stage4_infer_bank", stage4BankOk, "state=\(infBankDone?.state ?? "nil") \(infBankDone?.error ?? "")")

        // Stage 4 from a simulated TimeSeries (sim.run_mosaic -> sbi.infer_observation with obs_ts_gid)
        let simForInfCid = addCell(
            toolId: "sim.run_mosaic",
            params: ["length_ms": 60.0],
            afterCellId: "",
            autoRun: false
        )
        setCellBinding(cellId: simForInfCid, portName: "mosaic_gid", target: "cell:\(mosCid)")
        runCell(cellId: simForInfCid, cascade: false)
        let simForInfDone = await waitForCellCompletion(simForInfCid, timeoutSeconds: 60.0)

        let infTsCid = addCell(
            toolId: "sbi.infer_observation",
            params: ["n_samples": 100],
            afterCellId: simForInfCid,
            autoRun: false
        )
        setCellBinding(cellId: infTsCid, portName: "posterior_gid", target: "cell:\(trainCid)")
        setCellBinding(cellId: infTsCid, portName: "obs_ts_gid", target: "cell:\(simForInfCid)")
        runCell(cellId: infTsCid, cascade: false)
        let infTsDone = await waitForCellCompletion(infTsCid, timeoutSeconds: 60.0)
        let stage4TsOk = (simForInfDone?.state == "clean")
            && (infTsDone?.state == "clean")
            && !(infTsDone?.output_gids.isEmpty ?? true)
        record("sbi_stage4_infer_timeseries", stage4TsOk, "sim=\(simForInfDone?.state ?? "nil"), infer=\(infTsDone?.state ?? "nil") \(infTsDone?.error ?? "")")

        // 3) Fit Warm-Start & Multimodal Monitor
        let sweepCid = addCell(
            toolId: "fit.score_sweep",
            params: ["n_grid": 8],
            afterCellId: "",
            autoRun: false
        )
        setCellBinding(cellId: sweepCid, portName: "mosaic_gid", target: "cell:\(mosCid)")
        runCell(cellId: sweepCid, cascade: false)
        let sweepDone = await waitForCellCompletion(sweepCid, timeoutSeconds: 60.0)

        let adjointCid = addCell(
            toolId: "fit.run_adjoint",
            params: ["n_iters": 10],
            afterCellId: sweepCid,
            autoRun: false
        )
        setCellBinding(cellId: adjointCid, portName: "mosaic_gid", target: "cell:\(mosCid)")
        setCellBinding(cellId: adjointCid, portName: "warm_start", target: "cell:\(sweepCid)")
        runCell(cellId: adjointCid, cascade: false)
        let adjointDone = await waitForCellCompletion(adjointCid, timeoutSeconds: 60.0)
        let fitOk = (sweepDone?.state == "clean")
            && (sweepDone?.output_types.contains("FitWarmStart") ?? false)
            && (adjointDone?.state == "clean")
        record("fit_warm_start_adjoint", fitOk, "sweep=\(sweepDone?.state ?? "nil"), types=\(sweepDone?.output_types ?? []), adjoint=\(adjointDone?.state ?? "nil") \(adjointDone?.error ?? "")")

        let boldCid = addCell(
            toolId: "mosaic.add_monitor",
            params: ["kind": "BalloonWindkessel", "period": 20.0, "replace_existing": false],
            afterCellId: "",
            autoRun: false
        )
        setCellBinding(cellId: boldCid, portName: "mosaic_gid", target: "cell:\(mosCid)")
        runCell(cellId: boldCid, cascade: false)
        let boldDone = await waitForCellCompletion(boldCid, timeoutSeconds: 60.0)

        let multiSimCid = addCell(
            toolId: "sim.run_mosaic",
            params: ["length_ms": 200.0],
            afterCellId: boldCid,
            autoRun: false
        )
        setCellBinding(cellId: multiSimCid, portName: "mosaic_gid", target: "cell:\(boldCid)")
        runCell(cellId: multiSimCid, cascade: false)
        let multiSimDone = await waitForCellCompletion(multiSimCid, timeoutSeconds: 60.0)
        let monitorOk = (boldDone?.state == "clean")
            && (multiSimDone?.state == "clean")
            && ((multiSimDone?.scenes.count ?? 0) >= 2)
        record(
            "multimodal_bold_monitor_sim",
            monitorOk,
            "bold=\(boldDone?.state ?? "nil"), sim=\(multiSimDone?.state ?? "nil"), scenes=\(multiSimDone?.scenes.count ?? 0), outputs=\(multiSimDone?.output_gids.count ?? 0)"
        )

        // 4) Project Library spawnTarget alignment via defaultTool(forDatatype:)
        let dtSpawn = bridge.defaultTool(forDatatype: "SimulationBank")
        let spawnOk = (dtSpawn?["tool_id"] == "sbi.train_posterior") && (dtSpawn?["port_name"] == "bank_gid")
        record(
            "project_library_spawn_target",
            spawnOk,
            "tool_id=\(dtSpawn?["tool_id"] ?? "nil"), port_name=\(dtSpawn?["port_name"] ?? "nil")"
        )

        // 5) Write <storageRoot>/manual_workflow_verify.json
        let allPassed = checks.allSatisfy(\.passed)
        let report: [String: Any] = [
            "ok": allPassed,
            "checks": checks.map { ["name": $0.name, "passed": $0.passed, "detail": $0.detail] }
        ]
        let outURL = URL(fileURLWithPath: bridge.storageRoot).appendingPathComponent("manual_workflow_verify.json")
        do {
            let data = try JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys])
            try data.write(to: outURL, options: .atomic)
        } catch {
            print("[VERIFY] write failed: \(error)")
            logger.error("verify_write_failed path=\(outURL.path, privacy: .public) error=\(error.localizedDescription, privacy: .public)")
        }
        logger.info("verify_complete ok=\(allPassed) path=\(outURL.path, privacy: .public)")
    }
}
