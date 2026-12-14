//
//  TVBStore.swift
//  TVBStudioiOS
//

import Foundation
import Observation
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
    var savedSessions: [SavedSessionSummary] = []
    var nextSuggestions: [SuggestedToolItem] = []

    // Launch-arg sheet presentation triggers (for Simulator walkthroughs)
    var inspectorCellIdOnLaunch: String? = nil
    var openComposerOnLaunch: Bool = false
    var initialComposerQuery: String = ""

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

    private var pollTimer: Timer?
    private var toastDismissTask: Task<Void, Never>?
    private var thermalObserver: NSObjectProtocol?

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
        let matrixTypes: Set<String> = [
            "CorrelationCoefficients", "FunctionalConnectivityDynamics", "Fcd", "FcdMatrix",
            "CrossCorrelation", "FourierSpectrum", "CoherenceSpectrum",
            "WaveletCoefficients", "PrincipalComponents", "GraphMetrics", "ConnectivityMeasure",
            "MultiscaleEntropy"
        ]
        return datatypes.filter { matrixTypes.contains($0.typeName) }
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
        bridge.bindWorkbenchProjectId(activeProjectId)
        if !projects.contains(where: { $0.projectId == activeProjectId }), let first = projects.first {
            activeProjectId = first.projectId
        }
        datatypes = bridge.listDatatypes(forProject: activeProjectId, typeFilter: nil)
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

    func importFile(url: URL) {
        let accessed = url.startAccessingSecurityScopedResource()
        defer { if accessed { url.stopAccessingSecurityScopedResource() } }

        let tempCopy = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString + "_" + url.lastPathComponent)
        do {
            if FileManager.default.fileExists(atPath: tempCopy.path) {
                try FileManager.default.removeItem(at: tempCopy)
            }
            try FileManager.default.copyItem(at: url, to: tempCopy)
            defer { try? FileManager.default.removeItem(at: tempCopy) }

            let summary = bridge.importFile(atPath: tempCopy.path, intoProject: activeProjectId)
            if summary.ok {
                refreshAll()
                Haptics.success()
                showToast("Imported \(summary.detectedKind): \(summary.importedGids.count) item(s)")
            } else {
                Haptics.warning()
                showToast(summary.message, isError: true)
            }
        } catch {
            Haptics.warning()
            showToast("Import error: \(error.localizedDescription)", isError: true)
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

    func handleScenePhaseChange(_ phase: ScenePhase) {
        switch phase {
        case .background:
            guard queue.hasActive else { return }
            var bgTask: UIBackgroundTaskIdentifier = .invalid
            bgTask = UIApplication.shared.beginBackgroundTask(withName: "TVBSweepCheckpoint") {
                if bgTask != .invalid {
                    UIApplication.shared.endBackgroundTask(bgTask)
                    bgTask = .invalid
                }
            }
            if queue.activeBadge == "SWEEP", let meta = activeSweepDraftMeta {
                // Trigger cooperative cancellation so JobManager saves SweepCheckpoint atomically.
                saveCheckpointMetaDisk(meta)
                resumableCheckpoint = meta
                bridge.cancelActiveJob()
            }
            DispatchQueue.global(qos: .utility).asyncAfter(deadline: .now() + 2.0) {
                if bgTask != .invalid {
                    UIApplication.shared.endBackgroundTask(bgTask)
                    bgTask = .invalid
                }
            }
        case .active:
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
        if let data = raw.data(using: .utf8),
           let decoded = try? JSONDecoder().decode([ToolSpecModel].self, from: data) {
            toolSpecs = decoded
            toolSpecsById = Dictionary(uniqueKeysWithValues: decoded.map { ($0.id, $0) })
        }
    }

    func reloadSessionSnapshot(from explicitJSON: String? = nil) {
        let raw = explicitJSON ?? bridge.sessionSnapshotJSON()
        if let data = raw.data(using: .utf8),
           let decoded = try? JSONDecoder().decode(SessionSnapshot.self, from: data) {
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
        if let data = raw.data(using: .utf8),
           let decoded = try? JSONDecoder().decode([SavedSessionSummary].self, from: data) {
            savedSessions = decoded
        }
    }

    func refreshNextSuggestions(anchorCellId: String? = nil) {
        let anchor = anchorCellId ?? focusedCellId ?? ""
        nextSuggestions = suggestNext(anchorCellId: anchor, query: "")
    }

    func suggestNext(anchorCellId: String = "", query: String = "") -> [SuggestedToolItem] {
        let raw = bridge.sessionSuggestNextJSON(anchorCellId, query: query)
        if let data = raw.data(using: .utf8),
           let decoded = try? JSONDecoder().decode([SuggestedToolItem].self, from: data) {
            return decoded
        }
        return []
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
        bridge.sessionSetCellParam(cellId, paramName: paramName, valueJSON: value.toJSONString())
        reloadSessionSnapshot()
        refreshAll()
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
                        else if type == "CorrelationCoefficients" || type == "FunctionalConnectivityDynamics" ||
                                    type == "Fcd" || type == "FcdMatrix" ||
                                    type == "FourierSpectrum" || type == "WaveletCoefficients" ||
                                    type == "PrincipalComponents" || type == "GraphMetrics" ||
                                    type == "ConnectivityMeasure" || type == "MultiscaleEntropy" ||
                                    type == "CrossCorrelation" || type == "CoherenceSpectrum" {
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

        resources = bridge.resourceSnapshot(forProject: activeProjectId)
    }

    private func observeThermalState() {
        thermalObserver = NotificationCenter.default.addObserver(
            forName: ProcessInfo.thermalStateDidChangeNotification,
            object: nil,
            queue: .main
        ) { [weak self] _ in
            Task { @MainActor in
                self?.thermalState = ProcessInfo.processInfo.thermalState
            }
        }
    }

    func requestNotificationPermission() {
        UNUserNotificationCenter.current().requestAuthorization(options: [.alert, .sound, .badge]) { granted, _ in
            Task { @MainActor in
                self.notificationsEnabled = granted
                self.showToast(granted ? "Queue alerts enabled" : "Notifications denied in Settings", isError: !granted)
            }
        }
    }

    private func checkNotificationStatus() {
        UNUserNotificationCenter.current().getNotificationSettings { settings in
            Task { @MainActor in
                self.notificationsEnabled = (settings.authorizationStatus == .authorized)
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
}
