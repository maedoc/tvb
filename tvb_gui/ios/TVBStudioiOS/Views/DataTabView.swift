//
//  DataTabView.swift
//  TVBStudioiOS
//

import SwiftUI
import UniformTypeIdentifiers

struct DataTabView: View {
    @Environment(TVBStore.self) private var store

    @State private var searchText = ""
    @State private var showFileImporter = false
    @State private var showCatalogSheet = false
    @State private var showNewProjectSheet = false
    @State private var showProvenanceSheet = false
    @State private var showConnectivityEditor = false
    @State private var showSyntheticConnSheet = false
    @State private var newProjectName = ""
    @State private var newProjectDesc = ""

    private var filteredDatatypes: [TVBDatatypeItem] {
        guard !searchText.trimmingCharacters(in: .whitespaces).isEmpty else {
            return store.datatypes
        }
        let q = searchText.lowercased()
        return store.datatypes.filter {
            $0.title.lowercased().contains(q) ||
            $0.typeName.lowercased().contains(q) ||
            $0.subject.lowercased().contains(q)
        }
    }

    private var groupedSections: [(String, [TVBDatatypeItem])] {
        let items = filteredDatatypes
        let anatomy = items.filter {
            ["Connectivity", "Surface", "RegionMapping", "StructuralMRI", "Tracts"].contains($0.typeName) ||
            $0.typeName.hasPrefix("Sensors") || $0.typeName.hasPrefix("Projection")
        }
        let dynamics = items.filter { $0.typeName.hasPrefix("TimeSeries") }
        let models = items.filter { $0.typeName == "MosaicNetwork" }
        let results = items.filter {
            !anatomy.contains($0) && !dynamics.contains($0) && !models.contains($0)
        }
        return [
            ("Anatomy & Structure", anatomy),
            ("Simulations & TimeSeries", dynamics),
            ("Mosaic Models", models),
            ("Sweeps, SBI & Analyses", results)
        ].filter { !$0.1.isEmpty }
    }

    var body: some View {
        NavigationStack {
            List {
                if store.datatypes.isEmpty {
                    emptyStarterSection
                } else {
                    quickActionsSection
                    ForEach(groupedSections, id: \.0) { title, items in
                        Section(title) {
                            ForEach(items, id: \.gid) { item in
                                datatypeRow(item)
                            }
                        }
                    }
                }
            }
            .listStyle(.insetGrouped)
            .navigationTitle((store.activeProject?.name ?? "TVB Studio").replacingOccurrences(of: "_", with: " "))
            .searchable(text: $searchText, prompt: "Filter datatypes")
            .refreshable { store.refreshAll() }
            .toolbar {
                ToolbarItem(placement: .topBarLeading) {
                    Menu {
                        ForEach(store.projects, id: \.projectId) { proj in
                            Button {
                                store.switchProject(to: proj.projectId)
                            } label: {
                                Label(proj.name,
                                      systemImage: proj.projectId == store.activeProjectId ? "checkmark" : "folder")
                            }
                        }
                        Divider()
                        Button {
                            showNewProjectSheet = true
                        } label: {
                            Label("New Project...", systemImage: "folder.badge.plus")
                        }
                        Button {
                            showProvenanceSheet = true
                        } label: {
                            Label("Provenance Lineage", systemImage: "point.3.connected.trianglepath.dotted")
                        }
                    } label: {
                        Label("Projects", systemImage: "folder")
                    }
                }
                ToolbarItemGroup(placement: .topBarTrailing) {
                    Button {
                        showCatalogSheet = true
                    } label: {
                        Image(systemName: "icloud.and.arrow.down")
                    }
                    .accessibilityLabel("TVB Data Catalog")

                    Button {
                        showFileImporter = true
                    } label: {
                        Image(systemName: "square.and.arrow.down")
                    }
                    .accessibilityLabel("Import File")
                }
            }
            .fileImporter(
                isPresented: $showFileImporter,
                allowedContentTypes: [.data, .archive, .zip, .commaSeparatedText, .plainText, .gzip],
                allowsMultipleSelection: false
            ) { result in
                if case .success(let urls) = result, let url = urls.first {
                    store.importFile(url: url)
                }
            }
            .sheet(isPresented: $showCatalogSheet) {
                CatalogDownloadSheet()
            }
            .sheet(isPresented: $showProvenanceSheet) {
                ProvenanceSheet()
            }
            .sheet(isPresented: $showConnectivityEditor) {
                ConnectivityEditorSheet()
            }
            .sheet(isPresented: $showSyntheticConnSheet) {
                SyntheticConnectomeSheet()
            }
            .sheet(isPresented: $showNewProjectSheet) {
                NavigationStack {
                    Form {
                        Section("Project Details") {
                            TextField("Project Name", text: $newProjectName)
                            TextField("Description (optional)", text: $newProjectDesc)
                        }
                    }
                    .navigationTitle("New Project")
                    .navigationBarTitleDisplayMode(.inline)
                    .toolbar {
                        ToolbarItem(placement: .cancellationAction) {
                            Button("Cancel") { showNewProjectSheet = false }
                        }
                        ToolbarItem(placement: .confirmationAction) {
                            Button("Create") {
                                store.createProject(name: newProjectName, description: newProjectDesc)
                                newProjectName = ""
                                newProjectDesc = ""
                                showNewProjectSheet = false
                            }
                            .disabled(newProjectName.trimmingCharacters(in: .whitespaces).isEmpty)
                        }
                    }
                }
                .presentationDetents([.medium])
            }
        }
    }

    private var emptyStarterSection: some View {
        Section {
            VStack(alignment: .leading, spacing: 14) {
                Label("Ready for Brain Simulation", systemImage: "brain.head.profile")
                    .font(.title3.weight(.semibold))
                Text("Start offline with a synthetic 16-region connectome, cortical sphere, and demo simulation, or download the official TVB 76-region Starter Pack.")
                    .font(.subheadline)
                    .foregroundStyle(.secondary)

                Button {
                    store.createOfflineTestKit()
                } label: {
                    HStack(spacing: 8) {
                        Image(systemName: "sparkles")
                        Text("Create Offline Demo Kit")
                            .fontWeight(.semibold)
                    }
                    .foregroundStyle(.white)
                    .frame(maxWidth: .infinity)
                }
                .buttonStyle(.borderedProminent)
                .controlSize(.large)

                HStack(spacing: 10) {
                    Button {
                        store.launchStarterPackDownload()
                    } label: {
                        HStack(spacing: 6) {
                            Image(systemName: "icloud.and.arrow.down")
                            Text("Starter Pack")
                                .lineLimit(1)
                                .minimumScaleFactor(0.85)
                        }
                        .frame(maxWidth: .infinity)
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.regular)

                    Button {
                        showFileImporter = true
                    } label: {
                        HStack(spacing: 6) {
                            Image(systemName: "doc.badge.plus")
                            Text("Import File")
                                .lineLimit(1)
                                .minimumScaleFactor(0.85)
                        }
                        .frame(maxWidth: .infinity)
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.regular)
                }
            }
            .padding(.vertical, 8)
        }
    }

    private var quickActionsSection: some View {
        Section {
            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 10) {
                    Button {
                        showFileImporter = true
                    } label: {
                        Label("Import .h5/.zip/.nii", systemImage: "doc.badge.plus")
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)

                    Button {
                        showCatalogSheet = true
                    } label: {
                        Label("TVB Catalog", systemImage: "icloud.and.arrow.down")
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)

                    Button {
                        store.createOfflineTestKit()
                    } label: {
                        Label("Offline Demo Kit", systemImage: "sparkles")
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)

                    Button {
                        showSyntheticConnSheet = true
                    } label: {
                        Label("New Synthetic", systemImage: "circle.grid.cross")
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)

                    if !store.connectivities.isEmpty {
                        Button {
                            showConnectivityEditor = true
                        } label: {
                            Label("Lesion / Normalize", systemImage: "scissors")
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.small)
                    }
                }
                .padding(.vertical, 2)
            }
            .listRowInsets(EdgeInsets(top: 6, leading: 12, bottom: 6, trailing: 12))
            .listRowBackground(Color.clear)
        }
    }

    private func datatypeRow(_ item: TVBDatatypeItem) -> some View {
        Button {
            openDatatype(item)
        } label: {
            HStack(spacing: 12) {
                Image(systemName: iconName(for: item.typeName))
                    .font(.title3)
                    .foregroundStyle(iconColor(for: item.typeName))
                    .frame(width: 28)

                VStack(alignment: .leading, spacing: 3) {
                    Text(item.title.isEmpty ? item.typeName : item.title)
                        .font(.body.weight(.medium))
                        .foregroundStyle(.primary)
                        .lineLimit(1)
                    HStack(spacing: 6) {
                        Text(item.typeName)
                            .font(.caption.weight(.medium))
                            .foregroundStyle(.secondary)
                        if !item.shapeSummary.isEmpty {
                            Text("• \(item.shapeSummary)")
                                .font(.caption)
                                .foregroundStyle(.secondary)
                        }
                    }
                }
                Spacer()
                Text(Formatters.bytes(UInt64(max(0, item.diskSize))))
                    .font(.caption2.monospacedDigit())
                    .foregroundStyle(.tertiary)
            }
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .swipeActions(edge: .trailing, allowsFullSwipe: true) {
            Button(role: .destructive) {
                store.deleteDatatype(gid: item.gid)
            } label: {
                Label("Delete", systemImage: "trash")
            }
        }
        .swipeActions(edge: .leading) {
            Button {
                openDatatype(item)
            } label: {
                Label("Open", systemImage: "eye")
            }
            .tint(.accentColor)

            if item.typeName == "Connectivity" {
                Button {
                    store.selectedConnectivityGid = item.gid
                    showConnectivityEditor = true
                } label: {
                    Label("Edit", systemImage: "scissors")
                }
                .tint(.orange)
            }
        }
    }

    private func openDatatype(_ item: TVBDatatypeItem) {
        Haptics.selection()
        switch item.typeName {
        case "Connectivity":
            store.selectedConnectivityGid = item.gid
            store.addCell(toolId: "viz.brain", params: ["connectivity_gid": item.gid, "mode": "connectome"], autoRun: true)
            store.selectedTab = .session
        case "Surface":
            store.selectedSurfaceGid = item.gid
            store.addCell(toolId: "viz.brain", params: ["surface_gid": item.gid, "mode": "surface"], autoRun: true)
            store.selectedTab = .session
        case "RegionMapping":
            store.selectedRegionMappingGid = item.gid
            store.addCell(toolId: "viz.brain", params: ["mode": "surface"], autoRun: true)
            store.selectedTab = .session
        case "StructuralMRI":
            store.selectedVolumeGid = item.gid
            store.selectedTab = .session
            store.showToast("Selected MRI: \(item.title)")
        case "Tracts":
            store.selectedTractsGid = item.gid
            store.addCell(toolId: "viz.brain", params: ["mode": "tracts"], autoRun: true)
            store.selectedTab = .session
        case "MosaicNetwork":
            store.loadMosaic(gid: item.gid)
        case "DataTypeGroup":
            store.selectedPseGid = item.gid
            store.selectedTab = .session
            store.showToast("Selected Sweep: \(item.title)")
        case "SimulationBank":
            store.selectedBankGid = item.gid
            store.selectedTab = .session
            store.showToast("Selected Bank: \(item.title)")
        case "AmortizedPosterior":
            store.selectedPosteriorGid = item.gid
            store.selectedTab = .session
            store.showToast("Selected Posterior: \(item.title)")
        case "PosteriorCalibrationReport":
            store.selectedCalibrationGid = item.gid
            store.selectedTab = .session
        case "PosteriorResult":
            store.selectedPosteriorResultGid = item.gid
            store.selectedTab = .session
        default:
            if item.typeName.hasPrefix("TimeSeries") {
                store.selectedTimeSeriesGid = item.gid
                store.addCell(toolId: "analyze.run", params: ["ts_gid": item.gid, "kind": "fc"], autoRun: true)
                store.selectedTab = .session
            } else if item.typeName.hasPrefix("Sensors") {
                store.selectedSensorsGid = item.gid
                store.addCell(toolId: "viz.brain", params: ["mode": "sensors"], autoRun: true)
                store.selectedTab = .session
            } else {
                store.selectedMatrixGid = item.gid
                store.selectedTab = .session
                store.showToast("Selected Analysis: \(item.title)")
            }
        }
    }

    private func iconName(for type: String) -> String {
        if type == "Connectivity" { return "circle.grid.cross" }
        if type == "Surface" { return "brain" }
        if type == "RegionMapping" { return "map" }
        if type == "StructuralMRI" { return "cube.transparent" }
        if type == "Tracts" { return "wind" }
        if type.hasPrefix("Sensors") { return "antenna.radiowaves.left.and.right" }
        if type.hasPrefix("TimeSeries") { return "waveform.path.ecg" }
        if type == "MosaicNetwork" { return "cpu" }
        if type == "DataTypeGroup" { return "square.grid.3x3" }
        if type == "SimulationBank" || type == "AmortizedPosterior" || type == "PosteriorResult" { return "chart.xyaxis.line" }
        return "square.grid.2x2"
    }

    private func iconColor(for type: String) -> Color {
        if type == "Connectivity" || type == "Surface" || type == "RegionMapping" { return .blue }
        if type.hasPrefix("TimeSeries") { return .green }
        if type == "MosaicNetwork" { return .indigo }
        if type == "DataTypeGroup" { return .orange }
        if type.contains("Posterior") || type == "SimulationBank" { return .purple }
        return .teal
    }
}

// MARK: - TVB Data Catalog Sheet

private struct CatalogDownloadSheet: View {
    @Environment(TVBStore.self) private var store
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationStack {
            List {
                Section {
                    Button {
                        store.launchStarterPackDownload()
                        dismiss()
                    } label: {
                        HStack {
                            VStack(alignment: .leading, spacing: 4) {
                                Text("Download TVB Starter Pack")
                                    .font(.headline)
                                Text("76-region connectome, 16k cortex surface, region mapping, 65-ch EEG sensors & projection.")
                                    .font(.caption)
                                    .foregroundStyle(.secondary)
                            }
                            Spacer()
                            Image(systemName: "icloud.and.arrow.down.fill")
                                .font(.title2)
                                .foregroundStyle(.tint)
                        }
                        .padding(.vertical, 4)
                    }
                }

                Section("Individual Datasets") {
                    ForEach(store.catalogItems, id: \.itemId) { item in
                        HStack {
                            VStack(alignment: .leading, spacing: 3) {
                                HStack(spacing: 6) {
                                    Text(item.name).font(.subheadline.weight(.medium))
                                    if item.cached {
                                        Image(systemName: "checkmark.circle.fill")
                                            .font(.caption)
                                            .foregroundStyle(.green)
                                    }
                                }
                                Text("\(item.category) • \(Formatters.bytes(UInt64(max(0, item.approxBytes))))")
                                    .font(.caption)
                                    .foregroundStyle(.secondary)
                            }
                            Spacer()
                            Button(item.cached ? "Import" : "Get") {
                                store.launchCatalogDownload(itemId: item.itemId)
                                dismiss()
                            }
                            .buttonStyle(.bordered)
                            .controlSize(.small)
                        }
                    }
                }
            }
            .navigationTitle("TVB Data Catalog")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button("Done") { dismiss() }
                }
            }
        }
    }
}

// MARK: - Provenance Lineage Sheet

private struct ProvenanceSheet: View {
    @Environment(TVBStore.self) private var store
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        let edges = store.bridge.provenanceEdges(forProject: store.activeProjectId)
        NavigationStack {
            List {
                if edges.isEmpty {
                    ContentUnavailableView("No Provenance Edges",
                                           systemImage: "point.3.connected.trianglepath.dotted",
                                           description: Text("Run simulations, sweeps, or analyzers to record lineage."))
                } else {
                    ForEach(Array(edges.enumerated()), id: \.offset) { _, edge in
                        VStack(alignment: .leading, spacing: 4) {
                            Text(edge.opName)
                                .font(.subheadline.weight(.semibold))
                            HStack(spacing: 6) {
                                Text(shortTitle(for: edge.inputGid))
                                    .font(.caption)
                                    .foregroundStyle(.secondary)
                                Image(systemName: "arrow.right")
                                    .font(.caption2)
                                    .foregroundStyle(.tertiary)
                                Text(shortTitle(for: edge.outputGid))
                                    .font(.caption.weight(.medium))
                                    .foregroundStyle(.primary)
                            }
                        }
                    }
                }
            }
            .navigationTitle("Provenance Lineage")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button("Done") { dismiss() }
                }
            }
        }
    }

    private func shortTitle(for gid: String) -> String {
        if let match = store.datatypes.first(where: { $0.gid == gid }) {
            return match.title.isEmpty ? match.typeName : match.title
        }
        return String(gid.prefix(8))
    }
}

// MARK: - Connectivity Editor (Normalization, Scaling & Structural Lesions)

struct ConnectivityEditorSheet: View {
    @Environment(TVBStore.self) private var store
    @Environment(\.dismiss) private var dismiss

    @State private var newTitle = ""
    @State private var normalizeMode: Int32 = 0 // 0=none, 1=byMax, 2=byRowSum
    @State private var weightScale: Double = 1.0
    @State private var tractScale: Double = 1.0
    @State private var lesionedRegions: Set<Int32> = []

    var body: some View {
        let labels = store.activeRegionLabels()
        NavigationStack {
            Form {
                Section("Output Connectome") {
                    TextField("Modified Title", text: $newTitle)
                    Picker("Weight Normalization", selection: $normalizeMode) {
                        Text("None (Keep Raw)").tag(Int32(0))
                        Text("Divide by Global Max").tag(Int32(1))
                        Text("Normalize Row Sums").tag(Int32(2))
                    }
                    VStack(alignment: .leading) {
                        HStack {
                            Text("Weight Scale")
                            Spacer()
                            Text(String(format: "%.2f×", weightScale))
                                .font(.caption.monospacedDigit()).foregroundStyle(.secondary)
                        }
                        Slider(value: $weightScale, in: 0.1...5.0, step: 0.1)
                    }
                    VStack(alignment: .leading) {
                        HStack {
                            Text("Tract Length Scale")
                            Spacer()
                            Text(String(format: "%.2f×", tractScale))
                                .font(.caption.monospacedDigit()).foregroundStyle(.secondary)
                        }
                        Slider(value: $tractScale, in: 0.2...3.0, step: 0.1)
                    }
                }

                Section {
                    ForEach(0..<labels.count, id: \.self) { i in
                        let idx = Int32(i)
                        let isLesioned = lesionedRegions.contains(idx)
                        Button {
                            if isLesioned { lesionedRegions.remove(idx) }
                            else { lesionedRegions.insert(idx) }
                            Haptics.selection()
                        } label: {
                            HStack {
                                Text("\(i): \(labels[i])")
                                    .foregroundStyle(isLesioned ? .red : .primary)
                                    .strikethrough(isLesioned)
                                Spacer()
                                Image(systemName: isLesioned ? "scissors.circle.fill" : "circle")
                                    .foregroundStyle(isLesioned ? .red : .secondary)
                            }
                        }
                        .buttonStyle(.plain)
                    }
                } header: {
                    Text("Structural Lesions (\(lesionedRegions.count) zeroed)")
                } footer: {
                    Text("Selected regions have all incoming and outgoing structural weights set to 0 in the cloned connectome.")
                }
            }
            .navigationTitle("Edit & Lesion Connectome")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("Cancel") { dismiss() }
                }
                ToolbarItem(placement: .confirmationAction) {
                    Button("Save Clone") {
                        let fallback = (store.connectivities.first(where: { $0.gid == store.selectedConnectivityGid })?.title ?? "Connectome")
                            + (lesionedRegions.isEmpty ? " (Normalized)" : " (Lesioned)")
                        store.cloneModifiedConnectivity(
                            newTitle: newTitle.trimmingCharacters(in: .whitespaces).isEmpty ? fallback : newTitle,
                            normalizeMode: normalizeMode,
                            weightScale: weightScale,
                            tractScale: tractScale,
                            lesionedRegions: Array(lesionedRegions)
                        )
                        dismiss()
                    }
                }
            }
            .onAppear {
                if let src = store.connectivities.first(where: { $0.gid == store.selectedConnectivityGid }) {
                    newTitle = src.title + " (Edited)"
                }
            }
        }
    }
}

// MARK: - Synthetic / Surrogate Connectome Generator

private struct SyntheticConnectomeSheet: View {
    @Environment(TVBStore.self) private var store
    @Environment(\.dismiss) private var dismiss

    @State private var title = "Surrogate Connectome"
    @State private var nRegions: Int32 = 32
    @State private var weightScale: Double = 0.25

    var body: some View {
        NavigationStack {
            Form {
                Section("Surrogate Topology") {
                    TextField("Title", text: $title)
                    Stepper("Regions: \(nRegions)", value: $nRegions, in: 8...96, step: 4)
                    VStack(alignment: .leading) {
                        HStack {
                            Text("Coupling Weight Scale")
                            Spacer()
                            Text(String(format: "%.2f", weightScale))
                                .font(.caption.monospacedDigit()).foregroundStyle(.secondary)
                        }
                        Slider(value: $weightScale, in: 0.05...1.0, step: 0.05)
                    }
                }
            }
            .navigationTitle("New Synthetic Connectome")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("Cancel") { dismiss() }
                }
                ToolbarItem(placement: .confirmationAction) {
                    Button("Create") {
                        store.createSyntheticConnectivity(title: title, nRegions: nRegions, weightScale: weightScale)
                        dismiss()
                    }
                }
            }
        }
        .presentationDetents([.medium])
    }
}
