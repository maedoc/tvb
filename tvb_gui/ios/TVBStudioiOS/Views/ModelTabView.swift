//
//  ModelTabView.swift
//  TVBStudioiOS
//

import SwiftUI

struct ModelTabView: View {
    @Environment(TVBStore.self) private var store

    @State private var showPhasePlane = false
    @State private var phasePlaneSubnetIndex = 0
    @State private var editingSubnetIndex: Int?
    @State private var editingProjectionIndex: Int?
    @State private var showResetConfirm = false
    @State private var showAddSubnetworkSheet = false

    private let lengthPresets: [Double] = [200, 500, 1000, 2000, 5000, 10000, 30000, 60000]
    private let integrators = ["Heun", "HeunStochastic", "Euler", "EulerStochastic"]
    private let monitorKinds = ["TemporalAverage", "Raw", "SubSample", "SpatialAverage", "Bold", "EEG", "MEG", "SEEG"]

    var body: some View {
        NavigationStack {
            Group {
                if store.connectivities.isEmpty {
                    ContentUnavailableView {
                        Label("No Connectome Loaded", systemImage: "cpu")
                    } description: {
                        Text("Create the Offline Demo Kit or download a TVB Connectome in the Data tab to configure a Mosaic model.")
                    } actions: {
                        Button("Create Offline Demo Kit") {
                            store.createOfflineTestKit()
                        }
                        .buttonStyle(.borderedProminent)
                    }
                } else {
                    Form {
                        networkHeaderSection
                        subnetworksSection
                        interProjectionsSection
                        monitorsSection
                    }
                }
            }
            .navigationTitle("Model Composer")
            .toolbar {
                ToolbarItemGroup(placement: .topBarTrailing) {
                    Button(role: .destructive) {
                        showResetConfirm = true
                    } label: {
                        Label("Reset", systemImage: "arrow.counterclockwise")
                    }
                    .disabled(store.connectivities.isEmpty)

                    Button {
                        store.saveCurrentMosaic()
                    } label: {
                        Label("Save", systemImage: "square.and.arrow.down")
                    }
                    .disabled(store.connectivities.isEmpty)
                }
            }
            .confirmationDialog(
                "Reset Model Configuration?",
                isPresented: $showResetConfirm,
                titleVisibility: .visible
            ) {
                Button("Reset to Default Model", role: .destructive) {
                    store.resetMosaicForSelectedConnectivity(preserveModelName: false)
                }
                Button("Cancel", role: .cancel) {}
            } message: {
                Text("Erases current subnetworks, projections, and parameter overrides and starts fresh for the selected connectome.")
            }
            .onChange(of: store.selectedConnectivityGid) { oldGid, newGid in
                guard !newGid.isEmpty, oldGid != newGid else { return }
                if store.mosaic.connectivity_gid != newGid {
                    store.resetMosaicForSelectedConnectivity(preserveModelName: true)
                }
            }
            .safeAreaInset(edge: .bottom) {
                if !store.connectivities.isEmpty {
                    bottomActionBar
                }
            }
            .sheet(isPresented: $showPhasePlane) {
                if phasePlaneSubnetIndex < store.mosaic.subnets.count {
                    PhasePlaneSheet(subnetIndex: phasePlaneSubnetIndex)
                }
            }
            .onAppear {
                if store.presentPhasePlaneOnLaunch && !store.mosaic.subnets.isEmpty {
                    store.presentPhasePlaneOnLaunch = false
                    phasePlaneSubnetIndex = 0
                    showPhasePlane = true
                }
            }
            .sheet(item: Binding(
                get: { editingSubnetIndex.map { SubnetEditToken(index: $0) } },
                set: { editingSubnetIndex = $0?.index }
            )) { token in
                if token.index < store.mosaic.subnets.count {
                    SubnetEditorSheet(subnetIndex: token.index)
                }
            }
            .sheet(item: Binding(
                get: { editingProjectionIndex.map { ProjectionEditToken(index: $0) } },
                set: { editingProjectionIndex = $0?.index }
            )) { token in
                if token.index < store.mosaic.inter_projections.count {
                    InterProjectionEditorSheet(projectionIndex: token.index)
                }
            }
            .sheet(isPresented: $showAddSubnetworkSheet) {
                AddSubnetworkSheet()
            }
        }
    }

    private var networkHeaderSection: some View {
        @Bindable var bindableStore = store
        return Section("Simulation Setup") {
            TextField("Network Title", text: $bindableStore.mosaic.title)

            Picker("Connectome", selection: $bindableStore.selectedConnectivityGid) {
                ForEach(store.connectivities, id: \.gid) { c in
                    Text(c.title.isEmpty ? String(c.gid.prefix(8)) : c.title).tag(c.gid)
                }
            }

            VStack(alignment: .leading, spacing: 8) {
                HStack {
                    Text("Length")
                    Spacer()
                    Text("\(Int(store.mosaic.simulation_length_ms)) ms")
                        .font(.subheadline.monospacedDigit().weight(.medium))
                        .foregroundStyle(.secondary)
                }
                ScrollView(.horizontal, showsIndicators: false) {
                    HStack(spacing: 8) {
                        ForEach(lengthPresets, id: \.self) { ms in
                            let selected = abs(store.mosaic.simulation_length_ms - ms) < 1.0
                            Button(ms >= 1000 ? "\(Int(ms / 1000))s" : "\(Int(ms))ms") {
                                store.mosaic.simulation_length_ms = ms
                                Haptics.selection()
                            }
                            .buttonStyle(.bordered)
                            .tint(selected ? .accentColor : .secondary)
                            .controlSize(.small)
                        }
                    }
                }
            }

            VStack(alignment: .leading, spacing: 4) {
                HStack {
                    Text("Conduction Speed")
                    Spacer()
                    Text(String(format: "%.1f mm/ms", store.mosaic.conduction_speed))
                        .font(.subheadline.monospacedDigit())
                        .foregroundStyle(.secondary)
                }
                Slider(value: $bindableStore.mosaic.conduction_speed, in: 1.0...20.0, step: 0.5)
            }
        }
    }

    private var subnetworksSection: some View {
        Section {
            ForEach(Array(store.mosaic.subnets.enumerated()), id: \.offset) { idx, subnet in
                Button {
                    editingSubnetIndex = idx
                } label: {
                    HStack {
                        VStack(alignment: .leading, spacing: 6) {
                            HStack(spacing: 8) {
                                Text(subnet.name)
                                    .font(.headline)
                                    .foregroundStyle(.primary)
                                if subnet.stim_enabled {
                                    Image(systemName: "bolt.fill")
                                        .font(.caption)
                                        .foregroundStyle(.orange)
                                }
                                Spacer()
                                Text("\(subnet.node_indices.count) nodes")
                                    .font(.caption.monospacedDigit())
                                    .foregroundStyle(.tint)
                                    .padding(.horizontal, 8)
                                    .padding(.vertical, 3)
                                    .background(.tint.opacity(0.14), in: Capsule())
                            }
                            HStack(spacing: 8) {
                                Label(subnet.model_name, systemImage: "function")
                                Text("• \(subnet.intra_coupling_kind)")
                                Text("• dt \(String(format: "%.2f", subnet.dt))ms")
                            }
                            .font(.caption)
                            .foregroundStyle(.secondary)
                            .lineLimit(1)
                        }
                        Image(systemName: "chevron.right")
                            .font(.caption.weight(.semibold))
                            .foregroundStyle(.tertiary)
                    }
                    .padding(.vertical, 4)
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .swipeActions(edge: .leading) {
                    Button {
                        phasePlaneSubnetIndex = idx
                        showPhasePlane = true
                    } label: {
                        Label("Phase Plane", systemImage: "waveform.path")
                    }
                    .tint(.indigo)
                }
            }

            Button {
                showAddSubnetworkSheet = true
            } label: {
                Label("Add Custom Region Subnetwork (e.g. EZ)", systemImage: "plus.circle")
            }

            if store.mosaic.subnets.count == 1 {
                Button {
                    store.splitHemispheresInMosaic()
                } label: {
                    Label("Split into Left / Right Hemispheres", systemImage: "rectangle.split.2x1")
                }
            } else if store.mosaic.subnets.count > 1 {
                Button {
                    store.mergeSubnetworksInMosaic()
                } label: {
                    Label("Merge Back to Whole Brain", systemImage: "rectangle.arrowtriangle.2.inward")
                }
            }
        } header: {
            Text("Subnetworks (Tap to Edit)")
        }
    }

    private var interProjectionsSection: some View {
        Section {
            ForEach(Array(store.mosaic.inter_projections.enumerated()), id: \.offset) { idx, proj in
                let srcName = (proj.src_subnet < store.mosaic.subnets.count)
                    ? store.mosaic.subnets[proj.src_subnet].name : "S\(proj.src_subnet)"
                let tgtName = (proj.tgt_subnet < store.mosaic.subnets.count)
                    ? store.mosaic.subnets[proj.tgt_subnet].name : "S\(proj.tgt_subnet)"
                Button {
                    editingProjectionIndex = idx
                } label: {
                    VStack(alignment: .leading, spacing: 4) {
                        HStack {
                            Text(proj.name)
                                .font(.subheadline.weight(.semibold))
                                .foregroundStyle(.primary)
                            Spacer()
                            Text(proj.coupling_kind)
                                .font(.caption2.weight(.medium))
                                .padding(.horizontal, 7)
                                .padding(.vertical, 2)
                                .background(.tint.opacity(0.14), in: Capsule())
                        }
                        Text("\(srcName) → \(tgtName)  •  a=\(String(format: "%.2f", proj.coupling_a))  •  scale=\(String(format: "%.2f", proj.scale))")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                    .padding(.vertical, 2)
                }
                .buttonStyle(.plain)
            }
            .onDelete { offsets in
                store.mosaic.inter_projections.remove(atOffsets: offsets)
                store.refreshSweepTargets()
                Haptics.light()
            }

            Button {
                store.addInterProjection()
                editingProjectionIndex = max(0, store.mosaic.inter_projections.count - 1)
            } label: {
                Label("Add Projection", systemImage: "plus.circle")
            }
        } header: {
            Text("Inter-Subnetwork Projections (Tap to Edit)")
        }
    }

    private var monitorsSection: some View {
        Section("Monitors") {
            ForEach(Array(store.mosaic.monitors.enumerated()), id: \.offset) { idx, mon in
                VStack(alignment: .leading, spacing: 6) {
                    Picker("Kind", selection: Binding(
                        get: { store.mosaic.monitors[idx].kind },
                        set: { store.mosaic.monitors[idx].kind = $0 }
                    )) {
                        ForEach(monitorKinds, id: \.self) { k in
                            Text(k).tag(k)
                        }
                    }
                    HStack {
                        Text("Sample Period")
                        Spacer()
                        Text(String(format: "%.1f ms", mon.period))
                            .font(.subheadline.monospacedDigit())
                            .foregroundStyle(.secondary)
                    }
                    Slider(value: Binding(
                        get: { store.mosaic.monitors[idx].period },
                        set: { store.mosaic.monitors[idx].period = $0 }
                    ), in: 1.0...50.0, step: 1.0)

                    if mon.kind == "Bold" {
                        VStack(alignment: .leading, spacing: 4) {
                            HStack {
                                Text("BOLD Drive Baseline")
                                Spacer()
                                Text(String(format: "%.2f", mon.bw_drive_baseline))
                                    .font(.caption.monospacedDigit()).foregroundStyle(.secondary)
                            }
                            Slider(value: Binding(
                                get: { store.mosaic.monitors[idx].bw_drive_baseline },
                                set: { store.mosaic.monitors[idx].bw_drive_baseline = $0 }
                            ), in: -2.0...2.0, step: 0.05)
                        }
                        VStack(alignment: .leading, spacing: 4) {
                            HStack {
                                Text("BOLD Drive Scale")
                                Spacer()
                                Text(String(format: "%.2f", mon.bw_drive_scale))
                                    .font(.caption.monospacedDigit()).foregroundStyle(.secondary)
                            }
                            Slider(value: Binding(
                                get: { store.mosaic.monitors[idx].bw_drive_scale },
                                set: { store.mosaic.monitors[idx].bw_drive_scale = $0 }
                            ), in: 0.05...5.0, step: 0.05)
                        }
                    }

                    if ["EEG", "MEG", "SEEG"].contains(mon.kind) {
                        Picker("Forward Projection", selection: Binding(
                            get: { store.mosaic.monitors[idx].projection_gid },
                            set: { store.mosaic.monitors[idx].projection_gid = $0 }
                        )) {
                            Text("None").tag("")
                            ForEach(store.projectionsList, id: \.gid) { p in
                                Text(p.title.isEmpty ? String(p.gid.prefix(8)) : p.title).tag(p.gid)
                            }
                        }
                        Picker("Sensors", selection: Binding(
                            get: { store.mosaic.monitors[idx].sensors_gid },
                            set: { store.mosaic.monitors[idx].sensors_gid = $0 }
                        )) {
                            Text("None").tag("")
                            ForEach(store.sensorsList, id: \.gid) { s in
                                Text(s.title.isEmpty ? String(s.gid.prefix(8)) : s.title).tag(s.gid)
                            }
                        }
                    }
                }
            }
            .onDelete { offsets in
                if store.mosaic.monitors.count > 1 {
                    store.mosaic.monitors.remove(atOffsets: offsets)
                }
            }

            Button {
                store.mosaic.monitors.append(MosaicMonitorSpec(kind: "TemporalAverage", period: 10.0))
                Haptics.light()
            } label: {
                Label("Add Monitor", systemImage: "plus.circle")
            }
        }
    }

    private var bottomActionBar: some View {
        HStack(spacing: 12) {
            Button {
                phasePlaneSubnetIndex = 0
                showPhasePlane = true
            } label: {
                Label("Phase Plane", systemImage: "waveform.path")
                    .frame(maxWidth: .infinity)
            }
            .buttonStyle(.bordered)
            .controlSize(.large)

            Button {
                store.launchSingleSimulation()
            } label: {
                HStack(spacing: 6) {
                    Image(systemName: "play.fill")
                    Text("Run Sim").fontWeight(.semibold)
                }
                .foregroundStyle(.white)
                .frame(maxWidth: .infinity)
            }
            .buttonStyle(.borderedProminent)
            .controlSize(.large)
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 10)
        .background(.ultraThinMaterial)
    }
}

private struct SubnetEditToken: Identifiable {
    let index: Int
    var id: Int { index }
}

private struct ProjectionEditToken: Identifiable {
    let index: Int
    var id: Int { index }
}

private struct InterProjectionEditorSheet: View {
    @Environment(TVBStore.self) private var store
    @Environment(\.dismiss) private var dismiss

    let projectionIndex: Int
    private let couplingKinds = ["Linear", "Sigmoidal", "Difference", "Kuramoto", "HyperbolicTangent", "PreSigmoidal"]

    var body: some View {
        NavigationStack {
            Form {
                Section("Routing") {
                    TextField("Projection Name", text: Binding(
                        get: { store.mosaic.inter_projections[projectionIndex].name },
                        set: { store.mosaic.inter_projections[projectionIndex].name = $0 }
                    ))
                    Picker("Source Subnetwork", selection: Binding(
                        get: { store.mosaic.inter_projections[projectionIndex].src_subnet },
                        set: { store.mosaic.inter_projections[projectionIndex].src_subnet = $0 }
                    )) {
                        ForEach(Array(store.mosaic.subnets.enumerated()), id: \.offset) { idx, sn in
                            Text(sn.name).tag(idx)
                        }
                    }
                    Picker("Target Subnetwork", selection: Binding(
                        get: { store.mosaic.inter_projections[projectionIndex].tgt_subnet },
                        set: { store.mosaic.inter_projections[projectionIndex].tgt_subnet = $0 }
                    )) {
                        ForEach(Array(store.mosaic.subnets.enumerated()), id: \.offset) { idx, sn in
                            Text(sn.name).tag(idx)
                        }
                    }
                    Stepper("Source CVAR: \(store.mosaic.inter_projections[projectionIndex].src_cvar)", value: Binding(
                        get: { store.mosaic.inter_projections[projectionIndex].src_cvar },
                        set: { store.mosaic.inter_projections[projectionIndex].src_cvar = $0 }
                    ), in: 0...4)
                    Stepper("Target CVAR: \(store.mosaic.inter_projections[projectionIndex].tgt_cvar)", value: Binding(
                        get: { store.mosaic.inter_projections[projectionIndex].tgt_cvar },
                        set: { store.mosaic.inter_projections[projectionIndex].tgt_cvar = $0 }
                    ), in: 0...4)
                }

                Section("Coupling Function") {
                    Picker("Coupling Kind", selection: Binding(
                        get: { store.mosaic.inter_projections[projectionIndex].coupling_kind },
                        set: { store.mosaic.inter_projections[projectionIndex].coupling_kind = $0 }
                    )) {
                        ForEach(couplingKinds, id: \.self) { Text($0).tag($0) }
                    }

                    VStack(alignment: .leading) {
                        HStack {
                            Text("Slope / Gain (a)")
                            Spacer()
                            Text(String(format: "%.3f", store.mosaic.inter_projections[projectionIndex].coupling_a))
                                .font(.caption.monospacedDigit()).foregroundStyle(.secondary)
                        }
                        Slider(value: Binding(
                            get: { store.mosaic.inter_projections[projectionIndex].coupling_a },
                            set: { store.mosaic.inter_projections[projectionIndex].coupling_a = $0 }
                        ), in: 0.0...2.0, step: 0.01)
                    }

                    VStack(alignment: .leading) {
                        HStack {
                            Text("Offset (b)")
                            Spacer()
                            Text(String(format: "%.3f", store.mosaic.inter_projections[projectionIndex].coupling_b))
                                .font(.caption.monospacedDigit()).foregroundStyle(.secondary)
                        }
                        Slider(value: Binding(
                            get: { store.mosaic.inter_projections[projectionIndex].coupling_b },
                            set: { store.mosaic.inter_projections[projectionIndex].coupling_b = $0 }
                        ), in: -2.0...2.0, step: 0.05)
                    }

                    VStack(alignment: .leading) {
                        HStack {
                            Text("Weight Scale")
                            Spacer()
                            Text(String(format: "%.2f", store.mosaic.inter_projections[projectionIndex].scale))
                                .font(.caption.monospacedDigit()).foregroundStyle(.secondary)
                        }
                        Slider(value: Binding(
                            get: { store.mosaic.inter_projections[projectionIndex].scale },
                            set: { store.mosaic.inter_projections[projectionIndex].scale = $0 }
                        ), in: 0.0...5.0, step: 0.05)
                    }
                }

                Section {
                    Button(role: .destructive) {
                        store.mosaic.inter_projections.remove(at: projectionIndex)
                        store.refreshSweepTargets()
                        dismiss()
                    } label: {
                        Label("Delete Projection", systemImage: "trash")
                    }
                }
            }
            .navigationTitle("Edit Projection")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button("Done") {
                        store.refreshSweepTargets()
                        dismiss()
                    }
                }
            }
        }
    }
}

// MARK: - Subnetwork Parameter Editor Sheet

private struct SubnetEditorSheet: View {
    @Environment(TVBStore.self) private var store
    @Environment(\.dismiss) private var dismiss

    let subnetIndex: Int
    @State private var showAllParams = false

    private let integrators = ["Heun", "HeunStochastic", "Euler", "EulerStochastic"]
    private let couplingKinds = ["Linear", "Sigmoidal", "Difference", "Kuramoto", "HyperbolicTangent", "PreSigmoidal"]
    private let stimKinds = ["PulseTrain", "Sinusoid", "Gaussian"]

    private var currentModelMeta: TVBModelMetaInfo? {
        let name = store.mosaic.subnets[subnetIndex].model_name
        return store.modelCatalog.first(where: { $0.name == name })
    }

    var body: some View {
        NavigationStack {
            Form {
                Section("Neural Mass Model") {
                    TextField("Subnetwork Name", text: Binding(
                        get: { store.mosaic.subnets[subnetIndex].name },
                        set: { store.mosaic.subnets[subnetIndex].name = $0 }
                    ))

                    Picker("Model", selection: Binding(
                        get: { store.mosaic.subnets[subnetIndex].model_name },
                        set: { newModel in
                            store.mosaic.subnets[subnetIndex].model_name = newModel
                            store.mosaic.subnets[subnetIndex].model_params = [:]
                            store.refreshSweepTargets()
                            Haptics.selection()
                        }
                    )) {
                        ForEach(store.modelCatalog, id: \.name) { m in
                            Text(m.name).tag(m.name)
                        }
                    }

                    Picker("Integrator", selection: Binding(
                        get: { store.mosaic.subnets[subnetIndex].integrator },
                        set: { store.mosaic.subnets[subnetIndex].integrator = $0 }
                    )) {
                        ForEach(integrators, id: \.self) { Text($0).tag($0) }
                    }
                }

                Section("Step, Coupling & Noise") {
                    Picker("Intra-Coupling", selection: Binding(
                        get: { store.mosaic.subnets[subnetIndex].intra_coupling_kind },
                        set: { store.mosaic.subnets[subnetIndex].intra_coupling_kind = $0 }
                    )) {
                        ForEach(couplingKinds, id: \.self) { Text($0).tag($0) }
                    }

                    VStack(alignment: .leading) {
                        HStack {
                            Text("Time Step (dt)")
                            Spacer()
                            Text(String(format: "%.2f ms", store.mosaic.subnets[subnetIndex].dt))
                                .foregroundStyle(.secondary).monospacedDigit()
                        }
                        Slider(value: Binding(
                            get: { store.mosaic.subnets[subnetIndex].dt },
                            set: { store.mosaic.subnets[subnetIndex].dt = $0 }
                        ), in: 0.05...2.0, step: 0.05)
                    }

                    VStack(alignment: .leading) {
                        HStack {
                            Text("Global Coupling (a)")
                            Spacer()
                            Text(String(format: "%.3f", store.mosaic.subnets[subnetIndex].intra_a))
                                .foregroundStyle(.secondary).monospacedDigit()
                        }
                        Slider(value: Binding(
                            get: { store.mosaic.subnets[subnetIndex].intra_a },
                            set: { store.mosaic.subnets[subnetIndex].intra_a = $0 }
                        ), in: 0.0...2.0, step: 0.01)
                    }

                    VStack(alignment: .leading) {
                        HStack {
                            Text("Coupling Offset (b)")
                            Spacer()
                            Text(String(format: "%.2f", store.mosaic.subnets[subnetIndex].intra_b))
                                .foregroundStyle(.secondary).monospacedDigit()
                        }
                        Slider(value: Binding(
                            get: { store.mosaic.subnets[subnetIndex].intra_b },
                            set: { store.mosaic.subnets[subnetIndex].intra_b = $0 }
                        ), in: -2.0...2.0, step: 0.05)
                    }

                    VStack(alignment: .leading) {
                        HStack {
                            Text("Noise (nsig)")
                            Spacer()
                            Text(String(format: "%.4f", store.mosaic.subnets[subnetIndex].noise_nsig))
                                .foregroundStyle(.secondary).monospacedDigit()
                        }
                        Slider(value: Binding(
                            get: { store.mosaic.subnets[subnetIndex].noise_nsig },
                            set: { store.mosaic.subnets[subnetIndex].noise_nsig = $0 }
                        ), in: 0.0...0.05, step: 0.0005)
                    }

                    VStack(alignment: .leading) {
                        HStack {
                            Text("Colored Noise τ (ntau)")
                            Spacer()
                            Text(String(format: "%.1f ms", store.mosaic.subnets[subnetIndex].ntau))
                                .foregroundStyle(.secondary).monospacedDigit()
                        }
                        Slider(value: Binding(
                            get: { store.mosaic.subnets[subnetIndex].ntau },
                            set: { store.mosaic.subnets[subnetIndex].ntau = $0 }
                        ), in: 0.0...50.0, step: 1.0)
                    }
                }

                Section("External Stimulus (StimuliRegion)") {
                    Toggle("Enable Stimulus", isOn: Binding(
                        get: { store.mosaic.subnets[subnetIndex].stim_enabled },
                        set: { store.mosaic.subnets[subnetIndex].stim_enabled = $0 }
                    ))
                    if store.mosaic.subnets[subnetIndex].stim_enabled {
                        Picker("Waveform", selection: Binding(
                            get: { store.mosaic.subnets[subnetIndex].stim_eq_kind },
                            set: { store.mosaic.subnets[subnetIndex].stim_eq_kind = $0 }
                        )) {
                            ForEach(stimKinds, id: \.self) { Text($0).tag($0) }
                        }
                        VStack(alignment: .leading) {
                            HStack {
                                Text("Amplitude")
                                Spacer()
                                Text(String(format: "%.3f", store.mosaic.subnets[subnetIndex].stim_amp))
                                    .foregroundStyle(.secondary).monospacedDigit()
                            }
                            Slider(value: Binding(
                                get: { store.mosaic.subnets[subnetIndex].stim_amp },
                                set: { store.mosaic.subnets[subnetIndex].stim_amp = $0 }
                            ), in: 0.0...5.0, step: 0.05)
                        }
                        VStack(alignment: .leading) {
                            HStack {
                                Text("Onset")
                                Spacer()
                                Text(String(format: "%.0f ms", store.mosaic.subnets[subnetIndex].stim_onset))
                                    .foregroundStyle(.secondary).monospacedDigit()
                            }
                            Slider(value: Binding(
                                get: { store.mosaic.subnets[subnetIndex].stim_onset },
                                set: { store.mosaic.subnets[subnetIndex].stim_onset = $0 }
                            ), in: 0.0...max(500.0, store.mosaic.simulation_length_ms), step: 10.0)
                        }
                        VStack(alignment: .leading) {
                            HStack {
                                Text("Pulse Duration")
                                Spacer()
                                Text(String(format: "%.0f ms", store.mosaic.subnets[subnetIndex].stim_duration))
                                    .foregroundStyle(.secondary).monospacedDigit()
                            }
                            Slider(value: Binding(
                                get: { store.mosaic.subnets[subnetIndex].stim_duration },
                                set: { store.mosaic.subnets[subnetIndex].stim_duration = $0 }
                            ), in: 2.0...200.0, step: 2.0)
                        }
                        VStack(alignment: .leading) {
                            HStack {
                                Text("Period")
                                Spacer()
                                Text(String(format: "%.0f ms", store.mosaic.subnets[subnetIndex].stim_period))
                                    .foregroundStyle(.secondary).monospacedDigit()
                            }
                            Slider(value: Binding(
                                get: { store.mosaic.subnets[subnetIndex].stim_period },
                                set: { store.mosaic.subnets[subnetIndex].stim_period = $0 }
                            ), in: 20.0...1000.0, step: 10.0)
                        }
                        VStack(alignment: .leading, spacing: 6) {
                            let targetCount = store.mosaic.subnets[subnetIndex].stim_local_nodes.count
                            Text(targetCount == 0
                                 ? "Target Nodes: All \(store.mosaic.subnets[subnetIndex].node_indices.count) nodes in subnetwork"
                                 : "Target Nodes: \(targetCount) selected")
                                .font(.caption)
                                .foregroundStyle(.secondary)
                            let labels = store.activeRegionLabels()
                            ScrollView(.horizontal, showsIndicators: false) {
                                HStack(spacing: 6) {
                                    ForEach(Array(store.mosaic.subnets[subnetIndex].node_indices.enumerated()), id: \.offset) { localIdx, globalNode in
                                        let g = Int(globalNode)
                                        let lbl = g < labels.count ? labels[g] : "R\(g)"
                                        let sel = store.mosaic.subnets[subnetIndex].stim_local_nodes.contains(Int32(localIdx))
                                        Button(lbl) {
                                            if sel {
                                                store.mosaic.subnets[subnetIndex].stim_local_nodes.removeAll { $0 == Int32(localIdx) }
                                            } else {
                                                store.mosaic.subnets[subnetIndex].stim_local_nodes.append(Int32(localIdx))
                                            }
                                            Haptics.selection()
                                        }
                                        .buttonStyle(.bordered)
                                        .tint(sel ? .orange : .secondary)
                                        .controlSize(.mini)
                                    }
                                }
                            }
                        }
                    }
                }

                if let meta = currentModelMeta {
                    let paramsToShow = showAllParams ? meta.params : Array(meta.params.prefix(8))
                    Section {
                        ForEach(paramsToShow, id: \.name) { p in
                            let lo = min(p.lo, p.hi)
                            let hi = max(p.lo + 1e-4, p.hi)
                            let curVal = store.mosaic.subnets[subnetIndex].model_params[p.name] ?? p.defaultVal
                            VStack(alignment: .leading, spacing: 4) {
                                HStack {
                                    Text(p.name).font(.subheadline.weight(.medium))
                                    Spacer()
                                    Text(String(format: "%.4g", curVal))
                                        .font(.caption.monospacedDigit())
                                        .foregroundStyle(.secondary)
                                }
                                Slider(value: Binding(
                                    get: { max(lo, min(hi, curVal)) },
                                    set: { store.mosaic.subnets[subnetIndex].model_params[p.name] = $0 }
                                ), in: lo...hi)
                                if !p.doc.isEmpty {
                                    Text(p.doc).font(.caption2).foregroundStyle(.tertiary).lineLimit(2)
                                }
                            }
                        }
                        if meta.params.count > 8 {
                            Button(showAllParams ? "Show Fewer Parameters" : "Show All \(meta.params.count) Parameters") {
                                showAllParams.toggle()
                            }
                        }
                    } header: {
                        Text("\(meta.name) Parameters")
                    }
                }
            }
            .navigationTitle("Edit Subnetwork")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button("Done") {
                        store.refreshSweepTargets()
                        dismiss()
                    }
                }
            }
        }
    }
}

private struct AddSubnetworkSheet: View {
    @Environment(TVBStore.self) private var store
    @Environment(\.dismiss) private var dismiss

    @State private var name: String = "Epileptogenic Zone"
    @State private var modelName: String = "Epileptor2D"
    @State private var selectedNodes: Set<Int32> = [0, 1]

    var body: some View {
        let labels = store.activeRegionLabels()
        NavigationStack {
            Form {
                Section("New Subnetwork") {
                    TextField("Name (e.g. EZ, Visual Cortex)", text: $name)
                    Picker("Neural Mass Model", selection: $modelName) {
                        ForEach(store.modelCatalog, id: \.name) { m in
                            Text(m.name).tag(m.name)
                        }
                    }
                }

                Section("Assign Regions (\(selectedNodes.count) selected)") {
                    ForEach(0..<labels.count, id: \.self) { idx in
                        let node = Int32(idx)
                        let picked = selectedNodes.contains(node)
                        Button {
                            if picked { selectedNodes.remove(node) }
                            else { selectedNodes.insert(node) }
                            Haptics.selection()
                        } label: {
                            HStack {
                                Text("\(idx): \(labels[idx])")
                                    .foregroundStyle(.primary)
                                Spacer()
                                Image(systemName: picked ? "checkmark.circle.fill" : "circle")
                                    .foregroundStyle(picked ? Color.accentColor : Color.secondary)
                            }
                        }
                        .buttonStyle(.plain)
                    }
                }
            }
            .navigationTitle("Add Subnetwork")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("Cancel") { dismiss() }
                }
                ToolbarItem(placement: .confirmationAction) {
                    Button("Add") {
                        store.addCustomSubnetwork(name: name, nodes: Array(selectedNodes), modelName: modelName)
                        dismiss()
                    }
                    .disabled(selectedNodes.isEmpty || selectedNodes.count >= labels.count)
                }
            }
            .onAppear {
                if let cur = store.mosaic.subnets.first?.model_name {
                    modelName = cur
                }
            }
        }
    }
}
