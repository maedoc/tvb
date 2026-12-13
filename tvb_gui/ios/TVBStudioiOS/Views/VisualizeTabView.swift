//
//  VisualizeTabView.swift
//  TVBStudioiOS
//

import Charts
import CoreGraphics
import SwiftUI

struct VisualizeTabView: View {
    @Environment(TVBStore.self) private var store
    @Environment(\.colorScheme) private var colorScheme

    @State private var subview: Int = 0 // 0=3D Brain, 1=TimeSeries, 2=Matrices, 3=MRI

    // 3D Brain State
    @State private var brainMode: BrainVizMode = .surface
    @State private var splitHemispheres = false
    @State private var showEdges = true
    @State private var showBorders = true
    @State private var wireframe = false
    @State private var selectedRegion: Int32 = -1
    @State private var scrubTimeIdx: Int32 = 0
    @State private var isPlaying = false
    @State private var showSceneSheet = false

    @State private var meshPayload: TVBBrainMeshPayload?
    @State private var dynamicVertexData: Data?
    @State private var playbackTimer: Timer?

    // 2D TimeSeries State
    @State private var tsPayload: TVBTimeSeriesPayload?
    @State private var maxChannels: Int = 6
    @State private var tsStateVar: Int32 = 0
    @State private var stackedTraces: Bool = true
    @State private var hiddenChannels: Set<Int> = []

    // Matrix & Spectral / PCA / MSE State
    @State private var showConnectivityMatrix = true
    @State private var showTractLengths = false
    @State private var showConnectivityEditor = false
    @State private var psdLogScale = true
    @State private var psdChannelIdx: Int = -1 // -1 = mean across regions
    @State private var matrixPayload: TVBMatrixPayload?
    @State private var tappedMatrixCell: (r: Int, c: Int, val: Double)?

    // MRI State
    @State private var mriAxis: Int32 = 0
    @State private var mriSlice: Double = 0
    @State private var mriPayload: TVBVolumeSlicePayload?
    @State private var mriImage: CGImage?

    var body: some View {
        NavigationStack {
            VStack(spacing: 0) {
                Picker("View", selection: $subview) {
                    Text("3D Brain").tag(0)
                    Text("Traces").tag(1)
                    Text("Matrices").tag(2)
                    Text("MRI").tag(3)
                }
                .pickerStyle(.segmented)
                .padding(.horizontal)
                .padding(.vertical, 8)

                switch subview {
                case 0: brain3DView
                case 1: timeSeriesView
                case 2: matrixView
                default: mriView
                }
            }
            .navigationTitle("Visualize")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                if subview == 0 {
                    ToolbarItem(placement: .topBarTrailing) {
                        Button {
                            showSceneSheet = true
                        } label: {
                            Image(systemName: "slider.horizontal.3")
                        }
                    }
                }
            }
            .sheet(isPresented: $showSceneSheet) {
                BrainSceneOptionsSheet(
                    brainMode: $brainMode,
                    splitHemispheres: $splitHemispheres,
                    showEdges: $showEdges,
                    showBorders: $showBorders,
                    wireframe: $wireframe
                )
            }
            .sheet(isPresented: $showConnectivityEditor) {
                ConnectivityEditorSheet()
            }
            .onAppear {
                subview = store.visualizeSubview
                brainMode = store.visualizeBrainMode
                if subview == 2 && !store.selectedMatrixGid.isEmpty {
                    showConnectivityMatrix = false
                }
                rebuildBrainMesh()
                reloadTimeSeries()
                reloadMatrix()
                reloadMRI()
            }
            .onDisappear {
                stopPlayback()
            }
            .onChange(of: brainMode) { _, _ in rebuildBrainMesh() }
            .onChange(of: splitHemispheres) { _, _ in rebuildBrainMesh() }
            .onChange(of: showEdges) { _, _ in rebuildBrainMesh() }
            .onChange(of: showBorders) { _, _ in rebuildBrainMesh() }
            .onChange(of: store.selectedSurfaceGid) { _, _ in rebuildBrainMesh() }
            .onChange(of: store.selectedConnectivityGid) { _, _ in rebuildBrainMesh(); reloadMatrix() }
            .onChange(of: store.selectedTimeSeriesGid) { _, _ in
                scrubTimeIdx = 0
                rebuildBrainMesh()
                reloadTimeSeries()
            }
            .onChange(of: store.selectedMatrixGid) { _, _ in
                if !store.selectedMatrixGid.isEmpty { showConnectivityMatrix = false }
                reloadMatrix()
            }
            .onChange(of: store.selectedVolumeGid) { _, _ in reloadMRI() }
        }
    }

    // MARK: - 3D Metal Brain View

    private var brain3DView: some View {
        ZStack {
            if store.connectivities.isEmpty && store.surfaces.isEmpty {
                ContentUnavailableView {
                    Label("No 3D Brain Scene", systemImage: "brain.head.profile")
                } description: {
                    Text("Create the Offline Demo Kit or import a Connectivity / Surface to explore in 3D Metal.")
                } actions: {
                    Button("Create Offline Demo Kit") {
                        store.createOfflineTestKit()
                    }
                    .buttonStyle(.borderedProminent)
                }
            } else {
                BrainMetalView(
                    payload: meshPayload,
                    dynamicVertexData: dynamicVertexData,
                    wireframe: wireframe,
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
                            atTime: scrubTimeIdx, stateVarIndex: tsStateVar, selectedRegion: selectedRegion
                        ) {
                            dynamicVertexData = fast
                        } else {
                            rebuildBrainMesh()
                        }
                    }
                )
                .ignoresSafeArea(edges: .horizontal)

                // Top floating mode chips
                VStack {
                    ScrollView(.horizontal, showsIndicators: false) {
                        HStack(spacing: 4) {
                            ForEach(BrainVizMode.allCases) { m in
                                Button {
                                    brainMode = m
                                    Haptics.selection()
                                } label: {
                                    HStack(spacing: 4) {
                                        Image(systemName: m.systemImage)
                                            .font(.caption2)
                                        Text(m.label)
                                            .font(.caption.weight(.medium))
                                            .lineLimit(1)
                                            .fixedSize()
                                    }
                                    .padding(.horizontal, 9)
                                    .padding(.vertical, 6)
                                    .background(brainMode == m ? Color.accentColor : Color.clear, in: Capsule())
                                    .foregroundStyle(brainMode == m ? .white : .primary)
                                }
                                .buttonStyle(.plain)
                            }
                        }
                        .padding(4)
                    }
                    .fixedSize(horizontal: true, vertical: false)
                    .background(.ultraThinMaterial, in: Capsule())
                    .padding(.top, 8)

                    if selectedRegion >= 0, let p = meshPayload {
                        let label = (Int(selectedRegion) < p.regionLabels.count)
                            ? p.regionLabels[Int(selectedRegion)]
                            : "Region \(selectedRegion)"
                        HStack(spacing: 8) {
                            Image(systemName: "mappin.circle.fill").foregroundStyle(.yellow)
                            Text("\(label) (#\(selectedRegion))")
                                .font(.caption.weight(.semibold))
                            Button {
                                selectedRegion = -1
                                rebuildBrainMesh()
                            } label: {
                                Image(systemName: "xmark.circle.fill").foregroundStyle(.secondary)
                            }
                        }
                        .padding(.horizontal, 12)
                        .padding(.vertical, 6)
                        .background(.ultraThinMaterial, in: Capsule())
                    }

                    Spacer()

                    // Floating TimeSeries playback bar
                    if let p = meshPayload, p.nTimeSteps > 1 {
                        VStack(spacing: 6) {
                            HStack(spacing: 12) {
                                Button {
                                    togglePlayback()
                                } label: {
                                    Image(systemName: isPlaying ? "pause.fill" : "play.fill")
                                        .font(.title3)
                                        .frame(width: 34, height: 34)
                                }
                                .buttonStyle(.borderedProminent)
                                .clipShape(Circle())

                                Slider(value: Binding(
                                    get: { Double(scrubTimeIdx) },
                                    set: { val in
                                        scrubTimeIdx = Int32(val)
                                        updateColorsFast()
                                    }
                                ), in: 0...Double(max(1, p.nTimeSteps - 1)), step: 1)

                                Text(String(format: "%.0f ms", Double(scrubTimeIdx) * p.samplePeriodMs))
                                    .font(.caption.monospacedDigit())
                                    .frame(width: 56, alignment: .trailing)
                            }
                            HStack {
                                Text(String(format: "%.2g", p.tsMin)).font(.caption2.monospacedDigit())
                                LinearGradient(
                                    colors: (0...8).map { Formatters.colormapRGB(Double($0) / 8.0) },
                                    startPoint: .leading, endPoint: .trailing
                                )
                                .frame(height: 6)
                                .clipShape(Capsule())
                                Text(String(format: "%.2g", p.tsMax)).font(.caption2.monospacedDigit())
                            }
                            .foregroundStyle(.secondary)
                        }
                        .padding(12)
                        .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 16))
                        .padding(.horizontal, 12)
                        .padding(.bottom, 12)
                    } else {
                        Text("Drag to orbit • Pinch to zoom • Tap region • Double-tap reset")
                            .font(.caption2)
                            .foregroundStyle(.secondary)
                            .padding(.horizontal, 12)
                            .padding(.vertical, 6)
                            .background(.ultraThinMaterial, in: Capsule())
                            .padding(.bottom, 12)
                    }
                }
            }
        }
    }

    // MARK: - 2D TimeSeries Traces View

    private var timeSeriesView: some View {
        @Bindable var bindableStore = store
        return Group {
            if store.timeSeriesList.isEmpty {
                ContentUnavailableView("No TimeSeries Yet",
                                       systemImage: "waveform.path.ecg",
                                       description: Text("Run a simulation from the Model tab to inspect traces and run analyzers."))
            } else {
                List {
                    Section {
                        Picker("TimeSeries", selection: $bindableStore.selectedTimeSeriesGid) {
                            ForEach(store.timeSeriesList, id: \.gid) { ts in
                                Text(ts.title.isEmpty ? String(ts.gid.prefix(8)) : ts.title).tag(ts.gid)
                            }
                        }
                        if let ts = tsPayload, ts.nStateVars > 1 {
                            Picker("State Variable", selection: $tsStateVar) {
                                ForEach(0..<Int(ts.nStateVars), id: \.self) { v in
                                    Text("Var \(v)").tag(Int32(v))
                                }
                            }
                            .pickerStyle(.segmented)
                            .onChange(of: tsStateVar) { _, _ in reloadTimeSeries() }
                        }
                        Toggle("Stacked Channels", isOn: $stackedTraces)
                        Stepper("Channels loaded: \(maxChannels)", value: $maxChannels, in: 1...16)
                            .onChange(of: maxChannels) { _, _ in
                                hiddenChannels.removeAll()
                                reloadTimeSeries()
                            }
                    }

                    if let ts = tsPayload, ts.nTime > 1 {
                        Section("\(ts.title) (\(ts.totalChannels) ch, Δt=\(String(format: "%.1f", ts.samplePeriodMs))ms)") {
                            ScrollView(.horizontal, showsIndicators: false) {
                                HStack(spacing: 6) {
                                    ForEach(0..<Int(ts.nChannels), id: \.self) { ch in
                                        let lbl = ch < ts.channelLabels.count ? ts.channelLabels[ch] : "R\(ch)"
                                        let visible = !hiddenChannels.contains(ch)
                                        Button(lbl) {
                                            if visible { hiddenChannels.insert(ch) }
                                            else { hiddenChannels.remove(ch) }
                                            Haptics.selection()
                                        }
                                        .buttonStyle(.bordered)
                                        .tint(visible ? .accentColor : .secondary)
                                        .controlSize(.mini)
                                    }
                                }
                            }

                            let visibleChs = (0..<Int(ts.nChannels)).filter { !hiddenChannels.contains($0) }
                            let rawVals = ts.values.map { $0.doubleValue }
                            let span = max(1e-3, (rawVals.max() ?? 1.0) - (rawVals.min() ?? -1.0))
                            let offsetStep = span * 1.15

                            Chart {
                                ForEach(Array(visibleChs.enumerated()), id: \.element) { slot, ch in
                                    let label = ch < ts.channelLabels.count ? ts.channelLabels[ch] : "R\(ch)"
                                    let yOff = stackedTraces ? Double(visibleChs.count - 1 - slot) * offsetStep : 0.0
                                    ForEach(0..<Int(ts.nTime), id: \.self) { t in
                                        let idx = t * Int(ts.nChannels) + ch
                                        let y = (idx < ts.values.count ? ts.values[idx].doubleValue : 0.0) + yOff
                                        let x = t < ts.timeMs.count ? ts.timeMs[t].doubleValue : Double(t)
                                        LineMark(
                                            x: .value("Time (ms)", x),
                                            y: .value("Activity", y),
                                            series: .value("Region", label)
                                        )
                                        .foregroundStyle(by: .value("Region", label))
                                    }
                                }
                            }
                            .chartYAxis(stackedTraces ? .hidden : .automatic)
                            .frame(height: stackedTraces ? max(240, CGFloat(visibleChs.count) * 40) : 240)
                        }

                        Section("Run Native C++ Analyzer") {
                            LazyVGrid(columns: [GridItem(.adaptive(minimum: 135))], spacing: 8) {
                                ForEach(TVBAnalyzerKind.allCases) { kind in
                                    Button {
                                        store.launchAnalyzer(kind)
                                    } label: {
                                        Text(kind.title)
                                            .font(.caption.weight(.medium))
                                            .frame(maxWidth: .infinity)
                                    }
                                    .buttonStyle(.bordered)
                                    .controlSize(.small)
                                }
                            }
                            .padding(.vertical, 4)
                        }
                    }
                }
                .listStyle(.insetGrouped)
            }
        }
    }

    // MARK: - 2D Matrix / Connectivity / Analyzer View

    private var matrixView: some View {
        @Bindable var bindableStore = store
        return List {
            Section {
                Picker("Source", selection: $showConnectivityMatrix) {
                    Text("Connectome").tag(true)
                    Text("Analyzer Results").tag(false)
                }
                .pickerStyle(.segmented)
                .onChange(of: showConnectivityMatrix) { _, _ in reloadMatrix() }

                if showConnectivityMatrix {
                    Picker("Connectome", selection: $bindableStore.selectedConnectivityGid) {
                        ForEach(store.connectivities, id: \.gid) { c in
                            Text(c.title.isEmpty ? String(c.gid.prefix(8)) : c.title).tag(c.gid)
                        }
                    }
                    Toggle("Show Tract Lengths (mm)", isOn: $showTractLengths)
                        .onChange(of: showTractLengths) { _, _ in reloadMatrix() }
                    Button {
                        showConnectivityEditor = true
                    } label: {
                        Label("Normalize / Lesion This Connectome", systemImage: "scissors")
                    }
                } else if !store.matrixAnalyses.isEmpty {
                    Picker("Analysis", selection: $bindableStore.selectedMatrixGid) {
                        ForEach(store.matrixAnalyses, id: \.gid) { m in
                            Text(m.title.isEmpty ? m.typeName : m.title).tag(m.gid)
                        }
                    }
                }
            }

            if let mat = matrixPayload, mat.rows > 0, mat.cols > 0 {
                if !showConnectivityMatrix && mat.kind == "FourierSpectrum" && !mat.axisX.isEmpty {
                    fourierSpectrumSection(mat)
                } else if !showConnectivityMatrix && mat.kind == "PrincipalComponents" && !mat.timeAxis.isEmpty {
                    pcaScreeSection(mat)
                    genericHeatmapSection(mat)
                } else if !showConnectivityMatrix && mat.kind == "MultiscaleEntropy" && !mat.axisX.isEmpty {
                    mseChartSection(mat)
                } else {
                    genericHeatmapSection(mat)
                }
            } else {
                Section {
                    Text("No matrix available. Run an analyzer from Traces or load a Connectome.")
                        .foregroundStyle(.secondary)
                }
            }
        }
        .listStyle(.insetGrouped)
    }

    private func fourierSpectrumSection(_ mat: TVBMatrixPayload) -> some View {
        let nCh = Int(mat.rows)
        let nFreq = min(Int(mat.cols), mat.axisX.count)
        var points: [(freq: Double, val: Double)] = []
        points.reserveCapacity(nFreq)
        for f in 0..<nFreq {
            let hz = mat.axisX[f].doubleValue
            var pwr = 0.0
            if psdChannelIdx < 0 || psdChannelIdx >= nCh {
                for ch in 0..<nCh {
                    let idx = ch * Int(mat.cols) + f
                    if idx < mat.values.count { pwr += mat.values[idx].doubleValue }
                }
                pwr /= Double(max(1, nCh))
            } else {
                let idx = psdChannelIdx * Int(mat.cols) + f
                pwr = idx < mat.values.count ? mat.values[idx].doubleValue : 0.0
            }
            let yVal = psdLogScale ? 10.0 * log10(max(1e-12, pwr)) : pwr
            points.append((hz, yVal))
        }
        let peak = points.max(by: { $0.val < $1.val })

        return Section(mat.title) {
            Toggle("Log Scale (dB)", isOn: $psdLogScale)
            Picker("Channel", selection: $psdChannelIdx) {
                Text("Mean (All \(nCh) ch)").tag(-1)
                ForEach(0..<min(nCh, 16), id: \.self) { ch in
                    Text(ch < mat.labels.count ? mat.labels[ch] : "R\(ch)").tag(ch)
                }
            }
            Chart {
                ForEach(Array(points.enumerated()), id: \.offset) { _, pt in
                    LineMark(
                        x: .value("Frequency (Hz)", pt.freq),
                        y: .value(psdLogScale ? "Power (dB)" : "Power", pt.val)
                    )
                    .foregroundStyle(.blue.gradient)
                    AreaMark(
                        x: .value("Frequency (Hz)", pt.freq),
                        yStart: .value("Floor", (points.map(\.val).min() ?? 0)),
                        yEnd: .value(psdLogScale ? "Power (dB)" : "Power", pt.val)
                    )
                    .foregroundStyle(.blue.opacity(0.14))
                }
            }
            .chartXAxisLabel("Frequency (Hz)")
            .chartYAxisLabel(psdLogScale ? "dB" : "Power")
            .frame(height: 230)

            if let pk = peak {
                LabeledContent("Peak Frequency", value: String(format: "%.2f Hz", pk.freq))
                    .font(.caption.monospacedDigit())
            }
        }
    }

    private func pcaScreeSection(_ mat: TVBMatrixPayload) -> some View {
        let count = min(12, mat.timeAxis.count)
        let cumTop3 = mat.timeAxis.prefix(3).reduce(0.0) { $0 + $1.doubleValue } * 100.0
        return Section("PCA Variance Explained (Top 3 = \(String(format: "%.1f%%", cumTop3)))") {
            Chart {
                ForEach(0..<count, id: \.self) { i in
                    BarMark(
                        x: .value("PC", "PC\(i + 1)"),
                        y: .value("Variance %", mat.timeAxis[i].doubleValue * 100.0)
                    )
                    .foregroundStyle(.indigo.gradient)
                }
            }
            .chartYAxisLabel("% Variance")
            .frame(height: 190)
        }
    }

    private func mseChartSection(_ mat: TVBMatrixPayload) -> some View {
        let nCh = Int(mat.rows)
        let nScales = min(Int(mat.cols), mat.axisX.count)
        var meanPts: [(scale: Double, val: Double)] = []
        for s in 0..<nScales {
            var acc = 0.0
            for ch in 0..<nCh {
                let idx = ch * Int(mat.cols) + s
                if idx < mat.values.count { acc += mat.values[idx].doubleValue }
            }
            meanPts.append((mat.axisX[s].doubleValue, acc / Double(max(1, nCh))))
        }
        return Section(mat.title) {
            Chart {
                ForEach(Array(meanPts.enumerated()), id: \.offset) { _, pt in
                    LineMark(
                        x: .value("Scale", pt.scale),
                        y: .value("Sample Entropy", pt.val)
                    )
                    .foregroundStyle(.teal)
                    PointMark(
                        x: .value("Scale", pt.scale),
                        y: .value("Sample Entropy", pt.val)
                    )
                    .foregroundStyle(.teal)
                }
            }
            .chartXAxisLabel("Coarse-Graining Scale τ")
            .chartYAxisLabel("Sample Entropy")
            .frame(height: 220)
        }
    }

    private func genericHeatmapSection(_ mat: TVBMatrixPayload) -> some View {
        let rows = Int(mat.rows)
        let cols = Int(mat.cols)
        let heatmapImage = makeHeatmapImage(mat)
        return Section(mat.title) {
            GeometryReader { geo in
                Group {
                    if let img = heatmapImage {
                        Image(decorative: img, scale: 1.0)
                            .interpolation(.none)
                            .resizable()
                            .frame(width: geo.size.width, height: geo.size.height)
                    } else {
                        Color(.secondarySystemFill)
                    }
                }
                .contentShape(Rectangle())
                .gesture(
                    DragGesture(minimumDistance: 0)
                        .onEnded { v in
                            let c = min(cols - 1, max(0, Int(v.location.x / max(1, geo.size.width) * CGFloat(cols))))
                            let r = min(rows - 1, max(0, Int(v.location.y / max(1, geo.size.height) * CGFloat(rows))))
                            let idx = r * cols + c
                            if idx < mat.values.count {
                                tappedMatrixCell = (r, c, mat.values[idx].doubleValue)
                                Haptics.selection()
                            }
                        }
                )
            }
            .aspectRatio(1.0, contentMode: .fit)
            .clipShape(RoundedRectangle(cornerRadius: 10))

            if let cell = tappedMatrixCell {
                let rLbl = cell.r < mat.labels.count ? mat.labels[cell.r] : "R\(cell.r)"
                let cLbl = cell.c < mat.labels.count ? mat.labels[cell.c] : "C\(cell.c)"
                LabeledContent("\(rLbl) × \(cLbl)", value: String(format: "%.4g", cell.val))
                    .font(.caption.monospacedDigit())
            }
        }
    }

    private func makeHeatmapImage(_ mat: TVBMatrixPayload) -> CGImage? {
        let rows = Int(mat.rows), cols = Int(mat.cols)
        guard rows > 0, cols > 0 else { return nil }
        let span = max(1e-6, mat.maxVal - mat.minVal)
        var rgba = [UInt8](repeating: 255, count: rows * cols * 4)
        for i in 0..<min(rows * cols, mat.values.count) {
            let t = max(0.0, min(1.0, (mat.values[i].doubleValue - mat.minVal) / span))
            let r: Double, g: Double, b: Double
            if t < 0.25 {
                let k = t / 0.25
                r = 0.06; g = 0.18 + 0.34 * k; b = 0.42 + 0.32 * k
            } else if t < 0.5 {
                let k = (t - 0.25) / 0.25
                r = 0.06 + 0.16 * k; g = 0.52 + 0.40 * k; b = 0.74 - 0.36 * k
            } else if t < 0.75 {
                let k = (t - 0.5) / 0.25
                r = 0.22 + 0.73 * k; g = 0.92 - 0.14 * k; b = 0.38 - 0.26 * k
            } else {
                let k = (t - 0.75) / 0.25
                r = 0.95 + 0.05 * k; g = 0.78 - 0.54 * k; b = 0.12 + 0.06 * k
            }
            let base = i * 4
            rgba[base + 0] = UInt8(max(0, min(255, Int(r * 255.0))))
            rgba[base + 1] = UInt8(max(0, min(255, Int(g * 255.0))))
            rgba[base + 2] = UInt8(max(0, min(255, Int(b * 255.0))))
            rgba[base + 3] = 255
        }
        let data = Data(rgba)
        guard let provider = CGDataProvider(data: data as CFData) else { return nil }
        return CGImage(
            width: cols, height: rows,
            bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: cols * 4,
            space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue),
            provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent
        )
    }

    // MARK: - NIfTI Orthogonal MRI Slice Viewer

    private var mriView: some View {
        @Bindable var bindableStore = store
        return Group {
            if store.volumeList.isEmpty {
                ContentUnavailableView("No MRI Volume Loaded",
                                       systemImage: "cube.transparent",
                                       description: Text("Import a .nii or .nii.gz structural MRI volume from the Data tab to inspect Axial, Coronal, and Sagittal slices."))
            } else {
                Form {
                    Section {
                        Picker("Volume", selection: $bindableStore.selectedVolumeGid) {
                            ForEach(store.volumeList, id: \.gid) { v in
                                Text(v.title.isEmpty ? String(v.gid.prefix(8)) : v.title).tag(v.gid)
                            }
                        }
                        Picker("Plane", selection: $mriAxis) {
                            Text("Axial").tag(Int32(0))
                            Text("Coronal").tag(Int32(1))
                            Text("Sagittal").tag(Int32(2))
                        }
                        .pickerStyle(.segmented)
                        .onChange(of: mriAxis) { _, _ in reloadMRI(resetSlice: true) }
                    }

                    if let img = mriImage, let p = mriPayload {
                        let maxIdx = Double(max(1, (mriAxis == 0 ? p.dimZ : (mriAxis == 1 ? p.dimY : p.dimX)) - 1))
                        Section("\(p.title) (\(p.dimX)×\(p.dimY)×\(p.dimZ))") {
                            Image(decorative: img, scale: 1.0)
                                .interpolation(.none)
                                .resizable()
                                .scaledToFit()
                                .frame(maxWidth: .infinity, maxHeight: 300)
                                .background(.black)
                                .clipShape(RoundedRectangle(cornerRadius: 12))

                            HStack {
                                Text("Slice \(Int(mriSlice)) / \(Int(maxIdx))")
                                    .font(.caption.monospacedDigit())
                                    .foregroundStyle(.secondary)
                                Slider(value: $mriSlice, in: 0...maxIdx, step: 1)
                                    .onChange(of: mriSlice) { _, _ in reloadMRI(resetSlice: false) }
                            }
                        }
                    }
                }
            }
        }
    }

    // MARK: - Data Loaders & Playback

    private func rebuildBrainMesh() {
        guard !store.connectivities.isEmpty || !store.surfaces.isEmpty else {
            meshPayload = nil
            return
        }
        dynamicVertexData = nil
        meshPayload = store.bridge.buildBrainMesh(
            withSurfaceGid: store.selectedSurfaceGid.isEmpty ? nil : store.selectedSurfaceGid,
            regionMappingGid: store.selectedRegionMappingGid.isEmpty ? nil : store.selectedRegionMappingGid,
            connectivityGid: store.selectedConnectivityGid.isEmpty ? nil : store.selectedConnectivityGid,
            sensorsGid: store.selectedSensorsGid.isEmpty ? nil : store.selectedSensorsGid,
            tractsGid: store.selectedTractsGid.isEmpty ? nil : store.selectedTractsGid,
            timeseriesGid: store.selectedTimeSeriesGid.isEmpty ? nil : store.selectedTimeSeriesGid,
            mosaicJSON: store.mosaic.toJSONString(),
            mode: brainMode.rawValue,
            splitHemispheres: splitHemispheres,
            showEdges: showEdges,
            showRegionBorders: showBorders,
            edgeThreshold: 0.2,
            time: scrubTimeIdx,
            stateVarIndex: tsStateVar,
            selectedRegion: selectedRegion
        )
    }

    private func updateColorsFast() {
        if let fast = store.bridge.updateBrainMeshColors(
            atTime: scrubTimeIdx, stateVarIndex: tsStateVar, selectedRegion: selectedRegion
        ) {
            dynamicVertexData = fast
        } else {
            rebuildBrainMesh()
        }
    }

    private func togglePlayback() {
        if isPlaying {
            stopPlayback()
        } else {
            guard let p = meshPayload, p.nTimeSteps > 1 else { return }
            isPlaying = true
            Haptics.light()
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

    private func reloadTimeSeries() {
        guard !store.selectedTimeSeriesGid.isEmpty else { tsPayload = nil; return }
        tsPayload = store.bridge.loadTimeSeriesPreview(
            forGid: store.selectedTimeSeriesGid,
            maxTimePoints: 240,
            maxChannels: Int32(maxChannels),
            stateVarIndex: tsStateVar
        )
    }

    private func reloadMatrix() {
        tappedMatrixCell = nil
        if showConnectivityMatrix {
            guard !store.selectedConnectivityGid.isEmpty else { matrixPayload = nil; return }
            matrixPayload = store.bridge.loadConnectivityMatrix(
                forGid: store.selectedConnectivityGid,
                tractLengths: showTractLengths
            )
        } else {
            guard !store.selectedMatrixGid.isEmpty else { matrixPayload = nil; return }
            matrixPayload = store.bridge.loadMatrixAnalysis(forGid: store.selectedMatrixGid)
        }
    }

    private func reloadMRI(resetSlice: Bool = true) {
        guard !store.selectedVolumeGid.isEmpty else { mriPayload = nil; mriImage = nil; return }
        let idx = resetSlice ? 32 : Int32(mriSlice)
        guard let p = store.bridge.loadVolumeSlice(forGid: store.selectedVolumeGid, axis: mriAxis, sliceIndex: idx) else {
            mriPayload = nil; mriImage = nil; return
        }
        mriPayload = p
        if resetSlice {
            let maxD = (mriAxis == 0 ? p.dimZ : (mriAxis == 1 ? p.dimY : p.dimX))
            mriSlice = Double(max(0, maxD / 2))
            if let mid = store.bridge.loadVolumeSlice(forGid: store.selectedVolumeGid, axis: mriAxis, sliceIndex: Int32(mriSlice)) {
                mriPayload = mid
                mriImage = makeGrayscaleImage(mid)
                return
            }
        }
        mriImage = makeGrayscaleImage(p)
    }

    private func makeGrayscaleImage(_ payload: TVBVolumeSlicePayload) -> CGImage? {
        let w = Int(payload.sliceWidth), h = Int(payload.sliceHeight)
        guard w > 0, h > 0, payload.grayscaleBytes.count >= w * h else { return nil }
        guard let provider = CGDataProvider(data: payload.grayscaleBytes as CFData) else { return nil }
        return CGImage(
            width: w, height: h,
            bitsPerComponent: 8, bitsPerPixel: 8, bytesPerRow: w,
            space: CGColorSpaceCreateDeviceGray(),
            bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue),
            provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent
        )
    }
}

private struct BrainSceneOptionsSheet: View {
    @Environment(TVBStore.self) private var store
    @Environment(\.dismiss) private var dismiss

    @Binding var brainMode: BrainVizMode
    @Binding var splitHemispheres: Bool
    @Binding var showEdges: Bool
    @Binding var showBorders: Bool
    @Binding var wireframe: Bool

    var body: some View {
        @Bindable var bindableStore = store
        NavigationStack {
            Form {
                Section("Display") {
                    Toggle("Split Hemispheres", isOn: $splitHemispheres)
                    Toggle("Show Connectome Edges", isOn: $showEdges)
                    Toggle("Show Region Borders", isOn: $showBorders)
                    Toggle("Wireframe Overlay", isOn: $wireframe)
                }
                Section("Active Scene Layers") {
                    Picker("Connectome", selection: $bindableStore.selectedConnectivityGid) {
                        Text("None").tag("")
                        ForEach(store.connectivities, id: \.gid) { c in
                            Text(c.title.isEmpty ? String(c.gid.prefix(8)) : c.title).tag(c.gid)
                        }
                    }
                    Picker("Surface", selection: $bindableStore.selectedSurfaceGid) {
                        Text("None").tag("")
                        ForEach(store.surfaces, id: \.gid) { s in
                            Text(s.title.isEmpty ? String(s.gid.prefix(8)) : s.title).tag(s.gid)
                        }
                    }
                    Picker("Activity Overlay", selection: $bindableStore.selectedTimeSeriesGid) {
                        Text("Static Regions").tag("")
                        ForEach(store.timeSeriesList, id: \.gid) { ts in
                            Text(ts.title.isEmpty ? String(ts.gid.prefix(8)) : ts.title).tag(ts.gid)
                        }
                    }
                }
            }
            .navigationTitle("3D Scene Options")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button("Done") { dismiss() }
                }
            }
        }
        .presentationDetents([.medium, .large])
    }
}
