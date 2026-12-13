//
//  ExploreTabView.swift
//  TVBStudioiOS
//

import Charts
import SwiftUI

struct ExploreTabView: View {
    @Environment(TVBStore.self) private var store

    @State private var mode: Int = 0 // 0 = Sweep (PSE), 1 = Inference (SBI)

    // PSE State
    @State private var axes: [SweepAxisDraft] = []
    @State private var selectedMetricIdx: Int = 0
    @State private var psePayload: TVBPsePayload?
    @State private var tappedPseCell: (row: Int, col: Int, val: Double)?

    // SBI State
    @State private var sbiStage: Int = 0 // 0=Bank, 1=Train, 2=Calibrate, 3=Infer
    @State private var priors: [PriorDimDraft] = []
    @State private var selectedFeatures: Set<String> = ["mean", "std", "rms", "dominant_freq"]
    @State private var mcSims: Int = 64
    private let availableFeatures = ["mean", "std", "rms", "dominant_freq", "spectral_entropy", "fc_mean", "fc_std"]
    @State private var mcBurnIn: Double = 100.0
    @State private var estimatorKind: String = "NSF"
    @State private var trainEpochs: Int = 60
    @State private var trainHidden: Int = 48
    @State private var calCount: Int = 24
    @State private var inferSamples: Int = 400
    @State private var calPayload: TVBCalibrationPayload?
    @State private var postPayload: TVBPosteriorResultPayload?

    private var totalGridPoints: Int {
        axes.reduce(1) { $0 * max(1, $1.steps) }
    }

    var body: some View {
        NavigationStack {
            VStack(spacing: 0) {
                Picker("Mode", selection: $mode) {
                    Text("Sweep (PSE)").tag(0)
                    Text("Inference (SBI)").tag(1)
                }
                .pickerStyle(.segmented)
                .padding(.horizontal)
                .padding(.vertical, 8)

                if mode == 0 {
                    pseView
                } else {
                    sbiView
                }
            }
            .navigationTitle("Explore & Infer")
            .navigationBarTitleDisplayMode(.inline)
            .onAppear {
                mode = store.exploreMode
                seedDefaultAxesAndPriorsIfEmpty()
                reloadResults()
            }
            .onChange(of: store.selectedPseGid) { _, _ in reloadResults() }
            .onChange(of: store.selectedCalibrationGid) { _, _ in reloadResults() }
            .onChange(of: store.selectedPosteriorResultGid) { _, _ in reloadResults() }
            .onChange(of: store.sweepTargets.count) { _, _ in seedDefaultAxesAndPriorsIfEmpty() }
        }
    }

    // MARK: - PSE Sweep View

    private var pseView: some View {
        Form {
            if store.connectivities.isEmpty {
                Section {
                    Text("Create the Offline Demo Kit or load a Connectome in the Data tab to run parameter sweeps.")
                        .foregroundStyle(.secondary)
                }
            } else {
                Section {
                    ForEach($axes) { $ax in
                        VStack(alignment: .leading, spacing: 6) {
                            HStack {
                                Picker("Param", selection: $ax.key) {
                                    ForEach(store.sweepTargets, id: \.key) { t in
                                        Text(t.key).tag(t.key)
                                    }
                                }
                                .labelsHidden()
                                Spacer()
                                Stepper("\(ax.steps) pts", value: $ax.steps, in: 2...16)
                                    .fixedSize()
                            }
                            HStack(spacing: 12) {
                                VStack(alignment: .leading) {
                                    Text("Min: \(String(format: "%.3g", ax.lo))").font(.caption2).foregroundStyle(.secondary)
                                    Slider(value: $ax.lo, in: rangeFor(ax.key))
                                }
                                VStack(alignment: .leading) {
                                    Text("Max: \(String(format: "%.3g", ax.hi))").font(.caption2).foregroundStyle(.secondary)
                                    Slider(value: $ax.hi, in: rangeFor(ax.key))
                                }
                            }
                        }
                        .padding(.vertical, 2)
                    }
                    .onDelete { idx in
                        axes.remove(atOffsets: idx)
                    }

                    if axes.count < 2, let next = nextUnusedTarget() {
                        Button {
                            axes.append(SweepAxisDraft(key: next.key,
                                                       lo: next.lo,
                                                       hi: max(next.lo + 0.05, next.hi),
                                                       steps: 4))
                            Haptics.light()
                        } label: {
                            Label("Add 2nd Sweep Axis", systemImage: "plus.circle")
                        }
                    }

                    HStack(spacing: 8) {
                        Text("Grid:").font(.caption).foregroundStyle(.secondary)
                        ForEach([4, 6, 8], id: \.self) { n in
                            Button(axes.count == 2 ? "\(n)×\(n)" : "\(n)") {
                                for i in axes.indices { axes[i].steps = n }
                                Haptics.selection()
                            }
                            .buttonStyle(.bordered)
                            .controlSize(.mini)
                        }
                        Spacer()
                        Text("\(totalGridPoints) runs")
                            .font(.caption.monospacedDigit().weight(.semibold))
                            .foregroundStyle(.secondary)
                    }

                    if store.isMemoryTight || store.thermalState == .serious || store.thermalState == .critical {
                        Label("Device guard active: \(store.availableMemoryMB) MB free • threads throttled to \(store.recommendedMaxThreads == 0 ? "Auto" : "\(store.recommendedMaxThreads)")",
                              systemImage: "exclamationmark.triangle.fill")
                            .font(.caption)
                            .foregroundStyle(.orange)
                    }

                    Button {
                        store.launchParameterSweep(axes: axes)
                    } label: {
                        HStack(spacing: 6) {
                            Image(systemName: "play.fill")
                            Text("Queue Parameter Sweep (\(totalGridPoints) pts)").fontWeight(.semibold)
                        }
                        .foregroundStyle(.white)
                        .frame(maxWidth: .infinity)
                    }
                    .buttonStyle(.borderedProminent)
                    .disabled(axes.isEmpty)
                } header: {
                    Text("Sweep Axes")
                }

                if !store.pseList.isEmpty {
                    pseResultSection
                }
            }
        }
    }

    private var pseResultSection: some View {
        @Bindable var bindableStore = store
        return Section("PSE Result Heatmap") {
            Picker("Result", selection: $bindableStore.selectedPseGid) {
                ForEach(store.pseList, id: \.gid) { item in
                    Text(item.title.isEmpty ? String(item.gid.prefix(8)) : item.title).tag(item.gid)
                }
            }

            if let pse = psePayload, !pse.metricNames.isEmpty {
                Picker("Metric", selection: $selectedMetricIdx) {
                    ForEach(0..<pse.metricNames.count, id: \.self) { i in
                        let raw = pse.metricNames[i]
                        Text(raw == "average_power" ? "power" : raw).tag(i)
                    }
                }
                .pickerStyle(.segmented)

                pseHeatmapView(pse: pse)
                    .frame(height: 230)

                if let cell = tappedPseCell {
                    HStack {
                        Text("Cell (\(cell.row), \(cell.col))")
                            .font(.caption.weight(.semibold))
                        Spacer()
                        Text(String(format: "%@ = %.4g",
                                    pse.metricNames[min(selectedMetricIdx, pse.metricNames.count - 1)],
                                    cell.val))
                            .font(.caption.monospacedDigit())
                            .foregroundStyle(.secondary)
                    }
                }
            }
        }
    }

    private func pseHeatmapView(pse: TVBPsePayload) -> some View {
        let nMetrics = max(1, pse.metricNames.count)
        let mIdx = min(selectedMetricIdx, nMetrics - 1)
        let rows = max(1, pse.axisValues.first?.count ?? 1)
        let cols = (pse.axisValues.count >= 2) ? max(1, pse.axisValues[1].count) : 1

        var vals: [Double] = []
        vals.reserveCapacity(rows * cols)
        for p in 0..<Int(pse.nPoints) {
            let idx = p * nMetrics + mIdx
            vals.append(idx < pse.metricValues.count ? pse.metricValues[idx].doubleValue : 0.0)
        }
        let mn = vals.min() ?? 0.0
        let mx = max(mn + 1e-6, vals.max() ?? 1.0)

        return GeometryReader { geo in
            Canvas { ctx, size in
                let cellW = size.width / CGFloat(cols)
                let cellH = size.height / CGFloat(rows)
                for r in 0..<rows {
                    for c in 0..<cols {
                        let p = r * cols + c
                        guard p < vals.count else { continue }
                        let norm = (vals[p] - mn) / (mx - mn)
                        let rect = CGRect(x: CGFloat(c) * cellW + 1,
                                          y: CGFloat(rows - 1 - r) * cellH + 1,
                                          width: max(1, cellW - 2),
                                          height: max(1, cellH - 2))
                        ctx.fill(Path(roundedRect: rect, cornerRadius: 4),
                                 with: .color(Formatters.colormapRGB(norm)))
                    }
                }
            }
            .contentShape(Rectangle())
            .gesture(
                DragGesture(minimumDistance: 0)
                    .onEnded { v in
                        let c = min(cols - 1, max(0, Int(v.location.x / max(1, geo.size.width) * CGFloat(cols))))
                        let rInv = min(rows - 1, max(0, Int(v.location.y / max(1, geo.size.height) * CGFloat(rows))))
                        let r = rows - 1 - rInv
                        let p = r * cols + c
                        if p < vals.count {
                            tappedPseCell = (r, c, vals[p])
                            Haptics.selection()
                        }
                    }
            )
        }
    }

    // MARK: - SBI / CDE 4-Stage Pipeline View

    private var sbiView: some View {
        @Bindable var bindableStore = store
        return Form {
            Section {
                Picker("Pipeline Stage", selection: $sbiStage) {
                    Text("1. Bank").tag(0)
                    Text("2. Train").tag(1)
                    Text("3. Calibrate").tag(2)
                    Text("4. Infer").tag(3)
                }
                .pickerStyle(.segmented)
            }

            if sbiStage == 0 {
                Section("Prior Parameters") {
                    ForEach($priors) { $pr in
                        let bounds = rangeFor(pr.key)
                        VStack(alignment: .leading, spacing: 6) {
                            HStack {
                                Picker("Param", selection: $pr.key) {
                                    ForEach(store.sweepTargets, id: \.key) { t in
                                        Text(t.key).tag(t.key)
                                    }
                                }
                                .labelsHidden()
                                Spacer()
                                Picker("Dist", selection: $pr.kind) {
                                    Text("Uniform").tag("uniform")
                                    Text("Normal").tag("normal")
                                    Text("TruncNorm").tag("truncated_normal")
                                }
                                .labelsHidden()
                            }
                            HStack(spacing: 12) {
                                VStack(alignment: .leading) {
                                    Text("Lo: \(String(format: "%.3g", pr.lo))")
                                        .font(.caption2.monospacedDigit()).foregroundStyle(.secondary)
                                    Slider(value: $pr.lo, in: bounds)
                                }
                                VStack(alignment: .leading) {
                                    Text("Hi: \(String(format: "%.3g", pr.hi))")
                                        .font(.caption2.monospacedDigit()).foregroundStyle(.secondary)
                                    Slider(value: $pr.hi, in: bounds)
                                }
                            }
                        }
                        .padding(.vertical, 2)
                    }
                    .onDelete { priors.remove(atOffsets: $0) }

                    if priors.count < 4, let next = nextUnusedPriorTarget() {
                        Button {
                            priors.append(PriorDimDraft(key: next.key, lo: next.lo, hi: max(next.lo + 0.05, next.hi)))
                        } label: {
                            Label("Add Prior Parameter", systemImage: "plus.circle")
                        }
                    }

                    VStack(alignment: .leading, spacing: 6) {
                        Text("Summary Features (\(selectedFeatures.count) selected)")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                        ScrollView(.horizontal, showsIndicators: false) {
                            HStack(spacing: 6) {
                                ForEach(availableFeatures, id: \.self) { feat in
                                    let on = selectedFeatures.contains(feat)
                                    Button(feat) {
                                        if on && selectedFeatures.count > 1 {
                                            selectedFeatures.remove(feat)
                                        } else {
                                            selectedFeatures.insert(feat)
                                        }
                                        Haptics.selection()
                                    }
                                    .buttonStyle(.bordered)
                                    .tint(on ? .accentColor : .secondary)
                                    .controlSize(.mini)
                                }
                            }
                        }
                    }

                    Stepper("Simulations: \(mcSims)", value: $mcSims, in: 32...1024, step: 32)
                    Stepper("Burn-in: \(Int(mcBurnIn)) ms", value: $mcBurnIn, in: 0...500, step: 50)

                    Button {
                        let ordered = availableFeatures.filter { selectedFeatures.contains($0) }
                        store.launchMonteCarloBank(priors: priors, nSims: mcSims, burnInMs: mcBurnIn,
                                                   features: ordered.isEmpty ? ["mean", "std", "rms"] : ordered)
                    } label: {
                        HStack(spacing: 6) {
                            Image(systemName: "play.fill")
                            Text("Queue MC Simulation Bank").fontWeight(.semibold)
                        }
                        .foregroundStyle(.white)
                        .frame(maxWidth: .infinity)
                    }
                    .buttonStyle(.borderedProminent)
                    .disabled(priors.isEmpty || store.connectivities.isEmpty)
                }
            } else if sbiStage == 1 {
                Section("Neural Density Estimator") {
                    Picker("Simulation Bank", selection: $bindableStore.selectedBankGid) {
                        ForEach(store.bankList, id: \.gid) { b in
                            Text(b.title.isEmpty ? String(b.gid.prefix(8)) : b.title).tag(b.gid)
                        }
                    }
                    Picker("Architecture", selection: $estimatorKind) {
                        Text("NSF (Spline Flow)").tag("NSF")
                        Text("MAF").tag("MAF")
                        Text("MDN (Fast)").tag("MDN")
                    }
                    Stepper("Epochs: \(trainEpochs)", value: $trainEpochs, in: 20...300, step: 20)
                    Stepper("Hidden Width: \(trainHidden)", value: $trainHidden, in: 16...128, step: 16)

                    Button {
                        store.launchCdeTraining(estimator: estimatorKind, epochs: trainEpochs, hiddenDim: trainHidden)
                    } label: {
                        HStack(spacing: 6) {
                            Image(systemName: "brain")
                            Text("Queue CDE Training").fontWeight(.semibold)
                        }
                        .foregroundStyle(.white)
                        .frame(maxWidth: .infinity)
                    }
                    .buttonStyle(.borderedProminent)
                    .disabled(store.selectedBankGid.isEmpty)
                }
            } else if sbiStage == 2 {
                Section("SBC & HPD Calibration") {
                    Picker("Posterior", selection: $bindableStore.selectedPosteriorGid) {
                        ForEach(store.posteriorList, id: \.gid) { p in
                            Text(p.title.isEmpty ? String(p.gid.prefix(8)) : p.title).tag(p.gid)
                        }
                    }
                    Picker("Held-out Bank", selection: $bindableStore.selectedBankGid) {
                        ForEach(store.bankList, id: \.gid) { b in
                            Text(b.title.isEmpty ? String(b.gid.prefix(8)) : b.title).tag(b.gid)
                        }
                    }
                    Stepper("Calibration Trials: \(calCount)", value: $calCount, in: 8...128, step: 8)
                    Button {
                        store.launchCalibration(nCal: calCount, nPostSamples: 200)
                    } label: {
                        HStack(spacing: 6) {
                            Image(systemName: "checkmark.seal")
                            Text("Queue SBC Calibration").fontWeight(.semibold)
                        }
                        .foregroundStyle(.white)
                        .frame(maxWidth: .infinity)
                    }
                    .buttonStyle(.borderedProminent)
                    .disabled(store.selectedPosteriorGid.isEmpty || store.selectedBankGid.isEmpty)
                }

                if let cal = calPayload {
                    Section("Calibration Report") {
                        LabeledContent("Min KS p-value", value: String(format: "%.3f", cal.minKsPValue))
                        if cal.coverageLevels.count == cal.hpdCoverage.count && !cal.coverageLevels.isEmpty {
                            Chart {
                                ForEach(0..<cal.coverageLevels.count, id: \.self) { i in
                                    LineMark(
                                        x: .value("Nominal", cal.coverageLevels[i].doubleValue),
                                        y: .value("Empirical HPD", cal.hpdCoverage[i].doubleValue)
                                    )
                                    .foregroundStyle(.blue)
                                    PointMark(
                                        x: .value("Nominal", cal.coverageLevels[i].doubleValue),
                                        y: .value("Empirical HPD", cal.hpdCoverage[i].doubleValue)
                                    )
                                    .foregroundStyle(.blue)
                                }
                            }
                            .chartXScale(domain: 0...1)
                            .chartYScale(domain: 0...1)
                            .frame(height: 160)
                        }
                    }
                }
            } else {
                Section("Amortized Posterior Inference") {
                    Picker("Posterior", selection: $bindableStore.selectedPosteriorGid) {
                        ForEach(store.posteriorList, id: \.gid) { p in
                            Text(p.title.isEmpty ? String(p.gid.prefix(8)) : p.title).tag(p.gid)
                        }
                    }
                    Picker("Observation TimeSeries", selection: $bindableStore.selectedTimeSeriesGid) {
                        Text("Use Bank Sample").tag("")
                        ForEach(store.timeSeriesList, id: \.gid) { ts in
                            Text(ts.title.isEmpty ? String(ts.gid.prefix(8)) : ts.title).tag(ts.gid)
                        }
                    }
                    Stepper("Posterior Samples: \(inferSamples)", value: $inferSamples, in: 100...2000, step: 100)
                    Button {
                        store.launchInference(nSamples: inferSamples)
                    } label: {
                        HStack(spacing: 6) {
                            Image(systemName: "sparkles")
                            Text("Run Posterior Inference").fontWeight(.semibold)
                        }
                        .foregroundStyle(.white)
                        .frame(maxWidth: .infinity)
                    }
                    .buttonStyle(.borderedProminent)
                    .disabled(store.selectedPosteriorGid.isEmpty)
                }

                if let post = postPayload {
                    Section("Posterior Summary (\(post.nSamples) samples)") {
                        ForEach(0..<Int(post.paramDim), id: \.self) { d in
                            let name = d < post.paramNames.count ? post.paramNames[d] : "θ\(d)"
                            let mean = d < post.posteriorMean.count ? post.posteriorMean[d].doubleValue : 0
                            let sd = d < post.posteriorStd.count ? post.posteriorStd[d].doubleValue : 0
                            let q05 = d < post.q05.count ? post.q05[d].doubleValue : 0
                            let q95 = d < post.q95.count ? post.q95[d].doubleValue : 0
                            VStack(alignment: .leading, spacing: 2) {
                                HStack {
                                    Text(name).font(.subheadline.weight(.semibold))
                                    Spacer()
                                    Text(String(format: "%.3g ± %.2g", mean, sd))
                                        .font(.subheadline.monospacedDigit())
                                }
                                Text(String(format: "90%% CI: [%.3g, %.3g]", q05, q95))
                                    .font(.caption.monospacedDigit())
                                    .foregroundStyle(.secondary)
                            }
                        }

                        if !post.activeEigenvalues.isEmpty {
                            Chart {
                                ForEach(0..<post.activeEigenvalues.count, id: \.self) { i in
                                    BarMark(
                                        x: .value("Mode", "λ\(i + 1)"),
                                        y: .value("Eigenvalue", post.activeEigenvalues[i].doubleValue)
                                    )
                                    .foregroundStyle(.purple.gradient)
                                }
                            }
                            .frame(height: 130)
                        }
                    }
                }
            }
        }
    }

    // MARK: - Helpers

    private func rangeFor(_ key: String) -> ClosedRange<Double> {
        if let t = store.sweepTargets.first(where: { $0.key == key }) {
            let lo = min(t.lo, t.hi)
            let hi = max(lo + 0.05, t.hi)
            return lo...hi
        }
        return -5.0...5.0
    }

    private func nextUnusedTarget() -> TVBSweepTargetItem? {
        store.sweepTargets.first(where: { t in !axes.contains(where: { $0.key == t.key }) })
    }

    private func nextUnusedPriorTarget() -> TVBSweepTargetItem? {
        store.sweepTargets.first(where: { t in !priors.contains(where: { $0.key == t.key }) })
    }

    private func seedDefaultAxesAndPriorsIfEmpty() {
        guard !store.sweepTargets.isEmpty else { return }
        if axes.isEmpty {
            for t in store.sweepTargets.prefix(2) {
                axes.append(SweepAxisDraft(key: t.key, lo: t.lo, hi: max(t.lo + 0.05, t.hi), steps: 4))
            }
        }
        if priors.isEmpty {
            for t in store.sweepTargets.prefix(2) {
                priors.append(PriorDimDraft(key: t.key, lo: t.lo, hi: max(t.lo + 0.05, t.hi)))
            }
        }
    }

    private func reloadResults() {
        if !store.selectedPseGid.isEmpty {
            psePayload = store.bridge.loadPseSweep(forGid: store.selectedPseGid)
        } else {
            psePayload = nil
        }
        if !store.selectedCalibrationGid.isEmpty {
            calPayload = store.bridge.loadCalibrationReport(forGid: store.selectedCalibrationGid)
        } else {
            calPayload = nil
        }
        if !store.selectedPosteriorResultGid.isEmpty {
            postPayload = store.bridge.loadPosteriorResult(forGid: store.selectedPosteriorResultGid)
        } else {
            postPayload = nil
        }
    }
}
