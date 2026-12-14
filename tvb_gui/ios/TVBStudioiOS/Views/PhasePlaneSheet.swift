//
//  PhasePlaneSheet.swift
//  TVBStudioiOS
//
//  Thin SwiftUI projection over tvb::workbench (Phase Plane with exact Dual<double>
//  equilibria/nullclines/separatrices, AUTO-2000 1D Bifurcation + Limit Cycles, and
//  AUTO-2000 2D Codim-2 Map). Zero duplicated numerical math in Swift.
//

import SwiftUI

// MARK: - Decodable Plot2DScene IR (matches tvb::workbench::Plot2DScene JSON)

struct WBPlotPolyline: Decodable {
    let label: String
    let xs: [Double]
    let ys: [Double]
    let color_rgba: UInt32
    let dashed: Bool
    let width: Double
}

struct WBPlotMarker: Decodable, Identifiable {
    var id: String { "\(label)_\(x)_\(y)" }
    let label: String
    let detail: String
    let x: Double
    let y: Double
    let shape: String
    let color_rgba: UInt32
    let size: Double
    let tag: String
}

struct WBPlotArrow: Decodable {
    let x: Double
    let y: Double
    let dx: Double
    let dy: Double
}

struct WBPlotHeatmap: Decodable {
    let rows: Int
    let cols: Int
    let values: [Double]
    let vmin: Double
    let vmax: Double
    let diverging: Bool
}

struct WBPlot2DScene: Decodable {
    let id: String
    let title: String
    let x_label: String
    let y_label: String
    let x_min: Double
    let x_max: Double
    let y_min: Double
    let y_max: Double
    let has_heatmap: Bool?
    let heatmap: WBPlotHeatmap?
    let polylines: [WBPlotPolyline]
    let markers: [WBPlotMarker]
    let arrows: [WBPlotArrow]
}

struct WBToolResponse: Decodable {
    let ok: Bool
    let error: String
    let tool_id: String
    let summary: String
    let elapsed_ms: Double
    let scenes: [WBPlot2DScene]
}

// MARK: - Reusable Generic Plot2DScene Renderer for iOS

struct Plot2DSceneView: View {
    let scene: WBPlot2DScene
    var onTapCoordinate: ((Double, Double) -> Void)? = nil

    private static func colorFromRGBA(_ rgba: UInt32) -> Color {
        let r = Double((rgba >> 24) & 0xFF) / 255.0
        let g = Double((rgba >> 16) & 0xFF) / 255.0
        let b = Double((rgba >> 8) & 0xFF) / 255.0
        let a = Double(rgba & 0xFF) / 255.0
        return Color(red: r, green: g, blue: b, opacity: a)
    }

    var body: some View {
        GeometryReader { geo in
            let pad: CGFloat = 22
            let rect = CGRect(x: pad, y: pad,
                              width: max(1, geo.size.width - 2 * pad),
                              height: max(1, geo.size.height - 2 * pad))
            let xSpan = max(1e-9, scene.x_max - scene.x_min)
            let ySpan = max(1e-9, scene.y_max - scene.y_min)

            Canvas { ctx, _ in
                // 0. Optional Heatmap backdrop (FC, FCD, PSE, Coherence, Wavelet, Weights)
                if scene.has_heatmap == true, let hm = scene.heatmap,
                   hm.rows > 0, hm.cols > 0, hm.values.count >= hm.rows * hm.cols {
                    let span = max(1e-12, hm.vmax - hm.vmin)
                    let cw = rect.width / CGFloat(hm.cols)
                    let ch = rect.height / CGFloat(hm.rows)
                    for r in 0..<hm.rows {
                        for c in 0..<hm.cols {
                            let v = hm.values[r * hm.cols + c]
                            let t = v.isFinite ? max(0.0, min(1.0, (v - hm.vmin) / span)) : 0.0
                            let col: Color = hm.diverging
                                ? Color(red: t > 0.5 ? (t - 0.5) * 2.0 : 0.15,
                                        green: 0.25 + 0.5 * (1.0 - abs(t - 0.5) * 2.0),
                                        blue: t < 0.5 ? (0.5 - t) * 2.0 : 0.15)
                                : Color(red: 0.12 + 0.85 * t, green: 0.08 + 0.72 * sqrt(t), blue: 0.35 + 0.45 * (1.0 - t))
                            let cell = CGRect(x: rect.minX + CGFloat(c) * cw,
                                              y: rect.minY + CGFloat(r) * ch,
                                              width: cw + 0.5, height: ch + 0.5)
                            ctx.fill(Path(cell), with: .color(col))
                        }
                    }
                }

                func toPt(_ x: Double, _ y: Double) -> CGPoint {
                    let nx = (x - scene.x_min) / xSpan
                    let ny = (y - scene.y_min) / ySpan
                    return CGPoint(x: rect.minX + nx * rect.width,
                                   y: rect.maxY - ny * rect.height)
                }

                // Subtle zero axes
                if scene.x_min < 0 && scene.x_max > 0 {
                    var p = Path()
                    p.move(to: toPt(0, scene.y_min))
                    p.addLine(to: toPt(0, scene.y_max))
                    ctx.stroke(p, with: .color(.secondary.opacity(0.22)), lineWidth: 1)
                }
                if scene.y_min < 0 && scene.y_max > 0 {
                    var p = Path()
                    p.move(to: toPt(scene.x_min, 0))
                    p.addLine(to: toPt(scene.x_max, 0))
                    ctx.stroke(p, with: .color(.secondary.opacity(0.22)), lineWidth: 1)
                }

                // 1. Vector field arrows
                if !scene.arrows.isEmpty {
                    let sx = 0.032 * xSpan
                    let sy = 0.032 * ySpan
                    var q = Path()
                    for a in scene.arrows {
                        let p0 = toPt(a.x, a.y)
                        let p1 = toPt(a.x + a.dx * sx, a.y + a.dy * sy)
                        q.move(to: p0)
                        q.addLine(to: p1)
                    }
                    ctx.stroke(q, with: .color(.secondary.opacity(0.45)), lineWidth: 1)
                }

                // 2. Polylines (solid & dashed)
                for pl in scene.polylines where pl.xs.count >= 2 && pl.xs.count == pl.ys.count {
                    var path = Path()
                    path.move(to: toPt(pl.xs[0], pl.ys[0]))
                    for i in 1..<pl.xs.count {
                        path.addLine(to: toPt(pl.xs[i], pl.ys[i]))
                    }
                    let style = pl.dashed
                        ? StrokeStyle(lineWidth: CGFloat(pl.width), dash: [5, 4])
                        : StrokeStyle(lineWidth: CGFloat(pl.width))
                    ctx.stroke(path, with: .color(Self.colorFromRGBA(pl.color_rgba)), style: style)
                }

                // 3. Markers (equilibria & special bifurcation points)
                for m in scene.markers {
                    let pt = toPt(m.x, m.y)
                    let r = CGFloat(max(4.0, m.size * 0.75))
                    let col = Self.colorFromRGBA(m.color_rgba)
                    if m.shape == "circle_open" {
                        ctx.stroke(Path(ellipseIn: CGRect(x: pt.x - r, y: pt.y - r, width: 2 * r, height: 2 * r)),
                                   with: .color(col), lineWidth: 2)
                    } else if m.shape == "cross" {
                        var xp = Path()
                        xp.move(to: CGPoint(x: pt.x - r, y: pt.y - r))
                        xp.addLine(to: CGPoint(x: pt.x + r, y: pt.y + r))
                        xp.move(to: CGPoint(x: pt.x - r, y: pt.y + r))
                        xp.addLine(to: CGPoint(x: pt.x + r, y: pt.y - r))
                        ctx.stroke(xp, with: .color(col), lineWidth: 2.2)
                    } else if m.shape == "diamond" {
                        var dp = Path()
                        dp.move(to: CGPoint(x: pt.x, y: pt.y - r))
                        dp.addLine(to: CGPoint(x: pt.x + r, y: pt.y))
                        dp.addLine(to: CGPoint(x: pt.x, y: pt.y + r))
                        dp.addLine(to: CGPoint(x: pt.x - r, y: pt.y))
                        dp.closeSubpath()
                        ctx.fill(dp, with: .color(col))
                    } else {
                        ctx.fill(Path(ellipseIn: CGRect(x: pt.x - r, y: pt.y - r, width: 2 * r, height: 2 * r)),
                                 with: .color(col))
                    }
                    if !m.label.isEmpty {
                        ctx.draw(Text(m.label).font(.caption2.bold()).foregroundStyle(col),
                                 at: CGPoint(x: pt.x + r + 10, y: pt.y - 6))
                    }
                }
            }
            .contentShape(Rectangle())
            .onTapGesture { loc in
                guard let cb = onTapCoordinate else { return }
                let x = scene.x_min + Double((loc.x - rect.minX) / rect.width) * xSpan
                let y = scene.y_min + Double((rect.maxY - loc.y) / rect.height) * ySpan
                cb(x, y)
            }
            .overlay(alignment: .bottomLeading) {
                Text("\(scene.x_label): [\(String(format: "%.2g", scene.x_min)), \(String(format: "%.2g", scene.x_max))]")
                    .font(.caption2.monospacedDigit()).foregroundStyle(.secondary)
                    .padding(.leading, 8).padding(.bottom, 4)
            }
            .overlay(alignment: .topLeading) {
                Text("\(scene.y_label): [\(String(format: "%.2g", scene.y_min)), \(String(format: "%.2g", scene.y_max))]")
                    .font(.caption2.monospacedDigit()).foregroundStyle(.secondary)
                    .padding(.leading, 8).padding(.top, 4)
            }
        }
    }
}

// MARK: - 3-Mode Dynamics Explorer Sheet (Phase Plane | 1D Bifurcation | 2D Map)

struct PhasePlaneSheet: View {
    @Environment(TVBStore.self) private var store
    @Environment(\.dismiss) private var dismiss

    let subnetIndex: Int

    enum ExplorerMode: Int, CaseIterable, Identifiable {
        case phasePlane = 0
        case bif1D = 1
        case bif2D = 2
        var id: Int { rawValue }
        var title: String {
            switch self {
            case .phasePlane: return "Phase Plane"
            case .bif1D: return "1D Bifurcation"
            case .bif2D: return "2D Map"
            }
        }
    }

    @State private var mode: ExplorerMode = .phasePlane
    @State private var xVar: Int32 = 0
    @State private var yVar: Int32 = 1
    @State private var couplingDrive: Double = 0.0
    @State private var showSeparatrices: Bool = true
    @State private var continueLC: Bool = true
    @State private var param1Name: String = ""
    @State private var param2Name: String = ""
    @State private var orbitSeeds: [[Double]] = []
    @State private var response: WBToolResponse?
    @State private var isComputing: Bool = false

    private var subnet: MosaicSubnetworkSpec {
        store.mosaic.subnets[min(subnetIndex, max(0, store.mosaic.subnets.count - 1))]
    }

    private var modelMeta: TVBModelMetaInfo? {
        store.modelCatalog.first(where: { $0.name == subnet.model_name })
    }

    var body: some View {
        NavigationStack {
            VStack(spacing: 10) {
                Picker("Mode", selection: $mode) {
                    ForEach(ExplorerMode.allCases) { m in
                        Text(m.title).tag(m)
                    }
                }
                .pickerStyle(.segmented)
                .padding(.horizontal)

                Group {
                    if let scene = response?.scenes.first {
                        Plot2DSceneView(scene: scene) { x, y in
                            guard mode == .phasePlane else { return }
                            orbitSeeds.append([x, y])
                            if orbitSeeds.count > 8 { orbitSeeds.removeFirst() }
                            Haptics.light()
                            recompute()
                        }
                    } else if let err = response?.error, !err.isEmpty {
                        ContentUnavailableView("Computation Note", systemImage: "exclamationmark.triangle", description: Text(err))
                    } else {
                        ProgressView("Computing via tvb::workbench...")
                    }
                }
                .frame(height: 290)
                .background(Color(.secondarySystemBackground), in: RoundedRectangle(cornerRadius: 16))
                .overlay(RoundedRectangle(cornerRadius: 16).stroke(Color(.separator), lineWidth: 0.5))
                .padding(.horizontal)

                if let resp = response, resp.ok {
                    HStack {
                        Text(resp.summary)
                            .font(.caption.weight(.medium))
                            .foregroundStyle(.secondary)
                            .lineLimit(1)
                        Spacer()
                        Text(String(format: "%.0f ms", resp.elapsed_ms))
                            .font(.caption2.monospacedDigit())
                            .foregroundStyle(.tertiary)
                    }
                    .padding(.horizontal, 20)
                }

                // Tappable marker badges (equilibria / LP / HB / CP)
                if let markers = response?.scenes.first?.markers, !markers.isEmpty {
                    ScrollView(.horizontal, showsIndicators: false) {
                        HStack(spacing: 8) {
                            ForEach(markers) { m in
                                Text("\(m.label): \(m.detail)")
                                    .font(.caption2)
                                    .padding(.horizontal, 10)
                                    .padding(.vertical, 5)
                                    .background(Color(.tertiarySystemBackground), in: Capsule())
                            }
                        }
                        .padding(.horizontal)
                    }
                }

                Form {
                    if let meta = modelMeta {
                        if mode == .phasePlane && meta.svarNames.count >= 2 {
                            Section("Phase Plane") {
                                HStack {
                                    Picker("X", selection: $xVar) {
                                        ForEach(0..<meta.svarNames.count, id: \.self) { i in
                                            Text(meta.svarNames[i]).tag(Int32(i))
                                        }
                                    }
                                    Picker("Y", selection: $yVar) {
                                        ForEach(0..<meta.svarNames.count, id: \.self) { i in
                                            Text(meta.svarNames[i]).tag(Int32(i))
                                        }
                                    }
                                }
                                Toggle("Saddle Separatrices", isOn: $showSeparatrices)
                                VStack(alignment: .leading) {
                                    HStack {
                                        Text("Coupling Drive")
                                        Spacer()
                                        Text(String(format: "%.2f", couplingDrive))
                                            .font(.caption.monospacedDigit()).foregroundStyle(.secondary)
                                    }
                                    Slider(value: $couplingDrive, in: -2.0...2.0, step: 0.05)
                                }
                                if !orbitSeeds.isEmpty {
                                    Button("Clear Orbits (\(orbitSeeds.count))") {
                                        orbitSeeds.removeAll()
                                        recompute()
                                    }
                                }
                            }
                        } else if mode == .bif1D {
                            Section("AUTO-2000 1D Continuation") {
                                Picker("Parameter", selection: $param1Name) {
                                    ForEach(meta.params, id: \.name) { p in
                                        Text(p.name).tag(p.name)
                                    }
                                }
                                Toggle("Continue Hopf Limit Cycles", isOn: $continueLC)
                                Button("Run 1D Continuation") { recompute() }
                            }
                        } else if mode == .bif2D {
                            Section("AUTO-2000 2D Codim-2 Map") {
                                Picker("X Parameter", selection: $param1Name) {
                                    ForEach(meta.params, id: \.name) { p in
                                        Text(p.name).tag(p.name)
                                    }
                                }
                                Picker("Y Parameter", selection: $param2Name) {
                                    ForEach(meta.params, id: \.name) { p in
                                        Text(p.name).tag(p.name)
                                    }
                                }
                                Button("Trace Fold / Hopf Curves") { recompute() }
                            }
                        }

                        Section("Live Parameters") {
                            ForEach(Array(meta.params.prefix(5)), id: \.name) { p in
                                let lo = min(p.lo, p.hi)
                                let hi = max(p.lo + 1e-4, p.hi)
                                let cur = store.mosaic.subnets[subnetIndex].model_params[p.name] ?? p.defaultVal
                                VStack(alignment: .leading, spacing: 2) {
                                    HStack {
                                        Text(p.name).font(.subheadline.weight(.medium))
                                        Spacer()
                                        Text(String(format: "%.3g", cur))
                                            .font(.caption.monospacedDigit()).foregroundStyle(.secondary)
                                    }
                                    Slider(value: Binding(
                                        get: { max(lo, min(hi, cur)) },
                                        set: {
                                            store.mosaic.subnets[subnetIndex].model_params[p.name] = $0
                                            if mode == .phasePlane { recompute() }
                                        }
                                    ), in: lo...hi)
                                }
                            }
                        }
                    }
                }
            }
            .navigationTitle("\(subnet.model_name) Dynamics")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button("Done") { dismiss() }
                }
            }
            .onAppear {
                initParamNames()
                recompute()
            }
            .onChange(of: mode) { _, _ in recompute() }
            .onChange(of: xVar) { _, _ in recompute() }
            .onChange(of: yVar) { _, _ in recompute() }
            .onChange(of: showSeparatrices) { _, _ in recompute() }
            .onChange(of: couplingDrive) { _, _ in recompute() }
        }
    }

    private func initParamNames() {
        guard let meta = modelMeta else { return }
        if param1Name.isEmpty, let first = meta.params.first {
            param1Name = first.name
        }
        if param2Name.isEmpty, meta.params.count > 1 {
            param2Name = meta.params[1].name
        }
    }

    private func recompute() {
        let modelName = subnet.model_name
        var paramsDict: [String: Any] = [:]
        for (k, v) in subnet.model_params { paramsDict[k] = v }

        let toolId: String
        var req: [String: Any] = ["model": modelName, "params": paramsDict]

        switch mode {
        case .phasePlane:
            toolId = "dyn.phase_plane_2d"
            req["x_var"] = Int(xVar)
            req["y_var"] = Int(yVar)
            req["coupling"] = [couplingDrive]
            req["show_separatrices"] = showSeparatrices
            req["orbit_seeds"] = orbitSeeds
        case .bif1D:
            toolId = "dyn.continue_1d"
            let p1 = param1Name.isEmpty ? (modelMeta?.params.first?.name ?? "a") : param1Name
            req["param_name"] = p1
            if let metaP = modelMeta?.params.first(where: { $0.name == p1 }) {
                req["p_min"] = metaP.lo
                req["p_max"] = metaP.hi
            }
            req["state_var"] = Int(xVar)
            req["continue_lc"] = continueLC
        case .bif2D:
            toolId = "dyn.continue_codim2"
            let p1 = param1Name.isEmpty ? (modelMeta?.params.first?.name ?? "a") : param1Name
            let p2 = param2Name.isEmpty ? (modelMeta?.params.dropFirst().first?.name ?? "b") : param2Name
            req["param1"] = p1
            req["param2"] = p2
            if let mp1 = modelMeta?.params.first(where: { $0.name == p1 }) {
                req["p1_min"] = mp1.lo
                req["p1_max"] = mp1.hi
            }
            if let mp2 = modelMeta?.params.first(where: { $0.name == p2 }) {
                req["p2_min"] = mp2.lo
                req["p2_max"] = mp2.hi
            }
        }

        guard let data = try? JSONSerialization.data(withJSONObject: req),
              let reqStr = String(data: data, encoding: .utf8) else { return }

        let bridge = store.bridge
        isComputing = true
        DispatchQueue.global(qos: .userInitiated).async {
            let outStr = bridge.invokeWorkbenchTool(toolId, paramsJSON: reqStr)
            let decoded = try? JSONDecoder().decode(WBToolResponse.self, from: Data(outStr.utf8))
            DispatchQueue.main.async {
                self.response = decoded
                self.isComputing = false
            }
        }
    }
}
