//
//  PhasePlaneSheet.swift
//  TVBStudioiOS
//

import SwiftUI

struct PhasePlaneSheet: View {
    @Environment(TVBStore.self) private var store
    @Environment(\.dismiss) private var dismiss

    let subnetIndex: Int

    @State private var xVar: Int32 = 0
    @State private var yVar: Int32 = 1
    @State private var xMin: Double = -3.0
    @State private var xMax: Double = 3.0
    @State private var yMin: Double = -3.0
    @State private var yMax: Double = 3.0
    @State private var couplingDrive: Double = 0.0
    @State private var field: TVBPhasePlaneField?
    @State private var orbitSeeds: [CGPoint] = []
    @State private var orbits: [[CGPoint]] = []

    private var subnet: MosaicSubnetworkSpec {
        store.mosaic.subnets[min(subnetIndex, max(0, store.mosaic.subnets.count - 1))]
    }

    private var modelMeta: TVBModelMetaInfo? {
        store.modelCatalog.first(where: { $0.name == subnet.model_name })
    }

    var body: some View {
        NavigationStack {
            VStack(spacing: 12) {
                phasePlaneCanvas
                    .frame(height: 310)
                    .background(Color(.secondarySystemBackground), in: RoundedRectangle(cornerRadius: 16))
                    .overlay(RoundedRectangle(cornerRadius: 16).stroke(Color(.separator), lineWidth: 0.5))
                    .padding(.horizontal)

                HStack(spacing: 16) {
                    Label("dx/dt = 0", systemImage: "line.diagonal")
                        .font(.caption.weight(.medium))
                        .foregroundStyle(.blue)
                    Label("dy/dt = 0", systemImage: "line.diagonal")
                        .font(.caption.weight(.medium))
                        .foregroundStyle(.orange)
                    Spacer()
                    Button("Clear Orbits") {
                        orbitSeeds.removeAll()
                        orbits.removeAll()
                        Haptics.light()
                    }
                    .font(.caption)
                    .disabled(orbitSeeds.isEmpty)
                }
                .padding(.horizontal, 20)

                Form {
                    if let meta = modelMeta, meta.svarNames.count >= 2 {
                        Section("Axes & Tonic Drive") {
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
                            VStack(alignment: .leading) {
                                HStack {
                                    Text("Coupling Drive")
                                    Spacer()
                                    Text(String(format: "%.2f", couplingDrive))
                                        .font(.caption.monospacedDigit()).foregroundStyle(.secondary)
                                }
                                Slider(value: $couplingDrive, in: -2.0...2.0, step: 0.05)
                            }
                        }

                        Section("Live Parameter Tuning") {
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
                                            recomputeField()
                                        }
                                    ), in: lo...hi)
                                }
                            }
                        }
                    }
                }
            }
            .navigationTitle("\(subnet.model_name) Phase Plane")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button("Done") { dismiss() }
                }
            }
            .onAppear {
                resetBoundsFromModel()
                if orbitSeeds.isEmpty {
                    orbitSeeds.append(CGPoint(x: xMin + 0.35 * (xMax - xMin), y: yMin + 0.65 * (yMax - yMin)))
                }
                recomputeField()
            }
            .onChange(of: xVar) { _, _ in resetBoundsFromModel(); recomputeField() }
            .onChange(of: yVar) { _, _ in resetBoundsFromModel(); recomputeField() }
            .onChange(of: couplingDrive) { _, _ in recomputeField() }
        }
    }

    private var phasePlaneCanvas: some View {
        GeometryReader { geo in
            Canvas { ctx, size in
                guard let f = field else { return }
                let G = Int(f.gridN)
                guard G >= 2, f.fx.count == G * G, f.fy.count == G * G else { return }

                let pad: CGFloat = 18
                let rect = CGRect(x: pad, y: pad, width: size.width - 2 * pad, height: size.height - 2 * pad)

                func toPt(_ x: Double, _ y: Double) -> CGPoint {
                    let nx = (x - f.xMin) / max(1e-6, f.xMax - f.xMin)
                    let ny = (y - f.yMin) / max(1e-6, f.yMax - f.yMin)
                    return CGPoint(x: rect.minX + nx * rect.width,
                                   y: rect.maxY - ny * rect.height)
                }

                // Subtle zero axes
                if f.xMin < 0 && f.xMax > 0 {
                    var p = Path()
                    p.move(to: toPt(0, f.yMin))
                    p.addLine(to: toPt(0, f.yMax))
                    ctx.stroke(p, with: .color(.secondary.opacity(0.25)), lineWidth: 1)
                }
                if f.yMin < 0 && f.yMax > 0 {
                    var p = Path()
                    p.move(to: toPt(f.xMin, 0))
                    p.addLine(to: toPt(f.xMax, 0))
                    ctx.stroke(p, with: .color(.secondary.opacity(0.25)), lineWidth: 1)
                }

                // Vector field arrows
                let dxStep = (f.xMax - f.xMin) / Double(G - 1)
                let dyStep = (f.yMax - f.yMin) / Double(G - 1)
                var quiver = Path()
                for j in stride(from: 0, to: G, by: 2) {
                    for i in stride(from: 0, to: G, by: 2) {
                        let idx = j * G + i
                        let ux = f.fx[idx].doubleValue
                        let uy = f.fy[idx].doubleValue
                        let mag = hypot(ux, uy)
                        if mag < 1e-8 || !mag.isFinite { continue }
                        let x0 = f.xMin + Double(i) * dxStep
                        let y0 = f.yMin + Double(j) * dyStep
                        let p0 = toPt(x0, y0)
                        let p1 = toPt(x0 + dxStep * 1.3 * (ux / mag), y0 + dyStep * 1.3 * (uy / mag))
                        quiver.move(to: p0)
                        quiver.addLine(to: p1)
                    }
                }
                ctx.stroke(quiver, with: .color(.secondary.opacity(0.45)), lineWidth: 1)

                // Marching-squares zero-contour nullclines
                drawZeroContour(ctx: ctx, values: f.fx, G: G, xMin: f.xMin, xMax: f.xMax,
                                yMin: f.yMin, yMax: f.yMax, toPt: toPt, color: .blue)
                drawZeroContour(ctx: ctx, values: f.fy, G: G, xMin: f.xMin, xMax: f.xMax,
                                yMin: f.yMin, yMax: f.yMax, toPt: toPt, color: .orange)

                // Seeded trajectories
                let orbitColors: [Color] = [.green, .purple, .pink, .teal, .red]
                for (oi, pts) in orbits.enumerated() where pts.count >= 2 {
                    var path = Path()
                    path.move(to: toPt(pts[0].x, pts[0].y))
                    for pt in pts.dropFirst() {
                        path.addLine(to: toPt(pt.x, pt.y))
                    }
                    let col = orbitColors[oi % orbitColors.count]
                    ctx.stroke(path, with: .color(col), lineWidth: 2)
                    let seed = toPt(pts[0].x, pts[0].y)
                    ctx.fill(Path(ellipseIn: CGRect(x: seed.x - 4, y: seed.y - 4, width: 8, height: 8)), with: .color(col))
                }
            }
            .contentShape(Rectangle())
            .gesture(
                DragGesture(minimumDistance: 0)
                    .onEnded { value in
                        let pad: CGFloat = 18
                        let w = max(1, geo.size.width - 2 * pad)
                        let h = max(1, geo.size.height - 2 * pad)
                        let nx = Double((value.location.x - pad) / w)
                        let ny = Double(1.0 - (value.location.y - pad) / h)
                        guard (0...1).contains(nx), (0...1).contains(ny) else { return }
                        let x0 = xMin + nx * (xMax - xMin)
                        let y0 = yMin + ny * (yMax - yMin)
                        seedOrbit(x0: x0, y0: y0)
                    }
            )
            .overlay(alignment: .bottomLeading) {
                Text("Tap anywhere to seed trajectory")
                    .font(.caption2)
                    .padding(.horizontal, 8)
                    .padding(.vertical, 4)
                    .background(.ultraThinMaterial, in: Capsule())
                    .padding(8)
            }
        }
    }

    private func drawZeroContour(ctx: GraphicsContext, values: [NSNumber], G: Int,
                                 xMin: Double, xMax: Double, yMin: Double, yMax: Double,
                                 toPt: (Double, Double) -> CGPoint, color: Color) {
        let dx = (xMax - xMin) / Double(G - 1)
        let dy = (yMax - yMin) / Double(G - 1)
        var path = Path()
        for j in 0..<(G - 1) {
            for i in 0..<(G - 1) {
                let v00 = values[j * G + i].doubleValue
                let v10 = values[j * G + i + 1].doubleValue
                let v11 = values[(j + 1) * G + i + 1].doubleValue
                let v01 = values[(j + 1) * G + i].doubleValue
                let x0 = xMin + Double(i) * dx
                let y0 = yMin + Double(j) * dy
                var cross: [CGPoint] = []
                if (v00 < 0) != (v10 < 0) {
                    let t = v00 / (v00 - v10)
                    cross.append(toPt(x0 + t * dx, y0))
                }
                if (v10 < 0) != (v11 < 0) {
                    let t = v10 / (v10 - v11)
                    cross.append(toPt(x0 + dx, y0 + t * dy))
                }
                if (v11 < 0) != (v01 < 0) {
                    let t = v11 / (v11 - v01)
                    cross.append(toPt(x0 + (1.0 - t) * dx, y0 + dy))
                }
                if (v01 < 0) != (v00 < 0) {
                    let t = v01 / (v01 - v00)
                    cross.append(toPt(x0, y0 + (1.0 - t) * dy))
                }
                if cross.count >= 2 {
                    path.move(to: cross[0])
                    path.addLine(to: cross[1])
                }
            }
        }
        ctx.stroke(path, with: .color(color), lineWidth: 2)
    }

    private func resetBoundsFromModel() {
        guard let meta = modelMeta else { return }
        let xi = Int(xVar), yi = Int(yVar)
        if xi < meta.svarLo.count && xi < meta.svarHi.count {
            let lo = meta.svarLo[xi].doubleValue
            let hi = meta.svarHi[xi].doubleValue
            xMin = lo
            xMax = hi > lo ? hi : lo + 4.0
        }
        if yi < meta.svarLo.count && yi < meta.svarHi.count {
            let lo = meta.svarLo[yi].doubleValue
            let hi = meta.svarHi[yi].doubleValue
            yMin = lo
            yMax = hi > lo ? hi : lo + 4.0
        }
    }

    private func nsParams() -> [String: NSNumber] {
        subnet.model_params.mapValues { NSNumber(value: $0) }
    }

    private func recomputeField() {
        field = store.bridge.computePhasePlane(
            forModel: subnet.model_name,
            params: nsParams(),
            xVar: xVar,
            yVar: yVar,
            xMin: xMin,
            xMax: xMax,
            yMin: yMin,
            yMax: yMax,
            gridN: 28,
            couplingDrive: couplingDrive
        )
        recomputeAllOrbits()
    }

    private func integrateOrbit(seed: CGPoint) -> [CGPoint] {
        let flat = store.bridge.integratePhasePlaneOrbit(
            forModel: subnet.model_name,
            params: nsParams(),
            xVar: xVar,
            yVar: yVar,
            x0: seed.x,
            y0: seed.y,
            dt: 0.1,
            steps: 600,
            couplingDrive: couplingDrive
        )
        var pts: [CGPoint] = []
        pts.reserveCapacity(flat.count / 2)
        for i in stride(from: 0, to: flat.count - 1, by: 2) {
            pts.append(CGPoint(x: flat[i].doubleValue, y: flat[i + 1].doubleValue))
        }
        return pts
    }

    private func recomputeAllOrbits() {
        orbits = orbitSeeds.compactMap { seed in
            let pts = integrateOrbit(seed: seed)
            return pts.count >= 2 ? pts : nil
        }
    }

    private func seedOrbit(x0: Double, y0: Double) {
        let seed = CGPoint(x: x0, y: y0)
        let pts = integrateOrbit(seed: seed)
        if pts.count >= 2 {
            orbitSeeds.append(seed)
            orbits.append(pts)
            if orbitSeeds.count > 6 {
                orbitSeeds.removeFirst()
                if !orbits.isEmpty { orbits.removeFirst() }
            }
            Haptics.light()
        }
    }
}
