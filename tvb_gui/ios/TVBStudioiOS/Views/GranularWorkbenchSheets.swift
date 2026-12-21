//
//  GranularWorkbenchSheets.swift
//  TVBStudioiOS
//
//  Touch-first native SwiftUI sheets & components for the Granular Workbench UX:
//  - NodeAssignerSheet (`mosaic.add_subnetwork`)
//  - ModelParamEditorSheet (`model.configure`, `dyn.*`, `mosaic.add_subnetwork`)
//  - ParamSpacePickerSheet (`param.space`)
//  - ProjectLibrarySheet (cross-session Project Data Library)
//  - MosaicPipelineBannerView (live accumulated Mosaic summary + warnings)
//

import SwiftUI

// MARK: - 1. Node Assigner Sheet (`mosaic.add_subnetwork`)

struct NodeAssignerSheet: View {
    @Environment(TVBStore.self) private var store
    @Environment(\.dismiss) private var dismiss

    let cellId: String

    @State private var regions: [ConnectivityRegionItem] = []
    @State private var query: String = ""

    private var filteredIndices: [Int] {
        let q = query.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if q.isEmpty { return Array(regions.indices) }
        return regions.indices.filter { i in
            let r = regions[i]
            let hemiWords = r.hemi == "L" ? "left lh" : (r.hemi == "R" ? "right rh" : "")
            let cortWords = r.cortical ? "cortical cort" : "subcortical subc"
            let ownerWords = r.owner.isEmpty ? "free unassigned" : r.owner
            let hay = "\(r.idx) \(r.label) \(hemiWords) \(cortWords) \(ownerWords)".lowercased()
            return hay.contains(q)
        }
    }

    private var cell: SessionCellModel? {
        store.sessionSnapshot.cell(id: cellId)
    }

    private var selectedCount: Int {
        regions.filter(\.selected).count
    }

    var body: some View {
        NavigationStack {
            Group {
                if cell == nil {
                    ContentUnavailableView("Cell Removed", systemImage: "trash")
                } else if regions.isEmpty {
                    ContentUnavailableView(
                        "No Connectivity Bound",
                        systemImage: "brain",
                        description: Text("Load TVB 76, import a connectome file, or add a Synthetic Connectivity cell first.")
                    )
                } else {
                    VStack(spacing: 0) {
                        presetPillsBar
                        Divider()
                        List {
                            ForEach(filteredIndices, id: \.self) { idx in
                                regionRow(idx: idx)
                            }
                        }
                        .listStyle(.plain)
                    }
                }
            }
            .navigationTitle("Assign Nodes (\(selectedCount)/\(regions.count))")
            .navigationBarTitleDisplayMode(.inline)
            .searchable(text: $query, placement: .navigationBarDrawer(displayMode: .always),
                        prompt: "Filter by name, index, L/R, cort/subc, free...")
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("Cancel") { dismiss() }
                }
                ToolbarItem(placement: .confirmationAction) {
                    Button("Apply") {
                        applySelection()
                    }
                    .fontWeight(.semibold)
                    .disabled(cell == nil || selectedCount == 0)
                }
            }
            .onAppear {
                if cell != nil {
                    regions = store.connectivityRegions(forCell: cellId)
                }
            }
        }
    }

    private var presetPillsBar: some View {
        ScrollView(.horizontal, showsIndicators: false) {
            HStack(spacing: 8) {
                presetPill("All", tint: .blue) {
                    for i in regions.indices { regions[i].selected = true }
                }
                presetPill("None", tint: .secondary) {
                    for i in regions.indices { regions[i].selected = false }
                }
                presetPill("Free", tint: .green) {
                    for i in regions.indices { regions[i].selected = regions[i].owner.isEmpty }
                }
                presetPill("Left", tint: .indigo) {
                    for i in regions.indices { regions[i].selected = (regions[i].hemi == "L") }
                }
                presetPill("Right", tint: .purple) {
                    for i in regions.indices { regions[i].selected = (regions[i].hemi == "R") }
                }
                presetPill("Cortical", tint: .teal) {
                    for i in regions.indices { regions[i].selected = regions[i].cortical }
                }
                presetPill("Subcortical", tint: .orange) {
                    for i in regions.indices { regions[i].selected = !regions[i].cortical }
                }
                if !query.trimmingCharacters(in: .whitespaces).isEmpty {
                    presetPill("+Shown (\(filteredIndices.count))", tint: .mint) {
                        for idx in filteredIndices { regions[idx].selected = true }
                    }
                }
            }
            .padding(.horizontal, 14)
            .padding(.vertical, 10)
        }
        .background(Color(.secondarySystemGroupedBackground))
    }

    private func presetPill(_ title: String, tint: Color, action: @escaping () -> Void) -> some View {
        Button {
            Haptics.selection()
            action()
        } label: {
            Text(title)
                .font(.caption.weight(.semibold))
                .padding(.horizontal, 11)
                .padding(.vertical, 6)
                .background(tint.opacity(0.14), in: Capsule())
                .foregroundStyle(tint)
        }
        .buttonStyle(.plain)
    }

    private func regionRow(idx: Int) -> some View {
        let r = regions[idx]
        return Button {
            Haptics.selection()
            regions[idx].selected.toggle()
        } label: {
            HStack(spacing: 10) {
                Image(systemName: r.selected ? "checkmark.circle.fill" : "circle")
                    .font(.title3)
                    .foregroundStyle(r.selected ? Color.accentColor : Color.secondary.opacity(0.5))

                Text(String(format: "%02d", r.idx))
                    .font(.caption.weight(.bold).monospacedDigit())
                    .foregroundStyle(.secondary)
                    .frame(width: 26, alignment: .leading)

                VStack(alignment: .leading, spacing: 3) {
                    Text(r.label)
                        .font(.subheadline.weight(.medium))
                        .foregroundStyle(.primary)
                        .lineLimit(1)

                    HStack(spacing: 6) {
                        let hemiText = r.hemi.isEmpty ? "?" : r.hemi
                        let cortText = r.cortical ? "Cort" : "Subc"
                        Text("\(hemiText) · \(cortText)")
                            .font(.system(size: 10, weight: .semibold, design: .monospaced))
                            .foregroundStyle(r.cortical ? .teal : .orange)
                            .padding(.horizontal, 6)
                            .padding(.vertical, 2)
                            .background((r.cortical ? Color.teal : Color.orange).opacity(0.13), in: Capsule())

                        if !r.owner.isEmpty {
                            Text("(\(r.owner))")
                                .font(.system(size: 10, weight: .medium, design: .monospaced))
                                .foregroundStyle(Color.amberTag)
                                .padding(.horizontal, 6)
                                .padding(.vertical, 2)
                                .background(Color.orange.opacity(0.13), in: Capsule())
                        } else {
                            Text("free")
                                .font(.system(size: 10, weight: .medium, design: .monospaced))
                                .foregroundStyle(.green)
                        }
                    }
                }
                Spacer()
            }
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
    }

    private func applySelection() {
        guard cell != nil else {
            dismiss()
            return
        }
        let picked = Array(Set(regions.filter(\.selected).map(\.idx))).sorted()
        guard !picked.isEmpty else { return }
        let spec = Self.formatCompactRanges(picked)
        store.setCellParam(cellId: cellId, paramName: "nodes", value: .string(spec))
        Haptics.success()
        store.showToast("Assigned \(picked.count) node(s) [\(spec.prefix(24))]")
        dismiss()
    }

    static func formatCompactRanges(_ indices: [Int]) -> String {
        let uniqueSorted = Array(Set(indices)).sorted()
        guard !uniqueSorted.isEmpty else { return "" }
        var parts: [String] = []
        var i = 0
        while i < uniqueSorted.count {
            var j = i
            while j + 1 < uniqueSorted.count && uniqueSorted[j + 1] == uniqueSorted[j] + 1 {
                j += 1
            }
            if j > i {
                parts.append("\(uniqueSorted[i]):\(uniqueSorted[j] + 1)")
            } else {
                parts.append("\(uniqueSorted[i])")
            }
            i = j + 1
        }
        return parts.joined(separator: ",")
    }
}

private extension Color {
    static var amberTag: Color { Color(red: 0.85, green: 0.45, blue: 0.0) }
}

// MARK: - 2. Model Parameter Editor Sheet (`model.configure`, `dyn.*`, `mosaic.add_subnetwork`)

struct ModelParamEditorSheet: View {
    @Environment(TVBStore.self) private var store
    @Environment(\.dismiss) private var dismiss

    let cellId: String

    @State private var modelName: String = ""
    @State private var dictKey: String = "params"
    @State private var catalogParams: [ModelCatalogParamItem] = []
    @State private var values: [String: Double] = [:]
    @State private var textBuffers: [String: String] = [:]
    @State private var sliderBounds: [String: ClosedRange<Double>] = [:]
    @State private var activeDraggingParam: String? = nil
    @State private var searchText: String = ""
    @FocusState private var focusedParam: String?

    private var cell: SessionCellModel? {
        store.sessionSnapshot.cell(id: cellId)
    }

    private var filteredParams: [ModelCatalogParamItem] {
        let q = searchText.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if q.isEmpty { return catalogParams }
        return catalogParams.filter {
            $0.name.lowercased().contains(q) ||
            $0.label.lowercased().contains(q) ||
            $0.doc.lowercased().contains(q)
        }
    }

    var body: some View {
        NavigationStack {
            Group {
                if cell == nil {
                    ContentUnavailableView("Cell Removed", systemImage: "trash")
                } else if catalogParams.isEmpty {
                    ContentUnavailableView(
                        "No Editable Parameters",
                        systemImage: "slider.horizontal.3",
                        description: Text("No catalog parameters found for model '\(modelName)'.")
                    )
                } else {
                    List {
                        Section {
                            HStack {
                                VStack(alignment: .leading, spacing: 2) {
                                    Text(modelName)
                                        .font(.headline)
                                    Text("\(catalogParams.count) physiological parameter(s) · dict: \(dictKey)")
                                        .font(.caption)
                                        .foregroundStyle(.secondary)
                                }
                                Spacer()
                                Button("Reset All") {
                                    resetAllToDefaults()
                                }
                                .font(.caption.weight(.semibold))
                                .buttonStyle(.bordered)
                                .controlSize(.small)
                            }
                        }

                        Section("Parameters") {
                            ForEach(filteredParams) { mp in
                                paramRow(mp)
                            }
                        }
                    }
                    .listStyle(.insetGrouped)
                }
            }
            .navigationTitle("Model Parameters")
            .navigationBarTitleDisplayMode(.inline)
            .searchable(text: $searchText, prompt: "Filter parameters...")
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button("Done") {
                        flushAllModifiedTextBuffers()
                        dismiss()
                    }
                    .fontWeight(.semibold)
                }
            }
            .onChange(of: focusedParam) { oldFocus, _ in
                if let prev = oldFocus {
                    commitTextField(prev)
                }
            }
            .onAppear {
                loadInitialState()
            }
        }
    }

    private func computeBounds(for mp: ModelCatalogParamItem, current cur: Double) -> ClosedRange<Double> {
        let baseLo = (mp.hi > mp.lo) ? mp.lo : (cur - 10.0)
        let baseHi = (mp.hi > mp.lo) ? mp.hi : (cur + 10.0)
        let lo = min(baseLo, cur)
        let hi = max(lo + 1e-4, max(baseHi, cur))
        return lo...hi
    }

    private func loadInitialState() {
        guard let c = cell else { return }
        let mname = store.activeModelName(for: c)
        modelName = mname
        dictKey = (c.tool_id == "mosaic.add_subnetwork") ? "model_params" : "params"
        let params = store.modelCatalogParams(forModel: mname)
        catalogParams = params

        var cur: [String: Double] = [:]
        for p in params { cur[p.name] = p.default_val }

        func merge(_ obj: [String: JSONValue]?) {
            guard let obj else { return }
            for (k, v) in obj {
                if let d = v.doubleValue { cur[k] = d }
            }
        }

        if let dr = c.payload["dynamics_range"]?.objectValue {
            merge(dr["params"]?.objectValue)
        }
        merge(c.payload["params"]?.objectValue)
        if let subs = c.payload["mosaic_summary"]?.objectValue?["subnets"]?.arrayValue, !subs.isEmpty {
            let reqName = c.params["name"]?.stringValue ?? ""
            var target = subs.last?.objectValue
            if !reqName.isEmpty {
                for sn in subs {
                    if sn.objectValue?["name"]?.stringValue == reqName {
                        target = sn.objectValue
                        break
                    }
                }
            }
            merge(target?["model_params"]?.objectValue)
        }
        merge(c.params[dictKey]?.objectValue)

        values = cur
        var bufs: [String: String] = [:]
        var bounds: [String: ClosedRange<Double>] = [:]
        for p in params {
            let v = cur[p.name] ?? p.default_val
            bufs[p.name] = formatNum(v)
            bounds[p.name] = computeBounds(for: p, current: v)
        }
        textBuffers = bufs
        sliderBounds = bounds
    }

    private func paramRow(_ mp: ModelCatalogParamItem) -> some View {
        let cur = values[mp.name] ?? mp.default_val
        let bounds = sliderBounds[mp.name] ?? computeBounds(for: mp, current: cur)
        let isModified = abs(cur - mp.default_val) > 1e-6

        return VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 8) {
                VStack(alignment: .leading, spacing: 1) {
                    Text(mp.name)
                        .font(.subheadline.weight(.bold).monospaced())
                    if !mp.label.isEmpty && mp.label != mp.name {
                        Text(mp.label)
                            .font(.caption2)
                            .foregroundStyle(.secondary)
                    }
                }

                Spacer()

                TextField("Value", text: Binding(
                    get: { textBuffers[mp.name] ?? formatNum(cur) },
                    set: { textBuffers[mp.name] = $0 }
                ))
                .focused($focusedParam, equals: mp.name)
                .keyboardType(.numbersAndPunctuation)
                .multilineTextAlignment(.trailing)
                .font(.subheadline.monospacedDigit())
                .frame(width: 82)
                .padding(.horizontal, 8)
                .padding(.vertical, 4)
                .background(Color(.tertiarySystemFill), in: RoundedRectangle(cornerRadius: 8))
                .onSubmit {
                    commitTextField(mp.name)
                }

                Button {
                    commitValue(mp.name, value: mp.default_val)
                    sliderBounds[mp.name] = computeBounds(for: mp, current: mp.default_val)
                    Haptics.light()
                } label: {
                    Image(systemName: "arrow.counterclockwise")
                        .font(.caption.weight(.semibold))
                        .foregroundStyle(isModified ? Color.accentColor : Color.secondary.opacity(0.4))
                }
                .buttonStyle(.plain)
                .disabled(!isModified)
                .accessibilityLabel("Reset \(mp.name)")
            }

            Slider(
                value: Binding(
                    get: { max(bounds.lowerBound, min(bounds.upperBound, values[mp.name] ?? mp.default_val)) },
                    set: { newVal in
                        values[mp.name] = newVal
                        textBuffers[mp.name] = formatNum(newVal)
                    }
                ),
                in: bounds,
                onEditingChanged: { editing in
                    if editing {
                        activeDraggingParam = mp.name
                    } else {
                        if activeDraggingParam == mp.name {
                            activeDraggingParam = nil
                        }
                        if let v = values[mp.name] {
                            sliderBounds[mp.name] = computeBounds(for: mp, current: v)
                            store.setCellModelParamValue(cellId: cellId, dictKey: dictKey, key: mp.name, value: v)
                        }
                    }
                }
            )

            HStack {
                Text("Range: [\(formatNum(mp.lo)), \(formatNum(mp.hi))]")
                Spacer()
                Text("Default: \(formatNum(mp.default_val))")
            }
            .font(.system(size: 10, design: .monospaced))
            .foregroundStyle(.tertiary)

            if !mp.doc.isEmpty {
                Text(mp.doc)
                    .font(.caption2)
                    .foregroundStyle(.secondary)
            }
        }
        .padding(.vertical, 4)
    }

    private func commitTextField(_ name: String) {
        guard cell != nil else { return }
        guard let raw = textBuffers[name]?.trimmingCharacters(in: .whitespacesAndNewlines),
              let parsed = Double(raw), parsed.isFinite else {
            if let existing = values[name] {
                textBuffers[name] = formatNum(existing)
            }
            return
        }
        if let existing = values[name], abs(existing - parsed) < 1e-12 {
            textBuffers[name] = formatNum(existing)
            return
        }
        commitValue(name, value: parsed)
        if activeDraggingParam != name, let mp = catalogParams.first(where: { $0.name == name }) {
            sliderBounds[name] = computeBounds(for: mp, current: parsed)
        }
        Haptics.selection()
    }

    private func flushAllModifiedTextBuffers() {
        focusedParam = nil
        guard let c = cell else { return }
        var obj = c.params[dictKey]?.objectValue ?? [:]
        var changed = false
        for mp in catalogParams {
            guard let raw = textBuffers[mp.name]?.trimmingCharacters(in: .whitespacesAndNewlines),
                  let parsed = Double(raw), parsed.isFinite else { continue }
            let existing = values[mp.name] ?? mp.default_val
            if abs(parsed - existing) > 1e-12 {
                values[mp.name] = parsed
                textBuffers[mp.name] = formatNum(parsed)
                obj[mp.name] = .double(parsed)
                changed = true
            }
        }
        if changed {
            store.setCellParam(cellId: cellId, paramName: dictKey, value: .object(obj))
        }
    }

    private func commitValue(_ name: String, value: Double) {
        guard cell != nil else { return }
        values[name] = value
        textBuffers[name] = formatNum(value)
        store.setCellModelParamValue(cellId: cellId, dictKey: dictKey, key: name, value: value)
    }

    private func resetAllToDefaults() {
        focusedParam = nil
        guard let c = cell else { return }
        for p in catalogParams {
            values[p.name] = p.default_val
            textBuffers[p.name] = formatNum(p.default_val)
            sliderBounds[p.name] = computeBounds(for: p, current: p.default_val)
        }
        if c.tool_id == "model.configure" {
            store.setCellParams(cellId: cellId, patch: [
                "preset": .string("custom"),
                "params": .object([:])
            ])
        } else {
            store.setCellParams(cellId: cellId, patch: [
                dictKey: .object([:])
            ])
        }
        Haptics.medium()
        store.showToast("Reset \(modelName) parameters to defaults")
    }

    private func formatNum(_ v: Double) -> String {
        if abs(v) < 1e-9 { return "0" }
        return String(format: "%.5g", v)
    }
}

// MARK: - 3. Fuzzy Parameter Space Picker Sheet (`param.space`)

struct ParamSpacePickerSheet: View {
    @Environment(TVBStore.self) private var store
    @Environment(\.dismiss) private var dismiss

    let cellId: String
    let axisIndex: Int  // 0 or 1

    @State private var query: String = ""
    @State private var availableParams: [AvailableParamItem] = []

    private var cell: SessionCellModel? {
        store.sessionSnapshot.cell(id: cellId)
    }

    private var isFitTool: Bool {
        cell?.tool_id.hasPrefix("fit.") ?? false
    }

    private var keyParamName: String {
        if isFitTool {
            if cell?.tool_id == "fit.run_adjoint" || cell?.tool_id == "fit.score_sweep" || axisIndex == 2 {
                return "param_path"
            }
            return axisIndex == 0 ? "param0_key" : "param1_key"
        }
        return axisIndex == 0 ? "axis0_key" : "axis1_key"
    }
    private var distParamName: String { axisIndex == 0 ? "axis0_dist" : "axis1_dist" }
    private var loParamName: String { axisIndex == 0 ? "axis0_lo" : "axis1_lo" }
    private var hiParamName: String { axisIndex == 0 ? "axis0_hi" : "axis1_hi" }

    private var currentKey: String {
        if let explicit = cell?.params[keyParamName]?.stringValue, !explicit.isEmpty {
            return explicit
        }
        if let axes = cell?.payload["parameter_space"]?.objectValue?["axes"]?.arrayValue,
           axisIndex < axes.count,
           let k = axes[axisIndex].objectValue?["key"]?.stringValue {
            return k
        }
        return ""
    }

    private var currentDist: String {
        cell?.params[distParamName]?.stringValue ?? "Uniform"
    }

    private var seedFromDyn: Bool {
        cell?.params["seed_from_dyn"]?.boolValue ?? true
    }

    private var filteredParams: [AvailableParamItem] {
        let q = query.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if q.isEmpty { return availableParams }
        return availableParams.filter {
            $0.key.lowercased().contains(q) || $0.description.lowercased().contains(q)
        }
    }

    var body: some View {
        NavigationStack {
            List {
                if !isFitTool {
                    Section("Axis \(axisIndex) Prior & Seeding") {
                        Picker("Distribution", selection: Binding(
                            get: { currentDist },
                            set: { newDist in
                                Haptics.selection()
                                store.setCellParam(cellId: cellId, paramName: distParamName, value: .string(newDist))
                            }
                        )) {
                            Text("Uniform").tag("Uniform")
                            Text("LogNormal").tag("LogNormal")
                            Text("Normal").tag("Normal")
                        }
                        .pickerStyle(.segmented)

                        Toggle(isOn: Binding(
                            get: { seedFromDyn },
                            set: { val in
                                Haptics.selection()
                                store.setCellParam(cellId: cellId, paramName: "seed_from_dyn", value: .bool(val))
                            }
                        )) {
                            VStack(alignment: .leading, spacing: 2) {
                                Text("Seed from Bifurcation")
                                    .font(.subheadline.weight(.medium))
                                Text("Auto-adopt bounds from bound DynamicsRange")
                                    .font(.caption2)
                                    .foregroundStyle(.secondary)
                            }
                        }
                    }
                }

                Section(isFitTool ? "Fit Parameters (\(filteredParams.count))" : "Sweepable Mosaic Parameters (\(filteredParams.count))") {
                    if keyParamName == "axis1_key" || keyParamName == "param1_key" {
                        let isNone = currentKey.lowercased() == "none"
                        Button {
                            selectParameterKey("none")
                        } label: {
                            HStack {
                                VStack(alignment: .leading, spacing: 2) {
                                    Text(isFitTool ? "None (1D Fit)" : "None (1D Space)")
                                        .font(.subheadline.weight(.semibold))
                                        .foregroundStyle(.primary)
                                    Text(isFitTool ? "Disable Parameter 1 to run a 1D fit" : "Disable Axis 1 to run a 1D parameter sweep or prior")
                                        .font(.caption2)
                                        .foregroundStyle(.secondary)
                                }
                                Spacer()
                                if isNone {
                                    Image(systemName: "checkmark.circle.fill")
                                        .foregroundStyle(.tint)
                                }
                            }
                            .contentShape(Rectangle())
                        }
                        .buttonStyle(.plain)
                    }

                    if filteredParams.isEmpty {
                        Text("No matching parameters on bound MosaicNetwork.")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    } else {
                        ForEach(filteredParams) { p in
                            let isSelected = (p.key == currentKey)
                            Button {
                                selectParameterKey(p.key)
                            } label: {
                                HStack(spacing: 10) {
                                    VStack(alignment: .leading, spacing: 3) {
                                        Text(p.key)
                                            .font(.subheadline.weight(.semibold).monospaced())
                                            .foregroundStyle(.primary)
                                        if !p.description.isEmpty {
                                            Text(p.description)
                                                .font(.caption2)
                                                .foregroundStyle(.secondary)
                                                .lineLimit(2)
                                        }
                                        Text(String(format: "default %.3g · range [%.3g, %.3g]", p.defaultVal, p.lo, p.hi))
                                            .font(.system(size: 10, design: .monospaced))
                                            .foregroundStyle(.tertiary)
                                    }
                                    Spacer()
                                    if isSelected {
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
            .navigationTitle(isFitTool ? (keyParamName == "param_path" ? "Fit Parameter" : "Parameter \(axisIndex)") : "Axis \(axisIndex) Parameter")
            .navigationBarTitleDisplayMode(.inline)
            .searchable(text: $query, placement: .navigationBarDrawer(displayMode: .always),
                        prompt: "Fuzzy search (e.g. eta, intra, inter0, nsig)")
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button("Done") { dismiss() }
                }
            }
            .onAppear {
                if let c = cell {
                    availableParams = store.availableParamsForCell(c)
                }
            }
        }
    }

    private func selectParameterKey(_ key: String) {
        Haptics.selection()
        if isFitTool {
            store.setCellParam(cellId: cellId, paramName: keyParamName, value: .string(key))
        } else {
            // Reset explicit lo/hi to 0 atomically so param.space auto-adopts the new parameter's physiological bounds
            store.setCellParams(cellId: cellId, patch: [
                loParamName: .double(0.0),
                hiParamName: .double(0.0),
                keyParamName: .string(key)
            ])
        }
        dismiss()
    }
}

// MARK: - 4. Project Library Sheet (Cross-Session Provenance & Reuse)

struct ProjectLibrarySheet: View {
    @Environment(TVBStore.self) private var store
    @Environment(\.dismiss) private var dismiss

    enum CategoryFilter: String, CaseIterable, Identifiable {
        case all = "All"
        case regimes = "Regimes"
        case connectomes = "Connectomes"
        case mosaics = "Mosaics"
        case timeSeries = "TimeSeries"
        case analyses = "Analyses"
        case sweeps = "Sweeps"

        var id: String { rawValue }

        func matches(_ item: ProjectLibraryItem) -> Bool {
            let t = TVBDatatypeMatching.stripIndex(item.type)
            switch self {
            case .all: return true
            case .regimes: return t == "DynamicalRegime" || t == "DynamicsRange"
            case .connectomes: return t == "Connectivity" || t == "Surface" || t == "RegionMapping"
            case .mosaics: return t == "MosaicNetwork" || t == "MosaicConfig" || t.contains("Mosaic")
            case .timeSeries: return t.contains("TimeSeries")
            case .analyses: return TVBDatatypeMatching.matches(actualType: item.type, filter: "MatrixAnalysis")
            case .sweeps:
                return t == "DataTypeGroup" || t == "PseSweepGroup" ||
                       t == "SimulationBank" || t == "AmortizedPosterior" ||
                       t == "PosteriorResult" || t == "PosteriorCalibrationReport"
            }
        }
    }

    @State private var selectedFilter: CategoryFilter = .all
    @State private var query: String = ""
    @State private var renamingItem: ProjectLibraryItem? = nil
    @State private var renameText: String = ""
    @State private var pendingDeleteItem: ProjectLibraryItem? = nil
    @State private var inlineBannerMessage: String? = nil
    @State private var inlineBannerIsError: Bool = false

    private var filteredItems: [ProjectLibraryItem] {
        let q = query.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return store.projectLibrary.reversed().filter { item in
            guard selectedFilter.matches(item) else { return false }
            if q.isEmpty { return true }
            return item.displayName.lowercased().contains(q) ||
                   item.type.lowercased().contains(q) ||
                   item.shape_summary.lowercased().contains(q) ||
                   item.origin_session_id.lowercased().contains(q)
        }
    }

    private var focusedCell: SessionCellModel? {
        guard let fid = store.focusedCellId else { return nil }
        return store.sessionSnapshot.cell(id: fid)
    }

    var body: some View {
        NavigationStack {
            VStack(spacing: 0) {
                filterBar
                if let msg = inlineBannerMessage {
                    HStack(spacing: 8) {
                        Image(systemName: inlineBannerIsError ? "exclamationmark.triangle.fill" : "checkmark.circle.fill")
                            .font(.caption.weight(.semibold))
                        Text(msg)
                            .font(.caption.weight(.medium))
                            .lineLimit(2)
                        Spacer()
                        Button {
                            inlineBannerMessage = nil
                        } label: {
                            Image(systemName: "xmark.circle.fill")
                                .font(.caption)
                                .foregroundStyle(.secondary)
                        }
                        .buttonStyle(.plain)
                    }
                    .foregroundStyle(inlineBannerIsError ? .red : .green)
                    .padding(.horizontal, 14)
                    .padding(.vertical, 8)
                    .background((inlineBannerIsError ? Color.red : Color.green).opacity(0.12))
                }
                Divider()
                if filteredItems.isEmpty {
                    ContentUnavailableView(
                        "No Project Artifacts",
                        systemImage: "books.vertical",
                        description: Text("Run cells, load TVB datasets, or configure neural mass regimes to build your reusable library.")
                    )
                } else {
                    List {
                        ForEach(filteredItems) { item in
                            libraryRow(item)
                                .swipeActions(edge: .trailing, allowsFullSwipe: false) {
                                    Button(role: .destructive) {
                                        pendingDeleteItem = item
                                    } label: {
                                        Label("Delete", systemImage: "trash")
                                    }
                                }
                        }
                    }
                    .listStyle(.insetGrouped)
                }
            }
            .navigationTitle("Project Library (\(store.projectLibrary.count))")
            .navigationBarTitleDisplayMode(.inline)
            .searchable(text: $query, placement: .navigationBarDrawer(displayMode: .always),
                        prompt: "Search regimes, connectomes, mosaics, #session...")
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button("Done") { dismiss() }
                }
            }
            .confirmationDialog(
                "Delete Artifact?",
                isPresented: Binding(
                    get: { pendingDeleteItem != nil },
                    set: { if !$0 { pendingDeleteItem = nil } }
                ),
                titleVisibility: .visible,
                presenting: pendingDeleteItem
            ) { item in
                Button("Delete \"\(item.displayName)\"", role: .destructive) {
                    store.deleteProjectLibraryItem(gid: item.gid)
                    pendingDeleteItem = nil
                }
                Button("Cancel", role: .cancel) {
                    pendingDeleteItem = nil
                }
            } message: { item in
                Text("This permanently removes \(item.type) (\(item.gid.prefix(8))) from the active project.")
            }
            .alert("Rename Artifact", isPresented: Binding(
                get: { renamingItem != nil },
                set: { if !$0 { renamingItem = nil } }
            )) {
                TextField("Title", text: $renameText)
                Button("Save") {
                    if let item = renamingItem {
                        store.renameDatatype(gid: item.gid, title: renameText)
                    }
                    renamingItem = nil
                }
                Button("Cancel", role: .cancel) {
                    renamingItem = nil
                }
            } message: {
                if let item = renamingItem {
                    Text("Rename \(item.type) (\(item.gid.prefix(8)))")
                }
            }
            .onAppear {
                store.refreshProjectLibrary()
            }
        }
    }

    private var filterBar: some View {
        ScrollView(.horizontal, showsIndicators: false) {
            HStack(spacing: 7) {
                ForEach(CategoryFilter.allCases) { f in
                    let isSel = (selectedFilter == f)
                    Button {
                        Haptics.selection()
                        selectedFilter = f
                    } label: {
                        Text(f.rawValue)
                            .font(.caption.weight(.semibold))
                            .padding(.horizontal, 11)
                            .padding(.vertical, 6)
                            .background(isSel ? Color.accentColor : Color(.tertiarySystemFill), in: Capsule())
                            .foregroundStyle(isSel ? .white : .primary)
                    }
                    .buttonStyle(.plain)
                }
            }
            .padding(.horizontal, 14)
            .padding(.vertical, 10)
        }
        .background(Color(.secondarySystemGroupedBackground))
    }

    private func libraryRow(_ item: ProjectLibraryItem) -> some View {
        let badge = TVBDatatypeMatching.shortBadge(item.type)
        let color = TVBDatatypeMatching.badgeColor(item.type)

        return VStack(alignment: .leading, spacing: 8) {
            HStack(alignment: .top, spacing: 8) {
                Text(badge)
                    .font(.system(size: 10, weight: .bold, design: .monospaced))
                    .foregroundStyle(.white)
                    .padding(.horizontal, 7)
                    .padding(.vertical, 3)
                    .background(color, in: Capsule())

                VStack(alignment: .leading, spacing: 2) {
                    Text(item.displayName)
                        .font(.subheadline.weight(.semibold))
                        .lineLimit(2)

                    HStack(spacing: 6) {
                        if !item.shape_summary.isEmpty {
                            Text(item.shape_summary)
                                .lineLimit(1)
                        }
                        if item.disk_size > 0 {
                            Text("· \(Formatters.bytes(UInt64(item.disk_size)))")
                        }
                    }
                    .font(.caption2)
                    .foregroundStyle(.secondary)
                }

                Spacer(minLength: 4)

                if !item.shortOriginHash.isEmpty {
                    Text(item.shortOriginHash)
                        .font(.system(size: 10, weight: .semibold, design: .monospaced))
                        .foregroundStyle(.indigo)
                        .padding(.horizontal, 6)
                        .padding(.vertical, 2)
                        .background(Color.indigo.opacity(0.12), in: Capsule())
                }
            }

            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 6) {
                    if let fc = focusedCell {
                        actionPill("Bind → #\(fc.seq_num)", icon: "link", tint: .indigo) {
                            if store.bindLibraryItem(item, toCellId: fc.id) {
                                inlineBannerMessage = nil
                                dismiss()
                            } else {
                                Haptics.warning()
                                inlineBannerIsError = true
                                inlineBannerMessage = "Cell #\(fc.seq_num) (\(fc.tool_id)) has no input port accepting \(item.type)."
                            }
                        }
                    }

                    if store.canSpawnCell(for: item) {
                        actionPill("+New Cell", icon: "plus.circle", tint: .blue) {
                            if store.spawnCellForLibraryItem(item) {
                                dismiss()
                            } else {
                                Haptics.warning()
                                inlineBannerIsError = true
                                inlineBannerMessage = "Could not spawn a downstream cell for \(item.type)."
                            }
                        }
                    }

                    actionPill("Rename", icon: "pencil", tint: .teal) {
                        renameText = item.displayName
                        renamingItem = item
                    }

                    if !item.origin_session_id.isEmpty {
                        actionPill("Jump to \(item.shortOriginHash)", icon: "arrow.uturn.right", tint: .purple) {
                            store.loadSession(id: item.origin_session_id)
                            dismiss()
                        }
                    }

                    actionPill("Delete", icon: "trash", tint: .red) {
                        pendingDeleteItem = item
                    }
                }
            }
        }
        .padding(.vertical, 4)
    }

    private func actionPill(_ title: String, icon: String, tint: Color, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            HStack(spacing: 4) {
                Image(systemName: icon)
                    .font(.system(size: 10, weight: .semibold))
                Text(title)
                    .font(.system(size: 11, weight: .semibold))
            }
            .padding(.horizontal, 9)
            .padding(.vertical, 5)
            .background(tint.opacity(0.12), in: Capsule())
            .foregroundStyle(tint)
        }
        .buttonStyle(.plain)
    }
}

// MARK: - 5. Live Accumulated Mosaic Pipeline Banner

struct MosaicPipelineBannerView: View {
    @Environment(TVBStore.self) private var store

    let cell: SessionCellModel
    let summary: MosaicSummaryInfo
    let onOpenNodeAssigner: () -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            // Subnets + projections summary line
            HStack(spacing: 6) {
                Image(systemName: "square.grid.2x2.fill")
                    .font(.caption2)
                    .foregroundStyle(.indigo)
                Text(pipelineLine)
                    .font(.system(size: 11, weight: .medium, design: .monospaced))
                    .foregroundStyle(.primary)
                    .lineLimit(2)
            }

            // Warning / hint pills + quick actions
            if summary.hasOverlap {
                Button(action: onOpenNodeAssigner) {
                    HStack(spacing: 5) {
                        Image(systemName: "exclamationmark.triangle.fill")
                            .font(.caption2)
                        Text("Overlapping nodes across subnets — tap [Nodes] → Free")
                            .font(.caption2.weight(.semibold))
                    }
                    .foregroundStyle(.orange)
                    .padding(.horizontal, 8)
                    .padding(.vertical, 4)
                    .background(Color.orange.opacity(0.14), in: Capsule())
                }
                .buttonStyle(.plain)
            } else if summary.unassignedNodes > 0 {
                HStack(spacing: 6) {
                    HStack(spacing: 4) {
                        Image(systemName: "exclamationmark.triangle.fill")
                            .font(.caption2)
                        Text("\(summary.unassignedNodes)/\(summary.totalRegions) nodes unassigned")
                            .font(.caption2.weight(.semibold))
                    }
                    .foregroundStyle(.orange)
                    .padding(.horizontal, 8)
                    .padding(.vertical, 4)
                    .background(Color.orange.opacity(0.14), in: Capsule())

                    Button {
                        store.addCell(toolId: "mosaic.add_subnetwork", params: [:], afterCellId: "", autoRun: true)
                    } label: {
                        Text("+Subnetwork")
                            .font(.caption2.weight(.bold))
                            .foregroundStyle(.white)
                            .padding(.horizontal, 8)
                            .padding(.vertical, 4)
                            .background(Color.orange, in: Capsule())
                    }
                    .buttonStyle(.plain)
                }
            } else if summary.nSubnets >= 2 && summary.nProjections == 0 && cell.tool_id != "sim.run_mosaic" {
                HStack(spacing: 6) {
                    Text("\(summary.nSubnets) subnets uncoupled")
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                    Button {
                        store.addCell(toolId: "mosaic.add_projection", params: [:], afterCellId: "", autoRun: true)
                    } label: {
                        Text("+Projection")
                            .font(.caption2.weight(.semibold))
                            .foregroundStyle(.indigo)
                            .padding(.horizontal, 8)
                            .padding(.vertical, 3)
                            .background(Color.indigo.opacity(0.14), in: Capsule())
                    }
                    .buttonStyle(.plain)
                }
            }
        }
        .padding(9)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Color.indigo.opacity(0.07), in: RoundedRectangle(cornerRadius: 10))
        .overlay(
            RoundedRectangle(cornerRadius: 10)
                .stroke(Color.indigo.opacity(0.20), lineWidth: 0.5)
        )
    }

    private var pipelineLine: String {
        let subStr = summary.subnets.map { "s\($0.id):\($0.name)(\($0.nNodes)n)" }.joined(separator: " + ")
        var projPart = "\(summary.nProjections) proj" + (summary.nProjections == 1 ? "" : "s")
        if !summary.projections.isEmpty {
            let arrows = summary.projections.prefix(4).map { "\($0.srcSubnet)→\($0.tgtSubnet)" }.joined(separator: ",")
            let suffix = summary.projections.count > 4 ? ",…" : ""
            projPart += " (\(arrows)\(suffix))"
        }
        return "\(subStr) · \(projPart) · \(summary.coveredNodes)/\(summary.totalRegions)n"
    }
}
