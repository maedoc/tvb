//
//  TVBModels.swift
//  TVBStudioiOS
//

import Foundation
import SwiftUI

// MARK: - Mosaic Network Spec (1:1 JSON round-trip with tvb_gui::MosaicConfigData)

struct MosaicSubnetworkSpec: Codable, Identifiable, Equatable {
    var id: String { "\(name)-\(node_indices.first ?? 0)-\(node_indices.count)" }

    var name: String = "Subnetwork A"
    var node_indices: [Int32] = []
    var is_surface: Bool = false
    var model_name: String = "Generic2dOscillator"
    var model_params: [String: Double] = [:]
    var integrator: String = "Heun"
    var dt: Double = 0.5
    var noise_nsig: Double = 0.0
    var ntau: Double = 0.0
    var intra_coupling_kind: String = "Linear"
    var intra_a: Double = 0.15
    var intra_b: Double = 0.0
    var intra_scale: Double = 1.0
    var stim_enabled: Bool = false
    var stim_eq_kind: String = "PulseTrain"
    var stim_amp: Double = 0.0
    var stim_onset: Double = 100.0
    var stim_duration: Double = 20.0
    var stim_period: Double = 200.0
    var stim_freq: Double = 0.01
    var stim_local_nodes: [Int32] = []
}

struct MosaicInterProjectionSpec: Codable, Identifiable, Equatable {
    var id: String { "\(name)-\(src_subnet)-\(tgt_subnet)" }

    var name: String = "inter_0"
    var src_subnet: Int = 0
    var tgt_subnet: Int = 1
    var src_cvar: Int = 0
    var tgt_cvar: Int = 0
    var coupling_kind: String = "Linear"
    var coupling_a: Double = 0.15
    var coupling_b: Double = 0.0
    var scale: Double = 1.0
}

struct MosaicMonitorSpec: Codable, Identifiable, Equatable {
    var id: String { "\(kind)-\(period)-\(subnet_idx)" }

    var kind: String = "TemporalAverage"
    var period: Double = 10.0
    var voi_indices: [Int] = []
    var projection_gid: String = ""
    var sensors_gid: String = ""
    var is_local: Bool = false
    var subnet_idx: Int = 0
    var bw_drive_baseline: Double = 0.0
    var bw_drive_scale: Double = 0.5
}

struct MosaicSpec: Codable, Equatable {
    var title: String = "Mosaic Network"
    var gid: String = ""
    var connectivity_gid: String = ""
    var surface_gid: String = ""
    var region_mapping_gid: String = ""
    var conduction_speed: Double = 4.0
    var simulation_length_ms: Double = 500.0
    var seed: UInt64 = 42
    var rng_kind: String = "Philox4x32"
    var coupling_schedule: String = "OncePerStep"
    var subnets: [MosaicSubnetworkSpec] = []
    var inter_projections: [MosaicInterProjectionSpec] = []
    var monitors: [MosaicMonitorSpec] = []

    func toJSONString() -> String? {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        guard let data = try? encoder.encode(self) else { return nil }
        return String(data: data, encoding: .utf8)
    }

    static func fromJSONString(_ json: String) -> MosaicSpec? {
        guard let data = json.data(using: .utf8) else { return nil }
        return try? JSONDecoder().decode(MosaicSpec.self, from: data)
    }
}

// MARK: - Exploration & Inference Specs

struct SweepAxisDraft: Identifiable, Codable, Equatable {
    var id = UUID()
    var key: String
    var lo: Double
    var hi: Double
    var steps: Int
}

struct PriorDimDraft: Identifiable, Codable, Equatable {
    var id = UUID()
    var key: String
    var kind: String = "uniform" // uniform, normal, truncated_normal
    var lo: Double
    var hi: Double
}

struct SavedSweepCheckpointMeta: Codable, Equatable {
    var projectId: Int64
    var connectivityGid: String
    var mosaicJSON: String
    var axesJSON: String
    var checkpointPath: String
    var summaryTitle: String
    var savedAt: Date
}

// MARK: - Enums & Helpers

enum AppTab: Int, CaseIterable, Hashable {
    case session = 0
    case data = 1
    case queue = 2

    var title: String {
        switch self {
        case .session: return "Session"
        case .data: return "Data"
        case .queue: return "Queue"
        }
    }

    var systemImage: String {
        switch self {
        case .session: return "sparkles.rectangle.stack"
        case .data: return "cylinder.split.1x2"
        case .queue: return "list.bullet.clipboard"
        }
    }
}

// MARK: - Generic JSON Value for SessionDAG Params & Payloads

enum JSONValue: Codable, Equatable, Hashable {
    case null
    case bool(Bool)
    case int(Int)
    case double(Double)
    case string(String)
    case array([JSONValue])
    case object([String: JSONValue])

    init(from decoder: Decoder) throws {
        let c = try decoder.singleValueContainer()
        if c.decodeNil() {
            self = .null
        } else if let b = try? c.decode(Bool.self) {
            self = .bool(b)
        } else if let i = try? c.decode(Int.self) {
            self = .int(i)
        } else if let d = try? c.decode(Double.self) {
            self = .double(d)
        } else if let s = try? c.decode(String.self) {
            self = .string(s)
        } else if let a = try? c.decode([JSONValue].self) {
            self = .array(a)
        } else if let o = try? c.decode([String: JSONValue].self) {
            self = .object(o)
        } else {
            self = .null
        }
    }

    func encode(to encoder: Encoder) throws {
        var c = encoder.singleValueContainer()
        switch self {
        case .null: try c.encodeNil()
        case .bool(let b): try c.encode(b)
        case .int(let i): try c.encode(i)
        case .double(let d): try c.encode(d)
        case .string(let s): try c.encode(s)
        case .array(let a): try c.encode(a)
        case .object(let o): try c.encode(o)
        }
    }

    var doubleValue: Double? {
        switch self {
        case .double(let d): return d
        case .int(let i): return Double(i)
        case .string(let s): return Double(s)
        default: return nil
        }
    }

    var intValue: Int? {
        switch self {
        case .int(let i): return i
        case .double(let d): return Int(d.rounded())
        case .string(let s): return Int(s)
        default: return nil
        }
    }

    var boolValue: Bool? {
        switch self {
        case .bool(let b): return b
        case .int(let i): return i != 0
        default: return nil
        }
    }

    var stringValue: String? {
        switch self {
        case .string(let s): return s
        case .int(let i): return String(i)
        case .double(let d): return String(format: "%.4g", d)
        case .bool(let b): return b ? "true" : "false"
        default: return nil
        }
    }

    var objectValue: [String: JSONValue]? {
        if case .object(let o) = self { return o }
        return nil
    }

    var arrayValue: [JSONValue]? {
        if case .array(let a) = self { return a }
        return nil
    }

    var compactDisplay: String {
        switch self {
        case .null: return "null"
        case .bool(let b): return b ? "ON" : "OFF"
        case .int(let i): return "\(i)"
        case .double(let d):
            if abs(d) >= 1000 || (abs(d) > 0 && abs(d) < 0.001) {
                return String(format: "%.2g", d)
            }
            return String(format: "%.3g", d)
        case .string(let s): return s.count > 18 ? String(s.prefix(16)) + "…" : s
        case .array(let a): return "[\(a.count)]"
        case .object(let o): return "{\(o.count)}"
        }
    }

    func toJSONString() -> String {
        switch self {
        case .null: return "null"
        case .bool(let b): return b ? "true" : "false"
        case .int(let i): return "\(i)"
        case .double(let d): return d.isFinite ? String(d) : "0.0"
        default:
            if let data = try? JSONEncoder().encode(self),
               let str = String(data: data, encoding: .utf8) {
                return str
            }
            return "null"
        }
    }
}

// MARK: - Reactive SessionDAG Models

struct SessionPolicyModel: Codable, Equatable {
    var threshold_ms: Double = 1000.0
    var always_rerun_all: Bool = false
    var enabled: Bool = true
}

struct SessionBranchModel: Codable, Identifiable, Equatable {
    let id: String
    let name: String
    let forked_from_branch: String
    let forked_after_cell_id: String
}

struct SessionCellModel: Decodable, Identifiable {
    let id: String
    let seq_num: Int
    let branch_id: String
    let tool_id: String
    let title: String
    let params: [String: JSONValue]
    let input_bindings: [String: String]
    let state: String
    let last_elapsed_ms: Double
    let has_run_once: Bool
    let summary: String
    let error: String
    let output_gids: [String]
    let output_types: [String]
    let payload: [String: JSONValue]
    let scenes: [WBPlot2DScene]
    let logs: [String]
    let active_scene_idx: Int
    let collapsed: Bool

    enum CodingKeys: String, CodingKey {
        case id, seq_num, branch_id, tool_id, title, params, input_bindings
        case state, last_elapsed_ms, has_run_once, summary, error
        case output_gids, output_types, payload, scenes, logs, active_scene_idx, collapsed
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        id = try c.decodeIfPresent(String.self, forKey: .id) ?? ""
        seq_num = try c.decodeIfPresent(Int.self, forKey: .seq_num) ?? 0
        branch_id = try c.decodeIfPresent(String.self, forKey: .branch_id) ?? "main"
        tool_id = try c.decodeIfPresent(String.self, forKey: .tool_id) ?? ""
        title = try c.decodeIfPresent(String.self, forKey: .title) ?? tool_id
        params = try c.decodeIfPresent([String: JSONValue].self, forKey: .params) ?? [:]
        input_bindings = try c.decodeIfPresent([String: String].self, forKey: .input_bindings) ?? [:]
        state = try c.decodeIfPresent(String.self, forKey: .state) ?? "pending"
        last_elapsed_ms = try c.decodeIfPresent(Double.self, forKey: .last_elapsed_ms) ?? 0.0
        has_run_once = try c.decodeIfPresent(Bool.self, forKey: .has_run_once) ?? false
        summary = try c.decodeIfPresent(String.self, forKey: .summary) ?? ""
        error = try c.decodeIfPresent(String.self, forKey: .error) ?? ""
        output_gids = try c.decodeIfPresent([String].self, forKey: .output_gids) ?? []
        output_types = try c.decodeIfPresent([String].self, forKey: .output_types) ?? []
        payload = try c.decodeIfPresent([String: JSONValue].self, forKey: .payload) ?? [:]
        scenes = try c.decodeIfPresent([WBPlot2DScene].self, forKey: .scenes) ?? []
        logs = try c.decodeIfPresent([String].self, forKey: .logs) ?? []
        active_scene_idx = try c.decodeIfPresent(Int.self, forKey: .active_scene_idx) ?? 0
        collapsed = try c.decodeIfPresent(Bool.self, forKey: .collapsed) ?? false
    }

    var isRunningOrQueued: Bool { state == "running" || state == "queued" }
    var isStaleOrPending: Bool { state == "stale" || state == "pending" }
    var isError: Bool { state == "error" }
    var isClean: Bool { state == "clean" }

    var formattedElapsed: String {
        if last_elapsed_ms <= 0 { return "" }
        if last_elapsed_ms < 1000.0 {
            return String(format: "%.0fms", last_elapsed_ms)
        }
        return String(format: "%.1fs", last_elapsed_ms / 1000.0)
    }
}

struct SessionSnapshot: Decodable {
    let version: Int
    let session_id: String
    let title: String
    let active_branch_id: String
    let policy: SessionPolicyModel
    let branches: [SessionBranchModel]
    let cells: [SessionCellModel]
    let active_branch_cell_ids: [String]
    let stale_count: Int
    let running_or_queued_count: Int

    enum CodingKeys: String, CodingKey {
        case version, session_id, title, active_branch_id, policy, branches, cells
        case active_branch_cell_ids, stale_count, running_or_queued_count
    }

    init(
        version: Int = 1,
        session_id: String = "",
        title: String = "Untitled Session",
        active_branch_id: String = "main",
        policy: SessionPolicyModel = SessionPolicyModel(),
        branches: [SessionBranchModel] = [],
        cells: [SessionCellModel] = [],
        active_branch_cell_ids: [String] = [],
        stale_count: Int = 0,
        running_or_queued_count: Int = 0
    ) {
        self.version = version
        self.session_id = session_id
        self.title = title
        self.active_branch_id = active_branch_id
        self.policy = policy
        self.branches = branches
        self.cells = cells
        self.active_branch_cell_ids = active_branch_cell_ids
        self.stale_count = stale_count
        self.running_or_queued_count = running_or_queued_count
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        version = try c.decodeIfPresent(Int.self, forKey: .version) ?? 1
        session_id = try c.decodeIfPresent(String.self, forKey: .session_id) ?? ""
        title = try c.decodeIfPresent(String.self, forKey: .title) ?? "Untitled Session"
        active_branch_id = try c.decodeIfPresent(String.self, forKey: .active_branch_id) ?? "main"
        policy = try c.decodeIfPresent(SessionPolicyModel.self, forKey: .policy) ?? SessionPolicyModel()
        branches = try c.decodeIfPresent([SessionBranchModel].self, forKey: .branches) ?? []
        cells = try c.decodeIfPresent([SessionCellModel].self, forKey: .cells) ?? []
        active_branch_cell_ids = try c.decodeIfPresent([String].self, forKey: .active_branch_cell_ids) ?? []
        stale_count = try c.decodeIfPresent(Int.self, forKey: .stale_count) ?? 0
        running_or_queued_count = try c.decodeIfPresent(Int.self, forKey: .running_or_queued_count) ?? 0
    }

    var activeBranchCells: [SessionCellModel] {
        let byId = Dictionary(uniqueKeysWithValues: cells.map { ($0.id, $0) })
        if !active_branch_cell_ids.isEmpty {
            return active_branch_cell_ids.compactMap { byId[$0] }
        }
        return cells.filter { $0.branch_id == active_branch_id }
    }

    var activeBranch: SessionBranchModel? {
        branches.first(where: { $0.id == active_branch_id })
    }

    func cell(id: String) -> SessionCellModel? {
        cells.first(where: { $0.id == id })
    }
}

struct SuggestedToolItem: Decodable, Identifiable, Equatable {
    let is_workflow: Bool
    let id: String
    let title: String
    let category: String
    let description: String
    let match_score: Int
    let type_compatible: Bool
    let matched_input_hint: String
}

struct ToolParamSpecModel: Decodable, Identifiable {
    var id: String { name }
    let name: String
    let label: String
    let kind: String
    let description: String
    let defaultValue: JSONValue?
    let has_range: Bool
    let min: Double
    let max: Double
    let choices: [String]?
    let datatype_filter: String?

    enum CodingKeys: String, CodingKey {
        case name, label, kind, description
        case defaultValue = "default"
        case has_range, min, max, choices, datatype_filter
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        name = try c.decodeIfPresent(String.self, forKey: .name) ?? ""
        label = try c.decodeIfPresent(String.self, forKey: .label) ?? name
        kind = try c.decodeIfPresent(String.self, forKey: .kind) ?? "string"
        description = try c.decodeIfPresent(String.self, forKey: .description) ?? ""
        defaultValue = try c.decodeIfPresent(JSONValue.self, forKey: .defaultValue)
        has_range = try c.decodeIfPresent(Bool.self, forKey: .has_range) ?? false
        min = try c.decodeIfPresent(Double.self, forKey: .min) ?? 0.0
        max = try c.decodeIfPresent(Double.self, forKey: .max) ?? 1.0
        choices = try c.decodeIfPresent([String].self, forKey: .choices)
        datatype_filter = try c.decodeIfPresent(String.self, forKey: .datatype_filter)
    }
}

struct ToolSpecModel: Decodable, Identifiable {
    let id: String
    let title: String
    let category: String
    let description: String
    let exec_mode: String
    let params: [ToolParamSpecModel]
}

struct SavedSessionSummary: Decodable, Identifiable, Equatable {
    let id: String
    let project_id: Int64
    let title: String
    let active_branch: String
    let updated_at: String
}

enum BrainVizMode: Int32, CaseIterable, Identifiable {
    case surface = 0
    case connectome = 1
    case sensors = 2
    case tracts = 3

    var id: Int32 { rawValue }

    var label: String {
        switch self {
        case .surface: return "Surface"
        case .connectome: return "Connectome"
        case .sensors: return "Sensors"
        case .tracts: return "Tracts"
        }
    }

    var systemImage: String {
        switch self {
        case .surface: return "brain"
        case .connectome: return "circle.grid.cross"
        case .sensors: return "antenna.radiowaves.left.and.right"
        case .tracts: return "wind"
        }
    }
}

enum TVBAnalyzerKind: Int32, CaseIterable, Identifiable {
    case pearsonFC = 0
    case fcd = 1
    case crossCorrelation = 2
    case fourierPSD = 3
    case coherence = 4
    case wavelet = 5
    case pca = 6
    case graphMetrics = 7
    case multiscaleEntropy = 8

    var id: Int32 { rawValue }

    var title: String {
        switch self {
        case .pearsonFC: return "Pearson FC"
        case .fcd: return "FCD Dynamics"
        case .crossCorrelation: return "Cross-Correlation"
        case .fourierPSD: return "Fourier PSD"
        case .coherence: return "Coherence"
        case .wavelet: return "Wavelet CWT"
        case .pca: return "PCA Modes"
        case .graphMetrics: return "Graph Metrics"
        case .multiscaleEntropy: return "Multiscale Entropy"
        }
    }

    var requiresConnectivity: Bool { self == .graphMetrics }
}

enum Formatters {
    static func bytes(_ count: UInt64) -> String {
        ByteCountFormatter.string(fromByteCount: Int64(min(count, UInt64(Int64.max))), countStyle: .file)
    }

    static func duration(_ seconds: Double) -> String {
        guard seconds.isFinite && seconds >= 0 else { return "—" }
        if seconds < 1.0 { return String(format: "%.0fms", seconds * 1000.0) }
        if seconds < 60.0 { return String(format: "%.1fs", seconds) }
        let mins = Int(seconds) / 60
        let secs = Int(seconds) % 60
        if mins < 60 { return "\(mins)m \(secs)s" }
        let hrs = mins / 60
        return "\(hrs)h \(mins % 60)m"
    }

    static func colormapRGB(_ norm01: Double) -> Color {
        let t = max(0.0, min(1.0, norm01))
        if t < 0.25 {
            let k = t / 0.25
            return Color(red: 0.06, green: 0.18 + 0.34 * k, blue: 0.42 + 0.32 * k)
        } else if t < 0.5 {
            let k = (t - 0.25) / 0.25
            return Color(red: 0.06 + 0.16 * k, green: 0.52 + 0.40 * k, blue: 0.74 - 0.36 * k)
        } else if t < 0.75 {
            let k = (t - 0.5) / 0.25
            return Color(red: 0.22 + 0.73 * k, green: 0.92 - 0.14 * k, blue: 0.38 - 0.26 * k)
        } else {
            let k = (t - 0.75) / 0.25
            return Color(red: 0.95 + 0.05 * k, green: 0.78 - 0.54 * k, blue: 0.12 + 0.06 * k)
        }
    }
}

enum Haptics {
    static func light() {
        let g = UIImpactFeedbackGenerator(style: .light)
        g.impactOccurred()
    }

    static func medium() {
        let g = UIImpactFeedbackGenerator(style: .medium)
        g.impactOccurred()
    }

    static func selection() {
        let g = UISelectionFeedbackGenerator()
        g.selectionChanged()
    }

    static func success() {
        let g = UINotificationFeedbackGenerator()
        g.notificationOccurred(.success)
    }

    static func warning() {
        let g = UINotificationFeedbackGenerator()
        g.notificationOccurred(.warning)
    }
}
