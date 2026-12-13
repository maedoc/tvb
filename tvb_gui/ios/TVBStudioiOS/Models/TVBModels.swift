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
    case data = 0
    case model = 1
    case explore = 2
    case visualize = 3
    case queue = 4

    var title: String {
        switch self {
        case .data: return "Data"
        case .model: return "Model"
        case .explore: return "Explore"
        case .visualize: return "Visualize"
        case .queue: return "Queue"
        }
    }

    var systemImage: String {
        switch self {
        case .data: return "folder"
        case .model: return "cpu"
        case .explore: return "slider.horizontal.3"
        case .visualize: return "brain.head.profile"
        case .queue: return "list.bullet.rectangle"
        }
    }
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
