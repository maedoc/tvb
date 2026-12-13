//
//  BrainMetalView.swift
//  TVBStudioiOS
//

import MetalKit
import simd
import SwiftUI
import UIKit

struct BrainMetalView: UIViewRepresentable {
    var payload: TVBBrainMeshPayload?
    var dynamicVertexData: Data?
    var wireframe: Bool
    var isPlaying: Bool
    var colorScheme: ColorScheme
    var onPickRay: (_ origin: SIMD3<Float>, _ direction: SIMD3<Float>) -> Void

    func makeCoordinator() -> Coordinator {
        Coordinator(onPickRay: onPickRay)
    }

    func makeUIView(context: Context) -> MTKView {
        let view = MTKView()
        view.device = MTLCreateSystemDefaultDevice()
        view.colorPixelFormat = .bgra8Unorm
        view.depthStencilPixelFormat = .depth32Float
        view.sampleCount = 1
        view.preferredFramesPerSecond = 60
        view.enableSetNeedsDisplay = false
        view.isPaused = false
        view.isMultipleTouchEnabled = true
        view.delegate = context.coordinator

        context.coordinator.configure(view: view)
        context.coordinator.attachGestures(to: view)
        return view
    }

    func updateUIView(_ uiView: MTKView, context: Context) {
        let c = context.coordinator
        c.onPickRay = onPickRay
        c.wireframe = wireframe
        c.isDarkMode = (colorScheme == .dark)
        uiView.preferredFramesPerSecond = isPlaying ? 60 : 60

        if let p = payload, c.lastPayload !== p {
            c.uploadFullPayload(p)
        } else if let dyn = dynamicVertexData, c.lastDynamicBytesCount != dyn.count || c.lastDynamicData != dyn {
            c.updateVertexColors(dyn)
        }
    }

    // MARK: - Metal Renderer & Multitouch Coordinator

    final class Coordinator: NSObject, MTKViewDelegate, UIGestureRecognizerDelegate {
        struct Uniforms {
            var mvp: simd_float4x4
            var lightDir: SIMD4<Float>
            var viewDir: SIMD4<Float>
            var tintAndAlpha: SIMD4<Float>
        }

        var onPickRay: (_ origin: SIMD3<Float>, _ direction: SIMD3<Float>) -> Void
        var wireframe: Bool = false
        var isDarkMode: Bool = false

        weak var mtkView: MTKView?
        private var device: MTLDevice?
        private var commandQueue: MTLCommandQueue?
        private var pipelineState: MTLRenderPipelineState?
        private var depthState: MTLDepthStencilState?

        private var triVertexBuffer: MTLBuffer?
        private var triIndexBuffer: MTLBuffer?
        private var lineVertexBuffer: MTLBuffer?
        private var triIndexCount: Int = 0
        private var lineVertexCount: Int = 0

        weak var lastPayload: TVBBrainMeshPayload?
        var lastDynamicData: Data?
        var lastDynamicBytesCount: Int = 0

        // Orbit camera state
        private var center = SIMD3<Float>(0, 0, 0)
        private var defaultDistance: Float = 260
        private var yaw: Float = 0.65
        private var pitch: Float = 0.25
        private var distance: Float = 260
        private var panOffset = SIMD3<Float>(0, 0, 0)
        private var yawVelocity: Float = 0
        private var pitchVelocity: Float = 0
        private var lastViewportSize = CGSize(width: 1, height: 1)

        init(onPickRay: @escaping (_ origin: SIMD3<Float>, _ direction: SIMD3<Float>) -> Void) {
            self.onPickRay = onPickRay
            super.init()
        }

        func configure(view: MTKView) {
            self.mtkView = view
            guard let dev = view.device else { return }
            self.device = dev
            self.commandQueue = dev.makeCommandQueue()

            guard let lib = dev.makeDefaultLibrary(),
                  let vfn = lib.makeFunction(name: "brain_vertex_main"),
                  let ffn = lib.makeFunction(name: "brain_fragment_main") else { return }

            let desc = MTLRenderPipelineDescriptor()
            desc.vertexFunction = vfn
            desc.fragmentFunction = ffn
            desc.colorAttachments[0].pixelFormat = view.colorPixelFormat
            desc.colorAttachments[0].isBlendingEnabled = true
            desc.colorAttachments[0].sourceRGBBlendFactor = .sourceAlpha
            desc.colorAttachments[0].destinationRGBBlendFactor = .oneMinusSourceAlpha
            desc.depthAttachmentPixelFormat = view.depthStencilPixelFormat
            self.pipelineState = try? dev.makeRenderPipelineState(descriptor: desc)

            let depthDesc = MTLDepthStencilDescriptor()
            depthDesc.depthCompareFunction = .less
            depthDesc.isDepthWriteEnabled = true
            self.depthState = dev.makeDepthStencilState(descriptor: depthDesc)
        }

        func attachGestures(to view: MTKView) {
            let orbitPan = UIPanGestureRecognizer(target: self, action: #selector(handleOrbitPan(_:)))
            orbitPan.minimumNumberOfTouches = 1
            orbitPan.maximumNumberOfTouches = 1
            orbitPan.delegate = self

            let twoFingerPan = UIPanGestureRecognizer(target: self, action: #selector(handleTranslatePan(_:)))
            twoFingerPan.minimumNumberOfTouches = 2
            twoFingerPan.maximumNumberOfTouches = 2
            twoFingerPan.delegate = self

            let pinch = UIPinchGestureRecognizer(target: self, action: #selector(handlePinch(_:)))
            pinch.delegate = self

            let doubleTap = UITapGestureRecognizer(target: self, action: #selector(handleDoubleTap(_:)))
            doubleTap.numberOfTapsRequired = 2

            let singleTap = UITapGestureRecognizer(target: self, action: #selector(handleSingleTap(_:)))
            singleTap.numberOfTapsRequired = 1
            singleTap.require(toFail: doubleTap)

            view.addGestureRecognizer(orbitPan)
            view.addGestureRecognizer(twoFingerPan)
            view.addGestureRecognizer(pinch)
            view.addGestureRecognizer(doubleTap)
            view.addGestureRecognizer(singleTap)
        }

        func gestureRecognizer(_ gestureRecognizer: UIGestureRecognizer,
                               shouldRecognizeSimultaneouslyWith other: UIGestureRecognizer) -> Bool {
            (gestureRecognizer is UIPinchGestureRecognizer && other is UIPanGestureRecognizer) ||
            (gestureRecognizer is UIPanGestureRecognizer && other is UIPinchGestureRecognizer)
        }

        func uploadFullPayload(_ payload: TVBBrainMeshPayload) {
            guard let dev = device else { return }
            let isFirstMesh = (lastPayload == nil)
            lastPayload = payload
            lastDynamicData = nil
            lastDynamicBytesCount = 0

            center = SIMD3<Float>(payload.centerX, payload.centerY, payload.centerZ)
            let aspect: Float = {
                if let b = mtkView?.bounds, b.height > 1 {
                    return Float(b.width / b.height)
                }
                return 0.62
            }()
            let aspectScale = 1.0 / max(0.5, min(1.0, aspect))
            defaultDistance = max(90.0, payload.boundingRadius * 2.35 * aspectScale)
            if isFirstMesh {
                distance = defaultDistance
                panOffset = .zero
            }

            if payload.triVerticesData.count > 0 {
                triVertexBuffer = payload.triVerticesData.withUnsafeBytes { ptr in
                    dev.makeBuffer(bytes: ptr.baseAddress!, length: payload.triVerticesData.count, options: .storageModeShared)
                }
            } else {
                triVertexBuffer = nil
            }
            if payload.triIndicesData.count > 0 {
                triIndexBuffer = payload.triIndicesData.withUnsafeBytes { ptr in
                    dev.makeBuffer(bytes: ptr.baseAddress!, length: payload.triIndicesData.count, options: .storageModeShared)
                }
                triIndexCount = Int(payload.triIndexCount)
            } else {
                triIndexBuffer = nil
                triIndexCount = 0
            }
            if payload.lineVerticesData.count > 0 {
                lineVertexBuffer = payload.lineVerticesData.withUnsafeBytes { ptr in
                    dev.makeBuffer(bytes: ptr.baseAddress!, length: payload.lineVerticesData.count, options: .storageModeShared)
                }
                lineVertexCount = Int(payload.lineVertexCount)
            } else {
                lineVertexBuffer = nil
                lineVertexCount = 0
            }
        }

        func updateVertexColors(_ data: Data) {
            guard let buf = triVertexBuffer, buf.length == data.count else { return }
            lastDynamicData = data
            lastDynamicBytesCount = data.count
            data.withUnsafeBytes { ptr in
                if let base = ptr.baseAddress {
                    memcpy(buf.contents(), base, data.count)
                }
            }
        }

        // MARK: - Gesture Handlers

        @objc private func handleOrbitPan(_ g: UIPanGestureRecognizer) {
            let t = g.translation(in: g.view)
            g.setTranslation(.zero, in: g.view)
            yaw -= Float(t.x) * 0.0085
            pitch = max(-1.48, min(1.48, pitch + Float(t.y) * 0.0085))
            if g.state == .ended {
                let v = g.velocity(in: g.view)
                yawVelocity = -Float(v.x) * 0.00014
                pitchVelocity = Float(v.y) * 0.00014
            } else {
                yawVelocity = 0
                pitchVelocity = 0
            }
        }

        @objc private func handleTranslatePan(_ g: UIPanGestureRecognizer) {
            let t = g.translation(in: g.view)
            g.setTranslation(.zero, in: g.view)
            let scale = distance * 0.0018
            let right = SIMD3<Float>(-sin(yaw), cos(yaw), 0)
            let up = SIMD3<Float>(0, 0, 1)
            panOffset -= right * Float(t.x) * scale
            panOffset += up * Float(t.y) * scale
        }

        @objc private func handlePinch(_ g: UIPinchGestureRecognizer) {
            let s = Float(g.scale)
            g.scale = 1.0
            distance = max(35.0, min(1200.0, distance / max(0.2, s)))
        }

        @objc private func handleDoubleTap(_ g: UITapGestureRecognizer) {
            yaw = 0.65
            pitch = 0.25
            distance = defaultDistance
            panOffset = .zero
            yawVelocity = 0
            pitchVelocity = 0
            Haptics.light()
        }

        @objc private func handleSingleTap(_ g: UITapGestureRecognizer) {
            guard let view = g.view else { return }
            let pt = g.location(in: view)
            let w = Float(max(1.0, view.bounds.width))
            let h = Float(max(1.0, view.bounds.height))
            let ndcX = (2.0 * Float(pt.x) / w) - 1.0
            let ndcY = 1.0 - (2.0 * Float(pt.y) / h)

            let (eye, mvp) = currentCamera(aspect: w / h)
            let invMVP = mvp.inverse
            let nearClip = invMVP * SIMD4<Float>(ndcX, ndcY, 0.0, 1.0)
            let farClip = invMVP * SIMD4<Float>(ndcX, ndcY, 1.0, 1.0)
            let nearW = SIMD3<Float>(nearClip.x, nearClip.y, nearClip.z) / max(1e-6, nearClip.w)
            let farW = SIMD3<Float>(farClip.x, farClip.y, farClip.z) / max(1e-6, farClip.w)
            let dir = simd_normalize(farW - nearW)
            onPickRay(eye, dir)
        }

        // MARK: - Camera & Rendering

        private func currentCamera(aspect: Float) -> (SIMD3<Float>, simd_float4x4) {
            let target = center + panOffset
            let eye = target + SIMD3<Float>(
                distance * cos(pitch) * cos(yaw),
                distance * cos(pitch) * sin(yaw),
                distance * sin(pitch)
            )
            let proj = Self.perspectiveMetal(fovY: 45.0 * .pi / 180.0, aspect: max(0.1, aspect), nearZ: 1.0, farZ: 2400.0)
            let view = Self.lookAt(eye: eye, center: target, up: SIMD3<Float>(0, 0, 1))
            return (eye, proj * view)
        }

        func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {
            lastViewportSize = size
        }

        func draw(in view: MTKView) {
            // Apply gentle inertial damping after orbit flick
            if abs(yawVelocity) > 0.0002 || abs(pitchVelocity) > 0.0002 {
                yaw += yawVelocity
                pitch = max(-1.48, min(1.48, pitch + pitchVelocity))
                yawVelocity *= 0.90
                pitchVelocity *= 0.90
            }

            if isDarkMode {
                view.clearColor = MTLClearColor(red: 0.07, green: 0.08, blue: 0.10, alpha: 1.0)
            } else {
                view.clearColor = MTLClearColor(red: 0.95, green: 0.96, blue: 0.98, alpha: 1.0)
            }

            guard let drawable = view.currentDrawable,
                  let rpd = view.currentRenderPassDescriptor,
                  let cmdBuf = commandQueue?.makeCommandBuffer(),
                  let enc = cmdBuf.makeRenderCommandEncoder(descriptor: rpd),
                  let pipe = pipelineState,
                  let depth = depthState else { return }

            let aspect = Float(max(1.0, view.drawableSize.width) / max(1.0, view.drawableSize.height))
            let target = center + panOffset
            let (eye, mvp) = currentCamera(aspect: aspect)
            let viewDir = simd_normalize(eye - target)
            let lightDir = simd_normalize(eye - target + SIMD3<Float>(40, 30, 80))

            enc.setRenderPipelineState(pipe)
            enc.setDepthStencilState(depth)

            if let vb = triVertexBuffer, let ib = triIndexBuffer, triIndexCount > 0 {
                var u = Uniforms(
                    mvp: mvp,
                    lightDir: SIMD4<Float>(lightDir.x, lightDir.y, lightDir.z, 1.0),
                    viewDir: SIMD4<Float>(viewDir.x, viewDir.y, viewDir.z, 0.0),
                    tintAndAlpha: SIMD4<Float>(0.55, 0.78, 1.0, 1.0)
                )
                enc.setTriangleFillMode(wireframe ? .lines : .fill)
                enc.setVertexBuffer(vb, offset: 0, index: 0)
                enc.setVertexBytes(&u, length: MemoryLayout<Uniforms>.stride, index: 1)
                enc.setFragmentBytes(&u, length: MemoryLayout<Uniforms>.stride, index: 1)
                enc.drawIndexedPrimitives(type: .triangle,
                                          indexCount: triIndexCount,
                                          indexType: .uint32,
                                          indexBuffer: ib,
                                          indexBufferOffset: 0)
            }

            if let lb = lineVertexBuffer, lineVertexCount > 1 {
                var u = Uniforms(
                    mvp: mvp,
                    lightDir: SIMD4<Float>(lightDir.x, lightDir.y, lightDir.z, 0.0),
                    viewDir: SIMD4<Float>(viewDir.x, viewDir.y, viewDir.z, 0.0),
                    tintAndAlpha: SIMD4<Float>(1.0, 1.0, 1.0, 0.85)
                )
                enc.setTriangleFillMode(.fill)
                enc.setVertexBuffer(lb, offset: 0, index: 0)
                enc.setVertexBytes(&u, length: MemoryLayout<Uniforms>.stride, index: 1)
                enc.setFragmentBytes(&u, length: MemoryLayout<Uniforms>.stride, index: 1)
                enc.drawPrimitives(type: .line, vertexStart: 0, vertexCount: lineVertexCount)
            }

            enc.endEncoding()
            cmdBuf.present(drawable)
            cmdBuf.commit()
        }

        private static func perspectiveMetal(fovY: Float, aspect: Float, nearZ: Float, farZ: Float) -> simd_float4x4 {
            let ys = 1.0 / tan(fovY * 0.5)
            let xs = ys / aspect
            let zs = farZ / (nearZ - farZ)
            return simd_float4x4(columns: (
                SIMD4<Float>(xs, 0, 0, 0),
                SIMD4<Float>(0, ys, 0, 0),
                SIMD4<Float>(0, 0, zs, -1),
                SIMD4<Float>(0, 0, zs * nearZ, 0)
            ))
        }

        private static func lookAt(eye: SIMD3<Float>, center: SIMD3<Float>, up: SIMD3<Float>) -> simd_float4x4 {
            let z = simd_normalize(eye - center)
            let x = simd_normalize(simd_cross(up, z))
            let y = simd_cross(z, x)
            return simd_float4x4(columns: (
                SIMD4<Float>(x.x, y.x, z.x, 0),
                SIMD4<Float>(x.y, y.y, z.y, 0),
                SIMD4<Float>(x.z, y.z, z.z, 0),
                SIMD4<Float>(-simd_dot(x, eye), -simd_dot(y, eye), -simd_dot(z, eye), 1)
            ))
        }
    }
}
