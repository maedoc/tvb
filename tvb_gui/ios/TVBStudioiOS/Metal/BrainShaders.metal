//
//  BrainShaders.metal
//  TVBStudioiOS
//

#include <metal_stdlib>
using namespace metal;

struct BrainVertexIn {
    packed_float3 position;
    packed_float3 normal;
    packed_float3 color;
};

struct BrainUniforms {
    float4x4 mvp;
    float4 lightDir;      // xyz = light direction (world), w = lit flag (1.0 = lit, 0.0 = unlit)
    float4 viewDir;       // xyz = camera forward/eye direction (world)
    float4 tintAndAlpha;  // rgb = optional rim tint, a = alpha
};

struct BrainVertexOut {
    float4 position [[position]];
    float3 normal;
    float3 color;
};

vertex BrainVertexOut brain_vertex_main(const device BrainVertexIn *vertices [[buffer(0)]],
                                        constant BrainUniforms &u [[buffer(1)]],
                                        uint vid [[vertex_id]]) {
    BrainVertexIn v = vertices[vid];
    BrainVertexOut out;
    out.position = u.mvp * float4(float3(v.position), 1.0);
    out.normal = float3(v.normal);
    out.color = float3(v.color);
    return out;
}

fragment float4 brain_fragment_main(BrainVertexOut in [[stage_in]],
                                    constant BrainUniforms &u [[buffer(1)]]) {
    if (u.lightDir.w < 0.5) {
        return float4(in.color, u.tintAndAlpha.a);
    }

    float3 n = normalize(in.normal);
    float3 l = normalize(u.lightDir.xyz);
    float3 v = normalize(u.viewDir.xyz);

    // Two-sided cortical shading + soft rim + gentle Blinn-Phong highlight for sulcal depth
    float ndl = abs(dot(n, l));
    float3 h = normalize(l + v);
    float spec = pow(max(abs(dot(n, h)), 0.0), 28.0) * 0.16;
    float rim = pow(1.0 - max(abs(dot(n, v)), 0.0), 2.4) * 0.22;

    float3 lit = in.color * (0.34 + 0.68 * ndl) + float3(spec) + u.tintAndAlpha.rgb * rim;
    return float4(clamp(lit, 0.0, 1.0), u.tintAndAlpha.a);
}
