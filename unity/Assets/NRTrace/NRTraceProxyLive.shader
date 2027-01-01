// NRTraceProxyLive (2027-01-01, RAVEN RR 0.1.1): the proxy material of the HDRP pass's tracer (NRTraceLive.raytrace). One proxy per
// scene material, its properties copied by OpenRRIndirectPass.MakeProxy. Started from NRTraceProxy.shader, which stays as it
// is (the training captures were made with it). New here: the emission map, Unlit materials with their texture, and the
// emission exposure weight taken with HDRP's live exposure (an emitter that HDRP keeps at the same brightness on screen
// changes its physical light when the exposure changes).
// Only a ray tracing pass ("NRTrace"): never rasterised. Approximations: no normal / detail maps (interpolated vertex
// normals), UV0 only, no subsurface / translucency; transparent surfaces: alpha-stochastic (no refraction) or, with
// refraction, passed through.
Shader "Hidden/NR/TraceProxyLive"
{
    Properties
    {
        _BaseColor("Base Color", Color) = (1, 1, 1, 1)
        _BaseColorMap("Base Map", 2D) = "white" {}
        _MaskMap("Mask Map", 2D) = "white" {}
        _EmissiveColorMap("Emissive Map", 2D) = "white" {}
        _Metallic("Metallic", Float) = 0
        _Smoothness("Smoothness", Float) = 0.5
        _MetallicRemap("Metallic remap", Vector) = (0, 1, 0, 0)
        _SmoothnessRemap("Smoothness remap", Vector) = (0, 1, 0, 0)
        _AORemap("AO remap", Vector) = (0, 1, 0, 0)
        [HDR] _EmissiveColor("Emissive", Color) = (0, 0, 0, 0)
        _EmissiveParams("Emissive params (exposure weight, albedo affects)", Vector) = (1, 0, 0, 0)
        _TransmittanceColor("Transmittance", Color) = (1, 1, 1, 1)
        _AlphaCutoff("Alpha cutoff", Float) = 0.5
        _Flags("Flags", Float) = 0
    }
    SubShader
    {
        Pass
        {
            Name "NRTrace"
            Tags { "LightMode" = "NRTrace" }

            HLSLPROGRAM
            #pragma raytracing nrtrace
            #include "UnityRayTracingMeshUtils.cginc"
            #include "NRTraceCommon.hlsl"

            #define NR_MAT_EMISSIVEMAP  16u     // _EmissiveColorMap is used
            #define NR_MAT_UNLIT        32u     // HDRP/Unlit: no reflection; base colour x map is the brightness on screen
            #define NR_MAT_EMISSIVEBASE 64u     // the emission map uses the base map's tiling

            Texture2D _BaseColorMap;
            SamplerState sampler_BaseColorMap;
            Texture2D _MaskMap;
            SamplerState sampler_MaskMap;
            Texture2D _EmissiveColorMap;
            SamplerState sampler_EmissiveColorMap;
            Texture2D<float4> _ExposureTexture;      // HDRP's live pre-exposure multiplier at (0, 0).x (global)

            cbuffer UnityPerMaterial
            {
            float4 _BaseColor;
            float4 _BaseColorMap_ST;
            float4 _MaskMap_ST;
            float4 _EmissiveColorMap_ST;
            float _Metallic;
            float _Smoothness;
            float4 _MetallicRemap;
            float4 _SmoothnessRemap;
            float4 _AORemap;
            float4 _EmissiveColor;
            float4 _EmissiveParams;   // x: exposure weight (1: physical, 0: constant brightness on screen), y: albedo affects emissive
            float4 _TransmittanceColor;
            float _AlphaCutoff;
            float _Flags;
            };

            float2 HitUV(NRAttributes a, out uint3 tri, out float3 bc)
            {
                tri = UnityRayTracingFetchTriangleIndices(PrimitiveIndex());
                bc = float3(1.0 - a.barycentrics.x - a.barycentrics.y, a.barycentrics.x, a.barycentrics.y);
                float2 uv = UnityRayTracingFetchVertexAttribute2(tri.x, kVertexAttributeTexCoord0) * bc.x +
                            UnityRayTracingFetchVertexAttribute2(tri.y, kVertexAttributeTexCoord0) * bc.y +
                            UnityRayTracingFetchVertexAttribute2(tri.z, kVertexAttributeTexCoord0) * bc.z;
                return uv;
            }

            // texture mip requested by the ray (payload.flags bits 8-11)
            float4 BaseColor(float2 uv, float lod)
            {
                return _BaseColor * _BaseColorMap.SampleLevel(sampler_BaseColorMap, uv * _BaseColorMap_ST.xy + _BaseColorMap_ST.zw, lod);
            }

            [shader("closesthit")]
            void ClosestHit(inout NRPayload p : SV_RayPayload, NRAttributes a : SV_IntersectionAttributes)
            {
                uint3 tri; float3 bc;
                float2 uv = HitUV(a, tri, bc);
                uint flags = (uint)_Flags;

                float3 nOS = UnityRayTracingFetchVertexAttribute3(tri.x, kVertexAttributeNormal) * bc.x +
                             UnityRayTracingFetchVertexAttribute3(tri.y, kVertexAttributeNormal) * bc.y +
                             UnityRayTracingFetchVertexAttribute3(tri.z, kVertexAttributeNormal) * bc.z;
                float3 p0 = UnityRayTracingFetchVertexAttribute3(tri.x, kVertexAttributePosition);
                float3 p1 = UnityRayTracingFetchVertexAttribute3(tri.y, kVertexAttributePosition);
                float3 p2 = UnityRayTracingFetchVertexAttribute3(tri.z, kVertexAttributePosition);
                float3x3 w2o = (float3x3)WorldToObject3x4();
                float3 ng = normalize(mul(cross(p1 - p0, p2 - p0), w2o));
                float3 n = normalize(mul(nOS, w2o));
                float3 d = WorldRayDirection();
                if (dot(ng, d) > 0) ng = -ng;            // face the incoming ray (two-sided shading)
                if (dot(n, ng) < 0) n = -n;

                float lod = (float)((p.flags >> 8) & 15u);
                float4 base = BaseColor(uv, lod);
                float metallic = _Metallic, smoothness = _Smoothness, ao = 1;
                if (flags & NR_MAT_MASKMAP)
                {
                    float4 m = _MaskMap.SampleLevel(sampler_MaskMap, uv * _BaseColorMap_ST.xy + _BaseColorMap_ST.zw, lod);
                    metallic = lerp(_MetallicRemap.x, _MetallicRemap.y, m.r);
                    smoothness = lerp(_SmoothnessRemap.x, _SmoothnessRemap.y, m.a);
                    ao = lerp(_AORemap.x, _AORemap.y, m.g);   // HDRP's path tracer scales the diffuse lobe by AO
                }
                bool unlit = (flags & NR_MAT_UNLIT) != 0;
                p.albedo = unlit ? 0 : saturate(base.rgb) * (1.0 - metallic) * ao;   // (an HDR colour: 1 at most, as in HDRP's G-buffer)
                p.pad0 = ao;
                p.layers = InstanceID();   // the renderer's rendering layer mask is passed as the instance id
                p.f0 = unlit ? 0 : lerp(float3(0.04, 0.04, 0.04), saturate(base.rgb), metallic);
                p.roughness = 1.0 - smoothness;
                p.normal = n;
                p.geomNormal = ng;
                float3 em = _EmissiveColor.rgb;
                float w = _EmissiveParams.x;
                float rcpExp = 1.0;
                if (w < 1.0 || unlit) rcpExp = 1.0 / max(_ExposureTexture.Load(int3(0, 0, 0)).x, 1e-7);
                if (max(em.r, max(em.g, em.b)) > 0)
                {
                    if (flags & NR_MAT_EMISSIVEMAP)
                    {
                        float4 st = (flags & NR_MAT_EMISSIVEBASE) ? _BaseColorMap_ST : _EmissiveColorMap_ST;
                        em *= _EmissiveColorMap.SampleLevel(sampler_EmissiveColorMap, uv * st.xy + st.zw, lod).rgb;
                    }
                    em *= lerp(rcpExp, 1.0, w) * lerp(float3(1, 1, 1), base.rgb, _EmissiveParams.y);
                }
                if (unlit) em += base.rgb * rcpExp;
                p.emission = em;
                p.hitT = RayTCurrent();
            }

            [shader("anyhit")]
            void AnyHit(inout NRPayload p : SV_RayPayload, NRAttributes a : SV_IntersectionAttributes)
            {
                uint flags = (uint)_Flags;
                if ((flags & (NR_MAT_CUTOUT | NR_MAT_TRANSPARENT)) == 0)
                {
                    if (p.flags & NR_RAY_SHADOW) p.transmit = 0;
                    return;
                }
                uint3 tri; float3 bc;
                float alpha = BaseColor(HitUV(a, tri, bc), (float)((p.flags >> 8) & 15u)).a;
                if ((flags & NR_MAT_CUTOUT) && alpha < _AlphaCutoff)
                {
                    IgnoreHit();
                    return;
                }
                if (flags & NR_MAT_TRANSPARENT)
                {
                    if (p.flags & NR_RAY_SHADOW)
                    {
                        // as HDRP's path tracer: refraction -> transmittance colour, otherwise 1 - opacity
                        p.transmit *= (flags & NR_MAT_REFRACTION) ? _TransmittanceColor.rgb : (1.0 - alpha);
                        if (max(p.transmit.r, max(p.transmit.g, p.transmit.b)) > 0) IgnoreHit();
                        return;
                    }
                    if (flags & NR_MAT_REFRACTION) { IgnoreHit(); return; }
                    uint s = p.seed ^ NRHash(PrimitiveIndex() * 9781u + asuint(RayTCurrent()));
                    if (NRRand(s) >= alpha) IgnoreHit();
                    return;
                }
                if (p.flags & NR_RAY_SHADOW) p.transmit = 0;
            }
            ENDHLSL
        }
    }
}
