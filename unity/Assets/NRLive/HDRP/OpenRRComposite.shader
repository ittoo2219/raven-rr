Shader "Hidden/OpenRR/HDRPComposite"
{
    SubShader
    {
        Tags { "RenderPipeline" = "HDRenderPipeline" }
        Cull Off ZWrite Off ZTest Always

        HLSLINCLUDE
        #pragma target 4.5
        #include "Packages/com.unity.render-pipelines.core/ShaderLibrary/Common.hlsl"

        #define OW 640
        #define OH 360

        Texture2D<float4> _GNormal;    // rgb world normal 0..1, a device depth
        Texture2D<float4> _GAlbedo;    // rgb diffuseColor, a smoothness
        Texture2D<float4> _GSpec;      // rgb f0, a material AO
        Texture2D<float4> _LoD;        // 640x360 indirect diffuse (bottom-up)
        Texture2D<float4> _LoS;        // 640x360 indirect specular (bottom-up)
        Texture2D<float4> _ExposureTexture; // HDRP live pre-exposure multiplier at (0,0).x

        float4x4 _ORR_W2C;
        float4 _ORR_Cam;       // near, far, tan(fov_x / 2), tan(fov_y / 2)
        float4 _ORR_Res;       // screenFW, screenFH, traceExposure, indirectScale
        float4 _ORR_GB;        // gbW (1280), gbH (720), 0, 0
        float4 _ORR_Split;     // splitX_px, mode (0=add, 1=split direct|add, 2=indirectOnly), useMatAO, 0

        struct Varyings
        {
            float4 posCS : SV_POSITION;
        };

        Varyings Vert(uint vid : SV_VertexID)
        {
            Varyings o;
            float2 uv = float2((vid << 1) & 2, vid & 2);
            o.posCS = float4(uv * 2.0 - 1.0, 0.0, 1.0);
            return o;
        }

        float3 EnvBRDFApprox(float3 f0, float perceptualRoughness, float NoV)
        {
            const float4 c0 = float4(-1, -0.0275, -0.572, 0.022);
            const float4 c1 = float4(1, 0.0425, 1.04, -0.04);
            float4 r = perceptualRoughness * c0 + c1;
            float a004 = min(r.x * r.x, exp2(-9.28 * NoV)) * r.x + r.y;
            float2 AB = float2(-1.04, 1.04) * a004 + r.zw;
            return f0 * AB.x + AB.y;
        }

        float3 ViewPos(uint2 q, float dev)
        {
            float z = _ORR_Cam.x * _ORR_Cam.y / (_ORR_Cam.x + dev * (_ORR_Cam.y - _ORR_Cam.x));
            float2 ndc = float2((q.x + 0.5) / _ORR_GB.x * 2.0 - 1.0, (q.y + 0.5) / _ORR_GB.y * 2.0 - 1.0);
            return float3(ndc.x * _ORR_Cam.z * z, ndc.y * _ORR_Cam.w * z, -z);
        }

        float3 ViewNormal(uint2 q)
        {
            return normalize(mul((float3x3)_ORR_W2C, _GNormal.Load(int3(q, 0)).rgb * 2.0 - 1.0));
        }

        float3 EvalIndirect(float2 screenPos, out float geo)
        {
            const int GBW = (int)_ORR_GB.x;
            const int GBH = (int)_ORR_GB.y;
            const float2 uv = screenPos / _ORR_Res.xy;
            const uint2 q = min((uint2)(uv * _ORR_GB.xy), uint2(GBW - 1, GBH - 1));
            const float4 gn = _GNormal.Load(int3(q, 0));
            const float dev = gn.a;
            if (dev <= 0.0) { geo = 0.0; return 0.0; }
            geo = 1.0;

            const float3 P = ViewPos(q, dev);
            const float3 N = normalize(mul((float3x3)_ORR_W2C, gn.rgb * 2.0 - 1.0));
            const float sigma = 0.01 * -P.z + 0.002;

            const uint2 t0 = q >> 1;
            const float2 f = float2(q & 1) * 0.5;

            float wSum = 0.0, wBest = -1.0;
            float3 sd = 0.0, ss = 0.0, bd = 0.0, bs = 0.0;
            [unroll]
            for (uint k = 0; k < 4; k++)
            {
                const uint2 o = uint2(k & 1, k >> 1);
                const float wb = (o.x ? f.x : 1.0 - f.x) * (o.y ? f.y : 1.0 - f.y);
                const uint2 t = min(t0 + o, uint2(OW - 1, OH - 1));
                const uint2 qs = 2 * t;
                const float devS = _GNormal.Load(int3(qs, 0)).a;
                if (devS <= 0.0) continue;
                const float3 Ns = ViewNormal(qs);
                const float dp = abs(dot(Ns, P - ViewPos(qs, devS))) / sigma;
                const float wg = exp(-dp * dp) * pow(saturate(dot(N, Ns)), 8.0);
                const float3 ld = _LoD.Load(int3(t, 0)).rgb;
                const float3 ls = _LoS.Load(int3(t, 0)).rgb;
                if (wg > wBest) { wBest = wg; bd = ld; bs = ls; }
                sd += wb * wg * ld;
                ss += wb * wg * ls;
                wSum += wb * wg;
            }
            const float3 Ld = wSum > 1e-4 ? sd / wSum : bd;
            const float3 Ls = wSum > 1e-4 ? ss / wSum : bs;

            const float4 ga = _GAlbedo.Load(int3(q, 0));
            const float4 gs = _GSpec.Load(int3(q, 0));
            const float matAO = lerp(1.0, saturate(gs.a), _ORR_Split.z);
            const float3 cd = saturate(ga.rgb) * matAO;
            const float pr = saturate(1.0 - ga.a);
            const float3 V = normalize(-P);
            const float NoV = max(dot(N, V), 1e-4);
            const float3 Espec = EnvBRDFApprox(saturate(gs.rgb), pr, NoV) * (max(gs.r, max(gs.g, gs.b)) > 1e-3 ? 1.0 : 0.0);

            // Convert from traceExposure units -> HDRP's live pre-exposed cameraColorBuffer units!
            const float liveExp = max(_ExposureTexture.Load(int3(0, 0, 0)).x, 1e-7);
            const float expScale = (liveExp / max(_ORR_Res.z, 1e-7)) * _ORR_Res.w;
            float3 ind = max(cd * Ld + Espec * Ls, 0.0) * expScale;
            if (any(isnan(ind) || isinf(ind))) return 0.0;
            // Hue-preserving pre-exposed ceiling: indirect GI/reflections never exceed 25x white,
            // preventing any moving-disocclusion outlier from triggering whole-screen Bloom or Auto-Exposure flashes.
            const float indLum = dot(ind, float3(0.2126, 0.7152, 0.0722));
            if (indLum > 25.0) ind *= 25.0 / indLum;
            return ind;
        }
        ENDHLSL

        // Pass 0: Additive composite onto HDRP cameraColorBuffer (preserves HDRP Direct + Emissive + Sky!)
        Pass
        {
            Name "OpenRRAdditive"
            Blend One One

            HLSLPROGRAM
            #pragma vertex Vert
            #pragma fragment FragAdd

            float4 FragAdd(Varyings i) : SV_Target
            {
                const uint2 sp = (uint2)i.posCS.xy;
                if ((int)sp.x >= (int)_ORR_Res.x || (int)sp.y >= (int)_ORR_Res.y) return 0;
                // Split mode: left side shows HDRP Direct Only (0 indirect added), right side adds Open RR
                if (_ORR_Split.y > 0.5 && _ORR_Split.y < 1.5)
                {
                    if ((int)sp.x == (int)_ORR_Split.x) return float4(10, 10, 10, 0);
                    if ((int)sp.x < (int)_ORR_Split.x) return 0;
                }
                float geo;
                float3 ind = EvalIndirect(i.posCS.xy, geo);
                return float4(ind * geo, 0.0);
            }
            ENDHLSL
        }

        // Pass 1: Indirect-only debug visualization (replaces opaque pixels, keeps sky)
        Pass
        {
            Name "OpenRRIndirectOnly"
            Blend One Zero

            HLSLPROGRAM
            #pragma vertex Vert
            #pragma fragment FragOnly

            float4 FragOnly(Varyings i) : SV_Target
            {
                const uint2 sp = (uint2)i.posCS.xy;
                if ((int)sp.x >= (int)_ORR_Res.x || (int)sp.y >= (int)_ORR_Res.y) discard;
                float geo;
                float3 ind = EvalIndirect(i.posCS.xy, geo);
                if (geo < 0.5) discard;
                return float4(ind, 1.0);
            }
            ENDHLSL
        }
    }
}
