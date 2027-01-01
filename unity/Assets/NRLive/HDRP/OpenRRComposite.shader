Shader "Hidden/OpenRR/HDRPComposite"
{
    SubShader
    {
        Tags { "RenderPipeline" = "HDRenderPipeline" }
        Cull Off ZWrite Off ZTest Always

        HLSLINCLUDE
        #pragma target 4.5
        #include "Packages/com.unity.render-pipelines.core/ShaderLibrary/Common.hlsl"
        #include "Packages/com.unity.render-pipelines.core/ShaderLibrary/TextureXR.hlsl"
        #include "Packages/com.unity.render-pipelines.core/ShaderLibrary/Packing.hlsl"

        #define OW 640
        #define OH 360

        Texture2D<float4> _GNormal;    // rgb world normal 0..1, a device depth
        Texture2D<float4> _GAlbedo;    // rgb diffuseColor, a smoothness
        Texture2D<float4> _GSpec;      // rgb f0, a material AO
        Texture2D<float4> _LoD;        // 640x360 indirect diffuse (bottom-up)
        Texture2D<float4> _LoS;        // 640x360 indirect specular (bottom-up)
        Texture2D<float4> _ExposureTexture; // HDRP live pre-exposure multiplier at (0,0).x
        // HDRP's table of its material's lobes (global; x: sqrt(N.V), y: perceptual roughness), for the two factors HDRP puts on
        // its own indirect light (missing in 0.1.0):
        //   .y: the energy the single-scattering GGX lobe reflects with a specular colour of 1 -> the light that leaves after
        //       more than one bounce between the microfacets (+10 % at roughness 0.5, 1.3-1.4x at 0.7, up to 2x at 0.9 on metals)
        //   .z + 0.5: what HDRP's diffuse lobe reflects of uniform light relative to a Lambert one (0.9 on smooth surfaces)
        Texture2D<float4> _PreIntegratedFGD_GGXDisneyDiffuse;
        SamplerState s_linear_clamp_sampler;
        // Full-resolution composite: HDRP's camera depth (device, reversed Z) and normal buffer, at the size of the screen and with
        // the camera's TAA jitter. Every screen pixel then has its own surface to gather the 640 x 360 light on, so TAA / DLSS can
        // smooth the edges; with the 1280 x 720 G-buffer's own texels (_ORR_GB.z = 0, 0.1.0) thin far geometry lit by indirect
        // light only had stair steps that stayed.
        TEXTURE2D_X(_FullDepth);
        TEXTURE2D_X(_FullNormal);

        float4x4 _ORR_W2C;
        float4 _ORR_Cam;       // near, far, tan(fov_x / 2), tan(fov_y / 2)
        float4 _ORR_Res;       // screenFW, screenFH, traceExposure, indirectScale
        float4 _ORR_GB;        // gbW (1280), gbH (720), full-resolution composite (1 / 0), HDRP's material factors (1 / 0)
        float4 _ORR_Shift;     // xy: off-centre projection, added to the view ray's slopes (lens shift); 0 when centred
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

        // the fit the tracer divided by (NRTraceLive.raytrace, with its source)
        float3 EnvBRDFApprox(float3 f0, float perceptualRoughness, float NoV)
        {
            const float4 c0 = float4(-1, -0.0275, -0.572, 0.022);
            const float4 c1 = float4(1, 0.0425, 1.04, -0.04);
            float4 r = perceptualRoughness * c0 + c1;
            float a004 = min(r.x * r.x, exp2(-9.28 * NoV)) * r.x + r.y;
            float2 AB = float2(-1.04, 1.04) * a004 + r.zw;
            return f0 * AB.x + AB.y;
        }

        // x: the fraction of the light a GGX lobe with specular colour 1 reflects in one bounce; y: the diffuse lobe's factor
        float2 HdrpLobes(float NoV, float perceptualRoughness)
        {
            const float2 c = float2(sqrt(saturate(NoV)), perceptualRoughness) * (63.0 / 64.0) + 0.5 / 64.0;   // a 64 x 64 table
            const float2 t = _PreIntegratedFGD_GGXDisneyDiffuse.SampleLevel(s_linear_clamp_sampler, c, 0).yz;
            if (t.x > 0.1) return float2(t.x, t.y + 0.5);
            return float2(EnvBRDFApprox(1.0, perceptualRoughness, NoV).x, 1.0);   // (the table is not there: an analytic fit)
        }

        // view-space position of G-buffer pixel coordinates g (the centre of texel q: g = q; may be fractional)
        float3 ViewPosF(float2 g, float dev)
        {
            float z = _ORR_Cam.x * _ORR_Cam.y / (_ORR_Cam.x + dev * (_ORR_Cam.y - _ORR_Cam.x));
            float2 ndc = float2((g.x + 0.5) / _ORR_GB.x * 2.0 - 1.0, (g.y + 0.5) / _ORR_GB.y * 2.0 - 1.0);
            return float3((ndc.x * _ORR_Cam.z + _ORR_Shift.x) * z, (ndc.y * _ORR_Cam.w + _ORR_Shift.y) * z, -z);
        }
        float3 ViewPos(uint2 q, float dev) { return ViewPosF(float2(q), dev); }

        float3 ViewNormal(uint2 q)
        {
            return normalize(mul((float3x3)_ORR_W2C, _GNormal.Load(int3(q, 0)).rgb * 2.0 - 1.0));
        }

        float3 EvalIndirect(float2 screenPos, out float geo)
        {
            const int GBW = (int)_ORR_GB.x;
            const int GBH = (int)_ORR_GB.y;
            const float2 uv = screenPos / _ORR_Res.xy;
            uint2 q = min((uint2)(uv * _ORR_GB.xy), uint2(GBW - 1, GBH - 1));
            float dev = 0.0;
            float3 P = 0.0, N = float3(0.0, 0.0, 1.0);
            uint2 t0 = 0;
            float2 f = 0.0;
            [branch]
            if (_ORR_GB.z > 0.5)
            {
                dev = LOAD_TEXTURE2D_X(_FullDepth, (uint2)screenPos).r;
                if (dev <= 0.0) { geo = 0.0; return 0.0; }
                const float3 nW = UnpackNormalOctQuadEncode(Unpack888ToFloat2(LOAD_TEXTURE2D_X(_FullNormal, (uint2)screenPos).rgb) * 2.0 - 1.0);
                N = normalize(mul((float3x3)_ORR_W2C, nW));
                const float2 g = uv * _ORR_GB.xy - 0.5;   // this pixel in G-buffer texels (texel centres at whole numbers)
                P = ViewPosF(g, dev);
                // the material: of the 4 G-buffer texels around, the one that is most likely on this pixel's surface (the normal counts less than
                // the place: on a bumpy surface it differs from texel to texel)
                const float sg = 0.01 * -P.z + 0.002;
                const int2 i0 = (int2)floor(g);
                const uint2 qn = q;                       // the nearest one: taken unless another one fits clearly better (on a flat wall all four fit
                                                          // alike, and rounding would pick another one in every frame: a texture would crawl)
                float best = 1e30;
                [unroll]
                for (uint m = 0; m < 4; m++)
                {
                    const uint2 c = (uint2)clamp(i0 + int2(m & 1, m >> 1), int2(0, 0), int2(GBW - 1, GBH - 1));
                    const float4 gc = _GNormal.Load(int3(c, 0));
                    if (gc.a <= 0.0) continue;
                    const float3 Nc = normalize(mul((float3x3)_ORR_W2C, gc.rgb * 2.0 - 1.0));
                    const float sc = abs(dot(N, P - ViewPos(c, gc.a))) / sg + (1.0 - saturate(dot(N, Nc))) * 2.0 - (all(c == qn) ? 0.25 : 0.0);
                    if (sc < best) { best = sc; q = c; }
                }
                const float2 tp = max(g * 0.5, 0.0);      // light pixel t was traced at the centre of G-buffer texel 2 t
                t0 = min((uint2)tp, uint2(OW - 1, OH - 1));
                f = tp - t0;
            }
            else
            {
                const float4 gn = _GNormal.Load(int3(q, 0));
                dev = gn.a;
                if (dev <= 0.0) { geo = 0.0; return 0.0; }
                P = ViewPos(q, dev);
                N = normalize(mul((float3x3)_ORR_W2C, gn.rgb * 2.0 - 1.0));
                t0 = q >> 1;
                f = float2(q & 1) * 0.5;
            }
            geo = 1.0;
            const float sigma = 0.01 * -P.z + 0.002;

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
            float3 cd = saturate(ga.rgb) * matAO;
            const float pr = saturate(1.0 - ga.a);
            const float3 V = normalize(-P);
            const float NoV = max(dot(N, V), 1e-4);
            const float3 f0 = saturate(gs.rgb);
            float3 Espec = EnvBRDFApprox(f0, pr, NoV) * (max(gs.r, max(gs.g, gs.b)) > 1e-3 ? 1.0 : 0.0);
            if (_ORR_GB.w > 0.5)
            {
                const float2 lobes = HdrpLobes(NoV, pr);
                Espec *= 1.0 + f0 * (1.0 / lobes.x - 1.0);
                cd *= lobes.y;
            }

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
