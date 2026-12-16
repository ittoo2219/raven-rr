// Open RR v1.1 HDRP integration (2026-12-11, Claude): motion of moving objects for Pack.
// Drawn by OpenRRIndirectPass for the objects that moved (or deformed) since the last frame only, into a 1280 x 720 RGBA32F
// target with its own depth buffer, with the camera of the G-buffer (no jitter). Per pixel: xyz = the surface point's position
// at the previous frame, in the previous frame's camera space; w = the point's view depth now (to match the G-buffer in Pack).
// Rigid objects: previous point = _ORR_PrevM * object-space position. Skinned meshes: the previous frame's baked vertex
// positions are in TEXCOORD3 (_ORR_UsePrev = 1). Uses no HDRP shader library and no unity_ObjectToWorld: the matrices are set
// per draw, so the result does not depend on HDRP's camera-relative rendering.
Shader "Hidden/OpenRR/ObjectMotion"
{
    SubShader
    {
        Tags { "RenderType" = "Opaque" }
        Pass
        {
            Name "ObjectMotion"
            ZTest LEqual
            ZWrite On
            Cull Off
            Blend Off

            HLSLPROGRAM
            #pragma target 4.5
            #pragma vertex vert
            #pragma fragment frag

            float4x4 _ORR_VP;       // GPU projection x world-to-camera, this frame (the G-buffer's camera)
            float4x4 _ORR_W2C;      // world-to-camera, this frame
            float4x4 _ORR_PrevW2C;  // world-to-camera, the previous frame
            float4x4 _ORR_CurM;     // object-to-world, this frame
            float4x4 _ORR_PrevM;    // object-to-world, the previous frame
            float _ORR_UsePrev;     // 1: the previous object-space positions are in TEXCOORD3 (skinned meshes)

            struct A { float3 p : POSITION; float3 pp : TEXCOORD3; };
            struct V { float4 pos : SV_Position; float3 prevW : TEXCOORD0; float zc : TEXCOORD1; };

            V vert(A a)
            {
                V o;
                float4 w = mul(_ORR_CurM, float4(a.p, 1.0));
                float3 po = _ORR_UsePrev > 0.5 ? a.pp : a.p;
                o.prevW = mul(_ORR_PrevM, float4(po, 1.0)).xyz;
                o.pos = mul(_ORR_VP, w);
                o.zc = -mul(_ORR_W2C, w).z;
                return o;
            }

            float4 frag(V i) : SV_Target
            {
                float3 pc = mul(_ORR_PrevW2C, float4(i.prevW, 1.0)).xyz;
                return float4(pc, i.zc);
            }
            ENDHLSL
        }
    }
}
