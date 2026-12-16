// Open RR v1.1 — Native Unity HDRP Integration (CustomPass at AfterOpaqueAndSky)
// Runs inside HDRP's standard rendering pipeline: HDRP renders Direct Lighting, Shadows,
// Emissives, Sky, Decals, Transparents, Particles, Fog, Post-Processing (Bloom/Exposure/ACES/TAA),
// and UI natively, while this CustomPass replaces HDRP's indirect lighting (GI + reflections)
// with 1-spp DXR path tracing + Open RR v1.1 + Stab v3, composited additively into cameraColorBuffer
// in HDRP's live pre-exposed radiance units.
using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using System.Runtime.InteropServices;
using UnityEngine;
using UnityEngine.Experimental.Rendering;
using UnityEngine.Rendering;
using UnityEngine.Rendering.HighDefinition;
using Object = UnityEngine.Object;

[Serializable]
public sealed class OpenRRIndirectPass : CustomPass
{
    public const int GBW = 1280, GBH = 720, OW = 640, OH = 360, N = OW * OH;
    const string DLL = "nrrr_unity";
    const string VARIANT = "prod";
    const int TRACE_FLAGS = 98, MAX_DEPTH = 4, SEED_BASE = 1, SEED_STRIDE = 7919;
    const uint MASK_VISIBLE = 1, MASK_SHADOW = 2;
    const int FLAG_MASKMAP = 1, FLAG_CUTOUT = 2, FLAG_TRANSPARENT = 4, FLAG_REFRACTION = 8;
    const int OP_RUN = 1, OP_STAMP = 2, OP_RESOLVE = 3;
    const float GRID_CELL = 2f;
    const int STAMPS = 7, STAMP_FRAMES = 64;

    public static readonly string[] PartNames = { "rtas", "gbuf", "trace", "pack", "open_rr", "stab" };

    // ----------------------------------------------------------------------------- Inspector / Runtime settings
    public ComputeShader computeShader;
    // The network's weights (weights.txt, weights_fp32.bin) and the executor's DXIL. Empty (the default from 2026-12-11):
    // StreamingAssets/OpenRR/weights and StreamingAssets/OpenRR/dxil (OpenRRHdrpAssets), so a player build and another project
    // work. A path overrides it (the tests set dxilDir).
    public string weightsDir = "";
    public string dxilDir = "";
    // Only this camera gets Open RR (null: Camera.main; if there is no main camera, every Game camera as before).
    // Open RR's history is one per pass, so a second Game camera (a minimap, a UI camera) would mix two histories.
    public Camera targetCamera;
    // Fixed internal radiometric working exposure for RTAS emissives, NRTrace, Open RR, and Stab v3.
    // Keeping this fixed prevents Volume-boundary exposure drift from corrupting Open RR's temporal buffer,
    // while OpenRRComposite smoothly converts to HDRP's live _ExposureTexture each frame.
    public float traceEV = 6.5f;
    public float fireflyClamp = 20f;
    public float packClamp = 25f;
    // Exposure-relative cut (2026-12-11): when on, the tracer's fixed clamp (fireflyClamp) is off and Pack cuts the 1spp
    // sum where it would exceed displayClamp in HDRP's pre-exposed (on-screen) units, so bright rooms are not cut.
    // The fixed cut (fireflyClamp / packClamp at traceEV 6.5, ~2,200 nit) took 37-40 % of the indirect light in sunlit rooms.
    // Measured 2026-12-11 (the development log, not published): 300 keeps Room 3 as the fixed cut had it (HDRP's exposure there is 12-25x
    // traceEV's, so the cut is ~12-25 trace units) and leaves Rooms 1-2 uncut (match the reference within 1 %). 1000 gives
    // Room 3 more light (0.67-0.75 of the reference instead of 0.42-0.66) with up to 2.8x the flickering pixels.
    // Never run with no cut at all: one huge sample can overflow Open RR's fp16 history (kept divided by the frame's mean
    // brightness, tiny in dark rooms) and leave a black block that stays until the history is reset.
    // On by default from 2026-12-11 (user: "300 で on"); off brings back the fixed cut above.
    public bool exposureRelativeClamp = true;
    public float displayClamp = 300f;
    public float indirectScale = 1.0f;
    public Vector3 sunAttenuation = new Vector3(0.85f, 0.82f, 0.78f);
    public bool useStabilizer = true;
    public bool useMaterialAO = true;
    public bool useHdrpMotionVectors = false;
    // 0 = Additive (HDRP Direct + OpenRR Indirect), 1 = Split (Direct | +OpenRR), 2 = OpenRR Indirect Only, 3 = 1-spp Indirect Only
    public int viewMode = 0;
    public float splitRatio = 0.5f;
    public bool activeIndirect = true;

    // Scene tracking (2026-12-11, Claude; for games). Before, the tracer's scene (the ray tracing acceleration structure) and
    // its light list were made once at start: moving or animated objects stayed where they were at start in the indirect
    // light, objects shown, hidden, spawned or destroyed later were not seen, and lights changed only on MarkLightsDirty.
    // On: every frame, moved / deformed / shown / hidden / destroyed renderers and changed lights are applied; every
    // sceneScanInterval frames (and after a scene load) new renderers and lights are picked up (RegisterRenderer /
    // RegisterLight / RescanScene do it at once). Moving objects also get their own motion vectors (objectMotionVectors)
    // instead of the camera's. A light whose colour x intensity changed by more than lightKickThreshold (relative), that was
    // switched on or off, that moved by more than lightKickMove x its range, or (directional) turned by more than
    // lightKickAngle degrees since the last kick, kicks Stab v3 (8 frames that follow Open RR at once, as MarkLightsDirty(true));
    // smaller changes update the light list without a kick (Stab then follows slowly, as measured on 2026-12-11).
    public bool trackSceneChanges = true;
    public int sceneScanInterval = 15;
    public bool objectMotionVectors = true;
    // Hidden spare instances (one triangle, mask 0) kept in the acceleration structure: an object added after the first build takes the
    // place of a spare and a removed one gives it back, so the instance count stays the same. Unity 6000.3 (D3D12) reports debug-layer
    // error 923 (the top level's scratch memory outside its placed resource) on every build of a structure with a few more instances than
    // the largest one built before in the session (measured 2026-12-11, HdrpTrackCheck.DebugSteps: moving, hiding and deforming do not
    // cause it; a new structure with the extra instance does; a much larger one did not, NRScratchProbe 2026-12-10). So the instance count
    // (real + spares) is at least the session's largest and grows only in steps of 1024 (also when the spares run out). 0 = no spares.
    public int spareInstances = 256;
    public float lightKickThreshold = 0.25f;
    public float lightKickMove = 0.25f;
    public float lightKickAngle = 5f;
    // Static merge (2026-12-11, field test in a game): renderers marked Renderer.rayTracingMode = Static (Unity's "never moves or
    // deforms") are put in the acceleration structure as one world-space mesh per area (mergeCellSize), with one sub-mesh (and one
    // instance) per (proxy material, mask, rendering layers, layer, flags), instead of one instance per (renderer, sub-mesh).
    // Measured in the game (procedural maps, 16 m tiles with ~25 sub-meshes each, 7,900-10,400 instances over ~360 meshes): Unity's
    // render thread pays every frame ~0.4 us per instance and ~0.7 us per distinct Mesh (fitted over 4 layouts), +5-9 ms per frame
    // in all. A merged renderer that is hidden, shown, moved or destroyed after all has its area made again (CPU, like a load);
    // meshes must be readable (Read/Write) and have normals, otherwise the renderer keeps its own instances. Off: as before.
    public bool mergeStaticRenderers = true;
    // Area (metres) of the merged meshes: a renderer goes to the cell of its bounds' centre. Larger cells = fewer instances (less
    // render thread) but larger, more overlapping boxes (slower trace: one cell for a whole map made the trace 2-3x slower). In the
    // game (5070 Ti, render-thread bound): frame 64 m 5.2-7.2 ms, 128 m 4.9-6.6 ms, no merge 6.5-9.7 ms; trace 0.7-1.5 / 0.9-2.0 /
    // 0.6-1.4 ms. 64 m keeps the trace near the unmerged one (a slower GPU, where the trace weighs more). 0 = one area.
    public float mergeCellSize = 64f;
    // Light grid (_CellRange): 2 m cells, larger when the lights' area would need more than this many cells.
    public int maxLightGridCells = 2 << 20;
    // HDRP rectangle lights in the tracer (2026-12-16, docs/P05_TRACER_PLAN.md A). The frozen NRTrace.raytrace knows directional,
    // point and spot lights only, and rectangle lights were skipped: they gave HDRP's direct light but no indirect light. On: they
    // go into the light list (type 3) and the pass traces with Assets/NRTrace/NRTraceExt.raytrace (NRTrace + rectangles + NaN
    // guards) whenever the list holds one; with none, the original tracer runs as before. Off, or NRTraceExt missing from the
    // assets: skipped as before. Disc lights are not drawn by HDRP's raster direct light (Lit: rectangles and tubes only) and stay
    // skipped; tube lights, cookies on rectangles and barn doors (off in HDRP's ShaderConfig by default) are not handled.
    public bool traceRectLights = true;
    [NonSerialized] public int traceFlagsExtra;      // checks only (RectLightCheck): OR-ed into the tracer's flags (1 = validation outputs)
    [NonSerialized] public bool forceExtTracer;      // checks only: NRTraceExt also without rectangle lights
    [NonSerialized] public int RectLights;           // rectangle lights in the list (0: the original tracer)
    // Frames where HDRP builds its own ray tracing acceleration structure for this camera (an HDRP ray-traced effect is on, e.g.
    // ray-traced AO from a volume) are skipped: that build next to Open RR's trace hung D3D12 (887a0006; 2026-12-11, and once in
    // a ported scene). OpenRRHdrpSetup turns the camera's HDRP ray tracing off in Play mode
    // only; for edit-mode rendering turn the RayTracing frame setting off on the camera. Off: trace anyway (not recommended).
    public bool skipWhenHdrpRayTracing = true;

    // Live runtime telemetry (read by HUD / tests)
    [NonSerialized] public double[] GpuMs = new double[PartNames.Length + 1];
    [NonSerialized] public int LastWidth, LastHeight;
    [NonSerialized] public string Status = "uninitialized";
    [NonSerialized] public string SceneSummary = "";
    // "" or why HDRP built its own acceleration structure in the last frame of the target camera; HdrpRayTracingSkips: frames skipped for it
    [NonSerialized] public string HdrpRayTracing = "";
    [NonSerialized] public int HdrpRayTracingSkips;
    // Scene tracking telemetry: tracked renderers, objects drawn into the motion target this frame, CPU ms of the tracking
    // (smoothed), light list rebuilds and Stab kicks from the light watch since Setup.
    [NonSerialized] public int TrackedRenderers, MovedObjects, WatchedLights, LightRebuilds, LightKicks, SpareLeft;
    // LightRecolours: colour-only changes written into the light list in place (no grid rebuild). LightBuildMs: CPU ms of the
    // last light list (re)build. Merged*: static merge (renderers merged, instances they became, merged-group rebuilds after setup).
    [NonSerialized] public int LightRecolours, MergedRenderers, MergedInstances, MergedMeshes, MergeRebuilds;
    [NonSerialized] public double TrackCpuMs, LightBuildMs, MergeCpuMs;
    [NonSerialized] public string LastLightChange = "";   // the last light change seen ("name: what"), for finding a light that changes every frame
    // How the G-buffer draw keeps decals out: "off" (DECALS_OFF: the HDRP asset does not support decals) or "neutral 3RT" /
    // "neutral 4RT" (HDRP's decal variant with "no decal" DBuffer textures bound; see DrawGBuffer).
    [NonSerialized] public string DecalMode = "";

    // Static reference for controller access
    public static OpenRRIndirectPass ActiveInstance { get; private set; }

    // -------------------------------------------------------------------------------------- Plugin C API
    [StructLayout(LayoutKind.Sequential)]
    struct Op { public int op, a, b; public uint flags; public float tanx, tany; public int pad0, pad1; }

    [DllImport(DLL)] static extern int NRRR_EventId();
    [DllImport(DLL)] static extern IntPtr NRRR_GetEventFunc();
    [DllImport(DLL)] static extern int NRRR_Ready();
    [DllImport(DLL)]
    static extern int NRRR_Init([MarshalAs(UnmanagedType.LPStr)] string dxil, [MarshalAs(UnmanagedType.LPStr)] string refDir, int w, int h,
                                [MarshalAs(UnmanagedType.LPStr)] string variant, int nnAlias, IntPtr inp, IntPtr outp, IntPtr exp, int stamps,
                                [MarshalAs(UnmanagedType.LPStr)] string logPath);
    [DllImport(DLL)] static extern int NRRR_Reset();
    [DllImport(DLL)] static extern void NRRR_Shutdown();
    [DllImport(DLL)] static extern int NRRR_GetError(byte[] buf, int n);
    [DllImport(DLL)] static extern double NRRR_TimestampFrequency();
    [DllImport(DLL)] static extern int NRRR_ReadStamps(ulong[] outp, int first, int count);
    [DllImport(DLL)] static extern int NRRR_DebugMessages(byte[] buf, int n, out int errors, out int warnings);

    static string Str(byte[] b) { int n = Array.IndexOf(b, (byte)0); return System.Text.Encoding.UTF8.GetString(b, 0, n < 0 ? b.Length : n); }
    public static string DebugLayer(out int errors, out int warnings)
    {
        var b = new byte[16384];
        int r = NRRR_DebugMessages(b, b.Length, out errors, out warnings);
        return r < 0 ? null : Str(b);
    }

    const int RING = 8192;
    static IntPtr ring = IntPtr.Zero;
    static int ringPos;
    IntPtr evFunc;
    int evId;
    double freq;

    void Ev(CommandBuffer cmd, int op, int a = 0, int b = 0, uint flags = 0, float tx = 0, float ty = 0)
    {
        if (ring == IntPtr.Zero) ring = Marshal.AllocHGlobal(32 * RING);
        var p = IntPtr.Add(ring, 32 * (ringPos++ % RING));
        Marshal.StructureToPtr(new Op { op = op, a = a, b = b, flags = flags, tanx = tx, tany = ty }, p, false);
        cmd.IssuePluginEventAndData(evFunc, evId, p);
    }

    // --------------------------------------------------------------------------------------- GPU resources
    OpenRRHdrpAssets assets;
    ComputeShader cs;
    Material compMat, motionMat;
    MaterialPropertyBlock motionMpb;
    RenderTexture objMv, objMvDepth;   // made on the first frame with a moving object (1280 x 720 RGBA32F + D32: 18.4 MB)
    float traceExpBuilt;
    GameObject gbCamGo;
    Camera gbCam;
    GraphicsBuffer inp, exp, outp, clampDbg;
    readonly List<RenderTexture> fixedRts = new List<RenderTexture>();
    RenderTexture gb0, gb1, gb2, gb3, gbDepth;
    RenderTexture gN, gA, gS, aovMetal;
    // "No decal" DBuffer for the G-buffer draw when the HDRP asset supports decals (made on first use, GBW x GBH):
    // dbNone0 R8 0 = (0,0,0,1) for DBuffer0 and 2, dbNone1 RGBA8 (127/255 x3, 1) for DBuffer1 (normal 0, weight 1),
    // dbNone3 RG8 (1,1) for DBuffer3 (4RT only). 0.9 + 3.7 + 1.8 MB.
    RenderTexture dbNone0, dbNone1, dbNone3;
    bool dbNoneCleared;
    RenderTargetIdentifier[] mrtIds;
    Dictionary<string, RenderTexture> outs;
    RenderTexture loD, loS, dummySky;
    readonly RenderTexture[] stD = new RenderTexture[2], stS = new RenderTexture[2], stAux = new RenderTexture[2], stAEma = new RenderTexture[2];

    RayTracingAccelerationStructure rtas;
    readonly Dictionary<Material, (Material p, bool cut, bool tr, bool ds)> proxies = new Dictionary<Material, (Material, bool, bool, bool)>();
    // One entry per renderer in the acceleration structure (2026-12-11 scene tracking)
    sealed class TrackedR
    {
        public Renderer r; public Transform t; public GameObject go; public SkinnedMeshRenderer smr;
        public Mesh mesh;                       // MeshFilter.sharedMesh, or our baked pose of a skinned mesh
        public Mesh bake;                       // skinned: the next pose is baked here (becomes `mesh` when the shape changed)
        public readonly List<int> handles = new List<int>(), subs = new List<int>();
        public readonly List<RayTracingMeshInstanceConfig> cfgs = new List<RayTracingMeshInstanceConfig>();
        public uint mask; public bool vis, moved, deformed, staticBatch;
        public Matrix4x4 cur, prev;
        public List<Vector3> verts, prevVerts;  // skinned: this frame's and the previous frame's baked positions
        public bool merged;                     // static merge: no own instances; its sub-meshes are in these groups
        public readonly List<MergeGroup> groupsOf = new List<MergeGroup>();
    }
    // Static merge: the sub-meshes of merged renderers with the same proxy material, mask, rendering layers, layer, flags and
    // culling, in world space, as one mesh and one instance
    // A merge group = one sub-mesh of its cell's mesh and one instance; a cell = one Mesh for all its groups (Unity's render thread
    // pays per instance and, more, per distinct Mesh: below)
    sealed class MergeGroup
    {
        public Material px; public uint mask, layers; public int layer; public RayTracingSubMeshFlags flags; public bool cull;
        public readonly List<(TrackedR e, int k)> parts = new List<(TrackedR, int)>();   // (renderer, index into its cfgs / subs)
        public MergeCell cell; public int handle; public bool hasInst;   // handles can be negative: hasInst says if there is one
    }
    sealed class MergeCell
    {
        public readonly List<MergeGroup> groups = new List<MergeGroup>();
        public Mesh mesh; public bool dirty = true;
    }
    readonly Dictionary<Vector3Int, MergeCell> cells = new Dictionary<Vector3Int, MergeCell>();
    readonly Dictionary<(Material, uint, uint, int, RayTracingSubMeshFlags, bool, Vector3Int), MergeGroup> groups =
        new Dictionary<(Material, uint, uint, int, RayTracingSubMeshFlags, bool, Vector3Int), MergeGroup>();
    bool groupsDirty;
    readonly List<TrackedR> tracked = new List<TrackedR>();
    readonly HashSet<Renderer> seenR = new HashSet<Renderer>();
    readonly List<TrackedR> movedList = new List<TrackedR>();
    sealed class WatchedL
    {
        public Light l; public Transform t; public GameObject go; public HDAdditionalLightData hd;
        public bool on, kOn, kicks = true; public Vector3 col, kCol, pos, kPos, fwd, kFwd; public Vector4 shape; public uint layers; public Texture cookie;
    }
    readonly List<WatchedL> watched = new List<WatchedL>();
    readonly HashSet<Light> seenL = new HashSet<Light>();
    bool rescanRequested;
    long trackFrame;
    int nSkipLod;
    Lights lights;
    Texture skyTex;

    bool pluginUp, rtasDirty = true, lightsDirty = true, lightsRecolour, rtasBuilt;
    readonly List<int> spares = new List<int>();
    const int CapacityStep = 1024;
    static int rtasHighWater;   // the largest instance count built in this session (spares included)
    Mesh spareMesh;
    Material spareMat;
    int stCur, stAge, stKickFrames;
    bool stHas, hasPrev;
    Matrix4x4 w2cPrev;
    float txPrev, tyPrev;
    long frameNo;
    readonly ulong[] stBuf = new ulong[STAMPS];

    static ShaderTagId s_DepthOnly, s_DepthForwardOnly, s_GBuffer;
    static readonly string[] DisableKwNames =
    {
        "RENDERING_LAYERS", "SHADOWS_SHADOWMASK",
        "WRITE_NORMAL_BUFFER", "WRITE_MSAA_DEPTH", "WRITE_DECAL_BUFFER", "DEBUG_DISPLAY",
    };
    static GlobalKeyword[] disableKws;
    static GlobalKeyword kwDecalsOff, kwDecals3RT, kwDecals4RT;
    static int[] idDBuffer;
    static bool kwsReady;
    readonly bool[] savedKw = new bool[DisableKwNames.Length];

    static void EnsureKeywords()
    {
        if (kwsReady) return;
        s_DepthOnly = new ShaderTagId("DepthOnly");
        s_DepthForwardOnly = new ShaderTagId("DepthForwardOnly");
        s_GBuffer = new ShaderTagId("GBuffer");
        disableKws = new GlobalKeyword[DisableKwNames.Length];
        for (int i = 0; i < DisableKwNames.Length; i++) disableKws[i] = GlobalKeyword.Create(DisableKwNames[i]);
        kwDecalsOff = GlobalKeyword.Create("DECALS_OFF");
        kwDecals3RT = GlobalKeyword.Create("DECALS_3RT");
        kwDecals4RT = GlobalKeyword.Create("DECALS_4RT");
        idDBuffer = new[] { Shader.PropertyToID("_DBufferTexture0"), Shader.PropertyToID("_DBufferTexture1"),
                            Shader.PropertyToID("_DBufferTexture2"), Shader.PropertyToID("_DBufferTexture3") };
        kwsReady = true;
    }
    static readonly (string, string)[] PackTexBindings =
    {
        ("_TDiffInd", "_OutDiffInd"), ("_TDiffLe", "_OutDiffLe"),
        ("_TGlossInd", "_OutGlossInd"), ("_TGlossLe", "_OutGlossLe"),
    };

    // Only run on the main Game camera so SceneView / ReflectionProbes never pollute temporal state
    protected override bool executeInSceneView => false;

    public void MarkLightsDirty(bool kickStab = true) { lightsDirty = true; if (kickStab) stKickFrames = 8; }
    bool RectsOn => traceRectLights && assets && assets.traceExt;

    // Per-light options (2026-12-11, field test in a game; static, so they can be set before the pass exists and stay over
    // Setup). SetLightTracerIntensity: the tracer uses this intensity instead of the light's own (NaN: the light's own again),
    // e.g. a flickering lamp's mean, so its indirect light stays steady while HDRP's direct light flickers. SetLightKicks(false):
    // the light's changes are still followed but never kick Stab v3 (the light list is updated; Stab follows slowly).
    static readonly Dictionary<Light, float> s_tracerIntensity = new Dictionary<Light, float>();
    static readonly HashSet<Light> s_noKick = new HashSet<Light>();
    public static void SetLightTracerIntensity(Light l, float intensity)
    {
        if (!l) return;
        if (float.IsNaN(intensity)) s_tracerIntensity.Remove(l); else s_tracerIntensity[l] = intensity;
    }
    public static void SetLightKicks(Light l, bool kicks)
    {
        if (!l) return;
        if (kicks) s_noKick.Remove(l); else s_noKick.Add(l);
    }
    static void DropDeadLightOptions()
    {
        foreach (var k in s_tracerIntensity.Keys.Where(k => !k).ToList()) s_tracerIntensity.Remove(k);
        s_noKick.RemoveWhere(k => !k);
    }
    public void MarkRtasDirty() { rtasDirty = true; }
    // Scene tracking: pick up new renderers and lights now instead of at the next scan (trackSceneChanges on)
    public void RescanScene() => rescanRequested = true;
    public void RegisterRenderer(Renderer r) { if (rtas != null && AddRenderer(r, null)) rtasDirty = true; }
    public void RegisterLight(Light l) { if (lights != null) AddLight(l, false); }
    // Never call WaitGpu() / NRRR_Reset() mid-gameplay: resetting hasPrev & stHas safely restarts temporal history on the GPU timeline.
    // Did HDRP build its own acceleration structure for this camera this frame (its internal GetRayTracingState), and for which
    // effect? Reflection on HDRP 17 internals; the fast path (camera's RayTracing frame setting off, as OpenRRHdrpSetup sets it) does none.
    static MethodInfo hdrpRtState;
    static FieldInfo hdrpRtShadows, hdrpRtContact;
    static bool hdrpRtProbed;
    bool hdrpSkipped;

    static bool HdrpBuiltRtas(HDCamera hc, out string why)
    {
        why = "";
        if (!hc.frameSettings.IsEnabled(FrameSettingsField.RayTracing)) return false;
        if (!hdrpRtProbed)
        {
            const BindingFlags NPI = BindingFlags.NonPublic | BindingFlags.Instance;
            var t = typeof(HDRenderPipeline);
            hdrpRtState = t.GetMethod("GetRayTracingState", NPI);
            hdrpRtShadows = t.GetField("m_RayTracedShadowsRequired", NPI);
            hdrpRtContact = t.GetField("m_RayTracedContactShadowsRequired", NPI);
            hdrpRtProbed = true;
        }
        var hdp = RenderPipelineManager.currentPipeline as HDRenderPipeline;
        if (hdp == null || hdrpRtState == null || !(bool)hdrpRtState.Invoke(hdp, null)) return false;
        bool sh = hdrpRtShadows != null && (bool)hdrpRtShadows.GetValue(hdp);
        bool ct = hdrpRtContact != null && (bool)hdrpRtContact.GetValue(hdp);
        var e = HDRenderPipeline.EvaluateEffectsParameters(hc, sh, ct);
        var w = new List<string>();
        if (e.ambientOcclusion) w.Add("AO");
        if (e.reflections) w.Add("reflections");
        if (e.globalIllumination) w.Add("GI");
        if (e.recursiveRendering) w.Add("recursive rendering");
        if (e.subSurface) w.Add("subsurface");
        if (e.pathTracing) w.Add("path tracing");
        if (e.shadows) w.Add("shadows");
        why = "HDRP builds its own ray tracing acceleration structure for " + hc.camera.name + " (ray-traced " + string.Join(", ", w) + ")";
        return true;
    }

    public void ResetHistory()
    {
        hasPrev = false;
        stHas = false;
        stAge = 0;
        stKickFrames = 8;
    }

    static RenderTexture MakeRT(List<RenderTexture> list, int w, int h, GraphicsFormat f, bool uav, string nm)
    {
        var rt = new RenderTexture(w, h, 0, f) { enableRandomWrite = uav, filterMode = FilterMode.Point, name = nm };
        rt.Create();
        list.Add(rt);
        return rt;
    }

    public void SyncGpu() => WaitGpu();
    // Test only (2026-12-11, the executor's guard test, AgentScripts/HdrpGuardCheck.cs): the next `frames` frames' 1 spp input
    // gets one bad sample (value in trace units, all 3 channels of diffuse or glossy) at pixel (x, y) of the 640 x 360
    // planes, written after the cut. Never serialized; off unless called.
    [NonSerialized] Vector4 injectP;
    [NonSerialized] int injectFrames;
    public void InjectSample(int x, int y, float value, bool glossy, int frames = 1)
    {
        injectP = new Vector4(x, y, value, glossy ? 2f : 1f);
        injectFrames = frames;
    }
    // For tests: [0] HDRP's live exposure as Pack read it, [1] the cut it used (trace units). Waits for the GPU.
    public float[] ClampDebug()
    {
        var d = new float[2];
        if (clampDbg != null) clampDbg.GetData(d, 0, 0, 2);
        return d;
    }
    void WaitGpu()
    {
        if (exp != null) { var r = AsyncGPUReadback.Request(exp, 4, 0); r.WaitForCompletion(); }
        AsyncGPUReadback.WaitAllRequests();
    }

    protected override void Setup(ScriptableRenderContext renderContext, CommandBuffer cmd)
    {
        ActiveInstance = this;
        targetColorBuffer = TargetBuffer.Camera;
        targetDepthBuffer = TargetBuffer.None;
#if UNITY_EDITOR
        UnityEditor.AssemblyReloadEvents.beforeAssemblyReload -= OnBeforeAssemblyReload;
        UnityEditor.AssemblyReloadEvents.beforeAssemblyReload += OnBeforeAssemblyReload;
#endif

        try
        {
            if (NRRR_Ready() != 1) { Status = "nrrr_unity not ready (need D3D12)"; return; }
        }
        catch (Exception e) { Status = "plugin load failed: " + e.Message; return; }

        CommandLineOverrides();
        assets = OpenRRHdrpAssets.Load();
        if (!assets || !assets.trace || !assets.proxy) { Status = "Resources/" + OpenRRHdrpAssets.ResourceName + " missing (Open RR/HDRP menu: make the assets)"; return; }
        string wDir = OpenRRHdrpAssets.ResolveWeights(weightsDir, out string whyW);
        string dDir = OpenRRHdrpAssets.ResolveDxil(dxilDir, out string whyD);
        if (wDir == null || dDir == null) { Status = whyW ?? whyD; return; }

        cs = computeShader ? computeShader : assets.compute;
        var compShader = assets.composite ? assets.composite : Shader.Find("Hidden/OpenRR/HDRPComposite");
        if (!cs || !compShader) { Status = $"Missing shader: cs={cs} comp={compShader}"; return; }
        compMat = new Material(compShader) { hideFlags = HideFlags.DontSave };
        if (assets.objectMotion) motionMat = new Material(assets.objectMotion) { hideFlags = HideFlags.DontSave };
        motionMpb = new MaterialPropertyBlock();
        EnsureGBCam();

        evFunc = NRRR_GetEventFunc();
        evId = NRRR_EventId();
        inp = new GraphicsBuffer(GraphicsBuffer.Target.Structured, 18 * N, 4);
        exp = new GraphicsBuffer(GraphicsBuffer.Target.Structured, 6 * N + 4, 4);
        outp = new GraphicsBuffer(GraphicsBuffer.Target.Structured, 20 * N, 4);
        clampDbg = new GraphicsBuffer(GraphicsBuffer.Target.Structured, 4, 4);

        var names = new[] { "_OutDiffInd", "_OutDiffLe", "_OutGlossInd", "_OutGlossLe", "_OutDirect", "_OutDirectSpec", "_OutInfo", "_OutHitT" };
        outs = names.ToDictionary(n => n, n => MakeRT(fixedRts, OW, OH, GraphicsFormat.R32G32B32A32_SFloat, true, "orr_tr_" + n));
        loD = MakeRT(fixedRts, OW, OH, GraphicsFormat.R16G16B16A16_SFloat, true, "orr_loD");
        loS = MakeRT(fixedRts, OW, OH, GraphicsFormat.R16G16B16A16_SFloat, true, "orr_loS");
        for (int k = 0; k < 2; k++)
        {
            stD[k] = MakeRT(fixedRts, OW, OH, GraphicsFormat.R32G32B32A32_SFloat, true, "orr_stD_" + k);
            stS[k] = MakeRT(fixedRts, OW, OH, GraphicsFormat.R32G32B32A32_SFloat, true, "orr_stS_" + k);
            stAux[k] = MakeRT(fixedRts, OW, OH, GraphicsFormat.R16G16B16A16_SFloat, true, "orr_stAux_" + k);
            stAEma[k] = MakeRT(fixedRts, OW, OH, GraphicsFormat.R16G16B16A16_SFloat, true, "orr_stAEma_" + k);
        }
        // Fixed 1280x720 internal G-buffer allocated ONCE in Setup() and never reallocated during gameplay
        // (100% safe under HDRP Dynamic Resolution / DLSS / GameView resize — zero mid-frame RT release or GPU stall!)
        gb0 = MakeRT(fixedRts, GBW, GBH, GraphicsFormat.R16G16B16A16_SFloat, false, "orr_gb0");
        gb1 = MakeRT(fixedRts, GBW, GBH, GraphicsFormat.R8G8B8A8_UNorm, false, "orr_gb1");
        gb2 = MakeRT(fixedRts, GBW, GBH, GraphicsFormat.R8G8B8A8_UNorm, false, "orr_gb2");
        gb3 = MakeRT(fixedRts, GBW, GBH, GraphicsFormat.B10G11R11_UFloatPack32, false, "orr_gb3");
        var depthDesc = new RenderTextureDescriptor(GBW, GBH, GraphicsFormat.None, GraphicsFormat.D32_SFloat_S8_UInt)
        {
            shadowSamplingMode = ShadowSamplingMode.RawDepth,
            msaaSamples = 1,
            useMipMap = false,
            autoGenerateMips = false,
        };
        gbDepth = new RenderTexture(depthDesc) { filterMode = FilterMode.Point, name = "orr_gbDepth" };
        gbDepth.Create();
        fixedRts.Add(gbDepth);
        mrtIds = new RenderTargetIdentifier[] { gb0, gb1, gb2, gb3 };
        gN = MakeRT(fixedRts, GBW, GBH, GraphicsFormat.R32G32B32A32_SFloat, true, "orr_gN");
        gA = MakeRT(fixedRts, GBW, GBH, GraphicsFormat.R16G16B16A16_SFloat, true, "orr_gA");
        gS = MakeRT(fixedRts, GBW, GBH, GraphicsFormat.R16G16B16A16_SFloat, true, "orr_gS");
        aovMetal = MakeRT(fixedRts, GBW, GBH, GraphicsFormat.R16_SFloat, true, "orr_metal");

        dummySky = new RenderTexture(new RenderTextureDescriptor(4, 4, GraphicsFormat.R16G16B16A16_SFloat, 0) { dimension = TextureDimension.CubeArray, volumeDepth = 6 });
        dummySky.Create();
        fixedRts.Add(dummySky);

        if (NRRR_Init(dDir, wDir, OW, OH, VARIANT, 1,
                      inp.GetNativeBufferPtr(), outp.GetNativeBufferPtr(), exp.GetNativeBufferPtr(),
                      STAMPS * STAMP_FRAMES, "") != 1)
        {
            var b = new byte[4096]; NRRR_GetError(b, b.Length);
            Status = "NRRR_Init failed: " + Str(b);
            return;
        }
        pluginUp = true;
        freq = NRRR_TimestampFrequency();

        traceExpBuilt = ColorUtils.ConvertEV100ToExposure(traceEV);
        rtas = NewRtas();
        rtasBuilt = false;
        nSkipLod = 0;
        ScanScene(true);
        RebuildGroups();
        MergeRebuilds = 0;
        spares.Clear();
        int real = tracked.Sum(e => e.handles.Count) + groups.Values.Count(g => g.hasInst);
        if (spareInstances > 0)
        {
            int cap = Math.Max(rtasHighWater, (real + spareInstances + CapacityStep - 1) / CapacityStep * CapacityStep);
            for (int i = real; i < cap; i++) AddSpare();
        }
        SpareLeft = spares.Count;
        lights = new Lights(trackSceneChanges ? watched.Where(w => w.l).Select(w => w.l).ToArray() : FindLights(), maxLightGridCells, RectsOn);
        RectLights = lights.nRect;
        LightBuildMs = lights.buildMs;
        lightsDirty = false;
        lightsRecolour = false;
        rtasDirty = true;
        rescanRequested = false;
        trackFrame = 0;
        UnityEngine.SceneManagement.SceneManager.sceneLoaded -= OnSceneLoaded;
        UnityEngine.SceneManagement.SceneManager.sceneLoaded += OnSceneLoaded;
        int nSkin = tracked.Count(e => e.smr);
        SceneSummary = $"RTAS {real} inst ({tracked.Count} renderers, {proxies.Count} mats, {nSkin} skinned, skipped LOD>0 {nSkipLod}; " +
                       (mergeStaticRenderers ? $"static merge (cell {mergeCellSize:0.#} m): {MergedRenderers} renderers -> {MergedMeshes} meshes, {MergedInstances} inst, {MergeCpuMs:F0} ms); " : "static merge off); ") + lights.log;
        Status = "OK";
    }

    void OnSceneLoaded(UnityEngine.SceneManagement.Scene s, UnityEngine.SceneManagement.LoadSceneMode m) => rescanRequested = true;

    // "No decal" DBuffer (see dbNone0): HDRP's DBuffer clear values, as large as the G-buffer (Load out of bounds returns 0,
    // which would read as a black decal). TEXTURE2D_X: a texture array where HDRP uses arrays (TextureXR).
    void EnsureNoDecalDBuffer(CommandBuffer cmd, bool rt4)
    {
        RenderTexture Make(GraphicsFormat f, string nm)
        {
            var rt = new RenderTexture(GBW, GBH, 0, f)
            {
                dimension = TextureXR.dimension, volumeDepth = TextureXR.slices, filterMode = FilterMode.Point, name = nm,
            };
            rt.Create();
            fixedRts.Add(rt);
            dbNoneCleared = false;
            return rt;
        }
        if (!dbNone0) dbNone0 = Make(GraphicsFormat.R8_UNorm, "orr_dbNone0");
        if (!dbNone1) dbNone1 = Make(GraphicsFormat.R8G8B8A8_UNorm, "orr_dbNone1");
        if (rt4 && !dbNone3) dbNone3 = Make(GraphicsFormat.R8G8_UNorm, "orr_dbNone3");
        if (dbNoneCleared && dbNone0.IsCreated() && dbNone1.IsCreated() && (!rt4 || dbNone3.IsCreated())) return;
        const float n = 127f / 255f;   // normal 0 exactly (DecodeFromDBuffer: x * 2 - 254 / 255)
        cmd.SetRenderTarget(dbNone0, 0, CubemapFace.Unknown, -1);
        cmd.ClearRenderTarget(false, true, Color.clear);
        cmd.SetRenderTarget(dbNone1, 0, CubemapFace.Unknown, -1);
        cmd.ClearRenderTarget(false, true, new Color(n, n, n, 1f));
        if (dbNone3)
        {
            cmd.SetRenderTarget(dbNone3, 0, CubemapFace.Unknown, -1);
            cmd.ClearRenderTarget(false, true, Color.white);
        }
        dbNoneCleared = true;
    }

    void EnsureGBCam()
    {
        if (gbCam && gbCamGo) return;
        gbCamGo = new GameObject("OpenRR_UnjitteredGBCam") { hideFlags = HideFlags.HideAndDontSave };
        gbCam = gbCamGo.AddComponent<Camera>();
        gbCam.enabled = false;
        var gbHd = gbCamGo.AddComponent<HDAdditionalCameraData>();
        gbHd.antialiasing = HDAdditionalCameraData.AntialiasingMode.None;
        gbHd.allowDynamicResolution = false;
        gbHd.allowDeepLearningSuperSampling = false;
        gbHd.allowFidelityFX2SuperResolution = false;
        gbHd.customRenderingSettings = true;
        gbHd.renderingPathCustomFrameSettingsOverrideMask.mask[(uint)FrameSettingsField.RayTracing] = true;
        gbHd.renderingPathCustomFrameSettings.SetEnabled(FrameSettingsField.RayTracing, false);
    }

    protected override void Execute(CustomPassContext ctx)
    {
        if (!pluginUp || !activeIndirect) return;
        var cam = ctx.hdCamera.camera;
        if (cam.cameraType != CameraType.Game) return;
        var target = targetCamera ? targetCamera : Camera.main;
        if (target && cam != target) return;
        if (HdrpBuiltRtas(ctx.hdCamera, out var hdrpWhy))
        {
            if (HdrpRayTracing != hdrpWhy) { HdrpRayTracing = hdrpWhy; Debug.LogWarning("Open RR: " + hdrpWhy + (skipWhenHdrpRayTracing ? " - Open RR skips these frames (turn the camera's RayTracing frame setting off)" : "")); }
            if (skipWhenHdrpRayTracing) { HdrpRayTracingSkips++; hdrpSkipped = true; return; }
        }
        else HdrpRayTracing = "";
        if (hdrpSkipped) { hdrpSkipped = false; ResetHistory(); }

        int fw = ctx.hdCamera.actualWidth;
        int fh = ctx.hdCamera.actualHeight;
        if (fw < 64 || fh < 64) return;
        LastWidth = fw; LastHeight = fh;

        var cmd = ctx.cmd;
        movedList.Clear();
        if (trackSceneChanges) TrackScene();
        if (groupsDirty) { RebuildGroups(); MergeRebuilds++; }
        if (lightsDirty)
        {
            lights?.Dispose();
            lights = new Lights(trackSceneChanges ? watched.Where(w => w.l).Select(w => w.l).ToArray() : FindLights(), maxLightGridCells, RectsOn);
        RectLights = lights.nRect;
            LightBuildMs = lights.buildMs;
            lightsDirty = false;
            lightsRecolour = false;
            LightRebuilds++;
        }
        else if (lightsRecolour)
        {
            lights.Recolour(cmd);   // colour-only changes: the same lights, slots and grid
            lightsRecolour = false;
            LightRecolours++;
        }
        var skyNow = Shader.GetGlobalTexture("_SkyTexture");
        if (skyNow != null && skyNow.dimension == TextureDimension.CubeArray) skyTex = skyNow;

        // 1. Lightweight unjittered opaque G-buffer extraction reusing HDRP's cullingResults (0 ms culling!).
        //    Using OverrideCameraRendering with an AA-disabled helper camera removes HDRP TAA's +/-0.5px
        //    sub-pixel jitter from _ViewProjMatrix so stationary pixels never trip Open RR disocclusion resets.
        EnsureKeywords();
        EnsureGBCam();
        gbCam.CopyFrom(cam);
        gbCam.transform.SetPositionAndRotation(cam.transform.position, cam.transform.rotation);
        gbCam.enabled = false;
        gbCam.targetTexture = null;

        for (int i = 0; i < disableKws.Length; i++)
        {
            savedKw[i] = Shader.IsKeywordEnabled(disableKws[i]);
            cmd.SetKeyword(disableKws[i], false);
        }
        // Decals stay out of this G-buffer (HDRP's DBuffer is at the camera's size and jitter, not 1280 x 720). When the HDRP
        // asset supports decals, HDRP strips the DECALS_OFF variants from player builds (HDRPPreprocessShaders), so forcing
        // DECALS_OFF drew the error shader there (magenta, 2026-12-11 game field test). Then the draw keeps HDRP's DECALS_3RT /
        // DECALS_4RT and reads "no decal" DBuffer textures instead. HDRP binds its DBuffer again in every pass that reads it
        // (GBuffer, forward opaque, debug), and transparents use the clustered decals, so they are left bound after this pass.
        var hdAsset = GraphicsSettings.currentRenderPipeline as HDRenderPipelineAsset;   // the asset HDRP set its keywords from
        var rpSettings = hdAsset ? hdAsset.currentPlatformRenderPipelineSettings : default;
        bool savedDecalsOff = Shader.IsKeywordEnabled(kwDecalsOff);
        bool saved3RT = Shader.IsKeywordEnabled(kwDecals3RT), saved4RT = Shader.IsKeywordEnabled(kwDecals4RT);
        if (rpSettings.supportDecals)
        {
            bool rt4 = rpSettings.decalSettings.perChannelMask;
            EnsureNoDecalDBuffer(cmd, rt4);
            cmd.SetKeyword(kwDecalsOff, false);
            cmd.SetKeyword(kwDecals3RT, !rt4);
            cmd.SetKeyword(kwDecals4RT, rt4);
            cmd.SetGlobalTexture(idDBuffer[0], dbNone0);
            cmd.SetGlobalTexture(idDBuffer[1], dbNone1);
            cmd.SetGlobalTexture(idDBuffer[2], dbNone0);
            if (rt4) cmd.SetGlobalTexture(idDBuffer[3], dbNone3);
            DecalMode = rt4 ? "neutral 4RT" : "neutral 3RT";
        }
        else
        {
            cmd.SetKeyword(kwDecalsOff, true);
            cmd.SetKeyword(kwDecals3RT, false);
            cmd.SetKeyword(kwDecals4RT, false);
            DecalMode = "off";
        }

        using (new CustomPassUtils.OverrideCameraRendering(ctx, gbCam, (float)fw / fh))
        {
            cmd.SetRenderTarget(gbDepth);
            cmd.SetViewport(new Rect(0, 0, GBW, GBH));
            cmd.ClearRenderTarget(true, false, Color.clear);
            var depthDraw = new DrawingSettings(s_DepthOnly, new SortingSettings(gbCam) { criteria = SortingCriteria.CommonOpaque })
            {
                perObjectData = PerObjectData.None,
                enableDynamicBatching = false,
                enableInstancing = true,
            };
            depthDraw.SetShaderPassName(1, s_DepthForwardOnly);
            var opaqueFilter = new FilteringSettings(RenderQueueRange.opaque);
            var depthParams = new RendererListParams(ctx.cameraCullingResults, depthDraw, opaqueFilter);
            cmd.DrawRendererList(ctx.renderContext.CreateRendererList(ref depthParams));

            cmd.SetRenderTarget(mrtIds, new RenderTargetIdentifier(gbDepth));
            cmd.SetViewport(new Rect(0, 0, GBW, GBH));
            cmd.ClearRenderTarget(false, true, Color.clear);
            var gbDraw = new DrawingSettings(s_GBuffer, new SortingSettings(gbCam) { criteria = SortingCriteria.CommonOpaque })
            {
                perObjectData = PerObjectData.None,
                enableDynamicBatching = false,
                enableInstancing = true,
            };
            var gbParams = new RendererListParams(ctx.cameraCullingResults, gbDraw, opaqueFilter);
            cmd.DrawRendererList(ctx.renderContext.CreateRendererList(ref gbParams));
        }

        for (int i = 0; i < disableKws.Length; i++)
            if (savedKw[i]) cmd.SetKeyword(disableKws[i], true);
        cmd.SetKeyword(kwDecalsOff, savedDecalsOff);
        cmd.SetKeyword(kwDecals3RT, saved3RT);
        cmd.SetKeyword(kwDecals4RT, saved4RT);

        // 2. Open RR pipeline inline on HDRP's command buffer
        var w2c = cam.worldToCameraMatrix;
        var c2w = cam.cameraToWorldMatrix;
        double tyD = Math.Tan(cam.fieldOfView * 0.5 * Math.PI / 180.0);
        double txD = tyD * fw / fh;
        float tx = (float)txD, ty = (float)tyD;

        var prevFromCur = hasPrev ? Mul(w2cPrev, InverseD(D(w2c))) : Matrix4x4.identity;
        // Fixed traceEV matches BuildRtas emissive scale and keeps Open RR's temporal history
        // in constant physical units across HDRP Volume boundaries; OpenRRComposite applies live _ExposureTexture.
        float traceExp = ColorUtils.ConvertEV100ToExposure(traceEV);
        int b0 = STAMPS * (int)(frameNo % STAMP_FRAMES);
        int seed = SEED_BASE + (int)(frameNo & 0x7fff) * SEED_STRIDE;

        // Stamp 0 -> RTAS build (only when dirty)
        Ev(cmd, OP_STAMP, b0 + 0);
        if (rtasDirty)
        {
            cmd.BuildRayTracingAccelerationStructure(rtas);
            rtasDirty = false;
            rtasBuilt = true;
            rtasHighWater = Math.Max(rtasHighWater, (int)rtas.GetInstanceCount());
        }
        // Stamp 1 -> moving objects' motion + GBuf decode
        Ev(cmd, OP_STAMP, b0 + 1);
        // Moving objects' motion (2026-12-11, timed with the G-buffer decode): only the objects that moved or deformed since the last frame, drawn with
        //     the G-buffer's camera (same matrices as the camera formula in Pack) into objMv; Pack uses it where the depth matches.
        bool objMvOn = false;
        MovedObjects = 0;
        if (objectMotionVectors && hasPrev && movedList.Count > 0 && motionMat)
        {
            EnsureObjMv();
            cmd.SetRenderTarget(objMv, objMvDepth);
            cmd.SetViewport(new Rect(0, 0, GBW, GBH));
            cmd.ClearRenderTarget(true, true, Color.clear);
            var vp = GL.GetGPUProjectionMatrix(Matrix4x4.Perspective(cam.fieldOfView, (float)fw / fh, cam.nearClipPlane, cam.farClipPlane), true) * w2c;
            foreach (var e in movedList)
            {
                motionMpb.Clear();
                motionMpb.SetMatrix("_ORR_VP", vp);
                motionMpb.SetMatrix("_ORR_W2C", w2c);
                motionMpb.SetMatrix("_ORR_PrevW2C", w2cPrev);
                motionMpb.SetMatrix("_ORR_CurM", e.cur);
                motionMpb.SetMatrix("_ORR_PrevM", e.prev);
                motionMpb.SetFloat("_ORR_UsePrev", e.deformed ? 1f : 0f);
                foreach (var sub in e.subs) cmd.DrawMesh(e.mesh, Matrix4x4.identity, motionMat, sub, 0, motionMpb);
            }
            objMvOn = true;
            MovedObjects = movedList.Count;
        }
        int kG = cs.FindKernel("GBuf");
        cmd.SetComputeIntParam(cs, "_FW", GBW);
        cmd.SetComputeIntParam(cs, "_FH", GBH);
        cmd.SetComputeTextureParam(cs, kG, "_GB0", gb0);
        cmd.SetComputeTextureParam(cs, kG, "_GB1", gb1);
        cmd.SetComputeTextureParam(cs, kG, "_GB2", gb2);
        cmd.SetComputeTextureParam(cs, kG, "_GBDepth", gbDepth);
        cmd.SetComputeTextureParam(cs, kG, "_GNormalW", gN);
        cmd.SetComputeTextureParam(cs, kG, "_GAlbedoW", gA);
        cmd.SetComputeTextureParam(cs, kG, "_GSpecW", gS);
        cmd.SetComputeTextureParam(cs, kG, "_AovMetalW", aovMetal);
        cmd.DispatchCompute(cs, kG, GBW / 8, GBH / 8, 1);

        // Stamp 2 -> 1-spp DXR Path Trace (640 x 360)
        Ev(cmd, OP_STAMP, b0 + 2);
        foreach (var rt in outs.Values) { cmd.SetRenderTarget(rt); cmd.ClearRenderTarget(false, true, Color.clear); }
        bool skyOk = skyTex != null && skyTex.dimension == TextureDimension.CubeArray;
        if (lights.withRects != RectsOn) lightsDirty = true;   // traceRectLights switched: the list is made again next frame
        var rs = (lights.nRect > 0 || forceExtTracer) && assets.traceExt ? assets.traceExt : assets.trace;
        cmd.SetRayTracingShaderPass(rs, "NRTrace");
        cmd.SetRayTracingAccelerationStructure(rs, "_Scene", rtas);
        cmd.SetRayTracingTextureParam(rs, "_GNormal", gN);
        cmd.SetRayTracingTextureParam(rs, "_GAlbedo", gA);
        cmd.SetRayTracingTextureParam(rs, "_GSpec", gS);
        foreach (var kv in outs) cmd.SetRayTracingTextureParam(rs, kv.Key, kv.Value);
        cmd.SetRayTracingTextureParam(rs, "_SkyTex", skyOk ? skyTex : dummySky);
        cmd.SetRayTracingTextureParam(rs, "_Cookie", lights.cookie != null ? lights.cookie : Texture2D.whiteTexture);
        cmd.SetRayTracingBufferParam(rs, "_Lights", lights.lightBuf);
        cmd.SetRayTracingBufferParam(rs, "_CellRange", lights.cellRangeBuf);
        cmd.SetRayTracingBufferParam(rs, "_CellLights", lights.cellIdxBuf);
        cmd.SetRayTracingVectorParam(rs, "_GridMin", new Vector4(lights.gmin.x, lights.gmin.y, lights.gmin.z, lights.cell));
        cmd.SetRayTracingIntParams(rs, "_GridDim", lights.gdim.x, lights.gdim.y, lights.gdim.z, 0);
        cmd.SetRayTracingIntParam(rs, "_GlobalLightCount", lights.nGlobal);
        cmd.SetRayTracingIntParam(rs, "_SecondaryMip", 0);
        cmd.SetRayTracingMatrixParam(rs, "_CamToWorld", c2w);
        cmd.SetRayTracingMatrixParam(rs, "_InvProj", cam.projectionMatrix.inverse);
        cmd.SetRayTracingVectorParam(rs, "_Cam", new Vector4(tx, ty, cam.nearClipPlane, cam.farClipPlane));
        cmd.SetRayTracingVectorParam(rs, "_Res", new Vector4(OW, OH, GBW, GBH));
        cmd.SetRayTracingVectorParam(rs, "_SunAtten", new Vector4(sunAttenuation.x, sunAttenuation.y, sunAttenuation.z, 0));
        float clampLum = fireflyClamp > 0f ? fireflyClamp : 20f;
        float pClamp = packClamp > 0f ? packClamp : 25f;
        cmd.SetRayTracingFloatParam(rs, "_Exposure", traceExp);
        cmd.SetRayTracingFloatParam(rs, "_ClampLum", exposureRelativeClamp ? 1e9f : clampLum);
        cmd.SetRayTracingFloatParam(rs, "_SkyEnabled", skyOk ? 1f : 0f);
        cmd.SetRayTracingIntParam(rs, "_LightCount", lights.count);
        cmd.SetRayTracingIntParam(rs, "_MaxDepth", MAX_DEPTH);
        cmd.SetRayTracingIntParam(rs, "_DebugMode", 0);
        cmd.SetRayTracingIntParam(rs, "_TraceFlags", TRACE_FLAGS | traceFlagsExtra);
        cmd.SetRayTracingIntParam(rs, "_Seed", seed);
        cmd.SetRayTracingIntParam(rs, "_SampleIndex", 0);
        cmd.DispatchRays(rs, "RayGen", OW, OH, 1, null);

        // Stamp 3 -> Pack (18 planes)
        Ev(cmd, OP_STAMP, b0 + 3);
        int kP = cs.FindKernel("Pack");
        foreach (var (n, t) in PackTexBindings) cmd.SetComputeTextureParam(cs, kP, n, outs[t]);
        cmd.SetComputeTextureParam(cs, kP, "_GNormal", gN);
        cmd.SetComputeTextureParam(cs, kP, "_GAlbedo", gA);
        cmd.SetComputeTextureParam(cs, kP, "_AovMetal", aovMetal);
        bool hasMv = useHdrpMotionVectors && ctx.cameraMotionVectorsBuffer != null && ctx.cameraMotionVectorsBuffer.rt != null;
        cmd.SetComputeTextureParam(cs, kP, "_HdrpMV", hasMv ? (Texture)ctx.cameraMotionVectorsBuffer : gA);
        cmd.SetComputeIntParam(cs, "_UseHdrpMv", hasMv ? 1 : 0);
        cmd.SetComputeTextureParam(cs, kP, "_ObjMv", objMvOn ? (Texture)objMv : gA);
        cmd.SetComputeIntParam(cs, "_UseObjMv", objMvOn ? 1 : 0);
        cmd.SetComputeBufferParam(cs, kP, "_Inp", inp);
        cmd.SetComputeMatrixParam(cs, "_W2C", w2c);
        cmd.SetComputeMatrixParam(cs, "_PrevFromCur", prevFromCur);
        cmd.SetComputeVectorParam(cs, "_Cam", new Vector4(cam.nearClipPlane, cam.farClipPlane, tx, ty));
        cmd.SetComputeVectorParam(cs, "_CamPrev", new Vector4(txPrev, tyPrev, hasPrev ? 1f : 0f, pClamp));
        cmd.SetComputeVectorParam(cs, "_ClampP", new Vector4(exposureRelativeClamp ? 1f : 0f, displayClamp, traceExp, 0f));
        cmd.SetComputeBufferParam(cs, kP, "_ClampDbg", clampDbg);
        cmd.SetComputeVectorParam(cs, "_InjectP", injectFrames > 0 ? injectP : Vector4.zero);
        if (injectFrames > 0) injectFrames--;
        cmd.DispatchCompute(cs, kP, OW / 8, OH / 8, 1);

        // Stamp 4 -> Open RR v1.1 inference (nrrr_unity.dll)
        Ev(cmd, OP_STAMP, b0 + 4);
        Ev(cmd, OP_RUN, 0, 0, useStabilizer ? 4u : 0u, tx, ty);

        // Stamp 5 -> Stab v3 + PrepIndirect
        Ev(cmd, OP_STAMP, b0 + 5);
        if (useStabilizer)
        {
            int kS = cs.FindKernel("Stab"), prev = stCur;
            stCur = 1 - stCur;
            if (!stHas) stAge = 0;
            bool kick = stKickFrames > 0;
            bool cold = stAge < 8;
            if (stKickFrames > 0) stKickFrames--;
            stAge++;
            cmd.SetComputeBufferParam(cs, kS, "_ExpR", exp);
            cmd.SetComputeBufferParam(cs, kS, "_InpR", inp);
            cmd.SetComputeBufferParam(cs, kS, "_OutR", outp);
            cmd.SetComputeTextureParam(cs, kS, "_StabPD", stD[prev]);
            cmd.SetComputeTextureParam(cs, kS, "_StabPS", stS[prev]);
            cmd.SetComputeTextureParam(cs, kS, "_StabPAux", stAux[prev]);
            cmd.SetComputeTextureParam(cs, kS, "_StabPAEma", stAEma[prev]);
            cmd.SetComputeTextureParam(cs, kS, "_StabDW", stD[stCur]);
            cmd.SetComputeTextureParam(cs, kS, "_StabSW", stS[stCur]);
            cmd.SetComputeTextureParam(cs, kS, "_StabAuxW", stAux[stCur]);
            cmd.SetComputeTextureParam(cs, kS, "_StabAEmaW", stAEma[stCur]);
            cmd.SetComputeIntParam(cs, "_StabHas", stHas ? 1 : 0);
            cmd.SetComputeVectorParam(cs, "_StabP", new Vector4(1f, 1f / 16f, 0.2f, 0.6f));
            cmd.SetComputeVectorParam(cs, "_StabM", new Vector4(0.25f, 2f, kick ? 1f : 0f, cold ? 1f : 0f));
            cmd.SetComputeVectorParam(cs, "_StabL", new Vector4(0f, 0.05f, 0.6f, 0.002f));
            cmd.SetComputeVectorParam(cs, "_StabS", new Vector4(1f, 1f / 512f, 0.02f, 2.2f));
            cmd.SetComputeVectorParam(cs, "_StabS2", new Vector4(3.5f, 0.22f, 0.20f, 0.035f));
            cmd.DispatchCompute(cs, kS, OW / 8, OH / 8, 1);
            stHas = true;
        }
        else { stHas = false; stAge = 0; }

        int kPrep = cs.FindKernel("PrepIndirect");
        cmd.SetComputeBufferParam(cs, kPrep, "_InpR", inp);
        cmd.SetComputeBufferParam(cs, kPrep, "_ExpR", exp);
        cmd.SetComputeTextureParam(cs, kPrep, "_StabRD", stD[stCur]);
        cmd.SetComputeTextureParam(cs, kPrep, "_StabRS", stS[stCur]);
        cmd.SetComputeTextureParam(cs, kPrep, "_LoDW", loD);
        cmd.SetComputeTextureParam(cs, kPrep, "_LoSW", loS);
        cmd.SetComputeIntParam(cs, "_Stab", useStabilizer ? 1 : 0);
        cmd.SetComputeIntParam(cs, "_ShowRaw1Spp", viewMode == 3 ? 1 : 0);
        cmd.DispatchCompute(cs, kPrep, OW / 8, OH / 8, 1);

        // 3. Fullscreen bilateral-upsampled additive composite directly onto HDRP's cameraColorBuffer!
        //    CoreUtils.SetRenderTarget(cmd, RTHandle) automatically sets the exact RTHandle / DRS viewport.
        CoreUtils.SetRenderTarget(cmd, ctx.cameraColorBuffer, ClearFlag.None);
        var mpb = ctx.propertyBlock;
        mpb.Clear();
        mpb.SetTexture("_GNormal", gN);
        mpb.SetTexture("_GAlbedo", gA);
        mpb.SetTexture("_GSpec", gS);
        mpb.SetTexture("_LoD", loD);
        mpb.SetTexture("_LoS", loS);
        mpb.SetMatrix("_ORR_W2C", w2c);
        mpb.SetVector("_ORR_Cam", new Vector4(cam.nearClipPlane, cam.farClipPlane, tx, ty));
        mpb.SetVector("_ORR_Res", new Vector4(fw, fh, traceExp, indirectScale));
        mpb.SetVector("_ORR_GB", new Vector4(GBW, GBH, 0f, 0f));
        mpb.SetVector("_ORR_Split", new Vector4(fw * splitRatio, viewMode, useMaterialAO ? 1f : 0f, 0f));
        int passIdx = (viewMode == 2 || viewMode == 3) ? 1 : 0;
        cmd.DrawProcedural(Matrix4x4.identity, compMat, passIdx, MeshTopology.Triangles, 3, 1, mpb);

        // Stamp 6 -> Resolve GPU timestamps
        Ev(cmd, OP_STAMP, b0 + 6);
        Ev(cmd, OP_RESOLVE, b0, STAMPS);

        w2cPrev = w2c;
        txPrev = tx;
        tyPrev = ty;
        hasPrev = true;
        frameNo++;
        ReadTimes();
        if (statsEvery > 0 && frameNo % statsEvery == 0)
            Debug.Log($"Open RR stats frame {frameNo}: lights watched {WatchedLights}, list rebuilds {LightRebuilds}, recolours {LightRecolours}, " +
                      $"Stab kicks from the light watch {LightKicks} (last change: {LastLightChange}), merged rebuilds {MergeRebuilds}, " +
                      $"decals {DecalMode}, GPU {GpuMs[GpuMs.Length - 1]:F2} ms");
    }

    void ReadTimes()
    {
        long f = frameNo - 4;
        if (f < 0 || freq <= 0) return;
        NRRR_ReadStamps(stBuf, STAMPS * (int)(f % STAMP_FRAMES), STAMPS);
        for (int i = 1; i < STAMPS; i++) if (stBuf[i] < stBuf[i - 1]) return;
        double total = (stBuf[STAMPS - 1] - stBuf[0]) / freq * 1000.0;
        if (total <= 0 || total > 1000) return;
        for (int i = 0; i < PartNames.Length; i++)
            GpuMs[i] = 0.9 * GpuMs[i] + 0.1 * ((stBuf[i + 1] - stBuf[i]) / freq * 1000.0);
        GpuMs[PartNames.Length] = 0.9 * GpuMs[PartNames.Length] + 0.1 * total;
    }

#if UNITY_EDITOR
    void OnBeforeAssemblyReload()
    {
        UnityEditor.AssemblyReloadEvents.beforeAssemblyReload -= OnBeforeAssemblyReload;
        Cleanup();
    }
#endif

    protected override void Cleanup()
    {
#if UNITY_EDITOR
        UnityEditor.AssemblyReloadEvents.beforeAssemblyReload -= OnBeforeAssemblyReload;
#endif
        if (ActiveInstance == this) ActiveInstance = null;
        UnityEngine.SceneManagement.SceneManager.sceneLoaded -= OnSceneLoaded;
        WaitGpu();
        if (pluginUp) { NRRR_Shutdown(); pluginUp = false; }
        inp?.Release(); exp?.Release(); outp?.Release(); clampDbg?.Release();
        inp = null; exp = null; outp = null; clampDbg = null;
        lights?.Dispose(); lights = null;
        rtas?.Release(); rtas = null;
        spares.Clear();
        if (spareMesh) Object.DestroyImmediate(spareMesh);
        if (spareMat) Object.DestroyImmediate(spareMat);
        spareMesh = null; spareMat = null;
        foreach (var e in tracked)
        {
            if (e.smr && e.mesh) Object.DestroyImmediate(e.mesh);
            if (e.bake) Object.DestroyImmediate(e.bake);
        }
        foreach (var mc in cells.Values) if (mc.mesh) Object.DestroyImmediate(mc.mesh);
        groups.Clear(); cells.Clear(); groupsDirty = false;
        MergedRenderers = 0; MergedInstances = 0; MergedMeshes = 0;
        tracked.Clear(); seenR.Clear(); movedList.Clear();
        watched.Clear(); seenL.Clear();
        foreach (var px in proxies.Values) if (px.p) Object.DestroyImmediate(px.p);
        proxies.Clear();
        foreach (var rt in fixedRts) if (rt) rt.Release();
        fixedRts.Clear();
        objMv = null; objMvDepth = null;
        dbNone0 = dbNone1 = dbNone3 = null; dbNoneCleared = false; DecalMode = "";
        if (compMat) Object.DestroyImmediate(compMat);
        compMat = null;
        if (motionMat) Object.DestroyImmediate(motionMat);
        motionMat = null;
        if (gbCamGo) Object.DestroyImmediate(gbCamGo);
        gbCamGo = null; gbCam = null;
    }

    // --------------------------------------------------------------------------- Scene RTAS & Light Grid
    static float F(Material m, string n, float def) => m.HasProperty(n) ? m.GetFloat(n) : def;

    static Material MakeProxy(Material m, Shader proxyShader, float exposure, out bool cutout, out bool transparent, out bool doubleSided)
    {
        var p = new Material(proxyShader) { hideFlags = HideFlags.DontSave, name = "orr_px_" + m.name };
        int flags = 0;
        if (m.HasProperty("_BaseColor")) p.SetColor("_BaseColor", m.GetColor("_BaseColor"));
        if (m.HasProperty("_BaseColorMap") && m.GetTexture("_BaseColorMap"))
        {
            p.SetTexture("_BaseColorMap", m.GetTexture("_BaseColorMap"));
            p.SetTextureScale("_BaseColorMap", m.GetTextureScale("_BaseColorMap"));
            p.SetTextureOffset("_BaseColorMap", m.GetTextureOffset("_BaseColorMap"));
        }
        if (m.HasProperty("_MaskMap") && m.GetTexture("_MaskMap") && m.IsKeywordEnabled("_MASKMAP"))
        {
            p.SetTexture("_MaskMap", m.GetTexture("_MaskMap"));
            flags |= FLAG_MASKMAP;
        }
        p.SetFloat("_Metallic", F(m, "_Metallic", 0));
        p.SetFloat("_Smoothness", F(m, "_Smoothness", 0.5f));
        p.SetVector("_MetallicRemap", new Vector4(F(m, "_MetallicRemapMin", 0), F(m, "_MetallicRemapMax", 1), 0, 0));
        p.SetVector("_AORemap", new Vector4(F(m, "_AORemapMin", 0), F(m, "_AORemapMax", 1), 0, 0));
        p.SetVector("_SmoothnessRemap", new Vector4(F(m, "_SmoothnessRemapMin", 0), F(m, "_SmoothnessRemapMax", 1), 0, 0));
        bool emitGI = (m.globalIlluminationFlags & MaterialGlobalIlluminationFlags.AnyEmissive) != 0;
        if (emitGI && m.HasProperty("_EmissiveColor")) p.SetColor("_EmissiveColor", m.GetColor("_EmissiveColor"));
        else p.SetColor("_EmissiveColor", Color.black);
        float w = F(m, "_EmissiveExposureWeight", 1);
        p.SetVector("_EmissiveParams", new Vector4(Mathf.Lerp(1f / exposure, 1f, w), F(m, "_AlbedoAffectEmissive", 0), 0, 0));
        if (m.HasProperty("_TransmittanceColor")) p.SetColor("_TransmittanceColor", m.GetColor("_TransmittanceColor"));
        p.SetFloat("_AlphaCutoff", F(m, "_AlphaCutoff", 0.5f));
        cutout = F(m, "_AlphaCutoffEnable", 0) > 0.5f;
        transparent = F(m, "_SurfaceType", 0) > 0.5f;
        doubleSided = F(m, "_DoubleSidedEnable", 0) > 0.5f;
        if (cutout) flags |= FLAG_CUTOUT;
        if (transparent) flags |= FLAG_TRANSPARENT;
        if (transparent && (m.IsKeywordEnabled("_REFRACTION_THIN") || m.IsKeywordEnabled("_REFRACTION_PLANE") || m.IsKeywordEnabled("_REFRACTION_SPHERE")))
            flags |= FLAG_REFRACTION;
        if (m.shader && m.shader.name.Contains("Unlit"))
        {
            p.SetColor("_BaseColor", Color.black);
            var uc = m.HasProperty("_UnlitColor") ? m.GetColor("_UnlitColor") : Color.black;
            p.SetColor("_EmissiveColor", uc);
            p.SetVector("_EmissiveParams", new Vector4(1f / exposure, 0, 0, 0));
        }
        p.SetFloat("_Flags", flags);
        return p;
    }

    // Scene tracking (2026-12-11, Claude). The acceleration structure holds one instance per (renderer, sub-mesh), with the
    // proxy material made from the renderer's material; inactive or disabled renderers are in it with mask 0. Static renderers
    // (mergeStaticRenderers) are merged per proxy material instead (MergeGroup).
    (Material p, bool cut, bool tr, bool ds) Proxy(Material m)
    {
        if (!proxies.TryGetValue(m, out var px))
        {
            var pm = MakeProxy(m, assets.proxy, traceExpBuilt, out var cut, out var tr, out var ds);
            px = (pm, cut, tr, ds);
            proxies[m] = px;
        }
        return px;
    }

    static HashSet<Renderer> LodSkip()
    {
        var lodSkip = new HashSet<Renderer>();
        foreach (var g in Object.FindObjectsByType<LODGroup>(FindObjectsInactive.Include, FindObjectsSortMode.None))
        {
            var lods = g.GetLODs();
            for (int i = 1; i < lods.Length; i++) foreach (var r in lods[i].renderers) if (r) lodSkip.Add(r);
        }
        return lodSkip;
    }

    // Adds a renderer to the acceleration structure (once; LOD > 0, ray tracing off, shadows-only-and-hidden and meshless ones
    // are remembered and skipped). Static batches (play mode / builds with static batching): the combined mesh's sub-meshes
    // from MeshRenderer.subMeshStartIndex; the combined vertices are in world space (identity), never moved.
    bool AddRenderer(Renderer r, HashSet<Renderer> lodSkip)
    {
        if (!r || rtas == null || !seenR.Add(r)) return false;
        if (lodSkip != null && lodSkip.Contains(r)) { nSkipLod++; return false; }
        if (r.rayTracingMode == UnityEngine.Experimental.Rendering.RayTracingMode.Off) return false;
        uint mask = 0;
        if (r.shadowCastingMode != ShadowCastingMode.ShadowsOnly) mask |= MASK_VISIBLE;
        if (r.shadowCastingMode != ShadowCastingMode.Off) mask |= MASK_SHADOW;
        if (mask == 0) return false;
        var smr = r as SkinnedMeshRenderer;
        var mr = r as MeshRenderer;
        Mesh mesh;
        if (smr)
        {
            if (!smr.sharedMesh) return false;
            mesh = new Mesh { name = "orr_skin_" + smr.name, hideFlags = HideFlags.DontSave };
            mesh.MarkDynamic();
            smr.BakeMesh(mesh, true);   // with useScale = true, localToWorldMatrix x the baked vertices = the skinned world positions
                                       // (checked against bones x bindposes, also with non-uniform and parent scale, 2026-12-11)
        }
        else
        {
            var mf = r.GetComponent<MeshFilter>();
            mesh = mf ? mf.sharedMesh : null;
            if (!mesh) return false;
        }
        var e = new TrackedR { r = r, t = r.transform, go = r.gameObject, smr = smr, mesh = mesh, mask = mask };
        e.vis = r.enabled && e.go.activeInHierarchy;
        e.staticBatch = mr && r.isPartOfStaticBatch;
        int subStart = e.staticBatch ? mr.subMeshStartIndex : 0;
        e.cur = e.prev = e.staticBatch ? Matrix4x4.identity : e.t.localToWorldMatrix;
        var mats = r.sharedMaterials;
        for (int k = 0; k < mats.Length; k++)
        {
            int sub = subStart + k;
            if (sub >= mesh.subMeshCount) break;
            var m = mats[k];
            if (!m || !m.shader || m.shader.name.Contains("Decal")) continue;
            var px = Proxy(m);
            var cfg = new RayTracingMeshInstanceConfig
            {
                mesh = mesh,
                subMeshIndex = (uint)sub,
                material = px.p,
                subMeshFlags = (px.cut || px.tr) ? (RayTracingSubMeshFlags.Enabled | RayTracingSubMeshFlags.UniqueAnyHitCalls)
                                                 : (RayTracingSubMeshFlags.Enabled | RayTracingSubMeshFlags.ClosestHitOnly),
                enableTriangleCulling = !px.ds,
                frontTriangleCounterClockwise = false,
                mask = mask,
                layer = e.go.layer,
                renderingLayerMask = r.renderingLayerMask,
            };
            e.cfgs.Add(cfg);
            e.subs.Add(sub);
        }
        if (e.cfgs.Count == 0) { if (smr) DestroyMesh(mesh); return false; }
        if (smr)
        {
            e.verts = new List<Vector3>(); e.prevVerts = new List<Vector3>();
            mesh.GetVertices(e.prevVerts);
            mesh.SetUVs(3, e.prevVerts);   // the previous positions' channel from the start: the vertex layout never changes later
        }
        if (mergeStaticRenderers && !smr && !e.staticBatch && r.rayTracingMode == UnityEngine.Experimental.Rendering.RayTracingMode.Static && Mergeable(mesh, e.subs))
        {
            e.merged = true;
            var cell = mergeCellSize > 0 ? Vector3Int.FloorToInt(r.bounds.center / mergeCellSize) : Vector3Int.zero;
            for (int k = 0; k < e.cfgs.Count; k++)
            {
                var c = e.cfgs[k];
                var key = (c.material, c.mask, c.renderingLayerMask, c.layer, c.subMeshFlags, c.enableTriangleCulling, cell);
                if (!groups.TryGetValue(key, out var g))
                {
                    if (!cells.TryGetValue(cell, out var mc)) cells[cell] = mc = new MergeCell();
                    g = new MergeGroup { px = c.material, mask = c.mask, layers = c.renderingLayerMask, layer = c.layer, flags = c.subMeshFlags, cull = c.enableTriangleCulling, cell = mc };
                    groups[key] = g;
                    mc.groups.Add(g);
                }
                g.parts.Add((e, k));
                g.cell.dirty = true;
                if (!e.groupsOf.Contains(g)) e.groupsOf.Add(g);
            }
            groupsDirty = true;
            MergedRenderers++;
        }
        else AddInstances(e);
        tracked.Add(e);
        TrackedRenderers = tracked.Count;
        return true;
    }

    // Static merge needs the vertices on the CPU (Read/Write), normals (the proxy's hit shader reads them) and triangles
    static bool Mergeable(Mesh mesh, List<int> subs)
    {
        if (!mesh || !mesh.isReadable || !mesh.HasVertexAttribute(VertexAttribute.Normal)) return false;
        foreach (int s in subs) if (mesh.GetTopology(s) != MeshTopology.Triangles) return false;
        return true;
    }

    void DirtyGroups(TrackedR e)
    {
        foreach (var g in e.groupsOf) g.cell.dirty = true;
        groupsDirty = true;
    }

    // Static merge: (re)make every dirty cell's world-space mesh from its groups' visible parts (positions, normals, UV0: what the
    // proxy's hit shader reads), one sub-mesh per group, and swap the groups' instances. A renderer's vertices go in once, whatever
    // groups its sub-meshes are in. Triangles of a part with a mirroring transform (negative determinant) are wound the other way,
    // so a back face stays a back face in object space terms (the tracer's camera rays cull back faces).
    void RebuildGroups()
    {
        var sw = System.Diagnostics.Stopwatch.StartNew();
        var cache = new Dictionary<Mesh, (List<Vector3> v, List<Vector3> n, List<Vector2> uv)>();
        int[] remap = Array.Empty<int>(), stampOf = Array.Empty<int>();
        int stamp = 0;
        var V = new List<Vector3>(); var Nn = new List<Vector3>(); var UV = new List<Vector2>();
        var I = new List<List<int>>();
        var All = new List<int>();
        var perE = new Dictionary<TrackedR, List<(int k, int gi)>>();
        var order = new List<TrackedR>();
        foreach (var mc in cells.Values)
        {
            if (!mc.dirty) continue;
            V.Clear(); Nn.Clear(); UV.Clear(); perE.Clear(); order.Clear();
            while (I.Count < mc.groups.Count) I.Add(new List<int>());
            for (int gi = 0; gi < mc.groups.Count; gi++)
            {
                var g = mc.groups[gi];
                I[gi].Clear();
                if (g.hasInst) { RemoveInst(g.handle); g.hasInst = false; }
                g.parts.RemoveAll(p => !p.e.r);
                foreach (var (e, k) in g.parts)
                {
                    if (!e.vis) continue;
                    if (!perE.TryGetValue(e, out var l)) { perE[e] = l = new List<(int, int)>(); order.Add(e); }
                    l.Add((k, gi));
                }
            }
            foreach (var e in order)
            {
                if (!cache.TryGetValue(e.mesh, out var src))
                {
                    src = (new List<Vector3>(), new List<Vector3>(), new List<Vector2>());
                    e.mesh.GetVertices(src.v);
                    e.mesh.GetNormals(src.n);
                    if (e.mesh.HasVertexAttribute(VertexAttribute.TexCoord0)) e.mesh.GetUVs(0, src.uv);
                    cache[e.mesh] = src;
                }
                int nv = src.v.Count;
                if (remap.Length < nv) { remap = new int[nv]; stampOf = new int[nv]; }
                stamp++;
                var m = e.cur;
                var nm = m.inverse.transpose;
                bool flip = m.determinant < 0f;
                foreach (var (k, gi) in perE[e])
                {
                    var dst = I[gi];
                    var idx = e.mesh.GetIndices(e.subs[k]);
                    for (int t = 0; t + 2 < idx.Length; t += 3)
                    {
                        for (int q = 0; q < 3; q++)
                        {
                            int vi = idx[t + (flip && q > 0 ? 3 - q : q)];
                            if (stampOf[vi] != stamp)
                            {
                                stampOf[vi] = stamp;
                                remap[vi] = V.Count;
                                V.Add(m.MultiplyPoint3x4(src.v[vi]));
                                Nn.Add(nm.MultiplyVector(src.n[vi]).normalized);
                                UV.Add(vi < src.uv.Count ? src.uv[vi] : Vector2.zero);
                            }
                            dst.Add(remap[vi]);
                        }
                    }
                }
            }
            DestroyMesh(mc.mesh);
            mc.mesh = null;
            int nSub = 0;
            for (int gi = 0; gi < mc.groups.Count; gi++) if (I[gi].Count > 0) nSub++;
            if (nSub > 0)
            {
                // one index buffer, then the sub-mesh ranges (SetIndices per sub-mesh redoes the whole buffer each time: seconds for a map)
                All.Clear();
                for (int gi = 0; gi < mc.groups.Count; gi++) All.AddRange(I[gi]);
                const MeshUpdateFlags fl = MeshUpdateFlags.DontValidateIndices | MeshUpdateFlags.DontNotifyMeshUsers | MeshUpdateFlags.DontRecalculateBounds;
                mc.mesh = new Mesh { name = "orr_merged", hideFlags = HideFlags.DontSave };
                mc.mesh.SetVertices(V);
                mc.mesh.SetNormals(Nn);
                mc.mesh.SetUVs(0, UV);
                mc.mesh.SetIndexBufferParams(All.Count, IndexFormat.UInt32);
                mc.mesh.SetIndexBufferData(All, 0, 0, All.Count, fl);
                mc.mesh.subMeshCount = nSub;
                int sub = 0, start = 0;
                for (int gi = 0; gi < mc.groups.Count; gi++)
                {
                    if (I[gi].Count == 0) continue;
                    mc.mesh.SetSubMesh(sub, new SubMeshDescriptor(start, I[gi].Count, MeshTopology.Triangles), fl);
                    start += I[gi].Count;
                    sub++;
                }
                mc.mesh.RecalculateBounds();
                sub = 0;
                for (int gi = 0; gi < mc.groups.Count; gi++)
                {
                    if (I[gi].Count == 0) continue;
                    var g = mc.groups[gi];
                    var cfg = new RayTracingMeshInstanceConfig
                    {
                        mesh = mc.mesh, subMeshIndex = (uint)sub, material = g.px, subMeshFlags = g.flags, enableTriangleCulling = g.cull,
                        frontTriangleCounterClockwise = false, mask = g.mask, layer = g.layer, renderingLayerMask = g.layers,
                    };
                    g.handle = AddInst(in cfg, Matrix4x4.identity, g.layers, true);
                    g.hasInst = true;
                    sub++;
                }
            }
            mc.dirty = false;
        }
        groupsDirty = false;
        rtasDirty = true;
        MergedInstances = groups.Values.Count(g => g.hasInst);
        MergedMeshes = cells.Values.Count(c => c.mesh);
        MergeCpuMs = sw.Elapsed.TotalMilliseconds;
    }

    // Field-test knobs on a built player's command line (2026-12-11): -orrMergeCell <metres> sets mergeCellSize; a negative value
    // turns the static merge off. Applied at every Setup.
    // Field-test options on a player's command line: -orrMergeCell <m> (negative = merge off), -orrStatsEvery <frames> (log the
    // light and Stab-kick counters every that many frames).
    int statsEvery;
    void CommandLineOverrides()
    {
        var a = Environment.GetCommandLineArgs();
        int i = Array.IndexOf(a, "-orrMergeCell");
        if (i >= 0 && i + 1 < a.Length && float.TryParse(a[i + 1], System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out float v))
        {
            mergeStaticRenderers = v >= 0;
            if (v >= 0) mergeCellSize = v;
        }
        i = Array.IndexOf(a, "-orrStatsEvery");
        statsEvery = i >= 0 && i + 1 < a.Length && int.TryParse(a[i + 1], out int n) ? Math.Max(0, n) : 0;
    }

    static RayTracingAccelerationStructure NewRtas() => new RayTracingAccelerationStructure(new RayTracingAccelerationStructure.Settings(
        RayTracingAccelerationStructure.ManagementMode.Manual, RayTracingAccelerationStructure.RayTracingModeMask.Everything, -1));

    // An object's instances; after the first build each one takes the place of a spare (spareInstances)
    void AddInstances(TrackedR e)
    {
        e.handles.Clear();
        foreach (var cfg in e.cfgs) e.handles.Add(AddInst(in cfg, e.cur, cfg.renderingLayerMask, e.vis));
    }

    void RemoveInstances(TrackedR e)
    {
        foreach (var h in e.handles) RemoveInst(h);
        e.handles.Clear();
    }

    // One instance in, one out; after the first build each takes the place of a spare / gives one back (spareInstances)
    int AddInst(in RayTracingMeshInstanceConfig cfg, Matrix4x4 m, uint id, bool vis)
    {
        if (rtasBuilt && spareInstances > 0)
        {
            if (spares.Count == 0) for (int i = 0; i < CapacityStep; i++) AddSpare();   // grow in one large step
            rtas.RemoveInstance(spares[spares.Count - 1]);
            spares.RemoveAt(spares.Count - 1);
        }
        int h = rtas.AddInstance(in cfg, m, (Matrix4x4?)null, id);
        if (!vis) rtas.UpdateInstanceMask(h, 0u);
        SpareLeft = spares.Count;
        return h;
    }

    void RemoveInst(int h)
    {
        rtas.RemoveInstance(h);
        if (rtasBuilt && spareInstances > 0) AddSpare();
        SpareLeft = spares.Count;
    }

    void AddSpare()
    {
        if (!spareMesh)
        {
            spareMesh = new Mesh { name = "orr_spare", hideFlags = HideFlags.DontSave };
            spareMesh.SetVertices(new List<Vector3> { Vector3.zero, new Vector3(1e-3f, 0, 0), new Vector3(0, 1e-3f, 0) });
            spareMesh.SetTriangles(new[] { 0, 1, 2 }, 0);
            spareMat = new Material(assets && assets.proxy ? assets.proxy : Shader.Find("Hidden/NR/TraceProxy")) { name = "orr_spare", hideFlags = HideFlags.DontSave };
        }
        var cfg = new RayTracingMeshInstanceConfig
        {
            mesh = spareMesh, subMeshIndex = 0, material = spareMat,
            subMeshFlags = RayTracingSubMeshFlags.Enabled | RayTracingSubMeshFlags.ClosestHitOnly,
            enableTriangleCulling = true, mask = 0u,
        };
        int h = rtas.AddInstance(in cfg, Matrix4x4.Translate(new Vector3(0f, -1e5f, 0f)));
        rtas.UpdateInstanceMask(h, 0u);
        spares.Add(h);
    }

    static void DestroyMesh(Mesh m)
    {
        if (!m) return;
        if (Application.isPlaying) Object.Destroy(m); else Object.DestroyImmediate(m);
    }

    static Light[] FindLights() => Object.FindObjectsByType<Light>(FindObjectsSortMode.None);

    // The colour x intensity the tracer uses (also in the light list): SetLightTracerIntensity's intensity when set
    static Vector3 LightCol(Light l, HDAdditionalLightData hd)
    {
        Color c = l.color.linear * (s_tracerIntensity.Count > 0 && s_tracerIntensity.TryGetValue(l, out float ti) ? ti : l.intensity);
        if (l.useColorTemperature) c *= Mathf.CorrelatedColorTemperatureToRGB(l.colorTemperature);
        if (hd) c *= hd.lightDimmer;
        return new Vector3(c.r, c.g, c.b);
    }

    // Everything else the light list uses (a change rebuilds the list; no kick by itself)
    // (rectangles: width, height and the up axis instead of the spot angles; the up axis because a roll moves the rectangle)
    static Vector4 LightShape(Light l, HDAdditionalLightData hd)
    {
        bool rect = l.type == LightType.Rectangle;
        Vector3 up = rect ? l.transform.up : Vector3.zero;
        return new Vector4((int)l.type * 1000f + l.range, rect ? l.areaSize.x * 1000f + l.areaSize.y : l.spotAngle * 1000f + l.innerSpotAngle,
                           hd ? hd.angularDiameter + (hd.applyRangeAttenuation ? 1000f : 0f) : -1f, rect ? up.x + 4f * up.y + 16f * up.z : 0f);
    }

    bool AddLight(Light l, bool initial)
    {
        if (!l || !seenL.Add(l)) return false;
        var w = new WatchedL { l = l, t = l.transform, go = l.gameObject, hd = l.GetComponent<HDAdditionalLightData>() };
        w.on = w.kOn = l.enabled && w.go.activeInHierarchy;
        w.kicks = !s_noKick.Contains(l);
        w.col = w.kCol = LightCol(l, w.hd);
        w.pos = w.kPos = w.t.position;
        w.fwd = w.kFwd = w.t.forward;
        w.shape = LightShape(l, w.hd);
        w.layers = (uint)l.renderingLayerMask;
        w.cookie = l.cookie;
        watched.Add(w);
        WatchedLights = watched.Count;
        if (!initial)
        {
            lightsDirty = true;
            if (w.on && w.kicks) { stKickFrames = 8; LightKicks++; }
        }
        return true;
    }

    // Initial = in Setup (no kick); later scans add what appeared since (spawned objects, additive scene loads).
    void ScanScene(bool initial)
    {
        var lodSkip = LodSkip();
        bool added = false;
        foreach (var r in Object.FindObjectsByType<MeshRenderer>(FindObjectsInactive.Include, FindObjectsSortMode.None)) added |= AddRenderer(r, lodSkip);
        foreach (var r in Object.FindObjectsByType<SkinnedMeshRenderer>(FindObjectsInactive.Include, FindObjectsSortMode.None)) added |= AddRenderer(r, lodSkip);
        if (added) rtasDirty = true;
        foreach (var l in Object.FindObjectsByType<Light>(FindObjectsInactive.Include, FindObjectsSortMode.None)) AddLight(l, initial);
        if (!initial) { seenR.RemoveWhere(r => !r); seenL.RemoveWhere(l => !l); DropDeadLightOptions(); }
    }

    static bool SameVerts(List<Vector3> a, List<Vector3> b)
    {
        if (a.Count != b.Count) return false;
        for (int i = 0; i < a.Count; i++) if (a[i] != b[i]) return false;
        return true;
    }

    // Every frame before the trace: apply what changed since the last frame (CPU; TrackCpuMs).
    void TrackScene()
    {
        var sw = System.Diagnostics.Stopwatch.StartNew();
        if (rescanRequested || (sceneScanInterval > 0 && trackFrame % sceneScanInterval == sceneScanInterval - 1))
        {
            rescanRequested = false;
            ScanScene(false);
        }
        trackFrame++;
        for (int i = tracked.Count - 1; i >= 0; i--)
        {
            var e = tracked[i];
            if (!e.r)
            {
                if (e.merged) { DirtyGroups(e); MergedRenderers--; }   // RebuildGroups drops the destroyed parts
                else RemoveInstances(e);
                if (e.smr) { DestroyMesh(e.mesh); DestroyMesh(e.bake); }
                tracked.RemoveAt(i);
                rtasDirty = true;
                continue;
            }
            bool vis = e.r.enabled && e.go.activeInHierarchy;
            if (vis != e.vis)
            {
                e.vis = vis;
                if (e.merged) DirtyGroups(e);
                else foreach (var h in e.handles) rtas.UpdateInstanceMask(h, vis ? e.mask : 0u);
                rtasDirty = true;
            }
            e.moved = false;
            e.deformed = false;
            e.prev = e.cur;
            if (e.staticBatch) continue;
            var m = e.t.localToWorldMatrix;
            if (!m.Equals(e.cur))   // exact: Unity's == ignores changes below ~1e-5 (slow movement would never be seen)
            {
                e.cur = m;
                if (e.merged) DirtyGroups(e);   // "static" after all: its groups are made again (CPU)
                else foreach (var h in e.handles) rtas.UpdateInstanceTransform(h, m);
                rtasDirty = true;
                e.moved = true;
            }
            if (e.smr && vis)
            {
                // Bake into a spare mesh; when the shape changed it becomes the traced mesh, in new instances (same count: remove, then
                // add). Baking into the traced mesh and UpdateInstanceGeometry (also with UploadMeshData, without MarkDynamic, or
                // re-adding the instance) traced something slightly different from a fresh structure of the same pose (~230 of 230k
                // pixels of the 1 spp differ; HdrpTrackCheck.ParityLag 2026-12-11); a new Mesh object traces identically.
                if (!e.bake) { e.bake = new Mesh { name = e.mesh.name, hideFlags = HideFlags.DontSave }; e.bake.MarkDynamic(); }
                e.smr.BakeMesh(e.bake, true);
                e.bake.GetVertices(e.verts);
                if (!SameVerts(e.verts, e.prevVerts))
                {
                    if (e.prevVerts.Count == e.verts.Count) e.bake.SetUVs(3, e.prevVerts);
                    else e.bake.SetUVs(3, e.verts);
                    foreach (var h in e.handles) rtas.RemoveInstance(h);
                    DestroyMesh(e.mesh);
                    e.mesh = e.bake;
                    e.bake = null;
                    e.handles.Clear();
                    for (int k = 0; k < e.cfgs.Count; k++)
                    {
                        var cfg = e.cfgs[k];
                        cfg.mesh = e.mesh;
                        e.cfgs[k] = cfg;
                        e.handles.Add(rtas.AddInstance(in cfg, e.cur, (Matrix4x4?)null, cfg.renderingLayerMask));
                    }
                    rtasDirty = true;
                    e.moved = true;
                    e.deformed = true;
                }
                (e.prevVerts, e.verts) = (e.verts, e.prevVerts);
            }
            if (e.moved && vis) movedList.Add(e);
        }
        TrackedRenderers = tracked.Count;
        TrackLights();
        TrackCpuMs = TrackCpuMs <= 0 ? sw.Elapsed.TotalMilliseconds : 0.9 * TrackCpuMs + 0.1 * sw.Elapsed.TotalMilliseconds;
    }

    static float Max3(Vector3 v) => Mathf.Max(v.x, Mathf.Max(v.y, v.z));

    // A change of on / off, position, direction, shape, layers or cookie (or a light gone) rebuilds the light list and its grid;
    // a change of colour x intensity alone (a dimmer, a flicker) is written into the list in place (Lights.Recolour). Before
    // 2026-12-11 both rebuilt it: in a game with 2,761 lights over a 300 m map and flickering lamps that took ~1.4 s per frame.
    void TrackLights()
    {
        bool rebuild = false, recolour = false, kick = false;
        for (int i = watched.Count - 1; i >= 0; i--)
        {
            var w = watched[i];
            if (!w.l) { watched.RemoveAt(i); rebuild = true; kick |= w.on && w.kicks; continue; }
            bool on = w.l.enabled && w.go.activeInHierarchy;
            var col = LightCol(w.l, w.hd);
            var pos = w.t.position;
            var fwd = w.t.forward;
            var shape = LightShape(w.l, w.hd);
            var cookie = w.l.cookie;
            uint layers = (uint)w.l.renderingLayerMask;
            // exact comparisons (Equals; also NaN-safe). Unity's Vector == ignores small changes, and a layer mask with every bit set
            // compared as a float (NaN) never equals itself: the list was rebuilt every frame (2026-12-11 test)
            bool other = on != w.on || !pos.Equals(w.pos) || !fwd.Equals(w.fwd) || !shape.Equals(w.shape) || layers != w.layers || cookie != w.cookie;
            bool colCh = !col.Equals(w.col);
            if (other || colCh)
            {
                string why = on != w.on ? "on" : colCh ? "colour" : !pos.Equals(w.pos) ? "position" : !fwd.Equals(w.fwd) ? "direction"
                           : !shape.Equals(w.shape) ? "shape" : layers != w.layers ? "layers" : "cookie";
                LastLightChange = w.l.name + ": " + why;
            }
            if (other) rebuild = true;
            else if (colCh && on) recolour = true;   // an off light is not in the list: nothing to write
            w.kicks = !s_noKick.Contains(w.l);
            if (!w.kicks) { w.kOn = on; w.kCol = col; w.kPos = pos; w.kFwd = fwd; }   // followed, never kicks
            else if (on != w.kOn) kick = true;
            else if (on)
            {
                var d = col - w.kCol;
                float mx = Mathf.Max(Mathf.Max(Max3(col), Max3(w.kCol)), 1e-6f);
                if (Max3(new Vector3(Mathf.Abs(d.x), Mathf.Abs(d.y), Mathf.Abs(d.z))) > lightKickThreshold * mx) kick = true;
                if (w.l.type == LightType.Directional) { if (Vector3.Angle(fwd, w.kFwd) > lightKickAngle) kick = true; }
                else if ((pos - w.kPos).magnitude > lightKickMove * Mathf.Max(w.l.range, 0.1f)) kick = true;
            }
            w.on = on; w.col = col; w.pos = pos; w.fwd = fwd; w.shape = shape; w.layers = layers; w.cookie = cookie;
        }
        WatchedLights = watched.Count;
        if (rebuild) lightsDirty = true;
        else if (recolour) lightsRecolour = true;
        else return;
        if (kick)
        {
            stKickFrames = 8;
            LightKicks++;
            foreach (var w in watched) { w.kOn = w.on; w.kCol = w.col; w.kPos = w.pos; w.kFwd = w.fwd; }
        }
    }

    void EnsureObjMv()
    {
        if (objMv && objMvDepth) return;
        objMv = MakeRT(fixedRts, GBW, GBH, GraphicsFormat.R32G32B32A32_SFloat, false, "orr_objMv");
        objMvDepth = new RenderTexture(new RenderTextureDescriptor(GBW, GBH, GraphicsFormat.None, GraphicsFormat.D32_SFloat)
        {
            msaaSamples = 1, useMipMap = false, autoGenerateMips = false,
        }) { name = "orr_objMvDepth" };
        objMvDepth.Create();
        fixedRts.Add(objMvDepth);
    }

    struct GpuLight { public Vector4 posType, fwdRange, color, spot, right, up; }
    static float LayerBits(Light l) => BitConverter.Int32BitsToSingle((int)l.renderingLayerMask);

    sealed class Lights : IDisposable
    {
        public GraphicsBuffer lightBuf, cellRangeBuf, cellIdxBuf;
        public Texture cookie;
        public int count, nGlobal, nRect;
        public bool withRects;                       // made with rectangle lights on (RectsOn at the time)
        public Vector3 gmin;
        public float cell;
        public Vector3Int gdim;
        public string log;
        public double buildMs;
        readonly GpuLight[] data;
        readonly Light[] slot;                       // the light of each entry of lightBuf (Recolour)
        readonly HDAdditionalLightData[] slotHd;
        static int[] s_cnt = Array.Empty<int>();     // reused between builds (the grid of a large map is ~1M cells)
        static uint[] s_range = Array.Empty<uint>(), s_idx = Array.Empty<uint>();
        static float[] s_dx = Array.Empty<float>(), s_dy = Array.Empty<float>(), s_dz = Array.Empty<float>();

        // From the given lights (the watched ones, or all found), in a fixed order: type, name, then instance id (names repeat);
        // global lights (directional, or no range attenuation) first. The grid: every cell lists, in light order, every local
        // light whose range sphere reaches it (the same cells and order as the per-cell lists before 2026-12-11, now two passes
        // over flat arrays: count, then fill).
        public Lights(Light[] given, int maxCells, bool rects)
        {
            withRects = rects;
            var sw = System.Diagnostics.Stopwatch.StartNew();
            var ents = new List<(GpuLight g, Light l, HDAdditionalLightData hd)>();
            var sceneLights = given.Where(q => q)
                .OrderBy(q => (int)q.type).ThenBy(q => q.name, StringComparer.Ordinal).ThenBy(q => q.GetInstanceID()).ToArray();
            foreach (var l in sceneLights)
            {
                if (!l.enabled || !l.gameObject.activeInHierarchy) continue;
                var hd = l.GetComponent<HDAdditionalLightData>();
                int type = l.type == LightType.Directional ? 0 : l.type == LightType.Point ? 1 : l.type == LightType.Spot ? 2
                         : rects && l.type == LightType.Rectangle ? 3 : -1;
                if (type < 0) continue;
                if (type > 0 && l.range < 0.02f) continue;
                if (type == 3 && !(l.areaSize.x > 0f && l.areaSize.y > 0f)) continue;
                var c = LightCol(l, hd);
                var t = l.transform;
                var gl = new GpuLight
                {
                    posType = new Vector4(t.position.x, t.position.y, t.position.z, type),
                    fwdRange = new Vector4(t.forward.x, t.forward.y, t.forward.z, (hd == null || hd.applyRangeAttenuation) ? l.range : 0),
                    color = new Vector4(c.x, c.y, c.z, type == 0 ? Mathf.Cos(0.5f * (hd ? hd.angularDiameter : 0.5f) * Mathf.Deg2Rad) : 0),
                };
                if (type == 3)
                {
                    // HDRP rectangle light: centre, forward (it emits along it), range always (HDRP's raster cuts at the range also
                    // without range attenuation), color.w = range attenuation on; spot = width, height; right / up = unit axes
                    gl.fwdRange.w = l.range;
                    gl.color.w = (hd == null || hd.applyRangeAttenuation) ? 1f : 0f;
                    gl.spot = new Vector4(l.areaSize.x, l.areaSize.y, 0, LayerBits(l));
                    gl.right = t.right;
                    gl.up = t.up;
                }
                else if (type == 2)
                {
                    float cosO = Mathf.Clamp01(Mathf.Cos(l.spotAngle * 0.5f * Mathf.Deg2Rad));
                    float sinO = Mathf.Sqrt(Mathf.Max(1e-6f, 1f - cosO * cosO));
                    float cosI = Mathf.Clamp01(Mathf.Cos(l.innerSpotAngle * 0.5f * Mathf.Deg2Rad));
                    float scale = 1f / Mathf.Max(1e-4f, cosI - cosO);
                    float cot = cosO / sinO;
                    bool hasCookie = l.cookie != null;
                    if (hasCookie) cookie = cookie ?? l.cookie;
                    gl.spot = new Vector4(scale, -cosO * scale, hasCookie ? 1 : 0, LayerBits(l));
                    gl.right = t.right * cot;
                    gl.up = t.up * cot;
                }
                else gl.spot = new Vector4(0, 1, 0, LayerBits(l));
                ents.Add((gl, l, hd));
            }
            ents = ents.OrderBy(q => (q.g.posType.w < 0.5f || q.g.fwdRange.w <= 0) ? 0 : 1).ToList();   // stable
            data = ents.Select(q => q.g).ToArray();
            slot = ents.Select(q => q.l).ToArray();
            slotHd = ents.Select(q => q.hd).ToArray();
            count = data.Length;
            nGlobal = data.Count(q => q.posType.w < 0.5f || q.fwdRange.w <= 0);
            nRect = data.Count(q => q.posType.w > 2.5f);

            Vector3 lo3 = Vector3.positiveInfinity, hi3 = Vector3.negativeInfinity;
            for (int i = nGlobal; i < count; i++)
            {
                var c3 = (Vector3)data[i].posType; float r = GridR(in data[i]);
                lo3 = Vector3.Min(lo3, c3 - Vector3.one * r); hi3 = Vector3.Max(hi3, c3 + Vector3.one * r);
            }
            if (nGlobal == count) { lo3 = Vector3.zero; hi3 = Vector3.one; }
            gmin = lo3;
            cell = GRID_CELL;
            gdim = Vector3Int.Max(Vector3Int.one, Vector3Int.CeilToInt((hi3 - lo3) / cell));
            while ((long)gdim.x * gdim.y * gdim.z > Math.Max(1, maxCells))
            {
                cell *= 1.25f;
                gdim = Vector3Int.Max(Vector3Int.one, Vector3Int.CeilToInt((hi3 - lo3) / cell));
            }
            int nCells = gdim.x * gdim.y * gdim.z;
            if (s_cnt.Length < nCells) s_cnt = new int[nCells];
            if (s_range.Length < 2 * nCells) s_range = new uint[2 * nCells];
            Array.Clear(s_cnt, 0, nCells);
            long total = 0;
            for (int pass = 0; pass < 2; pass++)
            {
                if (pass == 1)
                {
                    long run = 0;
                    for (int ci = 0; ci < nCells; ci++) { s_range[2 * ci] = (uint)run; s_range[2 * ci + 1] = (uint)s_cnt[ci]; run += s_cnt[ci]; s_cnt[ci] = 0; }
                    total = run;
                    if (s_idx.Length < Math.Max(1, total)) s_idx = new uint[Math.Max(1, total)];
                }
                for (int i = nGlobal; i < count; i++)
                {
                    float cx = data[i].posType.x, cy = data[i].posType.y, cz = data[i].posType.z, r = GridR(in data[i]), r2 = r * r;
                    int x0 = Mathf.Max(0, Mathf.FloorToInt((cx - r - gmin.x) / cell)), x1 = Mathf.Min(gdim.x - 1, Mathf.FloorToInt((cx + r - gmin.x) / cell));
                    int y0 = Mathf.Max(0, Mathf.FloorToInt((cy - r - gmin.y) / cell)), y1 = Mathf.Min(gdim.y - 1, Mathf.FloorToInt((cy + r - gmin.y) / cell));
                    int z0 = Mathf.Max(0, Mathf.FloorToInt((cz - r - gmin.z) / cell)), z1 = Mathf.Min(gdim.z - 1, Mathf.FloorToInt((cz + r - gmin.z) / cell));
                    if (x1 < x0 || y1 < y0 || z1 < z0) continue;
                    AxisD2(ref s_dx, x0, x1, gmin.x, cell, cx);
                    AxisD2(ref s_dy, y0, y1, gmin.y, cell, cy);
                    AxisD2(ref s_dz, z0, z1, gmin.z, cell, cz);
                    for (int z = z0; z <= z1; z++)
                    {
                        float dz2 = s_dz[z - z0];
                        if (dz2 > r2) continue;
                        for (int y = y0; y <= y1; y++)
                        {
                            float dy2 = s_dy[y - y0];
                            if ((float)(dy2 + dz2) > r2) continue;
                            int row = (z * gdim.y + y) * gdim.x;
                            for (int x = x0; x <= x1; x++)
                            {
                                if ((float)((float)(s_dx[x - x0] + dy2) + dz2) > r2) continue;   // = Vector3.sqrMagnitude's order
                                int ci = row + x;
                                if (pass == 0) s_cnt[ci]++;
                                else s_idx[s_range[2 * ci] + (uint)s_cnt[ci]++] = (uint)i;
                            }
                        }
                    }
                }
            }
            if (total == 0) s_idx[0] = 0;
            lightBuf = new GraphicsBuffer(GraphicsBuffer.Target.Structured, Mathf.Max(1, count), 6 * 16);
            if (count > 0) lightBuf.SetData(data);
            cellRangeBuf = new GraphicsBuffer(GraphicsBuffer.Target.Structured, nCells, 8);
            cellRangeBuf.SetData(s_range, 0, 0, 2 * nCells);
            int nIdx = (int)Math.Max(1, total);
            cellIdxBuf = new GraphicsBuffer(GraphicsBuffer.Target.Structured, nIdx, 4);
            cellIdxBuf.SetData(s_idx, 0, 0, nIdx);
            buildMs = sw.Elapsed.TotalMilliseconds;
            log = $"lights {count} (global {nGlobal}" + (nRect > 0 ? $", rectangles {nRect}" : "") + $"), grid {gdim.x}x{gdim.y}x{gdim.z}" + (cell != GRID_CELL ? $" of {cell:F2} m" : "") + $", built in {buildMs:F1} ms";
        }

        // the radius of a light's sphere in the grid: its range; rectangles: range + half the diagonal (the window is 0 beyond
        // the range from the rectangle's closest point)
        static float GridR(in GpuLight g) => g.posType.w > 2.5f ? g.fwdRange.w + 0.5f * Mathf.Sqrt(g.spot.x * g.spot.x + g.spot.y * g.spot.y) : g.fwdRange.w;

        // per cell index along one axis: the squared distance from the light's centre to the cell's slab (Vector3.Max / Min as before)
        static void AxisD2(ref float[] d2, int a0, int a1, float g, float cell, float c)
        {
            if (d2.Length < a1 - a0 + 1) d2 = new float[Math.Max(64, 2 * (a1 - a0 + 1))];
            for (int a = a0; a <= a1; a++)
            {
                float b = g + a * cell;
                float q = Mathf.Max(b, Mathf.Min(c, b + cell));
                float d = q - c;
                d2[a - a0] = d * d;
            }
        }

        // colour x intensity of every entry again (the lights, their slots and the grid unchanged)
        public void Recolour(CommandBuffer cmd)
        {
            if (count == 0) return;
            for (int i = 0; i < count; i++)
            {
                if (!slot[i]) continue;
                var c = LightCol(slot[i], slotHd[i]);
                data[i].color = new Vector4(c.x, c.y, c.z, data[i].color.w);
            }
            cmd.SetBufferData(lightBuf, data);
        }

        public void Dispose() { lightBuf?.Release(); cellRangeBuf?.Release(); cellIdxBuf?.Release(); }
    }

    // --------------------------------------------------------------------------- Double-precision 4x4 helpers
    static double[,] D(Matrix4x4 m) { var a = new double[4, 4]; for (int r = 0; r < 4; r++) for (int c = 0; c < 4; c++) a[r, c] = m[r, c]; return a; }
    static double[,] InverseD(double[,] m)
    {
        var a = (double[,])m.Clone();
        var inv = new double[4, 4];
        for (int i = 0; i < 4; i++) inv[i, i] = 1;
        for (int c = 0; c < 4; c++)
        {
            int p = c;
            for (int r = c + 1; r < 4; r++) if (Math.Abs(a[r, c]) > Math.Abs(a[p, c])) p = r;
            for (int k = 0; k < 4; k++) { (a[c, k], a[p, k]) = (a[p, k], a[c, k]); (inv[c, k], inv[p, k]) = (inv[p, k], inv[c, k]); }
            double piv = a[c, c];
            for (int k = 0; k < 4; k++) { a[c, k] /= piv; inv[c, k] /= piv; }
            for (int r = 0; r < 4; r++)
            {
                if (r == c) continue;
                double f = a[r, c];
                if (f == 0) continue;
                for (int k = 0; k < 4; k++) { a[r, k] -= f * a[c, k]; inv[r, k] -= f * inv[c, k]; }
            }
        }
        return inv;
    }
    static Matrix4x4 Mul(Matrix4x4 a, double[,] b)
    {
        var A2 = D(a);
        var o = new Matrix4x4();
        for (int r = 0; r < 4; r++)
            for (int c = 0; c < 4; c++)
            {
                double s = 0;
                for (int k = 0; k < 4; k++) s += A2[r, k] * b[k, c];
                o[r, c] = (float)s;
            }
        return o;
    }
}
