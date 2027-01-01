// Open RR v1.1 — Native Unity HDRP Integration (CustomPass at AfterOpaqueAndSky)
// Runs inside HDRP's standard rendering pipeline: HDRP renders Direct Lighting, Shadows,
// Emissives, Sky, Decals, Transparents, Particles, Fog, Post-Processing (Bloom/Exposure/ACES/TAA),
// and UI natively, while this CustomPass replaces HDRP's indirect lighting (GI + reflections)
// with 1-spp DXR path tracing + Open RR v1.1 + Stab v3, composited additively into cameraColorBuffer
// in HDRP's live pre-exposed radiance units.
// 2027-01-01 (RAVEN RR 0.1.1): the brightness with Adaptive Probe Volumes, a history drop that really drops the network's history,
// off-centre projections, the full-resolution composite, lights written in place (moving lights in a list of their own), cookies and
// IES, the sun's attenuation from HDRP, emission maps, late / replaced meshes and materials, terrains, and a tracer of its own
// (NRTraceLive; NRTrace / NRTraceExt are kept for the training captures). docs: integration guide 7-4, CHANGELOG.
using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using System.Runtime.InteropServices;
using Unity.Collections;
using Unity.Collections.LowLevel.Unsafe;
using UnityEngine;
using UnityEngine.Experimental.Rendering;
using UnityEngine.Rendering;
using UnityEngine.Rendering.HighDefinition;
using Object = UnityEngine.Object;

[Serializable]
public sealed class OpenRRIndirectPass : CustomPass
{
    public const int GBW = 1280, GBH = 720, OW = 640, OH = 360, N = OW * OH;
    const string DLL = "nrrr_unity_2";        // the number goes up with every new plugin: Unity keeps a loaded one, an import cannot replace its file
    const string VARIANT = "prod";
    public const string Release = "0.1.1";
    const int PLUGIN_API = 2;                // the NRRR_Version this file needs
    const int TRACE_FLAGS = 98, TRACE_EVERYLAYER = 4, MAX_DEPTH = 4, SEED_BASE = 1, SEED_STRIDE = 7919;
    const uint MASK_VISIBLE = 1, MASK_SHADOW = 2;
    const uint LAYER_BITS = 0xFFFFFF;        // of a rendering layer mask in an instance id, which has 24. All 32 set ("Everything") would mean "no id" to Unity
    const int FLAG_MASKMAP = 1, FLAG_CUTOUT = 2, FLAG_TRANSPARENT = 4, FLAG_REFRACTION = 8, FLAG_EMISSIVEMAP = 16, FLAG_UNLIT = 32, FLAG_EMISSIVEBASE = 64;
    const int OP_RUN = 1, OP_STAMP = 2, OP_RESOLVE = 3;
    const uint RUN_WRITE_OAV = 4, RUN_DROP_HISTORY = 32;   // flags of OP_RUN (passes.slang Params.flags)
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
    // Directional lights that interact with the sky lose light in the air (physically based sky). On: the tracer applies what HDRP applies
    // to its own direct light, with HDRP's own function. (Until 0.1.0 a constant, 0.85 / 0.82 / 0.78, fitted to one sample scene, was
    // multiplied onto every directional light of every project.) directionalLightScale: an extra factor, 1 = none.
    public bool sunAtmosphere = true;
    public Vector3 directionalLightScale = Vector3.one;
    public bool useStabilizer = true;
    public bool useMaterialAO = true;
    // The factors HDRP's Lit material puts on its own indirect light, from HDRP's table: the light that leaves a rough metal after more than
    // one bounce between its microfacets (+10 % at roughness 0.5, +30-40 % at 0.7), and the diffuse lobe's reflectance (about 0.9 on smooth
    // surfaces). With them a surface in uniform light has the brightness HDRP gives it. Missing in 0.1.0.
    public bool matchHdrpShading = true;
    // Full-resolution composite: each screen pixel gathers the 640 x 360 indirect light on its own surface (HDRP's depth and normal, TAA
    // jitter included), so TAA / DLSS / FSR can smooth the edges. Off: from the nearest texel of the unjittered 1280 x 720 G-buffer (0.1.0:
    // stair steps on thin far geometry lit by indirect light only).
    public bool fullResComposite = true;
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
    // Gradual registration: renderers found by a scan after Setup are added a few per frame (visible ones first, nearest the camera
    // first), up to newInstancesPerFrame ray tracing instances (sub-meshes) per frame; hidden ones only hiddenInstancesPerFrame. A
    // streamed block of 150-250 tiles (~1,000 new bottom-level structures) added at once took 0.7-1.5 s. 0 = all at once.
    public int newInstancesPerFrame = 96;
    public int hiddenInstancesPerFrame = 16;
    // Objects on layers the camera does not draw (Camera.cullingMask) neither light nor shadow the others. Off: they do (e.g. a player body
    // hidden from its own camera that should still throw a shadow in the indirect light).
    public bool useCameraCullingMask = true;
    // Unity terrains in the tracer: one mesh per terrain from its height map (at most terrainResolution x terrainResolution points) with
    // the colour of its layers baked into one texture. Trees, grass and later edits of the heights are not traced.
    public bool traceTerrains = true;
    // Which glowing materials light the tracer's scene. Off: those whose Emission > Global Illumination is Realtime or Baked (and all Unlit ones).
    // HDRP's default is None: then Notes counts them. On: also those left at that default, as in HDRP's own ray tracing. Not the default here:
    // where lamps are made of a light and a glowing part, both would count (a station with 479 lights: 4 times the light).
    public bool traceEmission = false;
    public int terrainResolution = 257;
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
    // HDRP rectangle lights in the tracer. Off: skipped (they then give HDRP's direct light but no indirect light). Disc lights are not
    // drawn by HDRP's raster direct light (Lit: rectangles and tubes only) and are skipped; tube lights, box and pyramid spots and barn
    // doors are not handled (Notes counts the skipped lights).
    public bool traceRectLights = true;
    // Lights that move, or that appear after the list was made, are kept in a list of their own that every shading point looks at; the
    // others are in the grid. So a moving light costs no grid rebuild. More moving lights than this: the list is made again, larger.
    public int movingLightSlots = 64;
    // A light whose shadows are off in HDRP lights through everything in HDRP's direct light. In the tracer, objects closer to it than
    // this (metres) let its light pass, so a lamp inside its opaque housing still gives bounce light, while walls farther away keep
    // stopping it. 1e6: nothing stops it (as HDRP's direct light; the bounce light then also passes through walls).
    // Lights with shadows: casters closer than the light's shadow near plane are ignored, as in HDRP's shadow maps.
    public float unshadowedLightClearance = 0.5f;
    [NonSerialized] public int traceFlagsExtra;      // checks only: OR-ed into the tracer's flags (1 = validation outputs)
    [NonSerialized] public int RectLights;           // rectangle lights in the list
    // Frames where HDRP builds its own ray tracing acceleration structure for this camera (an HDRP ray-traced effect is on, e.g.
    // ray-traced AO from a volume) are skipped: that build next to Open RR's trace hung D3D12 (887a0006; 2026-12-11, and once in
    // a ported scene). OpenRRHdrpSetup turns the camera's HDRP ray tracing off in Play mode
    // only; for edit-mode rendering turn the RayTracing frame setting off on the camera. Off: trace anyway (not recommended).
    public bool skipWhenHdrpRayTracing = true;

    // Live runtime telemetry (read by HUD / tests)
    [NonSerialized] public double[] GpuMs = new double[PartNames.Length + 1];
    [NonSerialized] public int LastWidth, LastHeight;
    [NonSerialized] public string Status = "uninitialized";   // "OK" while the pass can run; else why it cannot
    [NonSerialized] public string SceneSummary = "";
    // What of the scene the pass does not light or does not trace (lights, materials, settings); "" = nothing found
    [NonSerialized] public string Notes = "";
    [NonSerialized] public int NoteKinds;                     // grows when a kind of note appears that was not there (the counts inside change often)
    // Renders of the target camera since the pass last drew its light: OpenRRHdrpSetup adds 1 at the start of each, Execute sets it back
    // to 0. Small: RAVEN lights the camera, so HDRP's own indirect light has to be off; when it grows (the pass is off, failed or
    // skips frames) OpenRRHdrpSetup gives HDRP's indirect light back. SkipReason: why the last render drew nothing ("" = it drew).
    [NonSerialized] public int RendersSinceDrawn;
    // Set by OpenRRHdrpSetup for a render in which HDRP's own indirect light is on (the pass had been skipping frames): the pass runs and builds
    // its history but adds no light, else the frame in which it comes back would be lit twice.
    [NonSerialized] public bool holdLight;
    // OpenRRHdrpSetup names the camera: the pass draws for targetCamera and nothing else (without a Setup and without a target it takes the camera
    // that is rendered).
    [NonSerialized] public bool driven;
    [NonSerialized] public string SkipReason = "";
    [NonSerialized] public string PluginInfo = "";            // NRRR_GetInfo after Setup (adapter, variant, release, model, memory)
    // "" or why HDRP built its own acceleration structure in the last frame of the target camera; HdrpRayTracingSkips: frames skipped for it
    [NonSerialized] public string HdrpRayTracing = "";
    [NonSerialized] public int HdrpRayTracingSkips;
    // Scene tracking telemetry: tracked renderers, objects drawn into the motion target this frame, CPU ms of the tracking
    // (smoothed), light list rebuilds and Stab kicks from the light watch since Setup.
    [NonSerialized] public int TrackedRenderers, MovedObjects, WatchedLights, LightRebuilds, LightKicks, SpareLeft;
    // PendingRenderers: found by a scan, waiting for their turn (newInstancesPerFrame); RegisteredInstances: added this frame.
    // Replaced: renderers registered again because their mesh or materials were swapped; ProxyUpdates: materials whose values changed
    [NonSerialized] public int PendingRenderers, RegisteredInstances, Replaced, ProxyUpdates, Terrains, MovingLights, Cookies;
    // LightRecolours: frames in which changed lights were written into the list in place (no grid rebuild). LightBuildMs: CPU ms of the
    // last light list (re)build. Merged*: static merge (renderers merged, instances they became, merged-group rebuilds after setup).
    [NonSerialized] public int LightRecolours, MergedRenderers, MergedInstances, MergedMeshes, MergeRebuilds;
    [NonSerialized] public double TrackCpuMs, LightBuildMs, MergeCpuMs;
    [NonSerialized] public string LastLightChange = "";   // the last light change seen ("name: what"), for finding a light that changes every frame
    // How the G-buffer draw keeps decals out: "off" (DECALS_OFF: the HDRP asset does not support decals) or "neutral 3RT" /
    // "neutral 4RT" (HDRP's decal variant with "no decal" DBuffer textures bound; see DrawGBuffer).
    [NonSerialized] public string DecalMode = "";

    // Static reference for controller access
    public static OpenRRIndirectPass ActiveInstance { get; private set; }
    // The plugin has one context per process, so one pass runs at a time: the first one. A second one (two levels loaded at once, each with its
    // own) waits and starts when the first has ended.
    static OpenRRIndirectPass s_owner;
    bool waiting, restart;
    int trouble;   // 100 for every render that threw, 1 less for every good one; at 300 the pass stops

    // -------------------------------------------------------------------------------------- Plugin C API
    [StructLayout(LayoutKind.Sequential)]
    struct Op { public int op, a, b; public uint flags; public float tanx, tany, shx, shy; }

    [DllImport(DLL)] static extern int NRRR_Version();
    [DllImport(DLL)] static extern int NRRR_State();     // 1 running, 0 not initialised, -1 stopped by an error
    [DllImport(DLL)] static extern int NRRR_GetInfo(byte[] buf, int n);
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

    static string PluginError() { var b = new byte[4096]; NRRR_GetError(b, b.Length); return Str(b); }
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

    void Ev(CommandBuffer cmd, int op, int a = 0, int b = 0, uint flags = 0, float tx = 0, float ty = 0, float sx = 0, float sy = 0)
    {
        if (ring == IntPtr.Zero) ring = Marshal.AllocHGlobal(32 * RING);
        var p = IntPtr.Add(ring, 32 * (ringPos++ % RING));
        Marshal.StructureToPtr(new Op { op = op, a = a, b = b, flags = flags, tanx = tx, tany = ty, shx = sx, shy = sy }, p, false);
        cmd.IssuePluginEventAndData(evFunc, evId, p);
    }

    // --------------------------------------------------------------------------------------- GPU resources
    OpenRRHdrpAssets assets;
    ComputeShader cs;
    Material compMat, motionMat;
    MaterialPropertyBlock motionMpb;
    RenderTexture objMv, objMvDepth;   // made on the first frame with a moving object (1280 x 720 RGBA32F + D32: 18.4 MB)
    GameObject gbCamGo;
    Camera gbCam, lastGbCam, lastCam;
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
    Dictionary<string, RenderTexture> outs;      // _OutDiff, _OutGloss; _OutDirect, _OutDirectSpec (checks; 1 x 1 otherwise)
    RenderTexture loD, loS, dummySky;
    readonly RenderTexture[] stD = new RenderTexture[2], stS = new RenderTexture[2], stAux = new RenderTexture[2], stAEma = new RenderTexture[2];

    RayTracingAccelerationStructure rtas;
    // One proxy per scene material (MakeProxy). Materials are looked at again a few per frame (every one within 30 frames, one that just
    // changed every frame for a while), so colours and emission animated by scripts reach the tracer.
    sealed class ProxyMat
    {
        public Material src, p; public bool cut, tr, ds, known; public int crc, hot; public float emit;
        public bool unused;      // it glows, but is left out (traceEmission)
        public float kEmit; public long kickedAt = -100000, changedAt = -100000; public int wait;   // its emission when it last kicked the stabilizer; when that was; its last change; the frames to the next kick
    }
    readonly Dictionary<Material, ProxyMat> proxies = new Dictionary<Material, ProxyMat>();
    readonly List<ProxyMat> proxyList = new List<ProxyMat>();
    int slowProxy, slowR;
    // One entry per renderer in the acceleration structure (2026-12-11 scene tracking)
    sealed class Lower { public Renderer r; public Transform t; public MeshFilter mf; public List<int> solid = new List<int>(); }
    sealed class TrackedR
    {
        public Renderer r; public Transform t; public GameObject go; public SkinnedMeshRenderer smr; public MeshFilter mf;
        public Material[] mats; public int layer;
        public Mesh mesh;                       // MeshFilter.sharedMesh, or our baked pose of a skinned mesh
        public Mesh src;                        // skinned: the SkinnedMeshRenderer's mesh when it was registered
        public Mesh bake;                       // skinned: the next pose is baked here (becomes `mesh` when the shape changed)
        public readonly List<int> handles = new List<int>(), subs = new List<int>();
        public readonly List<int> solid = new List<int>();   // the sub-meshes the G-buffer shows (not transparent, not for shadows only)
        public readonly List<RayTracingMeshInstanceConfig> cfgs = new List<RayTracingMeshInstanceConfig>();
        public uint mask, rlayers; public UnityEngine.Experimental.Rendering.RayTracingMode mode;
        public int nVerts; public long nIndex;          // of its mesh when it was registered (a mesh may be filled or changed in place)
        public Lower[] lower; public bool inLod;        // the first level of a LODGroup: its lower levels (at the first renderer of the level only)
        public bool vis, moved, deformed, staticBatch, isStaticRt, skinned, gone;   // gone: taken out, its merged parts go with the next rebuild
        public Matrix4x4 cur, prev;
        public List<Vector3> verts, prevVerts;  // skinned: this frame's and the previous frame's baked positions
        public bool changed;                    // its mesh was changed in place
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
    bool groupsDirty, groupsUrgent;   // urgent: something merged was hidden, moved or removed (not only added)
    readonly List<TrackedR> tracked = new List<TrackedR>();
    readonly HashSet<Renderer> seenR = new HashSet<Renderer>();
    readonly List<TrackedR> movedList = new List<TrackedR>();
    readonly List<Renderer> pendingR = new List<Renderer>();
    readonly HashSet<Renderer> pendingSet = new HashSet<Renderer>();
    HashSet<Renderer> pendingLodSkip;
    Vector3 trackCamPos;
    int cullMask = -1;
    sealed class TrackedT
    {
        public Terrain t; public TerrainData data; public Mesh mesh; public Material mat; public RenderTexture colour; public int handle; public bool vis; public Vector3 pos;
    }
    readonly List<TrackedT> terrains = new List<TrackedT>();
    readonly HashSet<Terrain> seenT = new HashSet<Terrain>();
    sealed class WatchedL
    {
        public Light l; public Transform t; public HDAdditionalLightData hd;
        public Color rawCol; public float rawInt, rawTemp, rawDim; public bool useTemp;      // what col was made from
        public bool on, kOn, kicks = true; public Vector3 col, kCol, pos, kPos, fwd, kFwd; public Quaternion rot;
        public LightShape shape; public Vector3 atm = Vector3.one; public float fade = 1f;
        public long movedAt = -1000;         // trackFrame of its last move
        public int type = -1, slot = -1;     // type: 0 directional, 1 point, 2 spot, 3 rectangle, -1 not traced; slot: its entry in the light list
        public int cookie;                   // its cookie slice + 1, 0 none
    }
    readonly List<WatchedL> watched = new List<WatchedL>();
    readonly HashSet<Light> seenL = new HashSet<Light>();
    bool kickWhenIn;                                     // the stabilizer is kicked once when everything of a level loaded on top is in
    bool rescanRequested, registerAll, pruneRequested;   // registerAll: the next scan takes everything at once (a scene load, not things that appeared)
    int leftSincePrune;
    long trackFrame;
    int nSkipLod;
    Lights lights;
    bool builtRects;                            // what the list was made with
    Vector3 builtScale; float builtClear; long builtAt;
    Texture skyTex;

    bool pluginUp, stopped, rtasDirty = true, lightsDirty = true, rtasBuilt, dropHistory;   // stopped: no more frames until the next Setup (Status says why)
    readonly List<int> spares = new List<int>();
    const int CapacityStep = 1024;
    static int rtasHighWater;   // the largest instance count built in this session (spares included)
    Mesh spareMesh;
    Material spareMat;
    int stCur, stAge, stKickFrames;
    bool stHas, hasPrev;
    Matrix4x4 w2cPrev;
    ViewProj vpPrev;
    long frameNo;
    readonly ulong[] stBuf = new ulong[STAMPS];

    static ShaderTagId s_DepthOnly, s_DepthForwardOnly, s_GBuffer;
    static int[] idDBuffer;
    static bool idsReady;

    static void EnsureIds()
    {
        if (idsReady) return;
        s_DepthOnly = new ShaderTagId("DepthOnly");
        s_DepthForwardOnly = new ShaderTagId("DepthForwardOnly");
        s_GBuffer = new ShaderTagId("GBuffer");
        idDBuffer = new[] { Shader.PropertyToID("_DBufferTexture0"), Shader.PropertyToID("_DBufferTexture1"),
                            Shader.PropertyToID("_DBufferTexture2"), Shader.PropertyToID("_DBufferTexture3") };
        idsReady = true;
    }

    // The camera's projection as the passes use it: a view ray's slopes are ndc x tan + shift (x right, y up). The shift is not 0 for
    // off-centre projections (physical cameras with lens shift, custom projection matrices).
    struct ViewProj
    {
        public float tx, ty, sx, sy, ox, oy;   // ox, oy: the matrix's m02, m12 (shift / tan)
        public ViewProj(Matrix4x4 m) { tx = 1f / m.m00; ty = 1f / m.m11; ox = m.m02; oy = m.m12; sx = ox * tx; sy = oy * ty; }
    }

    // The view HDRP draws with: the directions of the camera's view matrix (a script may have set one) from the position of its transform
    // (HDRP's camera-relative rendering drops the matrix's own translation). For a camera without a matrix of its own: Unity's matrices as they are.
    static Matrix4x4 ViewOf(Camera cam, out Matrix4x4 c2w)
    {
        var v = cam.worldToCameraMatrix;
        c2w = cam.cameraToWorldMatrix;
        var p = cam.transform.position;
        Vector3 t = -v.MultiplyVector(p), d = t - (Vector3)v.GetColumn(3);
        if (d.magnitude <= 1e-4f + 1e-5f * p.magnitude) return v;
        v.SetColumn(3, new Vector4(t.x, t.y, t.z, 1f));
        c2w = v.inverse;
        return v;
    }

    // Only run on the main Game camera so SceneView / ReflectionProbes never pollute temporal state
    protected override bool executeInSceneView => false;

    public void MarkLightsDirty(bool kickStab = true) { lightsDirty = true; if (kickStab) stKickFrames = 8; }

    // Per-light options (2026-12-11, field test in a game; static, so they can be set before the pass exists and stay over
    // Setup). SetLightTracerIntensity: the tracer uses this intensity instead of the light's own (NaN: the light's own again),
    // e.g. a flickering lamp's mean, so its indirect light stays steady while HDRP's direct light flickers. SetLightKicks(false):
    // the light's changes are still followed but never kick Stab v3 (the light list is updated; Stab follows slowly).
    static readonly Dictionary<Light, float> s_tracerIntensity = new Dictionary<Light, float>();
    static readonly HashSet<Light> s_noKick = new HashSet<Light>();
    static readonly HashSet<Material> s_noKickM = new HashSet<Material>();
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
    // the same for a material whose emission changes (a flickering tube)
    public static void SetMaterialKicks(Material m, bool kicks)
    {
        if (!m) return;
        if (kicks) s_noKickM.Remove(m); else s_noKickM.Add(m);
    }
    static void DropDeadLightOptions()
    {
        s_noKickM.RemoveWhere(k => !k);
        foreach (var k in s_tracerIntensity.Keys.Where(k => !k).ToList()) s_tracerIntensity.Remove(k);
        s_noKick.RemoveWhere(k => !k);
    }
    public void MarkRtasDirty() { rtasDirty = true; }
    // Scene tracking: pick up new renderers and lights now instead of at the next scan (trackSceneChanges on)
    public void RescanScene() => rescanRequested = true;
    // Kept (static) until the object is destroyed: objects with HideFlags.DontSave are found by no scan, also not by the one of the next Setup
    static readonly HashSet<Renderer> s_extraR = new HashSet<Renderer>();
    static readonly HashSet<Light> s_extraL = new HashSet<Light>();
    public void RegisterRenderer(Renderer r)
    {
        if (!r) return;
        s_extraR.Add(r);
        if (rtas != null && AddRenderer(r, LodSkip(r))) rtasDirty = true;
    }
    // A mesh whose vertices were changed in place while their number stayed the same (Mesh.SetVertices, ...): a new number is seen within 30 frames
    public void RefreshRenderer(Renderer r)
    {
        for (int i = tracked.Count - 1; i >= 0; i--) if (ReferenceEquals(tracked[i].r, r)) { Reregister(i); return; }
        RegisterRenderer(r);
    }
    public void RegisterLight(Light l)
    {
        if (!l) return;
        s_extraL.Add(l);
        if (lights != null) AddLight(l, false);
    }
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

    // The next frame starts without any history (a camera cut, a teleport, another scene): the network's, the stabilizer's and the motion.
    // Done on the GPU's own timeline (RUN_DROP_HISTORY), so it can be called at any time; nothing waits. (Until 0.1.0 only the
    // stabilizer's history and the motion were dropped, and the network mixed in the old picture where the surfaces happened to match.)
    public void ResetHistory()
    {
        dropHistory = true;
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

    // An exception in here would cost HDRP the whole frame (a black picture), every frame: the pass stops instead and says why, and
    // OpenRRHdrpSetup gives HDRP's own indirect light back.
    protected override void Setup(ScriptableRenderContext renderContext, CommandBuffer cmd) => TryBegin();

    void TryBegin()
    {
        stopped = false;
        try { Begin(); }
        catch (Exception e) { Stop("setup failed: " + e.Message); Debug.LogException(e); }
    }

    // An OpenRRHdrpSetup runs: only the pass it drives may start (another one would add its light to HDRP's)
    internal static bool s_anyDriven;
    internal static OpenRRIndirectPass Owner => s_owner;
    int waited;

    static bool InUse(OpenRRIndirectPass p)
    {
        foreach (var v in Resources.FindObjectsOfTypeAll<CustomPassVolume>()) if (v && v.isActiveAndEnabled && v.customPasses.Contains(p)) return true;
        foreach (CustomPassInjectionPoint i in Enum.GetValues(typeof(CustomPassInjectionPoint)))
            foreach (var g in CustomPassVolume.GetGlobalCustomPasses(i)) if (ReferenceEquals(g.instance, p)) return true;
        return false;
    }

    void Stop(string why) { stopped = true; SkipReason = Status = why; }
    public bool Stopped => stopped;
    // Starts again from nothing in its next render (after a stop: OpenRRHdrpSetup calls it when it is switched on again)
    public void Restart() { restart = true; }

    void Begin()
    {
        restart = false;
        if (s_owner != null && s_owner != this && !InUse(s_owner)) s_owner.Cleanup();   // (taken out of its volume's list: HDRP does not end such a pass)
        waiting = (s_owner != null && s_owner != this) || (s_anyDriven && !driven);
        if (waiting) { Status = "waiting: another OpenRRIndirectPass is running (one at a time)"; return; }
        ActiveInstance = this;
        lastCam = null;
        hasPrev = false; stHas = false; stAge = 0; stKickFrames = 0; trouble = 0;   // everything below is new
        targetColorBuffer = TargetBuffer.Camera;
        targetDepthBuffer = TargetBuffer.None;
#if UNITY_EDITOR
        UnityEditor.AssemblyReloadEvents.beforeAssemblyReload -= OnBeforeAssemblyReload;
        UnityEditor.AssemblyReloadEvents.beforeAssemblyReload += OnBeforeAssemblyReload;
#endif

        try
        {
            if (NRRR_Ready() != 1) { Status = DLL + " not ready (RAVEN RR needs Direct3D 12: Player settings, Graphics APIs; and Load on startup in the plugin's import settings)"; return; }
            int api = NRRR_Version();
            if (api != PLUGIN_API)
            {
                Status = $"{DLL}.dll has interface {api}, RAVEN RR {Release} needs {PLUGIN_API}: close Unity, delete the file and import the package again";
                return;
            }
        }
        catch (Exception e) { Status = "plugin load failed: " + e.Message; return; }
        if (!SystemInfo.supportsRayTracing) { Status = "this GPU, driver or graphics API has no ray tracing (DXR)"; return; }

#if !UNITY_EDITOR
        if (GraphicsSettings.currentRenderPipeline is HDRenderPipelineAsset hda && hda.currentPlatformRenderPipelineSettings.supportedLitShaderMode == RenderPipelineSettings.SupportedLitShaderMode.ForwardOnly)
        {
            Status = "the HDRP asset supports Forward only, so this build has no G-buffer shaders (set Lit Shader Mode to Deferred or Both)";
            return;
        }
#endif
        CommandLineOverrides();
        assets = OpenRRHdrpAssets.Load();
        if (!assets || !assets.traceLive || !assets.proxyLive) { Status = "Resources/" + OpenRRHdrpAssets.ResourceName + " missing (Open RR/HDRP menu: make the assets)"; return; }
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

        // the tracer's outputs; the direct-light ones only for the checks (traceFlagsExtra 1, set before Setup)
        outs = new Dictionary<string, RenderTexture>();
        foreach (var n in new[] { "_OutDiff", "_OutGloss", "_OutDirect", "_OutDirectSpec" })
        {
            bool full = !n.StartsWith("_OutDirect") || (traceFlagsExtra & 1) != 0;
            outs[n] = MakeRT(fixedRts, full ? OW : 1, full ? OH : 1, GraphicsFormat.R32G32B32A32_SFloat, true, "orr_tr_" + n);
        }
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
            Status = "NRRR_Init failed: " + PluginError();
            return;
        }
        pluginUp = true;
        s_owner = this;
        dropHistory = false;   // the plugin starts from the zero state
        freq = NRRR_TimestampFrequency();
        { var b = new byte[4096]; NRRR_GetInfo(b, b.Length); PluginInfo = Str(b); }

        rtas = NewRtas();
        rtasBuilt = false;
        nSkipLod = 0;
        notes.Clear();
        leftOut = 0; kickWhenIn = false;
        var eye = targetCamera ? targetCamera : Camera.main;
        cullMask = useCameraCullingMask && eye ? eye.cullingMask : -1;
        if (eye) trackCamPos = eye.transform.position;
        ScanScene(true);
        RebuildGroups();
        MergeRebuilds = 0;
        spares.Clear();
        int real = tracked.Sum(e => e.handles.Count) + groups.Values.Count(g => g.hasInst) + terrains.Count;
        if (spareInstances > 0)
        {
            int cap = Math.Max(rtasHighWater, (real + spareInstances + CapacityStep - 1) / CapacityStep * CapacityStep);
            for (int i = real; i < cap; i++) AddSpare();
        }
        SpareLeft = spares.Count;
        trackFrame = 0;
        BuildLights(null);
        lightsDirty = false;
        rtasDirty = true;
        rescanRequested = registerAll = pruneRequested = false;
        UnityEngine.SceneManagement.SceneManager.sceneLoaded -= OnSceneLoaded;
        UnityEngine.SceneManagement.SceneManager.sceneLoaded += OnSceneLoaded;
        UnityEngine.SceneManagement.SceneManager.sceneUnloaded -= OnSceneUnloaded;
        UnityEngine.SceneManagement.SceneManager.sceneUnloaded += OnSceneUnloaded;
        int nSkin = tracked.Count(e => e.smr);
        SceneSummary = $"RTAS {real} inst ({tracked.Count} renderers, {proxies.Count} mats, {nSkin} skinned, skipped LOD>0 {nSkipLod}; " +
                       (mergeStaticRenderers ? $"static merge (cell {mergeCellSize:0.#} m): {MergedRenderers} renderers -> {MergedMeshes} meshes, {MergedInstances} inst, {MergeCpuMs:F0} ms" : "static merge off") +
                       (terrains.Count > 0 ? $"; {terrains.Count} terrains" : "") + "); " + lights.log;
        CheckProject();
        Status = "OK";
    }

    void OnSceneLoaded(UnityEngine.SceneManagement.Scene s, UnityEngine.SceneManagement.LoadSceneMode m)
    {
        rescanRequested = true;
        if (m != UnityEngine.SceneManagement.LoadSceneMode.Single) { kickWhenIn = true; return; }
        ResetHistory();        // the pass outlived its scene: another place
        registerAll = true;    // all of it at once, as at a start (a few per frame, and the sky would shine through walls that are not in yet)
    }

    void OnSceneUnloaded(UnityEngine.SceneManagement.Scene s) { pruneRequested = rescanRequested = true; }

    // What the pass found that it does not handle; one line per kind (Notes)
    readonly SortedDictionary<string, string> notes = new SortedDictionary<string, string>();
    void Note(string kind, string text) { if (!notes.ContainsKey(kind)) NoteKinds++; notes[kind] = text; }

    int checkedMats = -1;
    void CheckProject()
    {
        checkedMats = proxyList.Count;
        var a = GraphicsSettings.currentRenderPipeline as HDRenderPipelineAsset;
        if (a && a.currentPlatformRenderPipelineSettings.supportedLitShaderMode == RenderPipelineSettings.SupportedLitShaderMode.ForwardOnly)
            Note("forward", "the HDRP asset supports Forward only: player builds then have no G-buffer shaders and RAVEN RR lights nothing there (set Lit Shader Mode to Deferred or Both)");
        // opaque materials drawn by HDRP's forward pass only: HDRP's indirect light is off for them and RAVEN's G-buffer does not have them
        int fwd = 0, coat = 0; string ex = null, exC = null;
        foreach (var p in proxyList)
        {
            if (p.src && !p.tr && F(p.src, "_CoatMask", 0f) > 0f) { coat++; exC = exC ?? p.src.name; }
            if (!p.src || p.tr || p.p == null || !p.src.shader || p.src.FindPass("GBuffer") >= 0 || IsUnlit(p.src)) continue;
            if (p.src.FindPass("ForwardOnly") < 0) continue;
            fwd++; ex = ex ?? p.src.name + " (" + p.src.shader.name + ")";
        }
        if (fwd == 0) notes.Remove("forwardOnly");
        else Note("forwardOnly", $"{fwd} opaque materials without a G-buffer pass get no indirect light from RAVEN RR, e.g. {ex} (hair, fabric, eye, StackLit; see OpenRRHdrpSetup.ravenLayers)");
        if (coat == 0) notes.Remove("coat");
        else Note("coat", $"{coat} materials with a clear coat are lit without the coat's own reflection, e.g. {exC}");
        int grey = 0; string exG = null;
        foreach (var p in proxyList) if (!p.known && p.src) { grey++; exG = exG ?? p.src.name; }
        if (grey == 0) notes.Remove("grey");
        else Note("grey", $"{grey} materials with a shader whose colour the tracer does not find are 50 % grey in reflections and bounces, e.g. {exG}");
        int glow = 0; string exL = null;
        foreach (var p in proxyList) if (p.unused && p.src) { glow++; exL = exL ?? p.src.name; }
        if (glow == 0) notes.Remove("glow");
        else Note("glow", $"{glow} glowing materials give no light in bounces and reflections, e.g. {exL}: their Emission > Global Illumination is None, HDRP's default (set it to Realtime or Baked, or traceEmission on for all)");
        Notes = string.Join("; ", notes.Values);
    }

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
        try
        {
            if (restart) { Cleanup(); TryBegin(); }
            Draw(ctx);
        }
        catch (Exception e)
        {
            // one bad moment (something destroyed in the wrong instant) costs this render; the same again and again stops the pass
            Debug.LogException(e);
            trouble += 100;
            ResetHistory();
            if (trouble >= 300) Stop("stopped: " + e.Message + " (the log has the exception; switching RAVEN off and on starts it again)");
            else SkipReason = "error: " + e.Message;
        }
    }

    void Draw(CustomPassContext ctx)
    {
        if (!activeIndirect) { SkipReason = "switched off"; return; }
        if (waiting && (s_owner == null || ++waited % 30 == 0)) TryBegin();   // has the pass that ran ended
        if (!pluginUp || stopped) { SkipReason = Status; return; }
        var cam = ctx.hdCamera.camera;
        if (cam.cameraType != CameraType.Game) return;
        if (!ReferenceEquals(ctx.hdCamera, HDCamera.GetOrCreate(cam))) return;   // (a render request, e.g. a screenshot, is a picture of its own: HDRP alone)
        var target = targetCamera || driven ? targetCamera : Camera.main;
        if (driven && !target) { SkipReason = "no camera (tag one MainCamera or set OpenRRHdrpSetup.targetCamera)"; return; }
        if (target ? cam != target : lastCam && lastCam != cam && lastCam.isActiveAndEnabled) return;   // (no target: the camera it began with)
        if (NRRR_State() != 1)
        {
            // the executor stopped (an error on the render thread): no more frames, and the status says why. OpenRRHdrpSetup gives
            // HDRP's own indirect light back.
            Stop("stopped: " + PluginError());
            Debug.LogError("Open RR: " + Status);
            return;
        }
        if (cam.orthographic) { SkipReason = "orthographic cameras are not supported"; return; }
        if (HdrpBuiltRtas(ctx.hdCamera, out var hdrpWhy))
        {
            if (HdrpRayTracing != hdrpWhy) { HdrpRayTracing = hdrpWhy; Debug.LogWarning("Open RR: " + hdrpWhy + (skipWhenHdrpRayTracing ? " - Open RR skips these frames (turn the camera's RayTracing frame setting off)" : "")); }
            if (skipWhenHdrpRayTracing) { HdrpRayTracingSkips++; hdrpSkipped = true; SkipReason = hdrpWhy; return; }
        }
        else HdrpRayTracing = "";
        if (hdrpSkipped || cam != lastCam) { hdrpSkipped = false; if (!ReferenceEquals(lastCam, null)) ResetHistory(); lastCam = cam; }   // frames were missed, or another camera (the old one may be destroyed)

        int fw = ctx.hdCamera.actualWidth;
        int fh = ctx.hdCamera.actualHeight;
        if (fw < 64 || fh < 64) { SkipReason = "the camera is smaller than 64 pixels"; return; }
        LastWidth = fw; LastHeight = fh;

        var cmd = ctx.cmd;
        movedList.Clear();
        trackCamPos = cam.transform.position;
        cullMask = useCameraCullingMask ? cam.cullingMask : -1;
        if (trackSceneChanges) TrackScene(ctx.hdCamera);
        else if (!lightsDirty) foreach (var w in watched) if (w.l && (w.type == 0 ? SunAtmosphere(ctx.hdCamera, w) : w.type > 0 && Fade(w, trackCamPos))) Place(w, false);   // (what depends on the camera)
        // (while objects are still being added a few per frame, their cells are not merged again in each of these frames)
        if (groupsDirty && (groupsUrgent || pendingR.Count == 0 || trackFrame % 30 == 0)) { RebuildGroups(); MergeRebuilds++; }
        if (traceRectLights != builtRects || directionalLightScale != builtScale || unshadowedLightClearance != builtClear) lightsDirty = true;
        if (lightsDirty)
        {
            BuildLights(ctx.hdCamera);
            lightsDirty = false;
            LightRebuilds++;
        }
        else if (lights.Upload(cmd)) LightRecolours++;
        CopyCookies(cmd);
        var skyNow = Shader.GetGlobalTexture("_SkyTexture");
        if (skyNow != null && skyNow.dimension == TextureDimension.CubeArray) skyTex = skyNow;

        // 1. Lightweight unjittered opaque G-buffer extraction reusing HDRP's cullingResults (0 ms culling!).
        //    Using OverrideCameraRendering with an AA-disabled helper camera removes HDRP TAA's +/-0.5px
        //    sub-pixel jitter from _ViewProjMatrix so stationary pixels never trip Open RR disocclusion resets.
        EnsureIds();
        EnsureGBCam();
        if (lastGbCam != cam) { gbCam.CopyFrom(cam); gbCam.enabled = false; gbCam.targetTexture = null; lastGbCam = cam; }
        gbCam.nearClipPlane = cam.nearClipPlane;
        gbCam.farClipPlane = cam.farClipPlane;
        gbCam.transform.SetPositionAndRotation(cam.transform.position, cam.transform.rotation);
        gbCam.worldToCameraMatrix = cam.worldToCameraMatrix;   // (also one a script has set)
        gbCam.projectionMatrix = cam.projectionMatrix;   // the same projection, also an off-centre one

        // The draws below use HDRP's G-buffer shaders with the keywords HDRP set for this camera, so the variants are the ones HDRP itself
        // draws with (a player build has no others). Nothing is switched, so nothing has to be put back. (Until 0.1.0 some were switched
        // off and the decal keywords stayed so for HDRP's transparent passes: magenta or wrong variants in builds.) Extra outputs of these
        // variants (rendering layers, shadow mask) have no target here and are dropped.
        // Decals stay out of this G-buffer: HDRP's DBuffer has the camera's size and jitter, not 1280 x 720. Where the project supports decals
        // the shaders read "no decal" DBuffer textures instead. HDRP binds its DBuffer again in every pass that reads it (GBuffer, forward
        // opaque, debug), and transparents use the clustered decals, so they are left bound after this pass.
        var hdAsset = GraphicsSettings.currentRenderPipeline as HDRenderPipelineAsset;   // the asset HDRP set its keywords from
        var rpSettings = hdAsset ? hdAsset.currentPlatformRenderPipelineSettings : default;
        if (rpSettings.supportDecals)
        {
            bool rt4 = rpSettings.decalSettings.perChannelMask;
            EnsureNoDecalDBuffer(cmd, rt4);
            cmd.SetGlobalTexture(idDBuffer[0], dbNone0);
            cmd.SetGlobalTexture(idDBuffer[1], dbNone1);
            cmd.SetGlobalTexture(idDBuffer[2], dbNone0);
            if (rt4) cmd.SetGlobalTexture(idDBuffer[3], dbNone3);
            DecalMode = rt4 ? "neutral 4RT" : "neutral 3RT";
        }
        else DecalMode = "off";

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

        // 2. Open RR pipeline inline on HDRP's command buffer
        var w2c = ViewOf(cam, out var c2w);
        var vpj = new ViewProj(cam.projectionMatrix);

        var prevFromCur = hasPrev ? Mul(w2cPrev, InverseD(D(w2c))) : Matrix4x4.identity;
        // Fixed traceEV keeps Open RR's temporal history in constant physical units across HDRP Volume boundaries;
        // OpenRRComposite applies live _ExposureTexture.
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
            var vp = GL.GetGPUProjectionMatrix(cam.projectionMatrix, true) * w2c;
            foreach (var e in movedList)
            {
                if (e.inLod && !e.r.isVisible)
                {
                    // a lower level of detail is on the screen: it moves as the first one does
                    if (e.lower == null) continue;
                    var back = e.prev * e.cur.inverse;
                    foreach (var q in e.lower)
                    {
                        if (!q.r || !q.r.isVisible || !q.mf.sharedMesh) continue;
                        var m = q.t.localToWorldMatrix;
                        motionMpb.Clear();
                        motionMpb.SetMatrix("_ORR_VP", vp);
                        motionMpb.SetMatrix("_ORR_W2C", w2c);
                        motionMpb.SetMatrix("_ORR_PrevW2C", w2cPrev);
                        motionMpb.SetMatrix("_ORR_CurM", m);
                        motionMpb.SetMatrix("_ORR_PrevM", back * m);
                        motionMpb.SetFloat("_ORR_UsePrev", 0f);
                        foreach (var sub in q.solid) cmd.DrawMesh(q.mf.sharedMesh, Matrix4x4.identity, motionMat, sub, 0, motionMpb);
                    }
                    continue;
                }
                motionMpb.Clear();
                motionMpb.SetMatrix("_ORR_VP", vp);
                motionMpb.SetMatrix("_ORR_W2C", w2c);
                motionMpb.SetMatrix("_ORR_PrevW2C", w2cPrev);
                motionMpb.SetMatrix("_ORR_CurM", e.cur);
                motionMpb.SetMatrix("_ORR_PrevM", e.prev);
                motionMpb.SetFloat("_ORR_UsePrev", e.deformed ? 1f : 0f);
                foreach (var sub in e.solid) cmd.DrawMesh(e.mesh, Matrix4x4.identity, motionMat, sub, 0, motionMpb);
            }
            objMvOn = true;
            MovedObjects = movedList.Count;
        }
        int kG = cs.FindKernel("GBuf");
        cmd.SetComputeIntParam(cs, "_FW", GBW);
        cmd.SetComputeIntParam(cs, "_FH", GBH);
        cmd.SetComputeIntParam(cs, "_AoPacked", rpSettings.lightProbeSystem == RenderPipelineSettings.LightProbeSystem.AdaptiveProbeVolumes ? 1 : 0);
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
        bool skyOk = skyTex != null && skyTex.dimension == TextureDimension.CubeArray;
        var rs = assets.traceLive;
        cmd.SetRayTracingShaderPass(rs, "NRTrace");
        cmd.SetRayTracingAccelerationStructure(rs, "_Scene", rtas);
        cmd.SetRayTracingTextureParam(rs, "_GNormal", gN);
        cmd.SetRayTracingTextureParam(rs, "_GAlbedo", gA);
        cmd.SetRayTracingTextureParam(rs, "_GSpec", gS);
        foreach (var kv in outs) cmd.SetRayTracingTextureParam(rs, kv.Key, kv.Value);
        cmd.SetRayTracingTextureParam(rs, "_SkyTex", skyOk ? skyTex : dummySky);
        cmd.SetRayTracingTextureParam(rs, "_Cookies", cookieArray);
        cmd.SetRayTracingBufferParam(rs, "_Lights", lights.lightBuf);
        cmd.SetRayTracingBufferParam(rs, "_CellRange", lights.cellRangeBuf);
        cmd.SetRayTracingBufferParam(rs, "_CellLights", lights.cellIdxBuf);
        cmd.SetRayTracingVectorParam(rs, "_GridMin", new Vector4(lights.gmin.x, lights.gmin.y, lights.gmin.z, lights.cell));
        cmd.SetRayTracingIntParams(rs, "_GridDim", lights.gdim.x, lights.gdim.y, lights.gdim.z, 0);
        cmd.SetRayTracingIntParam(rs, "_GlobalLightCount", lights.nGlobal);
        cmd.SetRayTracingIntParam(rs, "_DynStart", lights.dynStart);
        cmd.SetRayTracingIntParam(rs, "_DynCount", lights.dynCount);
        MovingLights = lights.moving;
        cmd.SetRayTracingIntParam(rs, "_SecondaryMip", 0);
        cmd.SetRayTracingMatrixParam(rs, "_CamToWorld", c2w);
        cmd.SetRayTracingMatrixParam(rs, "_InvProj", cam.projectionMatrix.inverse);
        cmd.SetRayTracingVectorParam(rs, "_Cam", new Vector4(vpj.tx, vpj.ty, cam.nearClipPlane, cam.farClipPlane));
        cmd.SetRayTracingVectorParam(rs, "_Res", new Vector4(OW, OH, GBW, GBH));
        float clampLum = fireflyClamp > 0f ? fireflyClamp : 20f;
        float pClamp = packClamp > 0f ? packClamp : 25f;
        cmd.SetRayTracingFloatParam(rs, "_Exposure", traceExp);
        // HDRP's height fog between the lights and the surfaces (half of a light is gone after 0.7 x the fog's attenuation distance)
        var fog = ctx.hdCamera.volumeStack.GetComponent<Fog>();
        bool foggy = fog != null && fog.enabled.value && ctx.hdCamera.frameSettings.IsEnabled(FrameSettingsField.AtmosphericScattering);
        cmd.SetRayTracingVectorParam(rs, "_Fog", foggy ? new Vector4(1f / Mathf.Max(fog.meanFreePath.value, 1f), fog.baseHeight.value, Mathf.Max(fog.maximumHeight.value - fog.baseHeight.value, 0.01f) * 0.144765f, 0f) : Vector4.zero);   // 0.144765 = 1 / ln 1000
        cmd.SetRayTracingFloatParam(rs, "_ClampLum", exposureRelativeClamp ? 1e9f : clampLum);
        cmd.SetRayTracingFloatParam(rs, "_SkyEnabled", skyOk ? 1f : 0f);
        cmd.SetRayTracingIntParam(rs, "_MaxDepth", MAX_DEPTH);
        cmd.SetRayTracingIntParam(rs, "_TraceFlags", TRACE_FLAGS | traceFlagsExtra | (ctx.hdCamera.frameSettings.IsEnabled(FrameSettingsField.LightLayers) ? 0 : TRACE_EVERYLAYER));
        cmd.SetRayTracingIntParam(rs, "_Seed", seed);
        cmd.DispatchRays(rs, "RayGen", OW, OH, 1, null);

        // Stamp 3 -> Pack (18 planes)
        Ev(cmd, OP_STAMP, b0 + 3);
        int kP = cs.FindKernel("Pack");
        cmd.SetComputeTextureParam(cs, kP, "_TDiff", outs["_OutDiff"]);
        cmd.SetComputeTextureParam(cs, kP, "_TGloss", outs["_OutGloss"]);
        cmd.SetComputeTextureParam(cs, kP, "_GNormal", gN);
        cmd.SetComputeTextureParam(cs, kP, "_GAlbedo", gA);
        cmd.SetComputeTextureParam(cs, kP, "_AovMetal", aovMetal);
        cmd.SetComputeTextureParam(cs, kP, "_ObjMv", objMvOn ? (Texture)objMv : gA);
        cmd.SetComputeIntParam(cs, "_UseObjMv", objMvOn ? 1 : 0);
        cmd.SetComputeBufferParam(cs, kP, "_Inp", inp);
        cmd.SetComputeMatrixParam(cs, "_W2C", w2c);
        cmd.SetComputeMatrixParam(cs, "_PrevFromCur", prevFromCur);
        cmd.SetComputeVectorParam(cs, "_Cam", new Vector4(cam.nearClipPlane, cam.farClipPlane, vpj.tx, vpj.ty));
        var vpp = hasPrev ? vpPrev : vpj;
        cmd.SetComputeVectorParam(cs, "_CamPrev", new Vector4(vpp.tx, vpp.ty, hasPrev ? 1f : 0f, pClamp));
        cmd.SetComputeVectorParam(cs, "_CamShift", new Vector4(vpj.sx, vpj.sy, vpp.ox, vpp.oy));
        cmd.SetComputeVectorParam(cs, "_ClampP", new Vector4(exposureRelativeClamp ? 1f : 0f, displayClamp, traceExp, 0f));
        cmd.SetComputeBufferParam(cs, kP, "_ClampDbg", clampDbg);
        cmd.SetComputeVectorParam(cs, "_InjectP", injectFrames > 0 ? injectP : Vector4.zero);
        if (injectFrames > 0) injectFrames--;
        cmd.DispatchCompute(cs, kP, OW / 8, OH / 8, 1);

        // Stamp 4 -> Open RR v1.1 inference (the plugin)
        Ev(cmd, OP_STAMP, b0 + 4);
        Ev(cmd, OP_RUN, 0, 0, (useStabilizer ? RUN_WRITE_OAV : 0u) | (dropHistory ? RUN_DROP_HISTORY : 0u), vpj.tx, vpj.ty, vpj.sx, vpj.sy);
        dropHistory = false;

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
        mpb.SetVector("_ORR_Cam", new Vector4(cam.nearClipPlane, cam.farClipPlane, vpj.tx, vpj.ty));
        mpb.SetVector("_ORR_Res", new Vector4(fw, fh, traceExp, indirectScale));
        // the camera's own depth and normals (not with MSAA: they are multisampled there)
        var fullD = ctx.cameraDepthBuffer != null ? ctx.cameraDepthBuffer.rt : null;
        var fullN = ctx.cameraNormalBuffer != null ? ctx.cameraNormalBuffer.rt : null;
        bool fullComp = fullResComposite && fullD && fullN && fullD.antiAliasing <= 1 && fullN.antiAliasing <= 1;
        mpb.SetTexture("_FullDepth", fullComp ? (Texture)fullD : (Texture)TextureXR.GetBlackTexture());   // (RTHandle -> RenderTexture would be null)
        mpb.SetTexture("_FullNormal", fullComp ? (Texture)fullN : (Texture)TextureXR.GetBlackTexture());
        mpb.SetVector("_ORR_GB", new Vector4(GBW, GBH, fullComp ? 1f : 0f, matchHdrpShading ? 1f : 0f));
        mpb.SetVector("_ORR_Shift", new Vector4(vpj.sx, vpj.sy, 0f, 0f));
        mpb.SetVector("_ORR_Split", new Vector4(fw * splitRatio, viewMode, useMaterialAO ? 1f : 0f, 0f));
        int passIdx = (viewMode == 2 || viewMode == 3) ? 1 : 0;
        if (!holdLight || passIdx == 1) cmd.DrawProcedural(Matrix4x4.identity, compMat, passIdx, MeshTopology.Triangles, 3, 1, mpb);

        // What HDRP draws after this pass (transparents, water, particles) is not lit by RAVEN: HDRP's own indirect light for it
        if (restoreIndirect) HdrpGlobals.Push(ref ctx, s_restore);

        // Stamp 6 -> Resolve GPU timestamps
        Ev(cmd, OP_STAMP, b0 + 6);
        Ev(cmd, OP_RESOLVE, b0, STAMPS);

        w2cPrev = w2c;
        vpPrev = vpj;
        hasPrev = true;
        frameNo++;
        RendersSinceDrawn = 0;
        SkipReason = "";
        if (trouble > 0) trouble--;
        ReadTimes();
        if (statsEvery > 0 && frameNo % statsEvery == 0)
            Debug.Log($"Open RR stats frame {frameNo}: lights watched {WatchedLights}, list rebuilds {LightRebuilds}, written in place {LightRecolours}, moving {MovingLights}, " +
                      $"Stab kicks from the light watch {LightKicks} (last change: {LastLightChange}), merged rebuilds {MergeRebuilds}, " +
                      $"decals {DecalMode}, GPU {GpuMs[GpuMs.Length - 1]:F2} ms");
    }

    // HDRP's indirect light for what it draws after this pass (OpenRRHdrpSetup turns it off for the camera and says here what the project's
    // volumes wanted: the two multipliers and the rendering layers they hold for)
    bool restoreIndirect;
    static readonly int[] s_restore = new int[4];
    public void RestoreIndirectAfterPass(float diffuse, float reflection, uint diffuseLayers = uint.MaxValue, uint reflectionLayers = uint.MaxValue)
    {
        restoreIndirect = true;
        s_restore[0] = BitConverter.SingleToInt32Bits(diffuse); s_restore[1] = unchecked((int)diffuseLayers);
        s_restore[2] = BitConverter.SingleToInt32Bits(reflection); s_restore[3] = unchecked((int)reflectionLayers);
    }
    public void EndRestore() { restoreIndirect = false; }   // the camera's rendering has ended (one may draw several times: AOV requests)

    // HDRP's global constants for what is still to be drawn in this frame, with the project's own indirect-light values. HDRP has recorded the
    // whole frame before this pass runs, and its transparent passes set the constants again from the copies they took then (so do HDRP after
    // them, and custom passes that draw with a camera of their own: a first-person weapon). In those copies four values are changed and
    // nothing else: they also hold the camera's jitter and the limits of the colour pyramid at that point of the frame. The types are internal to HDRP (17.0 to 17.4 have them): found once by reflection, the values written through OpenRRUnsafe, no
    // allocation per frame. Where that fails nothing is changed, Problem says so, and transparent objects get no indirect light (as in 0.1.0).
    abstract class HdrpGlobals
    {
        static HdrpGlobals inst;
        static bool tried;
        public static string Problem = "";

        public static void Push(ref CustomPassContext ctx, int[] values)
        {
            try
            {
                if (!tried)
                {
                    tried = true;
                    var t = typeof(HDRenderPipeline).Assembly.GetType("UnityEngine.Rendering.HighDefinition.ShaderVariablesGlobal", true);
                    inst = (HdrpGlobals)Activator.CreateInstance(typeof(Of<>).MakeGenericType(t));
                }
                if (inst != null && RenderPipelineManager.currentPipeline is HDRenderPipeline p) inst.Do(ref ctx, p, values);
            }
            catch (Exception e)
            {
                inst = null;
                Problem = "transparent objects get no indirect light with this HDRP version: " + (e.InnerException ?? e).Message;
                Debug.LogWarning("Open RR: " + Problem);
            }
        }

        protected abstract void Do(ref CustomPassContext ctx, HDRenderPipeline p, int[] values);

        [UnityEngine.Scripting.Preserve]
        sealed class Of<T> : HdrpGlobals where T : struct
        {
            const BindingFlags All = BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Instance;
            readonly FieldInfo graph, passes, state;
            readonly List<(Type pass, FieldInfo data, int at)> kinds = new List<(Type, FieldInfo, int)>();   // the recorded passes that set the constants again, their data, the copy in it
            readonly int[] offs = new int[4];                                // the four values in a T
            readonly int stateAt = -1, id;
            bool stateChecked;

            static FieldInfo Field(Type t, string n, bool must = true)
            {
                for (var q = t; q != null; q = q.BaseType) { var f = q.GetField(n, All | BindingFlags.DeclaredOnly); if (f != null) return f; }
                return must ? throw new MissingFieldException(t.Name, n) : (FieldInfo)null;
            }

            [UnityEngine.Scripting.Preserve]
            public Of()
            {
                var names = new[] { "_IndirectDiffuseLightingMultiplier", "_IndirectDiffuseLightingLayers", "_ReflectionLightingMultiplier", "_ReflectionLightingLayers" };
                for (int i = 0; i < 4; i++) offs[i] = UnsafeUtility.GetFieldOffset(Field(typeof(T), names[i]));
                var hd = typeof(HDRenderPipeline);
                graph = Field(hd, "m_RenderGraph");
                passes = Field(graph.FieldType, "m_RenderPasses");
                foreach (var (of, n, f) in new[] { (hd, "ForwardTransparentPassData", "globalCB"), (hd, "RenderLowResTransparentPassData", "globalCB"), (hd, "PushGlobalCameraParamPassData", "globalCB"), (typeof(CustomPass), "ExecutePassData", "shaderVariablesGlobal"),
                                                 (hd, "AfterPostProcessPassData", "globalCB"), (hd, "RestoreNonJitteredPassData", "globalCB"), (hd, "UpdatePostProcessScreenSizePassData", "shaderVariablesGlobal"),
                                                 (hd, "ResetCameraSizeForAfterPostProcessPassData", "shaderVariablesGlobal") })
                {
                    var t = of.GetNestedType(n, BindingFlags.NonPublic | BindingFlags.Public);
                    var copy = t != null ? Field(t, f, kinds.Count == 0) : null;
                    if (copy == null || copy.FieldType != typeof(T)) continue;
                    int at = UnsafeUtility.GetFieldOffset(copy);
                    // do the offsets hold in this runtime? Written through the address, read back by reflection
                    var probe = Activator.CreateInstance(t, true);
                    OpenRRUnsafe.Write(probe, at, offs, new[] { 1, 2, 3, 4 });
                    if (!Reads(copy.GetValue(probe), 1, 2, 3, 4)) throw new InvalidOperationException("unexpected layout of " + n);
                    foreach (var g in new[] { "RenderGraphPass`1", "UnsafeRenderGraphPass`1" })   // HDRP 17.0 to 17.2, later ones
                    {
                        var k = graph.FieldType.Assembly.GetType("UnityEngine.Rendering.RenderGraphModule." + g)?.MakeGenericType(t);
                        if (k != null) kinds.Add((k, Field(k, "data"), at));
                    }
                }
                if (kinds.Count == 0) throw new TypeLoadException("ForwardTransparentPassData");
                state = Field(typeof(CustomPassContext), "currentGlobalState", false);
                if (state != null && state.FieldType == typeof(T)) stateAt = UnsafeUtility.GetFieldOffset(state);
                id = Shader.PropertyToID("ShaderVariablesGlobal");
            }

            bool Reads(object box, params int[] v)
            {
                var t = (T)box; var q = new int[1];
                for (int i = 0; i < 4; i++) { OpenRRUnsafe.Copy(ref t, offs[i], ref q[0]); if (q[0] != v[i]) return false; }
                return true;
            }

            protected override void Do(ref CustomPassContext ctx, HDRenderPipeline p, int[] values)
            {
                var all = (System.Collections.IList)passes.GetValue(graph.GetValue(p));
                var now = default(T);
                bool have = false;
                if (stateAt >= 0)
                {
                    // the constants as HDRP recorded them for this point of the frame
                    OpenRRUnsafe.Copy(ref ctx, stateAt, ref now);
                    have = true;
                    if (!stateChecked)
                    {
                        stateChecked = true;
                        var v = new int[4];
                        for (int i = 0; i < 4; i++) OpenRRUnsafe.Copy(ref now, offs[i], ref v[i]);
                        if (!Reads(state.GetValue(ctx), v)) throw new InvalidOperationException("unexpected layout of CustomPassContext");
                    }
                }
                for (int i = 0; i < all.Count; i++)
                {
                    var t = all[i].GetType();
                    for (int k = 0; k < kinds.Count; k++)
                    {
                        if (t != kinds[k].pass) continue;
                        var d = kinds[k].data.GetValue(all[i]);
                        if (!have) { OpenRRUnsafe.Copy(d, kinds[k].at, ref now); have = true; }
                        OpenRRUnsafe.Write(d, kinds[k].at, offs, values);
                    }
                }
                // for what sets no constants of its own (water, clouds, fog)
                if (!have) return;
                OpenRRUnsafe.Write(ref now, offs, values);
                ConstantBuffer.PushGlobal(ctx.cmd, now, id);
            }
        }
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
        waiting = false;
        if (ActiveInstance == this) ActiveInstance = null;
        UnityEngine.SceneManagement.SceneManager.sceneLoaded -= OnSceneLoaded;
        UnityEngine.SceneManagement.SceneManager.sceneUnloaded -= OnSceneUnloaded;
        WaitGpu();
        if (pluginUp) { NRRR_Shutdown(); pluginUp = false; }
        if (s_owner == this) s_owner = null;
        inp?.Release(); exp?.Release(); outp?.Release(); clampDbg?.Release();
        inp = null; exp = null; outp = null; clampDbg = null;
        lights?.Dispose(); lights = null;
        rtas?.Release(); rtas = null;
        spares.Clear();
        DestroyObj(spareMesh);   // (not at once in Play mode: Cleanup may run inside a physics or animation callback)
        DestroyObj(spareMat);
        spareMesh = null; spareMat = null;
        foreach (var e in tracked)
        {
            if (e.skinned) DestroyObj(e.mesh);
            DestroyObj(e.bake);
        }
        foreach (var w in terrains) FreeTerrain(w);
        terrains.Clear(); seenT.Clear(); Terrains = 0;
        foreach (var mc in cells.Values) DestroyObj(mc.mesh);
        groups.Clear(); cells.Clear(); groupsDirty = false;
        MergedRenderers = 0; MergedInstances = 0; MergedMeshes = 0;
        tracked.Clear(); seenR.Clear(); movedList.Clear(); pendingR.Clear(); pendingSet.Clear(); pendingLodSkip = null; PendingRenderers = 0;
        watched.Clear(); seenL.Clear();
        foreach (var px in proxyList) DestroyObj(px.p);
        proxies.Clear(); proxyList.Clear();
        cookies.Clear(); cookieArray = null; Cookies = 0;   // (the array itself is in fixedRts)
        foreach (var rt in fixedRts) if (rt) rt.Release();
        fixedRts.Clear();
        objMv = null; objMvDepth = null;
        dbNone0 = dbNone1 = dbNone3 = null; dbNoneCleared = false; DecalMode = "";
        DestroyObj(compMat);
        compMat = null;
        DestroyObj(motionMat);
        motionMat = null;
        DestroyObj(gbCamGo);
        gbCamGo = null; gbCam = null; lastGbCam = null;
    }

    // --------------------------------------------------------------------------- Scene RTAS & Light Grid
    static float F(Material m, string n, float def) => m.HasProperty(n) ? m.GetFloat(n) : def;
    static readonly string[] s_colourNames = { "_BaseColor", "_BaseColor0", "_Color", "_TintColor", "_Tint", "_MainColor", "_AlbedoColor", "_DiffuseColor" };
    static readonly string[] s_mapNames = { "_BaseColorMap", "_BaseColorMap0", "_BaseMap", "_MainTex", "_AlbedoMap", "_Albedo", "_DiffuseMap", "_BaseTexture", "_MainTexture" };
    static readonly string[] s_emitColourNames = { "_EmissiveColor", "_EmissionColor" };
    static readonly string[] s_emitMapNames = { "_EmissiveColorMap", "_EmissionMap" };
    static readonly HashSet<Shader> s_greyLogged = new HashSet<Shader>();

    // The material's property with the first of these names: as written, then without regard to underscores and case (Shader Graph makes
    // _Base_Map of "Base Map"), then the one the shader marks as its main one. Textures: only a 2D one that is set.
    static string FirstProp(Material m, string[] names, bool texture, bool orMain = false)
    {
        foreach (var n in names) if (texture ? m.HasTexture(n) && Flat(m.GetTexture(n)) : m.HasColor(n)) return n;
        foreach (var n in Alike(m.shader, names, texture, orMain)) if (!texture || Flat(m.GetTexture(n))) return n;
        return null;
    }
    static bool Flat(Texture t) => t && t.dimension == TextureDimension.Tex2D;

    static readonly Dictionary<(Shader, string[]), List<string>> s_alike = new Dictionary<(Shader, string[]), List<string>>();
    static List<string> Alike(Shader s, string[] names, bool texture, bool orMain)
    {
        if (s_alike.TryGetValue((s, names), out var l)) return l;
        s_alike[(s, names)] = l = new List<string>();
        string Plain(string n) => n.Replace("_", "").ToLowerInvariant();
        var all = Enumerable.Range(0, s ? s.GetPropertyCount() : 0).Where(i => s.GetPropertyType(i) == (texture ? ShaderPropertyType.Texture : ShaderPropertyType.Color)).ToList();
        foreach (var n in names) foreach (int i in all) if (Plain(s.GetPropertyName(i)) == Plain(n)) l.Add(s.GetPropertyName(i));
        if (orMain) foreach (int i in all) if ((s.GetPropertyFlags(i) & (texture ? ShaderPropertyFlags.MainTexture : ShaderPropertyFlags.MainColor)) != 0) l.Add(s.GetPropertyName(i));
        return l;
    }

    // HDRP marks its Unlit shaders, also those of Shader Graph, with this tag
    static bool IsUnlit(Material m) => m.shader && (m.shader.name.Contains("Unlit") || m.GetTag("RenderType", false, "") == "HDUnlitShader");
    static bool Hdr(Material m, string n) { int i = m.shader.FindPropertyIndex(n); return i >= 0 && (m.shader.GetPropertyFlags(i) & ShaderPropertyFlags.HDR) != 0; }
    // A colour for a plain Color property of the proxy: Unity makes those linear on the way to the shader, [HDR] ones are sent as they are
    static Color Plain(Material m, string n) => Hdr(m, n) ? m.GetColor(n).gamma : m.GetColor(n);

    static void CopyMap(Material from, string a, Material to, string b)
    {
        to.SetTexture(b, from.GetTexture(a));
        to.SetTextureScale(b, from.GetTextureScale(a));
        to.SetTextureOffset(b, from.GetTextureOffset(a));
    }

    // The proxy's values from the scene material (HDRP/Lit, Unlit and layered (layer 0) by their property names; other shaders: the usual
    // names of a base colour and its texture, else 50 % grey, said once)
    void FillProxy(ProxyMat x, Shader proxyShader)
    {
        var m = x.src;
        if (!x.p) x.p = new Material(proxyShader) { hideFlags = HideFlags.DontSave, name = "orr_px_" + m.name };
        var p = x.p;
        int flags = 0;
        bool unlit = IsUnlit(m);
        string col = unlit && m.HasColor("_UnlitColor") ? "_UnlitColor" : FirstProp(m, s_colourNames, false, true);
        string map = unlit && m.HasTexture("_UnlitColorMap") ? (m.GetTexture("_UnlitColorMap") ? "_UnlitColorMap" : null) : FirstProp(m, s_mapNames, true, true);
        x.known = col != null || map != null;
        // not found: 50 % grey (0.735 sRGB = 0.5 linear); an unlit one gives no light, and a see-through one of them is not there for the rays
        var c = col != null ? Plain(m, col) : x.known ? Color.white : unlit ? new Color(0f, 0f, 0f, F(m, "_SurfaceType", 0) > 0.5f ? 0f : 1f) : new Color(0.735f, 0.735f, 0.735f, 1f);
        if (F(m, "_SurfaceType", 0) > 0.5f)
        {
            if (F(m, "_BlendMode", 0) == 1f) c.a = 0f;   // additive: it hides nothing
            // a see-through unlit card of another shader whose alpha is not in its colour or texture (made in the graph): not there, rather than an opaque lamp
            else if (unlit && map == null && c.a > 0.99f && !m.HasColor("_UnlitColor")) c.a = 0f;
        }
        p.SetColor("_BaseColor", c);
        if (map != null) CopyMap(m, map, p, "_BaseColorMap"); else p.SetTexture("_BaseColorMap", null);
        if (!x.known && m.shader && s_greyLogged.Add(m.shader))
            Debug.LogWarning($"Open RR: the tracer does not know the colour properties of shader \"{m.shader.name}\" (material {m.name}): {(unlit ? "no light from it" : "50 % grey")} in reflections and bounces");
        if (m.HasProperty("_MaskMap") && m.GetTexture("_MaskMap") && m.IsKeywordEnabled("_MASKMAP"))
        {
            p.SetTexture("_MaskMap", m.GetTexture("_MaskMap"));
            flags |= FLAG_MASKMAP;
        }
        p.SetFloat("_Metallic", F(m, "_Metallic", F(m, "_Metallic0", 0)));
        p.SetFloat("_Smoothness", F(m, "_Smoothness", F(m, "_Smoothness0", 0.5f)));
        p.SetVector("_MetallicRemap", new Vector4(F(m, "_MetallicRemapMin", 0), F(m, "_MetallicRemapMax", 1), 0, 0));
        p.SetVector("_AORemap", new Vector4(F(m, "_AORemapMin", 0), F(m, "_AORemapMax", 1), 0, 0));
        p.SetVector("_SmoothnessRemap", new Vector4(F(m, "_SmoothnessRemapMin", 0), F(m, "_SmoothnessRemapMax", 1), 0, 0));
        // emission (traceEmission); its map with its own or the base map's tiling. _EmissionColor counts only with the keyword _EMISSION (shaders in
        // the built-in style): every surface Shader Graph has a hidden white one
        string ecol = FirstProp(m, s_emitColourNames, false), emap = FirstProp(m, s_emitMapNames, true);
        if (ecol == "_EmissionColor" && !m.IsKeywordEnabled("_EMISSION")) ecol = Alike(m.shader, s_emitColourNames, false, false).Find(n => n != "_EmissionColor");
        bool emitGI = unlit || (traceEmission ? m.globalIlluminationFlags != MaterialGlobalIlluminationFlags.None : (m.globalIlluminationFlags & MaterialGlobalIlluminationFlags.AnyEmissive) != 0);
        var em = emitGI && ecol != null ? (Hdr(m, ecol) ? m.GetColor(ecol) : m.GetColor(ecol).linear) : Color.black;
        p.SetColor("_EmissiveColor", em);
        if (em.maxColorComponent > 0f && emap != null)
        {
            CopyMap(m, emap, p, "_EmissiveColorMap");
            flags |= FLAG_EMISSIVEMAP;
            if (m.IsKeywordEnabled("_EMISSIVE_MAPPING_BASE")) flags |= FLAG_EMISSIVEBASE;
        }
        p.SetVector("_EmissiveParams", new Vector4(F(m, "_EmissiveExposureWeight", 1), F(m, "_AlbedoAffectEmissive", 0), 0, 0));
        x.emit = em.maxColorComponent;
        if (m.HasProperty("_TransmittanceColor")) p.SetColor("_TransmittanceColor", m.GetColor("_TransmittanceColor"));
        p.SetFloat("_AlphaCutoff", F(m, "_AlphaCutoff", 0.5f));
        x.cut = F(m, "_AlphaCutoffEnable", 0) > 0.5f;
        x.tr = F(m, "_SurfaceType", 0) > 0.5f;
        x.ds = F(m, "_DoubleSidedEnable", 0) > 0.5f;
        x.unused = !emitGI && ecol != null && m.GetColor(ecol).maxColorComponent > 0f;
        if (x.cut) flags |= FLAG_CUTOUT;
        if (x.tr) flags |= FLAG_TRANSPARENT;
        if (x.tr && (m.IsKeywordEnabled("_REFRACTION_THIN") || m.IsKeywordEnabled("_REFRACTION_PLANE") || m.IsKeywordEnabled("_REFRACTION_SPHERE")))
            flags |= FLAG_REFRACTION;
        if (unlit) flags |= FLAG_UNLIT;
        p.SetFloat("_Flags", flags);
        x.crc = m.ComputeCRC();
    }

    // Scene tracking (2026-12-11, Claude). The acceleration structure holds one instance per (renderer, sub-mesh), with the
    // proxy material made from the renderer's material; inactive or disabled renderers are in it with mask 0. Static renderers
    // (mergeStaticRenderers) are merged per proxy material instead (MergeGroup).
    ProxyMat Proxy(Material m)
    {
        if (!proxies.TryGetValue(m, out var px))
        {
            px = new ProxyMat { src = m };
            FillProxy(px, assets.proxyLive);
            px.kEmit = px.emit;
            proxies[m] = px;
            proxyList.Add(px);
        }
        return px;
    }

    bool filledEmission;
    // A few materials per frame: the values of one that changed are copied again (ComputeCRC over its properties and keywords)
    void TrackMaterials()
    {
        int n = proxyList.Count;
        if (n == 0) return;
        if (traceEmission != filledEmission) { filledEmission = traceEmission; foreach (var x in proxyList) if (x.src) FillProxy(x, assets.proxyLive); }
        for (int k = Mathf.CeilToInt(n / 30f); k > 0; k--) { slowProxy = (slowProxy + 1) % n; if (proxyList[slowProxy].hot == 0) CheckProxy(proxyList[slowProxy]); }
        for (int i = 0; i < n; i++) { var x = proxyList[i]; if (x.hot > 0) { x.hot--; CheckProxy(x); } }   // (CheckProxy can add to the list)
    }

    // on the screen, or near
    bool Seen(Material p) { foreach (var e in tracked) if (e.vis && Uses(e, p) && (e.r.isVisible || (e.r.bounds.center - trackCamPos).sqrMagnitude < 900f)) return true; return false; }
    static bool Uses(TrackedR e, Material p) { foreach (var c in e.cfgs) if (c.material == p) return true; return false; }

    void CheckProxy(ProxyMat x)
    {
        if (!x.src || x.src.ComputeCRC() == x.crc) return;
        bool cut = x.cut, tr = x.tr, ds = x.ds;
        FillProxy(x, assets.proxyLive);
        x.hot = 60;
        ProxyUpdates++;   // (the values reach the tracer without a new build of the structure: Fix011Tests.MatChange)
        // A glow that changed much since its last kick: the stabilizer follows at once. A lamp that is switched kicks once; one that goes on
        // changing kicks again after 120, 240, 480, ... frames (a flickering tube would keep the stabilizer off for the whole picture).
        // SetMaterialKicks(m, false): never.
        if (trackFrame - x.changedAt > 120) x.wait = 0;
        x.changedAt = trackFrame;
        if (Mathf.Abs(x.emit - x.kEmit) > lightKickThreshold * Mathf.Max(Mathf.Max(x.emit, x.kEmit), 1e-6f) && trackFrame - x.kickedAt >= x.wait && !s_noKickM.Contains(x.src))
        {
            x.kickedAt = trackFrame;
            if (!Seen(x.p)) x.wait = 30;   // (asked again in 30 frames: the question goes through all renderers)
            else
            {
                stKickFrames = 8;
                LightKicks++;
                LastLightChange = x.src.name + ": emission";
                x.kEmit = x.emit;
                x.wait = Math.Max(120, 2 * x.wait);
            }
        }
        if (cut != x.cut || tr != x.tr || ds != x.ds)
            for (int i = tracked.Count - 1; i >= 0; i--) if (tracked[i].r && Uses(tracked[i], x.p)) Reregister(i);
    }

    // Renderers that only belong to lower levels of detail: of every LODGroup the tracer takes the first level that has a renderer. One that
    // is also part of that level (a mesh shared between levels) is taken.
    readonly Dictionary<Renderer, (LODGroup g, bool one)> lodOf = new Dictionary<Renderer, (LODGroup, bool)>();   // a first level's renderers; one: the first of them
    void AddLods(LODGroup g, HashSet<Renderer> use, HashSet<Renderer> skip)
    {
        if (!g || !g.enabled) return;
        var lods = g.GetLODs();
        int first = -1;
        for (int i = 0; i < lods.Length; i++)
        {
            if (lods[i].renderers == null) continue;
            foreach (var r in lods[i].renderers)
            {
                if (!r) continue;
                if (first < 0) first = i;
                (i == first ? use : skip).Add(r);
            }
        }
        if (first < 0) return;
        bool one = true;
        foreach (var r in lods[first].renderers) if (r) { lodOf[r] = (g, one); one = false; }
    }

    // The G-buffer shows the level of detail HDRP picks, the tracer has the first one: what of the lower levels is drawn for the motion when the
    // first one moves (skinned ones are left out: their pose is not baked)
    static Lower[] LowerLevels(LODGroup g, Renderer of)
    {
        var low = new List<Lower>();
        var firsts = new HashSet<Renderer>();
        bool past = false;
        foreach (var l in g.GetLODs())
        {
            if (l.renderers == null) continue;
            if (!past) { foreach (var r in l.renderers) if (r) firsts.Add(r); past = firsts.Contains(of); continue; }
            foreach (var r in l.renderers)
            {
                if (!(r is MeshRenderer) || firsts.Contains(r) || !r.TryGetComponent<MeshFilter>(out var mf) || !mf.sharedMesh) continue;
                var q = new Lower { r = r, t = r.transform, mf = mf };
                r.GetSharedMaterials(s_mats);
                for (int k = 0; k < Math.Min(s_mats.Count, mf.sharedMesh.subMeshCount); k++) if (s_mats[k] && F(s_mats[k], "_SurfaceType", 0) <= 0.5f) q.solid.Add(k);
                low.Add(q);
            }
        }
        return low.Count > 0 ? low.ToArray() : null;
    }

    HashSet<Renderer> LodSkip()
    {
        HashSet<Renderer> use = new HashSet<Renderer>(), skip = new HashSet<Renderer>();
        lodOf.Clear();
        foreach (var g in Object.FindObjectsByType<LODGroup>(FindObjectsInactive.Include, FindObjectsSortMode.None)) AddLods(g, use, skip);
        skip.ExceptWith(use);
        return skip;
    }

    HashSet<Renderer> LodSkip(Renderer r)
    {
        HashSet<Renderer> use = new HashSet<Renderer>(), skip = new HashSet<Renderer>();
        foreach (var g in r.GetComponentsInParent<LODGroup>(true)) AddLods(g, use, skip);
        skip.ExceptWith(use);
        return skip;
    }

    bool Visible(Renderer r, GameObject go, int layer) => r.enabled && !r.forceRenderingOff && go.activeInHierarchy && (cullMask & (1 << layer)) != 0;
    static long Indices(Mesh m) { long n = 0; for (int i = 0; i < m.subMeshCount; i++) n += m.GetIndexCount(i); return n; }
    static uint MaskOf(Renderer r) => (r.shadowCastingMode != ShadowCastingMode.ShadowsOnly ? MASK_VISIBLE : 0u) | (r.shadowCastingMode != ShadowCastingMode.Off ? MASK_SHADOW : 0u);

    // Adds a renderer to the acceleration structure (once). Skipped, and looked at again by the next scan: ray tracing off,
    // shadows-only-and-hidden, without a mesh or materials yet. Skipped for good: lower levels of detail. Static batches (play mode / builds
    // with static batching): the combined mesh's sub-meshes from MeshRenderer.subMeshStartIndex; the combined vertices are in
    // world space (identity), never moved.
    bool AddRenderer(Renderer r, HashSet<Renderer> lodSkip)
    {
        try { return Add(r, lodSkip); }
        catch (Exception e) { LeaveOut(r, e); return false; }
    }

    // One object the tracer cannot take must not stop the pass: it is left out, and the log says so once
    int leftOut;
    void LeaveOut(Renderer r, Exception e)
    {
        if (leftOut++ == 0) Debug.LogException(e, r);
        if (r) seenR.Add(r);
        Note("left out", $"{leftOut} objects could not be added to the tracer, e.g. {(r ? r.name : "(destroyed)")}: {e.Message}");
        Notes = string.Join("; ", notes.Values);
    }

    bool Add(Renderer r, HashSet<Renderer> lodSkip)
    {
        if (!r || rtas == null || seenR.Contains(r)) return false;
        if (lodSkip != null && lodSkip.Contains(r)) { seenR.Add(r); nSkipLod++; return false; }
        if (r.rayTracingMode == UnityEngine.Experimental.Rendering.RayTracingMode.Off) return false;
        uint mask = MaskOf(r);
        var smr = r as SkinnedMeshRenderer;
        var mr = r as MeshRenderer;
        MeshFilter mf = null;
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
            mf = r.GetComponent<MeshFilter>();
            mesh = mf ? mf.sharedMesh : null;
            if (!mesh || mesh.vertexCount == 0) return false;   // (an empty one may be filled later: the next scan looks again)
        }
        var e = new TrackedR { r = r, t = r.transform, go = r.gameObject, smr = smr, skinned = smr, mf = mf, mesh = mesh, src = smr ? smr.sharedMesh : null, mask = mask };
        e.layer = e.go.layer;
        if (!smr) { e.nVerts = mesh.vertexCount; e.nIndex = Indices(mesh); }
        if (lodOf.TryGetValue(r, out var lod)) { e.inLod = true; if (lod.one && lod.g) e.lower = LowerLevels(lod.g, r); }
        e.rlayers = r.renderingLayerMask;
        e.mode = r.rayTracingMode;
        e.vis = Visible(r, e.go, e.layer);
        e.staticBatch = mr && r.isPartOfStaticBatch;
        e.isStaticRt = !smr && r.rayTracingMode == UnityEngine.Experimental.Rendering.RayTracingMode.Static;
        int subStart = e.staticBatch ? mr.subMeshStartIndex : 0;
        e.cur = e.prev = e.staticBatch ? Matrix4x4.identity : e.t.localToWorldMatrix;
        var mats = e.mats = r.sharedMaterials;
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
                layer = e.layer,
                renderingLayerMask = r.renderingLayerMask,
            };
            e.cfgs.Add(cfg);
            e.subs.Add(sub);
            if (!px.tr && (mask & MASK_VISIBLE) != 0) e.solid.Add(sub);
        }
        if (e.cfgs.Count == 0)
        {
            if (smr) DestroyMesh(mesh);
            if (Array.Exists(mats, m => m)) seenR.Add(r);   // only materials that are never traced (decals); without any material yet: the next scan looks again
            return false;
        }
        seenR.Add(r);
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
        groupsDirty = groupsUrgent = true;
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
                g.parts.RemoveAll(p => p.e.gone || !p.e.r);
                foreach (var (e, k) in g.parts)
                {
                    if (!e.vis) continue;
                    if (!perE.TryGetValue(e, out var l)) { perE[e] = l = new List<(int, int)>(); order.Add(e); }
                    l.Add((k, gi));
                }
            }
            foreach (var e in order)
            {
                if (!e.mesh) continue;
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
        groupsDirty = groupsUrgent = false;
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
        // When a mesh is destroyed, Unity takes its instances out itself and gives their handles to the next ones that are added: removing them
        // here would take out another object.
        if (e.mesh) foreach (var h in e.handles) RemoveInst(h);
        else if (rtasBuilt && spareInstances > 0) foreach (var _ in e.handles) AddSpare();
        SpareLeft = spares.Count;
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
        int h = rtas.AddInstance(in cfg, m, (Matrix4x4?)null, id & LAYER_BITS);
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
            spareMat = new Material(assets.proxyLive) { name = "orr_spare", hideFlags = HideFlags.DontSave };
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

    // The colour x intensity the tracer uses (w.col): SetLightTracerIntensity's intensity when set. True when it changed
    static bool ReadColour(WatchedL w, bool force = false)
    {
        var l = w.l;
        var raw = l.color;
        float inten = s_tracerIntensity.Count > 0 && s_tracerIntensity.TryGetValue(l, out float ti) ? ti : l.intensity;
        float temp = w.useTemp ? l.colorTemperature : 0f, dim = w.hd ? w.hd.lightDimmer : 1f;
        if (!force && raw.Equals(w.rawCol) && inten == w.rawInt && temp == w.rawTemp && dim == w.rawDim) return false;
        w.rawCol = raw; w.rawInt = inten; w.rawTemp = temp; w.rawDim = dim;
        Color c = raw.linear * inten;
        if (w.useTemp) c *= Mathf.CorrelatedColorTemperatureToRGB(temp);
        c *= dim;
        var v = new Vector3(c.r, c.g, c.b);
        if (v.Equals(w.col)) return false;
        w.col = v;
        return true;
    }

    // all of a light again
    void ReadLight(WatchedL w)
    {
        w.on = w.l.isActiveAndEnabled;
        w.useTemp = w.l.useColorTemperature;
        ReadColour(w, true);
        w.t.GetPositionAndRotation(out w.pos, out w.rot);
        w.fwd = w.rot * Vector3.forward;
        w.shape = ReadShape(w.l, w.hd);
    }

    // What the light list uses of a light besides its colour, position and direction (looked at every 8th frame, and when it is switched on)
    struct LightShape
    {
        public int type; public float range, spot, inner, diameter, near, shadow, radius, fade; public Vector2 size; public bool atten, shadows, noDiffuse, noSpecular; public uint layers;
        public Texture cookie, ies;
        public bool Same(in LightShape o) => type == o.type && range == o.range && spot == o.spot && inner == o.inner && diameter == o.diameter && near == o.near
            && shadow == o.shadow && radius == o.radius && size == o.size && atten == o.atten && shadows == o.shadows && noDiffuse == o.noDiffuse && noSpecular == o.noSpecular && layers == o.layers
            && ReferenceEquals(cookie, o.cookie) && ReferenceEquals(ies, o.ies);
    }

    static LightShape ReadShape(Light l, HDAdditionalLightData hd)
    {
        var s = new LightShape { type = (int)l.type, range = l.range, layers = (uint)l.renderingLayerMask, shadows = l.shadows != LightShadows.None, atten = true, diameter = 0.5f, shadow = 1f, fade = float.PositiveInfinity };
        if (l.type == LightType.Spot) { s.spot = l.spotAngle; s.inner = l.innerSpotAngle; }
        else if (l.type == LightType.Rectangle) s.size = l.areaSize;
        else if (l.type == LightType.Directional && l.cookie)
#if UNITY_6000_3_OR_NEWER
            s.size = l.cookieSize2D;
#else
            s.size = hd ? new Vector2(hd.shapeWidth, hd.shapeHeight) : Vector2.one * l.cookieSize;
#endif
        s.cookie = l.cookie;
        if (hd)
        {
            s.atten = hd.applyRangeAttenuation;
            s.diameter = hd.angularDiameter;
            s.near = Mathf.Max(hd.shadowNearPlane, 0.01f);   // HDRP's smallest shadow near plane
            s.shadow = hd.shadowDimmer;
            s.ies = hd.IESTexture;
            s.radius = hd.shapeRadius;
            s.fade = hd.fadeDistance;
            s.noDiffuse = !hd.affectDiffuse;
            s.noSpecular = !hd.affectSpecular;
            int layers = (int)hd.lightlayersMask;            // the layers it lights (Light.renderingLayerMask: the ones that shadow it)
            s.layers = layers < 0 ? uint.MaxValue : (uint)layers;
            if (l.type == LightType.Rectangle) s.cookie = hd.areaLightCookie;
        }
        return s;
    }

    int TypeOf(in LightShape s)
    {
        if (s.type == (int)LightType.Directional) return 0;
        if (s.range < 0.02f) return -1;
        if (s.type == (int)LightType.Point) return 1;
        if (s.type == (int)LightType.Spot) return 2;
        if (s.type == (int)LightType.Rectangle && traceRectLights && s.size.x > 0f && s.size.y > 0f) return 3;
        return -1;
    }

    bool AddLight(Light l, bool initial)
    {
        if (!l || !seenL.Add(l)) return false;
        var w = new WatchedL { l = l, t = l.transform, hd = l.GetComponent<HDAdditionalLightData>() };
        ReadLight(w);
        w.kicks = !s_noKick.Contains(l);
        w.kOn = w.on; w.kCol = w.col; w.kPos = w.pos; w.kFwd = w.fwd;
        w.type = TypeOf(w.shape);
        watched.Add(w);
        WatchedLights = watched.Count;
        if (!initial)
        {
            if (lights != null) Place(w, true);
            if (w.on && w.kicks && Shines(w)) { stKickFrames = 8; LightKicks++; }
        }
        return true;
    }

    // Initial = in Setup (no kick, everything at once); later scans queue what appeared since (spawned objects, additive scene loads).
    void ScanScene(bool initial)
    {
        if (registerAll) for (int i = tracked.Count - 1; i >= 0; i--) if (!tracked[i].r) Unregister(i);   // (the new level takes the old one's places)
        var lodSkip = LodSkip();
        bool added = false, all = initial || registerAll || newInstancesPerFrame <= 0;
        registerAll = false;
        if (all)
            foreach (var r in Object.FindObjectsByType<MeshRenderer>(FindObjectsInactive.Include, FindObjectsSortMode.None)) added |= AddRenderer(r, lodSkip);
        else
        {
            // queued: RegisterPending adds them a few per frame
            pendingLodSkip = lodSkip;
            foreach (var r in Object.FindObjectsByType<MeshRenderer>(FindObjectsInactive.Include, FindObjectsSortMode.None))
                if (r && !seenR.Contains(r) && r.rayTracingMode != UnityEngine.Experimental.Rendering.RayTracingMode.Off && r.TryGetComponent<MeshFilter>(out var mf) && mf.sharedMesh && pendingSet.Add(r)) pendingR.Add(r);
            PendingRenderers = pendingR.Count;
        }
        foreach (var r in Object.FindObjectsByType<SkinnedMeshRenderer>(FindObjectsInactive.Include, FindObjectsSortMode.None)) added |= AddRenderer(r, lodSkip);
        if (traceTerrains)
            foreach (var t in Object.FindObjectsByType<Terrain>(FindObjectsInactive.Include, FindObjectsSortMode.None)) added |= AddTerrain(t);
        s_extraR.RemoveWhere(r => !r); s_extraL.RemoveWhere(l => !l);
        foreach (var r in s_extraR) if (!seenR.Contains(r)) added |= AddRenderer(r, LodSkip(r));
        if (added) rtasDirty = true;
        int newLights = 0;
        foreach (var l in Object.FindObjectsByType<Light>(FindObjectsInactive.Include, FindObjectsSortMode.None)) if (AddLight(l, initial)) newLights++;
        foreach (var l in s_extraL) if (AddLight(l, initial)) newLights++;
        if (!initial && lights != null)
        {
            // Lights that came with a level, or that have come to rest, belong in the grid: every shading point looks at all the moving slots
            int resting = 0;
            foreach (var w in watched) if (w.type > 0 && w.slot >= 0 && lights.IsMoving(w.slot) && trackFrame - w.movedAt >= 120) resting++;
            if (newLights > 4 || (resting > 16 && trackFrame - builtAt > 600)) lightsDirty = true;
        }
        if (!initial)
        {
            seenR.RemoveWhere(r => !r); seenL.RemoveWhere(l => !l); seenT.RemoveWhere(t => !t); DropDeadLightOptions();
            if (pruneRequested || leftSincePrune >= 256) Prune();
            if (proxyList.Count != checkedMats)
                try { CheckProject(); } catch (Exception e) { Debug.LogException(e); checkedMats = proxyList.Count; }   // (a note must not cost a frame)
        }
    }

    // Lets go of what nothing in the scene uses any more: the proxies of materials no renderer has (levels that were unloaded, spawned objects
    // with materials of their own), merge groups without parts, and the cookie slots of lights that are gone. By a scan, after a scene was
    // unloaded or 256 renderers have left.
    void Prune()
    {
        pruneRequested = false;
        leftSincePrune = 0;
        foreach (var key in groups.Where(g => !g.Value.parts.Exists(p => !p.e.gone && p.e.r)).Select(g => g.Key).ToList())
        {
            var g = groups[key];
            if (g.hasInst) { RemoveInst(g.handle); g.hasInst = false; rtasDirty = true; }
            g.cell.groups.Remove(g);
            g.cell.dirty = groupsDirty = true;
            groups.Remove(key);
        }
        foreach (var c in cells.Where(c => c.Value.groups.Count == 0).Select(c => c.Key).ToList()) { DestroyMesh(cells[c].mesh); cells.Remove(c); }
        var used = new HashSet<Material>();
        foreach (var e in tracked) if (e.r) foreach (var c in e.cfgs) used.Add(c.material);   // (the others are taken out later in this frame)
        foreach (var g in groups.Values) used.Add(g.px);
        foreach (var x in proxyList)
        {
            if (used.Contains(x.p)) continue;
            proxies.Remove(x.src);
            DestroyObj(x.p);
            x.p = null;
        }
        proxyList.RemoveAll(x => x.p == null);
        for (int i = 0; i < cookies.Count; i++)
            if (!watched.Exists(w => w.cookie == i + 1)) { cookies[i].a = cookies[i].b = null; cookies[i].free = true; }
        Cookies = cookies.Count(c => !c.free);
        if (cookies.Exists(c => c.free) && notes.Remove("cookies")) lightsDirty = true;   // room again for the lights that got none
    }

    // The queued renderers, a few per frame (newInstancesPerFrame): visible before hidden, nearest the camera first. One that alone
    // has more sub-meshes than the frame's allowance still goes in when it is the frame's first.
    void RegisterPending()
    {
        RegisteredInstances = 0;
        if (pendingR.Count == 0) return;
        pendingR.RemoveAll(r => { if (r) return false; pendingSet.Remove(r); return true; });
        int count = pendingR.Count;
        if (s_keys.Length < count) { s_keys = new float[count + 1024]; s_queue = new Renderer[count + 1024]; }
        for (int i = 0; i < count; i++)
        {
            var r = s_queue[i] = pendingR[i];
            s_keys[i] = (r.enabled && r.gameObject.activeInHierarchy ? 0f : 1e12f) + (r.bounds.center - trackCamPos).sqrMagnitude;
        }
        Array.Sort(s_keys, s_queue, 0, count);
        for (int i = 0; i < count; i++) { pendingR[i] = s_queue[i]; s_queue[i] = null; }
        int visLeft = newInstancesPerFrame, hidLeft = hiddenInstancesPerFrame, n = 0;
        bool added = false;
        for (; n < pendingR.Count; n++)
        {
            var r = pendingR[n];
            bool vis = r.enabled && r.gameObject.activeInHierarchy;
            r.GetSharedMaterials(s_mats);
            int cost = Math.Max(1, s_mats.Count);
            if (vis ? cost > visLeft && visLeft < newInstancesPerFrame : cost > hidLeft && (hidLeft < hiddenInstancesPerFrame || RegisteredInstances > 0)) break;
            pendingSet.Remove(r);
            if (!AddRenderer(r, pendingLodSkip)) continue;   // (the allowance is for what went in)
            added = true;
            RegisteredInstances += cost;
            if (vis) visLeft -= cost; else hidLeft -= cost;
        }
        pendingR.RemoveRange(0, n);
        PendingRenderers = pendingR.Count;
        if (kickWhenIn && pendingR.Count == 0) { kickWhenIn = false; stKickFrames = 8; }
        if (added) rtasDirty = true;
    }

    static readonly List<Material> s_mats = new List<Material>();
    static float[] s_keys = Array.Empty<float>();
    static Renderer[] s_queue = Array.Empty<Renderer>();

    static bool Whole(TrackedR e) => e.skinned ? e.src && e.smr.sharedMesh == e.src : e.mesh;   // (null equals a destroyed mesh)

    // tracked[i] out of the acceleration structure and the list; the renderer may be registered again (Reregister) or is gone
    void Unregister(int i)
    {
        var e = tracked[i];
        if (e.merged) { e.vis = false; e.gone = true; DirtyGroups(e); MergedRenderers--; }   // RebuildGroups drops its parts
        else RemoveInstances(e);
        if (e.skinned) { DestroyMesh(e.mesh); DestroyMesh(e.bake); }   // (not e.smr: a destroyed one is null)
        tracked.RemoveAt(i);
        leftSincePrune++;
        rtasDirty = true;
    }

    // Out and in again, at the same place of the list (the slow look goes through it in order). False: not in it any more (no mesh now, ...)
    bool Reregister(int i)
    {
        var r = tracked[i].r;
        var old = tracked[i].skinned ? null : tracked[i].mesh;
        var was = tracked[i].cur;
        Unregister(i);
        seenR.Remove(r);
        Replaced++;
        if (!AddRenderer(r, null)) return false;
        var e = tracked[tracked.Count - 1];
        if (ReferenceEquals(e.mesh, old)) foreach (var h in e.handles) rtas.UpdateInstanceGeometry(h);   // (the same Mesh object: Unity keeps its structure unless told)
        tracked.RemoveAt(tracked.Count - 1);
        tracked.Insert(i, e);
        if (!e.staticBatch && !e.isStaticRt) e.cur = was;   // (it may be moving: this frame's look finds its new place and has the old one)
        return true;
    }

    // The slow look at one tracked renderer (every one within 30 frames): another mesh, other materials, another shadow or ray tracing mode,
    // other layers; static ones also a new place
    bool Swapped(TrackedR e)
    {
        if (MaskOf(e.r) != e.mask || e.r.rayTracingMode != e.mode || e.r.renderingLayerMask != e.rlayers) return true;
        if (e.mf && !e.staticBatch && (e.mesh.vertexCount != e.nVerts || Indices(e.mesh) != e.nIndex)) { e.changed = true; return true; }
        if (e.mf && !e.staticBatch && e.mf.sharedMesh != e.mesh) return true;
        e.r.GetSharedMaterials(s_mats);
        if (s_mats.Count != e.mats.Length) return true;
        for (int k = 0; k < s_mats.Count; k++) if (!ReferenceEquals(s_mats[k], e.mats[k])) return true;
        e.layer = e.go.layer;
        if (e.isStaticRt && !e.staticBatch) Moved(e);
        return false;
    }

    bool Moved(TrackedR e)
    {
        var m = e.t.localToWorldMatrix;
        if (m.Equals(e.cur)) return false;   // exact: Unity's == ignores changes below ~1e-5 (slow movement would never be seen)
        e.cur = m;
        if (e.merged) DirtyGroups(e);        // "static" after all: its groups are made again (CPU)
        else foreach (var h in e.handles) rtas.UpdateInstanceTransform(h, m);
        rtasDirty = true;
        return true;
    }

    static bool SameVerts(List<Vector3> a, List<Vector3> b)
    {
        if (a.Count != b.Count) return false;
        for (int i = 0; i < a.Count; i++) if (a[i] != b[i]) return false;
        return true;
    }

    // Every frame before the trace: apply what changed since the last frame (CPU; TrackCpuMs).
    void TrackScene(HDCamera hc)
    {
        var sw = System.Diagnostics.Stopwatch.StartNew();
        if (rescanRequested || (sceneScanInterval > 0 && trackFrame % sceneScanInterval == sceneScanInterval - 1))
        {
            rescanRequested = false;
            ScanScene(false);
        }
        RegisterPending();
        trackFrame++;
        for (int k = Mathf.CeilToInt(tracked.Count / 30f); k > 0 && tracked.Count > 0; k--)
        {
            slowR = (slowR + 1) % tracked.Count;
            if (tracked[slowR].r && Whole(tracked[slowR]) && Swapped(tracked[slowR]) && !Reregister(slowR)) slowR--;   // (gone: the next one has moved up to slowR)
        }
        TrackMaterials();
        for (int i = tracked.Count - 1; i >= 0; i--)
        {
            var e = tracked[i];
            if (!e.r) { Unregister(i); continue; }
            // a destroyed mesh, or another one on a skinned renderer: now, not at its turn of the slow look (both would be used below)
            if (!Whole(e)) { if (!Reregister(i)) continue; e = tracked[i]; }
            bool vis = Visible(e.r, e.go, e.layer);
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
            if (e.staticBatch || e.isStaticRt) continue;   // static ones: Swapped looks at their place
            e.moved = Moved(e);
            if (e.smr && vis) try
            {
                // Bake into a spare mesh; when the shape changed it becomes the traced mesh, in new instances (same count: remove, then
                // add). Baking into the traced mesh and UpdateInstanceGeometry (also with UploadMeshData, without MarkDynamic, or
                // re-adding the instance) traced something slightly different from a fresh structure of the same pose (~230 of 230k
                // pixels of the 1 spp differ; HdrpTrackCheck.ParityLag 2026-12-11); a new Mesh object traces identically.
                if (!e.bake) { e.bake = new Mesh { name = e.mesh.name, hideFlags = HideFlags.DontSave }; e.bake.MarkDynamic(); }
                e.smr.BakeMesh(e.bake, true);
                if (e.subs[e.subs.Count - 1] >= e.bake.subMeshCount) { Reregister(i); continue; }   // (changed in place)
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
                        e.handles.Add(rtas.AddInstance(in cfg, e.cur, (Matrix4x4?)null, cfg.renderingLayerMask & LAYER_BITS));
                    }
                    rtasDirty = true;
                    e.moved = true;
                    e.deformed = true;
                }
                (e.prevVerts, e.verts) = (e.verts, e.prevVerts);
            }
            catch (Exception x) { var r = e.r; Unregister(i); LeaveOut(r, x); continue; }
            if (e.moved && vis && (e.solid.Count > 0 || e.lower != null)) movedList.Add(e);
        }
        TrackTerrains();
        TrackedRenderers = tracked.Count;
        TrackLights(hc);   // (also when the list is made again in this frame: the kicks and the sun's share of air come from here)
        TrackCpuMs = TrackCpuMs <= 0 ? sw.Elapsed.TotalMilliseconds : 0.9 * TrackCpuMs + 0.1 * sw.Elapsed.TotalMilliseconds;
    }

    // ---- terrains: a mesh from the height map (at most terrainResolution points a side, holes left out) and its layers' colours in a texture
    bool AddTerrain(Terrain t)
    {
        if (!t || !t.terrainData || seenT.Contains(t)) return false;
        seenT.Add(t);
        var d = t.terrainData;
        int hr = d.heightmapResolution, step = 1;
        while ((hr - 1) / step + 1 > Mathf.Max(terrainResolution, 33)) step *= 2;
        int n = (hr - 1) / step + 1;
        var h = d.GetHeights(0, 0, hr, hr);           // [z, x], 0..1
        var size = d.size;
        var v = new Vector3[n * n]; var uv = new Vector2[n * n]; var nr = new Vector3[n * n];
        float H(int x, int z) => h[Mathf.Clamp(z, 0, hr - 1), Mathf.Clamp(x, 0, hr - 1)] * size.y;
        float cell = size.x / (hr - 1), cellZ = size.z / (hr - 1);
        for (int z = 0; z < n; z++)
            for (int x = 0; x < n; x++)
            {
                int i = z * n + x, hx = x * step, hz = z * step;
                v[i] = new Vector3(hx * cell, H(hx, hz), hz * cellZ);
                uv[i] = new Vector2((float)hx / (hr - 1), (float)hz / (hr - 1));
                nr[i] = new Vector3((H(hx - step, hz) - H(hx + step, hz)) / (2f * step * cell), 1f, (H(hx, hz - step) - H(hx, hz + step)) / (2f * step * cellZ)).normalized;
            }
        bool[,] holes = d.holesResolution > 0 ? d.GetHoles(0, 0, d.holesResolution, d.holesResolution) : null;   // [z, x], true = solid
        var idx = new List<int>((n - 1) * (n - 1) * 6);
        for (int z = 0; z < n - 1; z++)
            for (int x = 0; x < n - 1; x++)
            {
                if (holes != null)
                {
                    int q = d.holesResolution, hx = Mathf.Min((int)((x + 0.5f) / (n - 1) * q), q - 1), hz = Mathf.Min((int)((z + 0.5f) / (n - 1) * q), q - 1);
                    if (!holes[hz, hx]) continue;
                }
                int i = z * n + x;
                idx.Add(i); idx.Add(i + n); idx.Add(i + 1);
                idx.Add(i + 1); idx.Add(i + n); idx.Add(i + n + 1);
            }
        if (idx.Count == 0) return false;
        var mesh = new Mesh { name = "orr_terrain_" + t.name, hideFlags = HideFlags.DontSave, indexFormat = IndexFormat.UInt32 };
        mesh.vertices = v; mesh.normals = nr; mesh.uv = uv;
        mesh.SetTriangles(idx, 0);
        mesh.RecalculateBounds();
        var w = new TrackedT { t = t, data = d, mesh = mesh, pos = t.GetPosition() };
        w.colour = BakeTerrain(d);
        w.mat = new Material(assets.proxyLive) { hideFlags = HideFlags.DontSave, name = "orr_px_" + mesh.name };
        w.mat.SetColor("_BaseColor", Color.white);
        w.mat.SetTexture("_BaseColorMap", w.colour);
        w.mat.SetFloat("_Smoothness", 0.1f);
        w.vis = TerrainVisible(t);
        uint mask = MASK_VISIBLE | (t.shadowCastingMode != ShadowCastingMode.Off ? MASK_SHADOW : 0u);
        var cfg = new RayTracingMeshInstanceConfig
        {
            mesh = mesh, subMeshIndex = 0, material = w.mat, subMeshFlags = RayTracingSubMeshFlags.Enabled | RayTracingSubMeshFlags.ClosestHitOnly,
            enableTriangleCulling = true, frontTriangleCounterClockwise = false, mask = mask, layer = t.gameObject.layer, renderingLayerMask = t.renderingLayerMask,
        };
        w.handle = AddInst(in cfg, Matrix4x4.Translate(w.pos), t.renderingLayerMask, w.vis);
        terrains.Add(w);
        Terrains = terrains.Count;
        return true;
    }

    bool TerrainVisible(Terrain t) => t.enabled && t.drawHeightmap && t.gameObject.activeInHierarchy && (cullMask & (1 << t.gameObject.layer)) != 0;

    void TrackTerrains()
    {
        for (int i = terrains.Count - 1; i >= 0; i--)
        {
            var w = terrains[i];
            if (!w.t || w.t.terrainData != w.data)
            {
                RemoveInst(w.handle);
                FreeTerrain(w);
                terrains.RemoveAt(i);
                Terrains = terrains.Count;
                if (w.t) { seenT.Remove(w.t); AddTerrain(w.t); }
                rtasDirty = true;
                continue;
            }
            bool vis = TerrainVisible(w.t);
            if (vis != w.vis) { w.vis = vis; rtas.UpdateInstanceMask(w.handle, vis ? MASK_VISIBLE | (w.t.shadowCastingMode != ShadowCastingMode.Off ? MASK_SHADOW : 0u) : 0u); rtasDirty = true; }
            var p = w.t.GetPosition();
            if (!p.Equals(w.pos)) { w.pos = p; rtas.UpdateInstanceTransform(w.handle, Matrix4x4.Translate(p)); rtasDirty = true; }
        }
    }

    static void FreeTerrain(TrackedT w)
    {
        DestroyMesh(w.mesh);
        if (w.mat) { if (Application.isPlaying) Object.Destroy(w.mat); else Object.DestroyImmediate(w.mat); }
        if (w.colour) { w.colour.Release(); if (Application.isPlaying) Object.Destroy(w.colour); else Object.DestroyImmediate(w.colour); }
    }

    RenderTexture BakeTerrain(TerrainData d)
    {
        const int size = 512;
        var rt = new RenderTexture(size, size, 0, GraphicsFormat.R16G16B16A16_SFloat) { enableRandomWrite = true, name = "orr_terrain_colour", wrapMode = TextureWrapMode.Clamp, hideFlags = HideFlags.DontSave };
        rt.Create();
        int k = cs.FindKernel("TerrainBake");
        var layers = d.terrainLayers;
        var maps = d.alphamapTextures;
        int groups = Mathf.Max(1, maps.Length);
        for (int g = 0; g < groups; g++)
        {
            cs.SetTexture(k, "_TbSplat", maps.Length > 0 ? maps[g] : Texture2D.whiteTexture);
            cs.SetTexture(k, "_TbOut", rt);
            cs.SetVector("_TbP", new Vector4(size, g == 0 ? 1 : 0, 0, 0));
            for (int q = 0; q < 4; q++)
            {
                int li = 4 * g + q;
                var l = li < layers.Length ? layers[li] : null;
                var tex = l && l.diffuseTexture ? l.diffuseTexture : Texture2D.whiteTexture;
                var st = l ? new Vector4(d.size.x / Mathf.Max(l.tileSize.x, 1e-3f), d.size.z / Mathf.Max(l.tileSize.y, 1e-3f), l.tileOffset.x / Mathf.Max(l.tileSize.x, 1e-3f), l.tileOffset.y / Mathf.Max(l.tileSize.y, 1e-3f)) : Vector4.zero;
                float mip = Mathf.Clamp(Mathf.Log(Mathf.Max(tex.width * st.x, tex.height * st.y, 1f) / size, 2f), 0f, 14f);
                var mn = l ? l.diffuseRemapMin : Vector4.zero; var mx = l ? l.diffuseRemapMax : Vector4.zero;
                bool used = l || (maps.Length == 0 && q == 0);
                if (!l) mx = new Vector4(0.5f, 0.5f, 0.5f, 1f);   // a terrain without layers: grey
                cs.SetTexture(k, "_TbL" + q, tex);
                cs.SetVector("_TbST" + q, st);
                cs.SetVector("_TbMin" + q, new Vector4(mn.x, mn.y, mn.z, mip));
                cs.SetVector("_TbMax" + q, new Vector4(mx.x, mx.y, mx.z, used ? 1f : 0f));
            }
            cs.Dispatch(k, size / 8, size / 8, 1);
        }
        return rt;
    }

    static float Max3(Vector3 v) => Mathf.Max(v.x, Mathf.Max(v.y, v.z));

    // The lights. Of those that are on, the colour is looked at every frame, the place every frame while it moves (every 4th when it has not
    // for 2 seconds or so), the rest every 8th frame. Everything is written into the list in place: a light that moved, grew or appeared goes to the moving lights' slots (Place), so the grid is made
    // again only when those are full or a directional light comes or goes. (0.1.0 rebuilt list and grid for every such change: 53 ms per
    // frame with 3,000 lights and one of them moving.)
    void TrackLights(HDCamera hc)
    {
        bool kick = false;
        int slow = (int)(trackFrame & 7);
        for (int i = watched.Count - 1; i >= 0; i--)
        {
            var w = watched[i];
            if (!w.l)
            {
                kick |= w.on && w.kicks && Shines(w);
                lights.Free(w.slot);
                if (w.type == 0) lightsDirty = true;
                watched.RemoveAt(i);
                continue;
            }
            bool on = w.l.isActiveAndEnabled;
            if (!on && !w.on) continue;              // stays off: nothing else is read
            bool onCh = on != w.on, colCh = false, shapeCh = false, moved = false;
            w.on = on;
            w.kicks = s_noKick.Count == 0 || !s_noKick.Contains(w.l);
            if (on)
            {
                colCh = ReadColour(w);
                if (onCh || trackFrame - w.movedAt < 120 || (i & 3) == (slow & 3) || w.type == 0)
                {
                    w.t.GetPositionAndRotation(out var p, out var q);
                    moved = !p.Equals(w.pos) || !q.Equals(w.rot);
                    if (moved) { w.pos = p; w.rot = q; w.fwd = q * Vector3.forward; w.movedAt = trackFrame; }
                }
                if (onCh || (i & 7) == slow)
                {
                    w.useTemp = w.l.useColorTemperature;
                    var s = ReadShape(w.l, w.hd);
                    if (!s.Same(in w.shape)) { shapeCh = true; w.shape = s; w.movedAt = trackFrame; }   // (counts as moving: it does not fit the grid)
                    else w.shape.fade = s.fade;
                }
                if (w.type > 0 && Fade(w, trackCamPos)) colCh = true;
                if (w.type == 0 && SunAtmosphere(hc, w)) colCh = true;
            }
            if (!(onCh || colCh || shapeCh || moved)) continue;
            LastLightChange = w.l.name + ": " + (onCh ? (on ? "on" : "off") : moved ? "moved" : colCh ? "colour" : "shape");
            Place(w, moved || shapeCh);
            if (!w.kicks || !Shines(w)) { w.kOn = on; w.kCol = w.col; w.kPos = w.pos; w.kFwd = w.fwd; }   // followed, never kicks
            else if (on != w.kOn) kick = true;
            else if (on)
            {
                var d = w.col - w.kCol;
                float mx = Mathf.Max(Mathf.Max(Max3(w.col), Max3(w.kCol)), 1e-6f);
                if (Max3(new Vector3(Mathf.Abs(d.x), Mathf.Abs(d.y), Mathf.Abs(d.z))) > lightKickThreshold * mx) kick = true;
                if (w.type == 0) { if (Vector3.Angle(w.fwd, w.kFwd) > lightKickAngle) kick = true; }
                else if ((w.pos - w.kPos).magnitude > lightKickMove * Mathf.Max(w.shape.range, 0.1f)) kick = true;
            }
        }
        WatchedLights = watched.Count;
        if (kick)
        {
            stKickFrames = 8;
            LightKicks++;
            foreach (var w in watched) { w.kOn = w.on; w.kCol = w.col; w.kPos = w.pos; w.kFwd = w.fwd; }
        }
    }

    // Does the tracer get light from it (kinds it does not know, faded out by distance, for fog only: no)
    static bool Shines(WatchedL w) => w.type == 0 ? !(w.shape.noDiffuse && w.shape.noSpecular) : w.type > 0 && w.fade > 0f && !(w.shape.noDiffuse && w.shape.noSpecular);

    // HDRP fades a light out with the distance of the camera (its Fade Distance; over the last tenth). No direct light there, no bounce light.
    // True when w.fade changed.
    static bool Fade(WatchedL w, Vector3 eye)
    {
        float far = w.shape.fade, near = 0.9f * far, d2 = (w.pos - eye).sqrMagnitude;
        float f = d2 <= near * near ? 1f : d2 >= far * far ? 0f : (far - Mathf.Sqrt(d2)) / (far - near);
        if (f == w.fade) return false;
        w.fade = f;
        return true;
    }

    // What the physically based sky's air takes from a directional light at the camera (HDRP's own function, internal: by reflection; 1 when
    // the light does not interact with the sky, for the other skies, or in an HDRP version without it). True when it changed by > 0.2 %.
    static MethodInfo s_getSky, s_attenuation;
    static bool s_skyProbed;
    static readonly object[] s_arg1 = new object[1], s_arg2 = new object[2];
    bool SunAtmosphere(HDCamera hc, WatchedL w)
    {
        var a = Vector3.one;
        if (sunAtmosphere && hc != null && w.hd && w.hd.interactsWithSky)
        {
            if (!s_skyProbed)
            {
                s_skyProbed = true;
                s_getSky = typeof(HDRenderPipeline).Assembly.GetType("UnityEngine.Rendering.HighDefinition.SkyManager")?.GetMethod("GetSkySetting", BindingFlags.NonPublic | BindingFlags.Static);
                s_attenuation = typeof(SkySettings).GetMethod("EvaluateAtmosphericAttenuation", BindingFlags.NonPublic | BindingFlags.Instance, null, new[] { typeof(Vector3), typeof(Vector3) }, null);
                if (s_getSky == null || s_attenuation == null) Debug.LogWarning("Open RR: this HDRP version has no sky attenuation function the tracer can call; the sun's bounce light is not dimmed by the air");
            }
            if (s_getSky != null && s_attenuation != null)
            {
                s_arg1[0] = hc.volumeStack;
                var sky = s_getSky.Invoke(null, s_arg1) as SkySettings;
                if (sky)
                {
                    s_arg2[0] = -w.fwd; s_arg2[1] = hc.camera.transform.position;
                    a = (Vector3)s_attenuation.Invoke(sky, s_arg2);
                }
            }
        }
        var d = a - w.atm;
        if (Mathf.Max(Mathf.Abs(d.x), Mathf.Max(Mathf.Abs(d.y), Mathf.Abs(d.z))) <= 0.002f * Mathf.Max(Max3(w.atm), 1e-3f) && !(Max3(a) == 0f && Max3(w.atm) > 0f)) return false;
        w.atm = a;
        return true;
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

    // NRLiveLight in NRTraceLive.raytrace
    struct GpuLight { public Vector4 posType, fwdRange, color, spot, right, up, shadow; }

    // A light's entry in the list; all zero (no light layers: every point passes it over) when it is off
    GpuLight Entry(WatchedL w)
    {
        var g = new GpuLight();
        if (!w.on || (w.type != 0 && w.fade <= 0f)) return g;
        ref readonly var s = ref w.shape;
        if (s.noDiffuse && s.noSpecular) return g;      // (a light for fog only)
        var c = w.type == 0 ? w.col : w.col * w.fade;
        Vector3 right = w.rot * Vector3.right, up = w.rot * Vector3.up;
        g.posType = new Vector4(w.pos.x, w.pos.y, w.pos.z, w.type);
        g.fwdRange = new Vector4(w.fwd.x, w.fwd.y, w.fwd.z, w.type == 0 ? 0f : s.range);
        float noAtten = s.atten ? 0f : 1f, cw = 0f, cookieSlot = 0f, upW = 0f;
        Vector2 sp = new Vector2(0f, 1f);
        switch (w.type)
        {
            case 0:
                c = Vector3.Scale(Vector3.Scale(c, w.atm), directionalLightScale);
                cw = Mathf.Cos(0.5f * s.diameter * Mathf.Deg2Rad);
                if (s.cookie)
                {
                    cookieSlot = CookieSlot(s.cookie, null, false);
                    right /= Mathf.Max(s.size.x, 1e-3f);
                    up /= Mathf.Max(s.size.y, 1e-3f);
                    upW = s.cookie.wrapMode == TextureWrapMode.Repeat ? 1f : 0f;
                }
                break;
            case 1:
                if (s.cookie || s.ies) cookieSlot = CookieSlot(s.cookie, s.ies, true);
                break;
            case 2:
            {
                float cosO = Mathf.Clamp01(Mathf.Cos(s.spot * 0.5f * Mathf.Deg2Rad));
                float sinO = Mathf.Sqrt(Mathf.Max(1e-6f, 1f - cosO * cosO));
                float cosI = Mathf.Clamp01(Mathf.Cos(s.inner * 0.5f * Mathf.Deg2Rad));
                float scale = 1f / Mathf.Max(1e-4f, cosI - cosO);
                sp = new Vector2(scale, -cosO * scale);
                right *= cosO / sinO;
                up *= cosO / sinO;
                if (s.cookie || s.ies) cookieSlot = CookieSlot(s.cookie, s.ies, false);
                break;
            }
            case 3:
                // HDRP rectangle light: centre, forward (it emits along it), range always (HDRP's raster cuts at the range also
                // without range attenuation)
                sp = s.size;
                cw = s.atten ? 1f : 0f;
                if (s.cookie || s.ies) cookieSlot = CookieSlot(s.cookie, s.ies, false);
                break;
        }
        g.color = new Vector4(c.x, c.y, c.z, cw);
        g.spot = new Vector4(sp.x, sp.y, noAtten, BitConverter.Int32BitsToSingle((int)s.layers));
        g.right = new Vector4(right.x, right.y, right.z, cookieSlot);
        w.cookie = (int)cookieSlot;
        g.up = new Vector4(up.x, up.y, up.z, upW);
        bool through = !s.shadows && unshadowedLightClearance >= 1e5f;
        g.shadow = new Vector4(through ? 0f : s.shadows ? Mathf.Clamp01(s.shadow) : 1f, w.type == 0 ? 0f : s.shadows ? s.near : Mathf.Max(s.near, unshadowedLightClearance),
                               w.type == 1 || w.type == 2 ? s.radius * s.radius : 0f, (s.noDiffuse ? 1f : 0f) + (s.noSpecular ? 2f : 0f));
        return g;
    }

    // Writes a light's entry. away: it moved, or its range, size or kind changed, so the grid's cells no longer fit it: it goes to the moving
    // lights' slots and its place in the grid stays empty until the next build. No slot left, or a directional light more: build again.
    void Place(WatchedL w, bool away)
    {
        int type = TypeOf(in w.shape);
        if (type != w.type)
        {
            if (type == 0 || w.type == 0) { w.type = type; lightsDirty = true; return; }
            lights.Free(w.slot);
            w.slot = -1;
            w.type = type;
        }
        if (type < 0) return;
        if (w.slot < 0 && !w.on) return;         // off and not in the list: taken in when it is switched on
        if (type == 0) { if (w.slot < 0) lightsDirty = true; else lights.Set(w.slot, Entry(w)); return; }
        if (w.slot < 0 || (away && w.on && !lights.IsMoving(w.slot)))
        {
            int s = lights.TakeMoving();
            if (s < 0) { lightsDirty = true; return; }
            lights.Free(w.slot);
            w.slot = s;
        }
        lights.Set(w.slot, Entry(w));
    }

    // The light list and its grid from scratch. Lights that moved in the last 120 frames go to the moving slots at once.
    void BuildLights(HDCamera hc)
    {
        builtRects = traceRectLights; builtScale = directionalLightScale; builtClear = unshadowedLightClearance; builtAt = trackFrame;
        var sw = System.Diagnostics.Stopwatch.StartNew();
        if (!trackSceneChanges || watched.Count == 0)
            foreach (var l in Object.FindObjectsByType<Light>(FindObjectsInactive.Include, FindObjectsSortMode.None)) AddLight(l, true);
        watched.RemoveAll(w => !w.l);
        int moving = 0, tube = 0, baked = 0;
        foreach (var w in watched)
        {
            ReadLight(w);
            w.type = TypeOf(in w.shape);
            w.slot = -1;
            if (w.type == 0 && hc != null) SunAtmosphere(hc, w);
            if (w.type > 0 && hc != null) Fade(w, trackCamPos);
            if (w.type > 0 && trackFrame - w.movedAt < 120) moving++;
            if (w.type < 0 && w.on && w.shape.range >= 0.02f) tube++;
            if (w.on && w.l.bakingOutput.isBaked && w.l.bakingOutput.lightmapBakeType == LightmapBakeType.Baked) baked++;
        }
        lights?.Dispose();
        lights = new Lights(this, Math.Min(4096, Math.Max(Math.Max(1, movingLightSlots), 2 * moving)), maxLightGridCells);
        LightBuildMs = lights.buildMs = sw.Elapsed.TotalMilliseconds;
        lights.log += $", built in {lights.buildMs:F1} ms";
        RectLights = lights.nRect;
        if (tube > 0) Note("lights", $"{tube} lights of kinds the tracer does not know (tube, disc, box or pyramid spot) give no bounce light"); else notes.Remove("lights");
        if (baked > 0) Note("baked", $"{baked} baked lights: HDRP draws no direct light for them and RAVEN RR replaces the lightmaps (set them to Realtime or Mixed)"); else notes.Remove("baked");
        Notes = string.Join("; ", notes.Values);
    }

    // The tracer's lights in one buffer: [0, nGlobal) directional; then the lights of the grid; then dynCap slots for moving ones, of which
    // the first dynCount are looked at. Entries are written with Set and sent once per frame (Upload).
    sealed class Lights : IDisposable
    {
        public GraphicsBuffer lightBuf, cellRangeBuf, cellIdxBuf;
        public readonly int count, nGlobal, nRect, dynStart, dynCap;
        public int dynCount, moving;                 // slots to look at, slots in use
        public Vector3 gmin;
        public float cell;
        public Vector3Int gdim;
        public string log;
        public double buildMs;
        public readonly GpuLight[] data;
        readonly bool[] used;                        // the moving slots
        int lo = int.MaxValue, hi = -1;              // entries changed since the last Upload
        static int[] s_cnt = Array.Empty<int>();     // reused between builds (the grid of a large map is ~1M cells)
        static uint[] s_range = Array.Empty<uint>(), s_idx = Array.Empty<uint>();
        static float[] s_dx = Array.Empty<float>(), s_dy = Array.Empty<float>(), s_dz = Array.Empty<float>();

        public bool IsMoving(int slot) => slot >= dynStart;
        public void Set(int slot, in GpuLight g) { data[slot] = g; lo = Math.Min(lo, slot); hi = Math.Max(hi, slot); }

        public int TakeMoving()
        {
            for (int i = 0; i < dynCap; i++)
                if (!used[i]) { used[i] = true; moving++; dynCount = Math.Max(dynCount, i + 1); return dynStart + i; }
            return -1;
        }

        public void Free(int slot)
        {
            if (slot < 0) return;
            Set(slot, default);
            if (slot < dynStart || !used[slot - dynStart]) return;
            used[slot - dynStart] = false;
            moving--;
            while (dynCount > 0 && !used[dynCount - 1]) dynCount--;
        }

        public bool Upload(CommandBuffer cmd)
        {
            if (hi < lo) return false;
            cmd.SetBufferData(lightBuf, data, lo, lo, hi - lo + 1);
            lo = int.MaxValue; hi = -1;
            return true;
        }

        // In a fixed order: kind, name, then place (names repeat). The grid: every cell lists, in that order, every light whose range
        // sphere reaches it (two passes over flat arrays: count, then fill). Lights that are off are in it too, so switching one on is a
        // write in place.
        public Lights(OpenRRIndirectPass o, int movingSlots, int maxCells)
        {
            var all = o.watched.Where(w => w.type >= 0)
                .OrderBy(w => (int)w.l.type).ThenBy(w => w.l.name, StringComparer.Ordinal).ThenBy(w => w.pos.x).ThenBy(w => w.pos.z).ThenBy(w => w.pos.y).ToList();
            bool Mv(WatchedL w) => w.type > 0 && o.trackFrame - w.movedAt < 120;
            var fix = all.Where(w => w.type == 0).Concat(all.Where(w => w.type > 0 && !Mv(w))).ToList();
            nGlobal = all.Count(w => w.type == 0);
            count = all.Count;
            nRect = all.Count(w => w.type == 3);
            dynStart = fix.Count;
            dynCap = movingSlots;
            data = new GpuLight[Math.Max(1, dynStart + dynCap)];
            used = new bool[dynCap];
            for (int i = 0; i < fix.Count; i++) { fix[i].slot = i; data[i] = o.Entry(fix[i]); }
            foreach (var w in all) if (Mv(w)) { w.slot = TakeMoving(); if (w.slot >= 0) data[w.slot] = o.Entry(w); }

            // the grid's spheres: the range; rectangles: range + half the diagonal (the window is 0 beyond the range from the rectangle's
            // closest point)
            int nFix = fix.Count;
            var cs = new Vector4[nFix];
            for (int i = nGlobal; i < nFix; i++)
            {
                var w = fix[i];
                cs[i] = new Vector4(w.pos.x, w.pos.y, w.pos.z, w.type == 3 ? w.shape.range + 0.5f * w.shape.size.magnitude : w.shape.range);
            }
            Vector3 lo3 = Vector3.positiveInfinity, hi3 = Vector3.negativeInfinity;
            for (int i = nGlobal; i < nFix; i++)
            {
                var c3 = (Vector3)cs[i]; float r = cs[i].w;
                lo3 = Vector3.Min(lo3, c3 - Vector3.one * r); hi3 = Vector3.Max(hi3, c3 + Vector3.one * r);
            }
            if (nGlobal == nFix) { lo3 = Vector3.zero; hi3 = Vector3.one; }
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
                for (int i = nGlobal; i < nFix; i++)
                {
                    float cx = cs[i].x, cy = cs[i].y, cz = cs[i].z, r = cs[i].w, r2 = r * r;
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
            lightBuf = new GraphicsBuffer(GraphicsBuffer.Target.Structured, data.Length, 7 * 16);
            lightBuf.SetData(data);
            lo = int.MaxValue; hi = -1;
            cellRangeBuf = new GraphicsBuffer(GraphicsBuffer.Target.Structured, nCells, 8);
            cellRangeBuf.SetData(s_range, 0, 0, 2 * nCells);
            int nIdx = (int)Math.Max(1, total);
            cellIdxBuf = new GraphicsBuffer(GraphicsBuffer.Target.Structured, nIdx, 4);
            cellIdxBuf.SetData(s_idx, 0, 0, nIdx);
            int off = o.watched.Count(w => w.type >= 0 && !w.on);
            log = $"lights {count} ({nGlobal} directional" + (nRect > 0 ? $", {nRect} rectangles" : "") + (off > 0 ? $", {off} off" : "") + $"), grid {gdim.x}x{gdim.y}x{gdim.z}" + (cell != GRID_CELL ? $" of {cell:F2} m" : "");
        }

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

        public void Dispose() { lightBuf?.Release(); cellRangeBuf?.Release(); cellIdxBuf?.Release(); }
    }

    // --------------------------------------------------------------------------- Light cookies and IES profiles
    // One slice of a texture array per (cookie, profile) pair, their product at CookieSize x CookieSize (point lights: an octahedral map of
    // the cubes). Copied when the pair is first used, when a texture's update count changes, and every 4th frame for render textures.
    const int CookieSize = 256, MaxCookies = 128;
    sealed class CookieE { public Texture a, b; public bool cube, done, free; public uint ca, cb; }
    readonly List<CookieE> cookies = new List<CookieE>();
    RenderTexture cookieArray;

    // the slice + 1; 0: no cookie (also a texture of the wrong kind, or no slice left)
    float CookieSlot(Texture a, Texture b, bool cube)
    {
        var dim = cube ? TextureDimension.Cube : TextureDimension.Tex2D;
        if (a && a.dimension != dim) a = null;
        if (b && b.dimension != dim) b = null;
        if (!a && !b) return 0f;
        int i = cookies.FindIndex(c => !c.free && c.cube == cube && ReferenceEquals(c.a, a) && ReferenceEquals(c.b, b));
        if (i < 0 && (i = cookies.FindIndex(c => c.free)) >= 0)   // the slot of a light that is gone
        {
            cookies[i] = new CookieE { a = a, b = b, cube = cube };
            Cookies++;
        }
        if (i < 0)
        {
            if (cookies.Count >= MaxCookies) { Note("cookies", $"more than {MaxCookies} different cookies / IES profiles: the others give their lights no pattern in the bounce light"); return 0f; }
            cookies.Add(new CookieE { a = a, b = b, cube = cube });
            i = cookies.Count - 1;
            Cookies++;
        }
        return i + 1f;
    }

    void EnsureCookieArray()
    {
        int need = Mathf.Max(1, cookies.Count), have = cookieArray ? cookieArray.volumeDepth : 0;
        if (have >= need && (cookies.Count == 0 || cookieArray.width == CookieSize)) return;   // (4 x 4 as long as there is none)
        if (cookieArray) { fixedRts.Remove(cookieArray); cookieArray.Release(); DestroyObj(cookieArray); }
        bool real = cookies.Count > 0;
        cookieArray = new RenderTexture(new RenderTextureDescriptor(real ? CookieSize : 4, real ? CookieSize : 4, GraphicsFormat.B10G11R11_UFloatPack32, 0)
        {
            dimension = TextureDimension.Tex2DArray, volumeDepth = Mathf.Min(MaxCookies, Mathf.Max(need, real ? Mathf.NextPowerOfTwo(need) : 1)), enableRandomWrite = true, msaaSamples = 1,
        }) { name = "orr_cookies", filterMode = FilterMode.Bilinear, wrapMode = TextureWrapMode.Clamp };
        cookieArray.Create();
        fixedRts.Add(cookieArray);
        foreach (var c in cookies) c.done = false;
    }

    void CopyCookies(CommandBuffer cmd)
    {
        EnsureCookieArray();
        int k = -1;
        for (int i = 0; i < cookies.Count; i++)
        {
            var c = cookies[i];
            if (c.free) continue;
            bool live = (c.a is RenderTexture || c.b is RenderTexture) && ((frameNo + i) & 3) == 0;
            uint ua = c.a ? c.a.updateCount : 0, ub = c.b ? c.b.updateCount : 0;
            if (c.done && !live && ua == c.ca && ub == c.cb) continue;
            c.done = true; c.ca = ua; c.cb = ub;
            if (k < 0) k = cs.FindKernel("CookieCopy");
            float Mip(Texture t) => t ? Mathf.Max(0f, Mathf.Log(Mathf.Max(t.width, t.height) / (float)(c.cube ? CookieSize / 2 : CookieSize), 2f)) : 0f;
            Texture w2 = Texture2D.whiteTexture, wc = CoreUtils.whiteCubeTexture;
            cmd.SetComputeTextureParam(cs, k, "_CookieA", !c.cube && c.a ? c.a : w2);
            cmd.SetComputeTextureParam(cs, k, "_CookieB", !c.cube && c.b ? c.b : w2);
            cmd.SetComputeTextureParam(cs, k, "_CookieCubeA", c.cube && c.a ? c.a : wc);
            cmd.SetComputeTextureParam(cs, k, "_CookieCubeB", c.cube && c.b ? c.b : wc);
            cmd.SetComputeTextureParam(cs, k, "_CookieOut", cookieArray);
            cmd.SetComputeVectorParam(cs, "_CookieP", new Vector4(i, CookieSize, Mip(c.a), Mip(c.b)));
            cmd.SetComputeIntParam(cs, "_CookieCube", c.cube ? 1 : 0);
            cmd.DispatchCompute(cs, k, CookieSize / 8, CookieSize / 8, 1);
        }
    }

    static void DestroyObj(Object o) { if (!o) return; if (Application.isPlaying) Object.Destroy(o); else Object.DestroyImmediate(o); }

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
