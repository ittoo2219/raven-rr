// Open RR v1.1 HDRP integration (2026-12-11, Claude): one component that puts Open RR into a game scene.
// Add it to any GameObject of the scene (a D3D12 HDRP project with the files of the OpenRR package). At Play:
//  1. If no CustomPassVolume has an OpenRRIndirectPass, makes a global one (After Opaque And Sky) with it. The pass replaces
//     HDRP's indirect light (GI and reflections) with 1 spp path tracing + Open RR v1.1 + Stab v3 and follows the scene
//     (moving / spawned / hidden objects, changed lights: OpenRRIndirectPass "Scene tracking").
//  2. Turns HDRP's own indirect light (diffuse, reflections, SSR, SSGI) off for the target camera, else it would be counted twice.
//     2027-01-01 (0.1.1): only for that camera, and only while the pass really draws its light:
//     - when the pass cannot start, stops or skips frames, HDRP's indirect light is back after two frames and the log says why;
//     - other cameras (a minimap, a mirror, a second view) keep HDRP's indirect light;
//     - what HDRP draws after the pass (transparent objects, water, particles) gets HDRP's indirect light (not its screen-space reflections):
//       RAVEN does not light it;
//     - opaque materials without a G-buffer pass (hair, fabric, eye, StackLit) get no indirect light, unless they are on rendering
//       layers left out of ravenLayers (see there).
//     The values are set on the camera's own volume stack for the time of its rendering; no Volume is added to the scene, and the
//     project's own volumes keep their say over everything else.
//  3. Turns HDRP's own ray tracing off on every camera while the pass is on (its acceleration structure build next to Open RR's hung D3D12,
//     error 923 / 887a0006, 2026-12-11), and back on when it is switched off or stops.
// One component runs at a time (a second one, e.g. of a level loaded on top, waits for its turn), for one camera: targetCamera, else the
// camera tagged MainCamera, else the one with the largest picture on the screen.
// openRR = false, SetOpenRR(false) or the toggle key gives HDRP's own indirect light back (A/B in the field test).
// Logs the pass's status once after start (and when it changes), so a missing file or a wrong graphics API shows in the console.
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.Rendering.HighDefinition;
using HDLayers = UnityEngine.Rendering.HighDefinition.RenderingLayerMask;   // (not UnityEngine.RenderingLayerMask)

[DisallowMultipleComponent]
public sealed class OpenRRHdrpSetup : MonoBehaviour
{
    public bool openRR = true;
    public Camera targetCamera;            // null: Camera.main, else the camera with the largest picture on the screen
    public bool toggleWithF9 = true;       // F9 switches Open RR / HDRP's own indirect light
    public bool logStatus = true;
    // HDRP's indirect light is turned off for objects on any of these rendering layers. Everything (the default): for all opaque objects. To keep
    // it for materials RAVEN cannot light (hair, fabric, ...): put those renderers on a rendering layer of their own, leave that layer out
    // here, and add it to the lights and the reflection probes (Light Layers) that should light them. Those objects then get HDRP's indirect light as it is (a multiplier of an Indirect
    // Lighting Controller does not reach them). Needs Light Layers on in the HDRP asset and the camera (without them HDRP does not look at layers).
    public HDLayers ravenLayers = HDLayers.Everything;
    // HDRP's screen-space ambient occlusion only darkens HDRP's own indirect light (unless its Direct Lighting Strength is used), which
    // is off while the pass runs: not computed then (only when ravenLayers is everything).
    public bool skipSsao = true;

    public OpenRRIndirectPass Pass { get; private set; }
    static OpenRRHdrpSetup s_running;
    GameObject passGo;                     // the pass this component made; null: it uses one of the scene
    CustomPassVolume passVol;              // the volume the pass is in
    Camera passCam;                        // the camera a pass of the scene was made for
    Camera inRender;                       // the camera whose volume stack is changed now (between its BeginCamera and EndCamera)
    readonly System.Collections.Generic.List<Held> held = new System.Collections.Generic.List<Held>();   // the cameras whose ray tracing is off
    string lastStatus, lastSkip;
    bool saidLayers;
    int lastNotes;
    readonly Saved saved = new Saved();

    static Camera[] s_cams = new Camera[8];
    Camera Target
    {
        get
        {
            if (targetCamera) return targetCamera;
            if (passCam) return passCam;
            var main = Camera.main;
            if (main) return main;
            if (s_cams.Length < Camera.allCamerasCount) s_cams = new Camera[Camera.allCamerasCount + 8];
            int n = Camera.GetAllCameras(s_cams);
            // the largest picture, of those on the screen first; of equal ones the one that is drawn first (the world, not an overlay)
            Camera picked = null;
            double most = 0;
            for (int i = 0; i < n; i++)
            {
                var c = s_cams[i];
                if (c.cameraType != CameraType.Game) continue;
                double size = (double)c.pixelWidth * c.pixelHeight * (c.targetTexture ? 1 : 1e6);
                if (!picked || size > most || (size == most && c.depth < picked.depth)) { picked = c; most = size; }
            }
            return picked;
        }
    }
    // true: in its last render the target camera was lit by RAVEN (HDRP's own indirect light was off)
    public bool Active { get; private set; }

    void OnEnable() => Run();

    void Run()
    {
        if (s_running && s_running != this)
        {
            if (logStatus) Debug.LogWarning($"Open RR: \"{name}\" waits: the OpenRRHdrpSetup on \"{s_running.name}\" is running (one at a time)", this);
            return;
        }
        s_running = this;
        OpenRRIndirectPass.s_anyDriven = true;
        Attach();
        RenderPipelineManager.beginContextRendering += BeginFrame;
        RenderPipelineManager.beginCameraRendering += BeginCamera;
        RenderPipelineManager.endCameraRendering += EndCamera;
        Apply();
    }

    // The pass: one the scene already has, else one of our own
    void Attach()
    {
        Pass = FindPass(out passVol);
        passCam = Pass != null ? Pass.targetCamera : null;
        if (Pass == null)
        {
            passGo = new GameObject("OpenRR_CustomPass") { hideFlags = HideFlags.DontSave };
            passVol = passGo.AddComponent<CustomPassVolume>();
            passVol.isGlobal = true;
            passVol.priority = 1e6f;                                 // before the other volumes of this injection point: what they draw gets HDRP's light
            passVol.injectionPoint = CustomPassInjectionPoint.AfterOpaqueAndSky;
            Pass = passVol.AddPassOfType<OpenRRIndirectPass>();
            Pass.name = "Open RR v1.1 Indirect";
        }
        Pass.RendersSinceDrawn = 0;
        Pass.driven = true;
        Follow(Target);
    }

    // The pass works for this camera from now on. Our own volume is bound to it, so neither its layer nor the camera's Volume Layer Mask
    // matters.
    void Follow(Camera cam)
    {
        if (!ReferenceEquals(Pass.targetCamera, cam)) Pass.targetCamera = cam;
        if (passGo && cam && passVol.targetCamera != cam) passVol.targetCamera = cam;
    }

    // While the pass is on, HDRP's own ray tracing is off on every camera that is rendered (also the Scene view and others without HDRP's
    // data: they all use its default object): one structure of HDRP's in the same frames as ours is enough to hang D3D12.
    void HoldRayTracing(System.Collections.Generic.List<Camera> cams)
    {
        if (!(openRR && Pass.enabled && (Pass.Status == "OK" || Pass.Status == "uninitialized"))) { ReleaseCameras(); return; }
        if (held.Count == 0) Pass.SyncGpu();                          // (HDRP's last frames may still use its structure)
        for (int i = held.Count - 1; i >= 0; i--) if (!held[i].hd) held.RemoveAt(i);
        foreach (var c in cams)
        {
            if (!c || c.cameraType == CameraType.Preview) continue;
            HDAdditionalCameraData hd = null;
            if (c.cameraType == CameraType.SceneView || !c.TryGetComponent(out hd)) hd = ComponentSingleton<HDAdditionalCameraData>.instance;
            Held h = null;
            for (int i = 0; i < held.Count && h == null; i++) if (ReferenceEquals(held[i].hd, hd)) h = held[i];
            if (h == null) held.Add(new Held(hd)); else h.Keep();
        }
    }

    void ReleaseCameras()
    {
        if (held.Count == 0) return;
        if (Pass != null) Pass.SyncGpu();                             // (HDRP may build its own structure now: ours must not be in use)
        foreach (var h in held) h.Release();
        held.Clear();
    }

    // The ray tracing frame settings of one camera, off; Release gives them back and leaves what the game has set on the camera meanwhile
    sealed class Held
    {
        const uint RT = (uint)FrameSettingsField.RayTracing, VFX = (uint)FrameSettingsField.RaytracingVFX;
        public readonly HDAdditionalCameraData hd;
        bool custom, rt, vfx, rtSet, vfxSet;
        FrameSettingsOverrideMask mask;

        public Held(HDAdditionalCameraData d) { hd = d; Take(); }

        void Take()
        {
            custom = hd.customRenderingSettings;
            mask = hd.renderingPathCustomFrameSettingsOverrideMask;
            rtSet = custom && mask.mask[RT]; vfxSet = custom && mask.mask[VFX];
            rt = hd.renderingPathCustomFrameSettings.IsEnabled(FrameSettingsField.RayTracing);
            vfx = hd.renderingPathCustomFrameSettings.IsEnabled(FrameSettingsField.RaytracingVFX);
            // (a camera keeps overrides it does not use while Custom Frame Settings is off: switching that on must not wake them)
            if (!custom) hd.renderingPathCustomFrameSettingsOverrideMask = default;
            hd.customRenderingSettings = true;
            Set(true, false, true, false);
        }

        void Set(bool rtMask, bool rtOn, bool vfxMask, bool vfxOn)
        {
            hd.renderingPathCustomFrameSettingsOverrideMask.mask[RT] = rtMask;
            hd.renderingPathCustomFrameSettingsOverrideMask.mask[VFX] = vfxMask;
            hd.renderingPathCustomFrameSettings.SetEnabled(FrameSettingsField.RayTracing, rtOn);
            hd.renderingPathCustomFrameSettings.SetEnabled(FrameSettingsField.RaytracingVFX, vfxOn);
        }

        // Every frame: the game may have written these settings (a graphics menu). What it wrote is what it gets back.
        public void Keep()
        {
            bool rtNow = hd.renderingPathCustomFrameSettings.IsEnabled(FrameSettingsField.RayTracing), vfxNow = hd.renderingPathCustomFrameSettings.IsEnabled(FrameSettingsField.RaytracingVFX);
            bool rtM = hd.renderingPathCustomFrameSettingsOverrideMask.mask[RT], vfxM = hd.renderingPathCustomFrameSettingsOverrideMask.mask[VFX];
            if (hd.customRenderingSettings && rtM && vfxM && !rtNow && !vfxNow) return;
            bool rtOurs = rtM && !rtNow, vfxOurs = vfxM && !vfxNow;
            Set(rtOurs ? rtSet : rtM, rtOurs ? rt : rtNow, vfxOurs ? vfxSet : vfxM, vfxOurs ? vfx : vfxNow);
            Take();
        }

        public void Release()
        {
            if (!hd) return;
            Set(rtSet, rt, vfxSet, vfx);
            if (custom || !hd.customRenderingSettings || !hd.renderingPathCustomFrameSettingsOverrideMask.mask.allFalse) return;
            hd.customRenderingSettings = false;
            hd.renderingPathCustomFrameSettingsOverrideMask = mask;
        }
    }

    void OnDisable()
    {
        if (s_running != this) return;
        s_running = null;
        OpenRRIndirectPass.s_anyDriven = false;
        RenderPipelineManager.beginContextRendering -= BeginFrame;
        RenderPipelineManager.beginCameraRendering -= BeginCamera;
        RenderPipelineManager.endCameraRendering -= EndCamera;
        saved.Restore();
        inRender = null;
        Active = false;
        ReleaseCameras();
        // the component off = HDRP's own indirect light alone, also where the scene has a pass of its own
        if (passGo) { passGo.SetActive(false); Kill(passGo); }   // (inactive: the pass ends now, not at the end of the frame)
        else if (Pass != null) { Pass.activeIndirect = false; Pass.holdLight = false; Pass.driven = false; Pass.targetCamera = passCam; }
        passGo = null; passVol = null; passCam = null; Pass = null;
    }

    static void Kill(Object o) { if (Application.isPlaying) Destroy(o); else DestroyImmediate(o); }

    public void SetOpenRR(bool on) { openRR = on; Apply(); }

    void Apply()
    {
        if (Pass == null) return;
        if (openRR && Pass.Stopped) { Pass.Restart(); Pass.RendersSinceDrawn = 0; }                  // once more from the start
        else if (openRR && !Pass.activeIndirect) { Pass.ResetHistory(); Pass.RendersSinceDrawn = 0; }   // the history is from before it was off
        Pass.activeIndirect = openRR;
    }

    // Before HDRP looks at any camera of this frame (its frame settings are read then)
    void BeginFrame(ScriptableRenderContext c, System.Collections.Generic.List<Camera> cams)
    {
        if (Pass == null || !passVol) return;
        try
        {
            if (Pass.activeIndirect != openRR) Apply();   // (the field was changed directly, e.g. in the Inspector)
            Follow(Target);
            HoldRayTracing(cams);
        }
        catch (System.Exception e) { Debug.LogException(e, this); }
    }

    // HDRP calls this for every camera after it has blended the camera's volumes and before it renders it. An exception here would cost
    // the whole frame (a black picture), so RAVEN is switched off instead and HDRP goes on alone.
    void BeginCamera(ScriptableRenderContext c, Camera cam)
    {
        if (Pass == null || !passVol) return;
        try
        {
            if (cam != Target) return;
#if UNITY_6000_3_OR_NEWER
            if (cam.isProcessingRenderRequest) return;                    // (a picture of its own, e.g. a screenshot: HDRP alone, as in the pass)
#endif
            saved.Restore();                                              // (after a rendering that did not end)
            inRender = cam;
            Begin(cam);
        }
        catch (System.Exception e) { Debug.LogException(e, this); saved.Restore(); Active = false; SetOpenRR(false); }
    }

    void Begin(Camera cam)
    {
        // ("uninitialized": the pass sets itself up in this render)
        bool lit = openRR && Pass.enabled && Pass.RendersSinceDrawn < 2 && (Pass.Status == "OK" || Pass.Status == "uninitialized");
        Pass.RendersSinceDrawn++;
        Pass.holdLight = !lit;
        Active = lit;
        if (!lit) { if (openRR) Pass.ResetHistory(); return; }   // (when it comes back, it starts without the old picture)
        var hc = HDCamera.GetOrCreate(cam);
        var stack = hc.volumeStack;
        var ilc = stack.GetComponent<IndirectLightingController>();
        bool layers = hc.frameSettings.IsEnabled(FrameSettingsField.LightLayers), all = ((int)ravenLayers & 0xffff) == 0xffff;   // (the Inspector writes -1 for "Everything")
        Pass.RestoreIndirectAfterPass(ilc.indirectDiffuseLightingMultiplier.value, ilc.reflectionLightingMultiplier.value,
                                      layers ? ilc.GetIndirectDiffuseLightingLayers() : uint.MaxValue, layers ? ilc.GetReflectionLightingLayers() : uint.MaxValue);
        if (!all && !layers && !saidLayers) { saidLayers = true; Debug.LogWarning("Open RR: ravenLayers leaves layers out, but Light Layers is off in the HDRP asset or the camera's frame settings: HDRP then does not look at layers", this); }
        saved.Set(ilc.indirectDiffuseLightingMultiplier, 0f);
        saved.Set(ilc.reflectionLightingMultiplier, 0f);
        saved.Set(ilc.indirectDiffuseLightingLayers, ravenLayers);
        saved.Set(ilc.reflectionLightingLayers, ravenLayers);
        saved.Set(stack.GetComponent<ScreenSpaceReflection>().enabled, false);
        saved.Set(stack.GetComponent<GlobalIllumination>().enable, false);
        var ao = stack.GetComponent<ScreenSpaceAmbientOcclusion>();
        if (skipSsao && all && ao.directLightingStrength.value <= 0f) saved.Set(ao.intensity, 0f);
    }

    void EndCamera(ScriptableRenderContext c, Camera cam) { if (ReferenceEquals(cam, inRender)) { saved.Restore(); Pass?.EndRestore(); inRender = null; } }

    // Values of the camera's volume stack, put back after its rendering: HDRP blends the stack again every frame only when a volume
    // is active, so a value left changed could stay. (The slots are kept between frames; the calls come in the same order every time.)
    sealed class Saved
    {
        abstract class Slot { public abstract void Undo(); }
        sealed class Slot<T> : Slot
        {
            public VolumeParameter<T> p; public T value; public bool state;
            public override void Undo() { p.value = value; p.overrideState = state; }
        }
        readonly System.Collections.Generic.List<Slot> slots = new System.Collections.Generic.List<Slot>();
        int n;

        public void Set<T>(VolumeParameter<T> p, T v)
        {
            if (n == slots.Count) slots.Add(new Slot<T>());
            if (!(slots[n] is Slot<T> s)) slots[n] = s = new Slot<T>();
            n++;
            s.p = p; s.value = p.value; s.state = p.overrideState;
            p.value = v;
        }

        public void Restore() { while (n > 0) slots[--n].Undo(); }
    }

    void Update()
    {
        if (s_running != this)
        {
            if (s_running) return;
            Run();                                                   // the one that ran has ended
        }
        if (!passVol) { passGo = null; Attach(); Apply(); }          // the pass was in a scene that is gone
        if (toggleWithF9 && F9Pressed()) SetOpenRR(!openRR);
        if (!logStatus || Pass == null) return;
        if (Pass.Status != lastStatus && Pass.Status != "uninitialized")
        {
            lastStatus = Pass.Status;
            if (Pass.Status == "OK") Debug.Log("Open RR: OK. RAVEN RR " + OpenRRIndirectPass.Release + ". " + Pass.SceneSummary + " | " + Pass.PluginInfo);
            else Debug.LogWarning("Open RR: " + Pass.Status + " - HDRP's own indirect light is used instead");
        }
        if (Pass.NoteKinds != lastNotes) { lastNotes = Pass.NoteKinds; if (Pass.Notes.Length > 0) Debug.LogWarning("Open RR: " + Pass.Notes); }
        bool up = Pass.Status == "OK" || Pass.Status == "uninitialized";
        string skip = openRR && up && Pass.RendersSinceDrawn >= 3 ? (Pass.SkipReason.Length > 0 ? Pass.SkipReason :
            "the custom pass does not run (is its CustomPassVolume active and its layer in the camera's Volume Layer Mask, and Custom Pass on in the HDRP asset and the camera's frame settings?)") : "";
        if (skip != lastSkip) { lastSkip = skip; if (skip.Length > 0) Debug.LogWarning("Open RR: not drawn: " + skip + " - HDRP's own indirect light is used instead"); }
    }

    static bool F9Pressed()
    {
#if ENABLE_INPUT_SYSTEM
        var kb = UnityEngine.InputSystem.Keyboard.current;
        return kb != null && kb.f9Key.wasPressedThisFrame;
#elif ENABLE_LEGACY_INPUT_MANAGER
        return Input.GetKeyDown(KeyCode.F9);
#else
        return false;
#endif
    }

    // The one that runs already, else the first. (Resources.FindObjectsOfTypeAll: also objects with HideFlags.DontSave)
    static OpenRRIndirectPass FindPass(out CustomPassVolume vol)
    {
        vol = null;
        OpenRRIndirectPass found = null;
        foreach (var v in Resources.FindObjectsOfTypeAll<CustomPassVolume>())
            if (v && v.isActiveAndEnabled && v.gameObject.scene.IsValid())
                foreach (var p in v.customPasses)
                    if (p is OpenRRIndirectPass op && (found == null || ReferenceEquals(op, OpenRRIndirectPass.Owner))) { vol = v; found = op; }
        return found;
    }
}
