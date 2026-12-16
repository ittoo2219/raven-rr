// Open RR v1.1 HDRP integration (2026-12-11, Claude): one component that puts Open RR into a game scene.
// Add it to any GameObject of the scene (a D3D12 HDRP project with the files of the OpenRR package). At Play:
//  1. If no CustomPassVolume has an OpenRRIndirectPass, makes a global one (After Opaque And Sky) with it. The pass replaces
//     HDRP's indirect light (GI and reflections) with 1 spp path tracing + Open RR v1.1 + Stab v3 and follows the scene
//     (moving / spawned / hidden objects, changed lights: OpenRRIndirectPass "Scene tracking").
//  2. A global Volume of high priority that zeroes HDRP's own indirect diffuse, reflections, SSR and SSGI while Open RR is on
//     (else the indirect light is counted twice).
//  3. Turns HDRP's own ray tracing off on the target camera (its acceleration structure build next to Open RR's hung D3D12,
//     error 923 / 887a0006, 2026-12-11).
// openRR = false, SetOpenRR(false) or the toggle key gives HDRP's own indirect light back (A/B in the field test).
// Logs the pass's status once after start (and when it changes), so a missing file or a wrong graphics API shows in the console.
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.Rendering.HighDefinition;

[DisallowMultipleComponent]
public sealed class OpenRRHdrpSetup : MonoBehaviour
{
    public bool openRR = true;
    public Camera targetCamera;            // null: Camera.main
    public bool toggleWithF9 = true;       // F9 switches Open RR / HDRP's own indirect light
    public bool logStatus = true;

    public OpenRRIndirectPass Pass { get; private set; }
    GameObject passGo, suppressGo;
    VolumeProfile suppressProfile;
    HDAdditionalCameraData camHd;
    bool savedCustom, savedRtMask, savedRtOn, savedVfxMask, savedVfxOn;
    string lastStatus;

    void OnEnable()
    {
        Pass = FindPass();
        if (Pass == null)
        {
            passGo = new GameObject("OpenRR_CustomPass") { hideFlags = HideFlags.DontSave };
            var vol = passGo.AddComponent<CustomPassVolume>();
            vol.isGlobal = true;
            vol.injectionPoint = CustomPassInjectionPoint.AfterOpaqueAndSky;
            Pass = vol.AddPassOfType<OpenRRIndirectPass>();
            Pass.name = "Open RR v1.1 Indirect";
        }
        Pass.targetCamera = targetCamera;

        suppressGo = new GameObject("OpenRR_SuppressHdrpIndirect") { hideFlags = HideFlags.DontSave };
        var sv = suppressGo.AddComponent<Volume>();
        sv.isGlobal = true;
        sv.priority = 10000f;
        suppressProfile = ScriptableObject.CreateInstance<VolumeProfile>();
        suppressProfile.hideFlags = HideFlags.DontSave;
        var ilc = suppressProfile.Add<IndirectLightingController>(true);
        ilc.indirectDiffuseLightingMultiplier.Override(0f);
        ilc.reflectionLightingMultiplier.Override(0f);
        ilc.reflectionProbeIntensityMultiplier.Override(0f);
        suppressProfile.Add<ScreenSpaceReflection>(true).enabled.Override(false);
        suppressProfile.Add<GlobalIllumination>(true).enable.Override(false);
        sv.sharedProfile = suppressProfile;

        var cam = targetCamera ? targetCamera : Camera.main;
        camHd = cam ? cam.GetComponent<HDAdditionalCameraData>() : null;
        if (camHd)
        {
            var mask = camHd.renderingPathCustomFrameSettingsOverrideMask;
            savedCustom = camHd.customRenderingSettings;
            savedRtMask = mask.mask[(uint)FrameSettingsField.RayTracing];
            savedRtOn = camHd.renderingPathCustomFrameSettings.IsEnabled(FrameSettingsField.RayTracing);
            savedVfxMask = mask.mask[(uint)FrameSettingsField.RaytracingVFX];
            savedVfxOn = camHd.renderingPathCustomFrameSettings.IsEnabled(FrameSettingsField.RaytracingVFX);
            camHd.customRenderingSettings = true;
            camHd.renderingPathCustomFrameSettingsOverrideMask.mask[(uint)FrameSettingsField.RayTracing] = true;
            camHd.renderingPathCustomFrameSettings.SetEnabled(FrameSettingsField.RayTracing, false);
            camHd.renderingPathCustomFrameSettingsOverrideMask.mask[(uint)FrameSettingsField.RaytracingVFX] = true;
            camHd.renderingPathCustomFrameSettings.SetEnabled(FrameSettingsField.RaytracingVFX, false);
        }
        Apply();
    }

    void OnDisable()
    {
        if (camHd)
        {
            camHd.customRenderingSettings = savedCustom;
            camHd.renderingPathCustomFrameSettingsOverrideMask.mask[(uint)FrameSettingsField.RayTracing] = savedRtMask;
            camHd.renderingPathCustomFrameSettings.SetEnabled(FrameSettingsField.RayTracing, savedRtOn);
            camHd.renderingPathCustomFrameSettingsOverrideMask.mask[(uint)FrameSettingsField.RaytracingVFX] = savedVfxMask;
            camHd.renderingPathCustomFrameSettings.SetEnabled(FrameSettingsField.RaytracingVFX, savedVfxOn);
        }
        if (suppressGo) Kill(suppressGo);
        if (suppressProfile)
        {
            foreach (var c in suppressProfile.components) if (c) Kill(c);
            Kill(suppressProfile);
        }
        if (passGo) Kill(passGo);
        passGo = null; suppressGo = null; suppressProfile = null; Pass = null;
    }

    static void Kill(Object o) { if (Application.isPlaying) Destroy(o); else DestroyImmediate(o); }

    public void SetOpenRR(bool on) { openRR = on; Apply(); }

    void Apply()
    {
        if (suppressGo) suppressGo.GetComponent<Volume>().weight = openRR ? 1f : 0f;
        if (Pass != null) Pass.activeIndirect = openRR;
    }

    void Update()
    {
        if (toggleWithF9 && F9Pressed()) SetOpenRR(!openRR);
        if (logStatus && Pass != null && Pass.Status != lastStatus && Pass.Status != "uninitialized")
        {
            lastStatus = Pass.Status;
            if (Pass.Status == "OK") Debug.Log("Open RR: OK. " + Pass.SceneSummary);
            else Debug.LogWarning("Open RR: " + Pass.Status);
        }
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

    static OpenRRIndirectPass FindPass()
    {
        foreach (var v in FindObjectsByType<CustomPassVolume>(FindObjectsSortMode.None))
            foreach (var p in v.customPasses)
                if (p is OpenRRIndirectPass op) return op;
        return null;
    }
}
