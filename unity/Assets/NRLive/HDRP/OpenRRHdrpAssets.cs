// Open RR v1.1 HDRP integration (2026-12-11, Claude): everything the pass needs at run time, in one asset
// (Assets/NRLive/HDRP/Resources/OpenRRHdrpAssets.asset, made by Editor/OpenRRHdrpPackager.cs), so a player build and another
// project find the shaders without Shader.Find or AssetDatabase. The network's weights and the executor's DXIL are files
// read by the native plugin; by default they come from StreamingAssets/OpenRR/{weights,dxil} (copied there by the packager).
using System.IO;
using UnityEngine;
using UnityEngine.Rendering;

public class OpenRRHdrpAssets : ScriptableObject
{
    public ComputeShader compute;        // OpenRRHdrp.compute (G-buffer decode, Pack, Stab v3, PrepIndirect)
    public Shader composite;             // Hidden/OpenRR/HDRPComposite
    public Shader objectMotion;          // Hidden/OpenRR/ObjectMotion (moving objects' motion vectors)
    public RayTracingShader trace;       // Assets/NRTrace/NRTrace.raytrace: the 1 spp tracer (the network's input)
    public RayTracingShader traceExt;    // Assets/NRTrace/NRTraceExt.raytrace: the same + HDRP rectangle lights (used when the scene has one)
    public Shader proxy;                 // Hidden/NR/TraceProxy (the tracer's hit shaders)

    public const string ResourceName = "OpenRRHdrpAssets";
    public static string StreamingDir => Path.Combine(Application.streamingAssetsPath, "OpenRR");
    public static string DefaultWeightsDir => Path.Combine(StreamingDir, "weights");
    public static string DefaultDxilDir => Path.Combine(StreamingDir, "dxil");

    public static OpenRRHdrpAssets Load() => Resources.Load<OpenRRHdrpAssets>(ResourceName);

    // An override (a pass field) wins when it is set; otherwise StreamingAssets. Returns null and a reason when the files are missing.
    public static string ResolveWeights(string overrideDir, out string why)
    {
        string d = string.IsNullOrEmpty(overrideDir) ? DefaultWeightsDir : overrideDir;
        why = File.Exists(Path.Combine(d, "weights.txt")) && File.Exists(Path.Combine(d, "weights_fp32.bin"))
            ? null : "weights missing: " + d + " needs weights.txt and weights_fp32.bin";
        return why == null ? d.Replace('\\', '/') : null;
    }

    public static string ResolveDxil(string overrideDir, out string why)
    {
        string d = string.IsNullOrEmpty(overrideDir) ? DefaultDxilDir : overrideDir;
        why = File.Exists(Path.Combine(d, "nn_manifest_f16.txt")) && File.Exists(Path.Combine(d, "p0_final_prod.dxil"))
            ? null : "executor shaders missing: " + d + " needs nn_*.dxil, nn_manifest_*.txt and *_prod.dxil";
        return why == null ? d.Replace('\\', '/') : null;
    }
}
