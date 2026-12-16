// Phase 7 (own 1 spp path tracer for the NN input): shared between the ray generation shader (NRTrace.raytrace) and
// the proxy material's hit shaders (NRTraceProxy.shader).
#ifndef NRTRACE_COMMON_INCLUDED
#define NRTRACE_COMMON_INCLUDED

#define NR_PI 3.14159265359

#define NR_RAY_SHADOW 1u            // payload.flags: this is a shadow (visibility) ray

#define NR_MAT_MASKMAP     1u       // proxy material flags (_Flags)
#define NR_MAT_CUTOUT      2u
#define NR_MAT_TRANSPARENT 4u
#define NR_MAT_REFRACTION  8u

#define NR_MASK_VISIBLE 1u          // instance masks
#define NR_MASK_SHADOW  2u

struct NRPayload
{
    float3 albedo;     float roughness;   // diffuse colour (base x (1 - metallic)), perceptual roughness
    float3 f0;         float hitT;        // specular colour at normal incidence; hit distance, < 0 = miss
    float3 normal;     uint flags;        // shading normal (world, facing the ray)
    float3 geomNormal; uint seed;         // geometric normal (world, facing the ray)
    float3 emission;   float pad0;        // emitted radiance (physical units); pad0 = material AO (mask map)
    float3 transmit;   uint layers;       // shadow rays: transmittance through transparent surfaces; layers = rendering layer mask of the hit (light layers)
};

struct NRAttributes
{
    float2 barycentrics;
};

uint NRHash(uint x)
{
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
    return x;
}

float NRRand(inout uint s)
{
    s = s * 747796405u + 2891336453u;
    uint w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    w = (w >> 22u) ^ w;
    return (w >> 8) * (1.0 / 16777216.0);
}

float NRLum(float3 c) { return dot(c, float3(0.2126, 0.7152, 0.0722)); }

#endif
