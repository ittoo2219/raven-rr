// NRTraceExt.hlsl (2026-12-16, Claude): what NRTraceExt.raytrace adds to the tracer (docs/P05_TRACER_PLAN.md, A).
// NRTrace.raytrace / NRTraceCommon.hlsl are frozen (the Unity 4096spp bench was made with them); nothing here changes them.
#ifndef NR_TRACE_EXT_HLSL
#define NR_TRACE_EXT_HLSL

// NaN / Inf by the bits (docs/OPENRR_FAULT_SPOT179.md 4-5: isnan can be optimised away)
bool NRBad(float x) { return (asuint(x) & 0x7fffffffu) >= 0x7f800000u; }
bool NRBad3(float3 v) { return NRBad(v.x) || NRBad(v.y) || NRBad(v.z); }
// a ray direction that TraceRay may take: finite, not zero
bool NRGoodDir(float3 d) { return !NRBad3(d) && dot(d, d) > 1e-12; }

// HDRP rectangle lights: the window of HDRP's raster direct light (PillowWindowing + SmoothDistanceWindowing in
// CommonLighting.hlsl): one factor per shaded point, from the squared distance to the closest point of the rectangle.
// lc = light centre - shaded point. With range attenuation: (saturate(1 - (d2 / r^2)^2))^2; without: 1 inside the range, 0 outside
// (HDRP's huge scale / bias, LightLoop's "solve f(x) = b - (a x)^2").
float NRRectWindow(float3 lc, float3 rx, float3 uy, float hw, float hh, float range, bool rangeAtten)
{
    float x = dot(lc, rx), y = dot(lc, uy);
    float dx = max(0.0, abs(x) - hw), dy = max(0.0, abs(y) - hh);
    float z2 = max(0.0, dot(lc, lc) - x * x - y * y);
    float d2 = z2 + dx * dx + dy * dy;
    float r2 = range * range;
    if (!rangeAtten) return d2 < r2 ? 1.0 : 0.0;
    float f = d2 / r2;
    float w = saturate(1.0 - f * f);
    return w * w;
}

// A point on the rectangle (corner s, edges ex, ey of lengths exl, eyl) seen from o, uniform in solid angle
// (Urena, Fajardo, King 2013, "An Area-Preserving Parametrization for Spherical Rectangles"). S = the solid angle (1 / pdf).
// False when the rectangle is too small or too flat seen from o (the caller samples by area then).
bool NRSphRect(float3 o, float3 s, float3 ex, float3 ey, float exl, float eyl, float u, float v, out float3 p, out float S)
{
    p = 0; S = 0;
    float3 X = ex / exl, Y = ey / eyl, Z = cross(X, Y);
    float3 d = s - o;
    float z0 = dot(d, Z);
    if (z0 > 0) { Z = -Z; z0 = -z0; }
    float x0 = dot(d, X), y0 = dot(d, Y), x1 = x0 + exl, y1 = y0 + eyl;
    float3 v00 = float3(x0, y0, z0), v01 = float3(x0, y1, z0), v10 = float3(x1, y0, z0), v11 = float3(x1, y1, z0);
    float3 c0 = cross(v00, v10), c1 = cross(v10, v11), c2 = cross(v11, v01), c3 = cross(v01, v00);
    if (!(dot(c0, c0) > 1e-20) || !(dot(c1, c1) > 1e-20) || !(dot(c2, c2) > 1e-20) || !(dot(c3, c3) > 1e-20)) return false;
    float3 n0 = normalize(c0), n1 = normalize(c1), n2 = normalize(c2), n3 = normalize(c3);
    float g0 = acos(clamp(-dot(n0, n1), -1.0, 1.0)), g1 = acos(clamp(-dot(n1, n2), -1.0, 1.0));
    float g2 = acos(clamp(-dot(n2, n3), -1.0, 1.0)), g3 = acos(clamp(-dot(n3, n0), -1.0, 1.0));
    float b0 = n0.z, b1 = n2.z, k = 2.0 * NR_PI - g2 - g3;
    S = g0 + g1 - k;
    if (!(S > 1e-3)) return false;               // float cancellation grows below this; area sampling is fine there
    float au = u * S + k;
    float sa = sin(au);
    if (!(abs(sa) > 1e-7)) return false;
    float fu = (cos(au) * b0 - b1) / sa;
    float cu = (fu > 0 ? 1.0 : -1.0) * rsqrt(fu * fu + b0 * b0);
    cu = clamp(cu, -1.0, 1.0);
    float xu = -(cu * z0) / max(sqrt(max(0.0, 1.0 - cu * cu)), 1e-7);
    xu = clamp(xu, x0, x1);
    float dd = sqrt(xu * xu + z0 * z0);
    float h0 = y0 / sqrt(dd * dd + y0 * y0), h1 = y1 / sqrt(dd * dd + y1 * y1);
    float hv = h0 + v * (h1 - h0), hv2 = hv * hv;
    float yv = hv2 < 1.0 - 1e-6 ? hv * dd / sqrt(1.0 - hv2) : y1;
    p = o + xu * X + yv * Y + z0 * Z;
    return !NRBad3(p) && !NRBad(S);
}

// One point y on an HDRP rectangle light (centre c, unit right rx / up uy / forward fwd, half sizes hw, hh) for the shaded
// point x, which must be in front of the light. g = the factor that turns the light's luminance into the estimate of its
// irradiance-weighted radiance: S (solid angle) or area x cos(light) / d^2 (area sampling, for far or grazing views).
bool NRSampleRect(float3 x, float3 c, float3 rx, float3 uy, float3 fwd, float hw, float hh, float u1, float u2,
                  out float3 y, out float g)
{
    y = 0; g = 0;
    float3 lc = c - x;
    float diag2 = 4.0 * (hw * hw + hh * hh);
    // nearer than 1.5 diagonals: solid angle (1/d^2 varies across the light). 2026-12-16: was 4 diagonals; the station's 3.4 m
    // strips then took the spherical-rectangle math for nearly every light-selection candidate (~60 % of the rectangles' extra trace
    // time); 1.5 saved ~0.25 ms there with the same 1spp noise (the development log, not published, rect lights check 5)
    if (dot(lc, lc) < 2.25 * diag2)
    {
        float S;
        if (NRSphRect(x, c - hw * rx - hh * uy, 2.0 * hw * rx, 2.0 * hh * uy, 2.0 * hw, 2.0 * hh, u1, u2, y, S))
        {
            g = S;
            return true;
        }
    }
    y = c + (2.0 * u1 - 1.0) * hw * rx + (2.0 * u2 - 1.0) * hh * uy;
    float3 d = y - x;
    float d2 = dot(d, d);
    if (!(d2 > 1e-6)) return false;
    float cosL = dot(-d, fwd) * rsqrt(d2);
    if (!(cosL > 0)) return false;
    g = 4.0 * hw * hh * cosL / d2;
    return !NRBad(g);
}

#endif
