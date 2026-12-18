// RAVEN RR release (2026-12-18): the D3D12 start-up self-test of 2-byte structured buffers bound as root UAVs.
// The prod variant's fp16 buffers (RWStructuredBuffer<half>) are root UAVs; a driver that handled 2-byte root UAVs wrongly
// would give wrong results with no error, so this is checked rather than trusted. The host runs these
// three entries once on its own queue with the same binding (root UAVs u0, u1) and falls back to x32 if any value is off.
// N = 65536 halves in h (128 KB), 2 N floats in f. Every value is exact in fp16, so the host compares bit for bit.
//   st16_write (N / 4 threads): 4 consecutive halves per thread (as the state's channels), the values V(i)
//   st16_rmw   (N threads):     h[i] = h[i] * 0.5 + h[i ^ 1] * 0.25  (a read of the neighbour, then a write: as P2 / P3)
//   st16_read  (N threads):     f[i] = float(h[i]) (after rmw), f[N + i] = float(h[(i * 7919) % N]) (scattered reads)
#define N 65536u
[[vk::binding(0, 0)]] RWStructuredBuffer<half> h : register(u0);
[[vk::binding(1, 0)]] RWStructuredBuffer<float> f : register(u1);

float V(uint i) { return float((i * 37u) & 1023u) * 0.125 - 50.0; }   // -50 .. 77.875 in steps of 1/8: exact in fp16

[shader("compute")]
[numthreads(64, 1, 1)]
void st16_write(uint3 id : SV_DispatchThreadID) {
    const uint b = id.x * 4u;
    if (b >= N) return;
    h[b] = half(V(b)); h[b + 1u] = half(V(b + 1u)); h[b + 2u] = half(V(b + 2u)); h[b + 3u] = half(V(b + 3u));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void st16_rmw(uint3 id : SV_DispatchThreadID) {
    const uint i = id.x;   // dispatched as exactly N / 64 groups: no early return before the barrier
    // the pair (i, i ^ 1) is read by both of its threads before either writes: a group of 64 holds whole pairs, and the
    // barrier makes every read of the group come first
    const float a = float(h[i]), b = float(h[i ^ 1u]);
    AllMemoryBarrierWithGroupSync();
    h[i] = half(a * 0.5 + b * 0.25);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void st16_read(uint3 id : SV_DispatchThreadID) {
    const uint i = id.x;
    if (i >= N) return;
    f[i] = float(h[i]);
    f[N + i] = float(h[(i * 7919u) % N]);
}
