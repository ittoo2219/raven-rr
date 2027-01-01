// RAVEN RR (2027-01-01, 0.1.1): the release these sources belong to and the model it ships. The only place with these names:
// the runners' text and JSON, the plugin's log and NRRR_GetInfo and, through the runners, the check kit's results take them
// from here. A new release changes RAVEN_RR_RELEASE; a new model RAVEN_RR_MODEL and its hash.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>

#define RAVEN_RR_RELEASE "0.1.1"
#define RAVEN_RR_MODEL "v1.1"   // v1.0, v1.1, ..: generations of the trained network, not releases

// FNV-1a (64 bits) of that model's weights_fp32.bin (2,757,696 bytes), the weight file every loader reads. It tells which
// weights a result was made with (a mixed-up or damaged file shows as "unknown weights"); it is no protection
constexpr uint64_t RAVEN_RR_MODEL_FNV = 0xe02c6f02f00f968dull;

inline uint64_t Fnv1a64(const void* data, size_t n) {   // about 3 ms for the weights
    const unsigned char* p = static_cast<const unsigned char*>(data);
    uint64_t h = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < n; i++) h = (h ^ p[i]) * 0x100000001b3ull;
    return h;
}
inline std::string HashHex(uint64_t h) { char s[24]; std::snprintf(s, sizeof s, "0x%016llx", (unsigned long long)h); return s; }
inline const char* ModelOf(uint64_t fnv) { return fnv == RAVEN_RR_MODEL_FNV ? RAVEN_RR_MODEL : "unknown weights"; }
// one line for the logs; unknown weights are a warning, not an error (a model of one's own runs as well)
inline std::string WeightsLine(uint64_t fnv) {
    const std::string h = "weights_fp32.bin FNV-1a " + HashHex(fnv);
    return fnv == RAVEN_RR_MODEL_FNV ? std::string("weights: model " RAVEN_RR_MODEL " (") + h + ")"
                                     : "WARNING: unknown weights (" + h + "; model " RAVEN_RR_MODEL " has " + HashHex(RAVEN_RR_MODEL_FNV) + ")";
}
