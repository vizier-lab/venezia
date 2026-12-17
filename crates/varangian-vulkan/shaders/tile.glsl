// Both matrix x matrix shaders work on tiles of ROWS x TOKENS results. They
// unpack DEPTH columns at a time to shared memory, so that each weight is
// unpacked once for many tokens.
// The including file chooses the three sizes.

layout(local_size_x = 256) in;

layout(push_constant) uniform Push {
    Weights w;
    Floats x;
    Floats y;
    uint cols; // a multiple of DEPTH
    uint rows;
    uint tokens;
};

// Both are padded with zeros at the edges.
#ifdef SPLIT
#include "split.glsl"
shared f16vec4 a[ROWS * DEPTH / 4];
shared f16vec4 b[TOKENS * DEPTH / 4];
shared f16vec4 a_rest[ROWS * DEPTH / 4];
shared f16vec4 b_rest[TOKENS * DEPTH / 4];
#define KEEP(to, at, value)                            \
    {                                                  \
        vec4 full = value;                             \
        vec4 near = rounded(full);                     \
        to[at] = f16vec4(near);                        \
        to##_rest[at] = f16vec4((full - near) * REST); \
    }
#else
shared vec4 a[ROWS * DEPTH / 4];
shared vec4 b[TOKENS * DEPTH / 4];
#define KEEP(to, at, value) to[at] = value;
#endif

void load(uint first_row, uint first_token, uint first_col) {
    // One part of 32 weights each, for the first threads, and then the inputs
    // for all of them.
    uint id = gl_LocalInvocationIndex;
    if (id < ROWS * DEPTH / 32) {
        uint row = id / (DEPTH / 32);
        uint part = id % (DEPTH / 32);
        uint to = row * DEPTH / 4 + part * 8;
        if (first_row + row < rows) {
            Part p = part_at(w, (first_row + row) * (cols / 32) + first_col / 32 + part);
            [[unroll]] for (uint i = 0; i < 8; i++) {
                KEEP(a, to + i, weights_at(p, i))
            }
        } else {
            [[unroll]] for (uint i = 0; i < 8; i++) {
                KEEP(a, to + i, vec4(0))
            }
        }
    }
    for (uint n = id; n < TOKENS * DEPTH / 4; n += 256) {
        uint token = first_token + n / (DEPTH / 4);
        vec4 v = vec4(0);
        if (token < tokens) {
            // `cols` is a multiple of 4.
            v = Floats4(uint64_t(x)).v[(token * cols + first_col) / 4 + n % (DEPTH / 4)];
        }
        KEEP(b, n, v)
    }
}
