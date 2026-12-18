// Both matrix x matrix shaders work on tiles of ROWS x TOKENS results. They
// unpack DEPTH columns at a time to shared memory, so that each weight is
// unpacked once for many tokens.
// The including file chooses the three sizes, and may choose PITCH, the
// distance between rows in shared memory in fours of numbers. A pitch that is
// no multiple of 32 banks spreads the reads of matrix hardware over more banks.
#ifndef PITCH
#define PITCH (DEPTH / 4)
#endif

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
shared f16vec4 a[ROWS * PITCH];
shared f16vec4 b[TOKENS * PITCH];
shared f16vec4 a_rest[ROWS * PITCH];
shared f16vec4 b_rest[TOKENS * PITCH];
#define KEEP(to, at, value)                            \
    {                                                  \
        vec4 full = value;                             \
        vec4 near = rounded(full);                     \
        to[at] = f16vec4(near);                        \
        to##_rest[at] = f16vec4((full - near) * REST); \
    }
#elif defined(HALF)
shared f16vec4 a[ROWS * PITCH];
shared f16vec4 b[TOKENS * PITCH];
#define KEEP(to, at, value) to[at] = f16vec4(value);
#else
shared vec4 a[ROWS * PITCH];
shared vec4 b[TOKENS * PITCH];
#define KEEP(to, at, value) to[at] = value;
#endif

// Threads that share a part of 32 weights, each unpacking an equal share.
#define SHARE (256 / (ROWS * DEPTH / 32))

void load(uint first_row, uint first_token, uint first_col) {
    uint id = gl_LocalInvocationIndex;
    uint row = id / SHARE / (DEPTH / 32);
    uint part = id / SHARE % (DEPTH / 32);
    uint to = row * PITCH + part * 8;
    // Rows past the end read the last row and keep zeros, which keeps the
    // loads out of a branch.
    bool inside = first_row + row < rows;
    Part p = part_at(w, min(first_row + row, rows - 1) * (cols / 32) + first_col / 32 + part);
    [[unroll]] for (uint j = 0; j < 8 / SHARE; j++) {
        uint i = id % SHARE * (8 / SHARE) + j;
        KEEP(a, to + i, inside ? weights_at(p, i) : vec4(0))
    }
    for (uint n = id; n < TOKENS * DEPTH / 4; n += 256) {
        uint token = first_token + n / (DEPTH / 4);
        vec4 v = vec4(0);
        if (token < tokens) {
            // `cols` is a multiple of 4.
            v = Floats4(uint64_t(x)).v[(token * cols + first_col) / 4 + n % (DEPTH / 4)];
        }
        KEEP(b, n / (DEPTH / 4) * PITCH + n % (DEPTH / 4), v)
    }
}
