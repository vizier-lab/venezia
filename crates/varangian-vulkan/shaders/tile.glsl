// Both matrix x matrix shaders work on tiles of ROWS x TOKENS results. They
// unpack DEPTH columns at a time to shared memory, so that each weight is
// unpacked once for many tokens.
#define ROWS 64
#define TOKENS 64
#define DEPTH 64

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
// Matrix hardware takes 16-bit numbers, which is not exact enough: at a few
// positions, models magnify the rounding a hundred times. So each number is
// split into its 16-bit value and the rest. The rest is stored larger, to keep
// it away from the smallest 16-bit numbers.
#define REST 4096.0
shared f16vec4 a[ROWS * DEPTH / 4];
shared f16vec4 b[TOKENS * DEPTH / 4];
shared f16vec4 a_rest[ROWS * DEPTH / 4];
shared f16vec4 b_rest[TOKENS * DEPTH / 4];
// Rounds to the 11 binary digits of a 16-bit number. This works on the bits,
// because some drivers take a conversion to 16 bits and back for nothing.
vec4 rounded(vec4 v) {
    return uintBitsToFloat((floatBitsToUint(v) + 0x1000) & 0xffffe000);
}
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
    // 128 parts of weights for the first half of the threads, and 4,096
    // inputs for all of them.
    uint id = gl_LocalInvocationIndex;
    if (id < ROWS * DEPTH / 32) {
        uint row = id / (DEPTH / 32);
        uint part = id % (DEPTH / 32);
        uint to = row * DEPTH / 4 + part * 8;
        if (first_row + row < rows) {
            Part p = part_at(w, (first_row + row) * (cols / 32) + first_col / 32 + part);
            [[unroll]] for (uint i = 0; i < 8; i++) {
                KEEP(a, to + i, weights_at(w, p, i))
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
            uint at = token * cols + first_col + n % (DEPTH / 4) * 4;
            v = vec4(x.v[at], x.v[at + 1], x.v[at + 2], x.v[at + 3]);
        }
        KEEP(b, n, v)
    }
}
