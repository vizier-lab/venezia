// Unpacking stored weights. The block layouts are those of ggml, part of
// llama.cpp (MIT, Copyright (c) 2023-2026 The ggml authors).
//
// A part is 32 weights that follow each other. `part_at` reads its scales, and
// `weights_at(p, i)` gives its weights 4 * i to 4 * i + 3, for i below 8.
//
// The including file defines one of Q4K, Q5K, Q6K or Q8_0.

struct Part {
    uint low;   // where the low bits start, in 32-bit words or bytes
    uint high;  // where the high bits start
    uint index; // position in the block
    vec2 scale; // for the first and second half of the part
    float offset;
};

#if defined(Q4K) || defined(Q5K)
#define PARTS_PER_BLOCK 8
#if defined(Q4K)
#define BLOCK_WORDS 36
#define LOW_WORD 4
#else
#define BLOCK_WORDS 44
#define LOW_WORD 12
#endif

Part part_at(Words w, uint number) {
    uint index = number % 8;
    uint base = number / 8 * BLOCK_WORDS;
    vec2 d = unpackHalf2x16(w.v[base]);
    // Scales and offsets have 6 bits. The last four of each keep their low
    // bits in the third word, and their high bits on top of the first four.
    uint shift = index % 4 * 8;
    uint s = w.v[base + 1] >> shift;
    uint m = w.v[base + 2] >> shift;
    if (index >= 4) {
        uint l = w.v[base + 3] >> shift;
        s = (l & 0xf) | ((s >> 2) & 0x30);
        m = ((l >> 4) & 0xf) | ((m >> 2) & 0x30);
    } else {
        s &= 0x3f;
        m &= 0x3f;
    }
    Part p;
    p.low = base + LOW_WORD + index / 2 * 8;
    p.high = base + 4;
    p.index = index;
    p.scale = vec2(d.x * float(s));
    p.offset = -d.y * float(m);
    return p;
}

vec4 weights_at(Words w, Part p, uint i) {
    uvec4 q = (uvec4(w.v[p.low + i]) >> (uvec4(0, 8, 16, 24) + p.index % 2 * 4)) & 0xf;
#if defined(Q5K)
    q |= ((uvec4(w.v[p.high + i]) >> (uvec4(0, 8, 16, 24) + p.index)) & 1) << 4;
#endif
    return vec4(q) * p.scale.x + p.offset;
}

#elif defined(Q6K)
#define PARTS_PER_BLOCK 8
#define BLOCK_BYTES 210

// Blocks start at even bytes only.
uint word_at(Shorts w, uint byte) {
    return uint(w.v[byte / 2]) | (uint(w.v[byte / 2 + 1]) << 16);
}

Part part_at(Shorts w, uint number) {
    uint index = number % 8;
    uint base = number / 8 * BLOCK_BYTES;
    uint s = uint(w.v[(base + 192) / 2 + index]);
    float d = unpackHalf2x16(uint(w.v[(base + 208) / 2])).x;
    Part p;
    p.low = base + index / 4 * 64 + index % 2 * 32;
    p.high = base + 128 + index / 4 * 32;
    p.index = index % 4;
    p.scale = d * vec2(bitfieldExtract(int(s), 0, 8), bitfieldExtract(int(s), 8, 8));
    p.offset = 0;
    return p;
}

vec4 weights_at(Shorts w, Part p, uint i) {
    uvec4 bytes = uvec4(0, 8, 16, 24);
    uvec4 low = (uvec4(word_at(w, p.low + 4 * i)) >> (bytes + p.index / 2 * 4)) & 0xf;
    uvec4 high = (uvec4(word_at(w, p.high + 4 * i)) >> (bytes + p.index * 2)) & 3;
    return (vec4(low | (high << 4)) - 32) * (i < 4 ? p.scale.x : p.scale.y);
}

#elif defined(Q8_0)
#define PARTS_PER_BLOCK 1
#define BLOCK_SHORTS 17

Part part_at(Shorts w, uint number) {
    Part p;
    p.low = number * BLOCK_SHORTS + 1;
    p.high = 0;
    p.index = 0;
    p.scale = vec2(unpackHalf2x16(uint(w.v[number * BLOCK_SHORTS])).x);
    p.offset = 0;
    return p;
}

vec4 weights_at(Shorts w, Part p, uint i) {
    int a = int(uint(w.v[p.low + 2 * i]));
    int b = int(uint(w.v[p.low + 2 * i + 1]));
    return p.scale.x * vec4(bitfieldExtract(a, 0, 8), bitfieldExtract(a, 8, 8),
                            bitfieldExtract(b, 0, 8), bitfieldExtract(b, 8, 8));
}
#endif

#if defined(Q4K) || defined(Q5K)
#define Weights Words
#elif defined(F32)
#define Weights Floats
#else
#define Weights Shorts
#endif
