// Unpacking stored weights. The block layouts are those of ggml, part of
// llama.cpp (MIT, Copyright (c) 2023-2026 The ggml authors).
//
// A part is 32 weights that follow each other. `part_at` reads it, and
// `weights_at(p, i)` gives its weights 4 * i to 4 * i + 3, for i below 8.
// They are `numbers_at(p, i)` with the scale and offset of their half of the
// part, so a sum over a half can apply those once.
//
// Memory is read in pieces of 16 bytes where possible, which is much faster
// than word by word.
//
// The including file defines one of Q4K, Q5K, Q6K or Q8_0.

struct Part {
    uvec4 low[2];  // the low bits
    uvec4 high[2]; // the high bits, if there are any
    uint shift;    // where this part's bits are in the low bits
    uint high_shift;
    vec2 scale; // for the first and second half of the part
    vec2 offset;
};

// The four bytes of a word, lowest first.
vec4 bytes(uint word) { return vec4((uvec4(word) >> uvec4(0, 8, 16, 24)) & 0xff); }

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
    Words4 block = Words4(uint64_t(w) + 4 * BLOCK_WORDS * uint64_t(number / 8));
    uvec4 head = block.v[0];
    vec2 d = unpackHalf2x16(head.x);
    // Scales and offsets have 6 bits. The last four of each keep their low
    // bits in the third word, and their high bits on top of the first four.
    uint shift = index % 4 * 8;
    uint s = head.y >> shift;
    uint m = head.z >> shift;
    if (index >= 4) {
        uint l = head.w >> shift;
        s = (l & 0xf) | ((s >> 2) & 0x30);
        m = ((l >> 4) & 0xf) | ((m >> 2) & 0x30);
    } else {
        s &= 0x3f;
        m &= 0x3f;
    }
    Part p;
    p.low[0] = block.v[LOW_WORD / 4 + index / 2 * 2];
    p.low[1] = block.v[LOW_WORD / 4 + index / 2 * 2 + 1];
    p.shift = index % 2 * 4;
#if defined(Q5K)
    p.high[0] = block.v[1];
    p.high[1] = block.v[2];
    p.high_shift = index;
#endif
    p.scale = vec2(d.x * float(s));
    p.offset = vec2(-d.y * float(m));
    return p;
}

vec4 numbers_at(Part p, uint i) {
    uint q = (p.low[i / 4][i % 4] >> p.shift) & 0x0f0f0f0f;
#if defined(Q5K)
    q |= ((p.high[i / 4][i % 4] >> p.high_shift) & 0x01010101) << 4;
#endif
    return bytes(q);
}

#elif defined(Q6K)
#define PARTS_PER_BLOCK 8
#define BLOCK_BYTES 210

// Blocks start at even bytes only, so memory is read in 16-bit pieces.
uvec4 read16(uint64_t at) {
    Shorts4 from = Shorts4(at);
    uvec4 a = uvec4(from.v[0]);
    uvec4 b = uvec4(from.v[1]);
    return uvec4(a.xz | (a.yw << 16), b.xz | (b.yw << 16));
}

Part part_at(Shorts w, uint number) {
    uint index = number % 8;
    uint64_t base = uint64_t(w) + BLOCK_BYTES * uint64_t(number / 8);
    Shorts tail = Shorts(base + 192);
    uint s = uint(tail.v[index]);
    float d = unpackHalf2x16(uint(tail.v[8])).x;
    Part p;
    uint low = index / 4 * 64 + index % 2 * 32;
    uint high = 128 + index / 4 * 32;
    p.low[0] = read16(base + low);
    p.low[1] = read16(base + low + 16);
    p.high[0] = read16(base + high);
    p.high[1] = read16(base + high + 16);
    p.shift = index % 4 / 2 * 4;
    p.high_shift = index % 4 * 2;
    p.scale = d * vec2(bitfieldExtract(int(s), 0, 8), bitfieldExtract(int(s), 8, 8));
    p.offset = vec2(0);
    return p;
}

vec4 numbers_at(Part p, uint i) {
    uint low = (p.low[i / 4][i % 4] >> p.shift) & 0x0f0f0f0f;
    uint high = (p.high[i / 4][i % 4] >> p.high_shift) & 0x03030303;
    return bytes(low | (high << 4)) - 32;
}

#elif defined(Q8_0)
#define PARTS_PER_BLOCK 1
#define BLOCK_BYTES 34

Part part_at(Shorts w, uint number) {
    uint64_t base = uint64_t(w) + BLOCK_BYTES * uint64_t(number);
    Shorts4 from = Shorts4(base + 2);
    Part p;
    [[unroll]] for (uint i = 0; i < 2; i++) {
        uvec4 a = uvec4(from.v[2 * i]);
        uvec4 b = uvec4(from.v[2 * i + 1]);
        p.low[i] = uvec4(a.xz | (a.yw << 16), b.xz | (b.yw << 16));
    }
    p.scale = vec2(unpackHalf2x16(uint(Shorts(base).v[0])).x);
    p.offset = vec2(0);
    return p;
}

vec4 numbers_at(Part p, uint i) {
    int q = int(p.low[i / 4][i % 4]);
    return vec4(bitfieldExtract(q, 0, 8), bitfieldExtract(q, 8, 8),
                bitfieldExtract(q, 16, 8), bitfieldExtract(q, 24, 8));
}
#endif

#if !defined(F32)
vec4 weights_at(Part p, uint i) {
    return numbers_at(p, i) * p.scale[i / 4] + p.offset[i / 4];
}
#endif

#if defined(Q4K) || defined(Q5K)
#define Weights Words
#elif defined(F32)
#define Weights Floats
#else
#define Weights Shorts
#endif
