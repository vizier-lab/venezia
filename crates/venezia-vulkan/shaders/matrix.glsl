// Weights times many vectors, with matrix hardware. Included by
// `mul_mat_coop.comp`, which is exact to about 32 bits, and by
// `mul_mat_half.comp`, which defines HALF: it multiplies the 16-bit values of
// weights and inputs only, which is several times faster and not exact.
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_KHR_shader_subgroup_basic : require
#pragma use_vulkan_memory_model
#include "common.glsl"
#include "unpack.glsl"
#ifndef HALF
#define SPLIT
#endif
#define ROWS 64
#define TOKENS 128
#define DEPTH 32
#define PITCH (DEPTH / 4 + 2)
#include "tile.glsl"

// The size of one hardware multiplication: M x K times K x N.
layout(constant_id = 0) const uint M = 16;
layout(constant_id = 1) const uint N = 16;
layout(constant_id = 2) const uint K = 16;
layout(constant_id = 3) const uint SUBGROUPS = 8;
const uint TILES = (ROWS / M) * (TOKENS / N);
const uint EACH = (TILES + SUBGROUPS - 1) / SUBGROUPS;

// Results at the edges are stored through here, because some of them are
// outside the output. Subgroups take turns with it: one for each would take
// enough shared memory to fit fewer groups on the GPU, and only groups at the
// edges need it.
shared float edge[M * N];

#define Sum coopmat<float, gl_ScopeSubgroup, M, N, gl_MatrixUseAccumulator>
#define Left coopmat<float16_t, gl_ScopeSubgroup, M, K, gl_MatrixUseA>
#define Right coopmat<float16_t, gl_ScopeSubgroup, K, N, gl_MatrixUseB>

void main() {
    uint first_row = gl_WorkGroupID.x * ROWS;
    uint first_token = gl_WorkGroupID.y * TOKENS;
    Sum sum[EACH];
    [[unroll]] for (uint i = 0; i < EACH; i++) {
        sum[i] = Sum(0.0);
    }
    for (uint col = 0; col < cols; col += DEPTH) {
        load(first_row, first_token, col);
        barrier();
        [[unroll]] for (uint i = 0; i < EACH; i++) {
            uint tile = i * SUBGROUPS + gl_SubgroupID;
            if (tile < TILES) {
                uint row = tile % (ROWS / M) * M;
                uint token = tile / (ROWS / M) * N;
#ifdef HALF
                [[unroll]] for (uint k = 0; k < DEPTH; k += K) {
                    Left left;
                    Right right;
                    coopMatLoad(left, a, row * PITCH + k / 4, PITCH,
                                gl_CooperativeMatrixLayoutRowMajor);
                    coopMatLoad(right, b, token * PITCH + k / 4, PITCH,
                                gl_CooperativeMatrixLayoutColumnMajor);
                    sum[i] = coopMatMulAdd(left, right, sum[i]);
                }
#else
                Sum rest = Sum(0.0);
                [[unroll]] for (uint k = 0; k < DEPTH; k += K) {
                    uint l = row * PITCH + k / 4;
                    uint r = token * PITCH + k / 4;
                    Left left, left_rest;
                    Right right, right_rest;
                    coopMatLoad(left, a, l, PITCH, gl_CooperativeMatrixLayoutRowMajor);
                    coopMatLoad(left_rest, a_rest, l, PITCH,
                                gl_CooperativeMatrixLayoutRowMajor);
                    coopMatLoad(right, b, r, PITCH, gl_CooperativeMatrixLayoutColumnMajor);
                    coopMatLoad(right_rest, b_rest, r, PITCH,
                                gl_CooperativeMatrixLayoutColumnMajor);
                    // Added up outside of the multiplication, because the
                    // hardware's own sum loses digits. The rests can afford
                    // that.
                    sum[i] = sum[i] + coopMatMulAdd(left, right, Sum(0.0));
                    // The product of both rests is too small to matter.
                    rest = coopMatMulAdd(left, right_rest, rest);
                    rest = coopMatMulAdd(left_rest, right, rest);
                }
                sum[i] = sum[i] + rest * (1.0 / REST);
#endif
            }
        }
        barrier();
    }
    // Unrolled, so that `sum` is only indexed by constants. Otherwise it is
    // kept in memory instead of registers, which made this shader several
    // times slower.
    // The same for the whole group, so the barriers below are reached by all.
    bool at_edge = first_row + ROWS > rows || first_token + TOKENS > tokens;
    for (uint turn = 0; turn < (at_edge ? SUBGROUPS : 1); turn++) {
        if (at_edge) {
            barrier();
        }
        if (at_edge && gl_SubgroupID != turn) {
            continue;
        }
        [[unroll]] for (uint i = 0; i < EACH; i++) {
            uint tile = i * SUBGROUPS + gl_SubgroupID;
            if (tile >= TILES) {
                continue;
            }
            uint row = first_row + tile % (ROWS / M) * M;
            uint token = first_token + tile / (ROWS / M) * N;
            if (row + M <= rows && token + N <= tokens) {
                coopMatStore(sum[i], y.v, token * rows + row, rows,
                             gl_CooperativeMatrixLayoutColumnMajor);
            } else if (row < rows && token < tokens) {
                coopMatStore(sum[i], edge, 0, M, gl_CooperativeMatrixLayoutColumnMajor);
                subgroupBarrier();
                for (uint j = gl_SubgroupInvocationID; j < M * N; j += gl_SubgroupSize) {
                    if (row + j % M < rows && token + j / M < tokens) {
                        y.v[(token + j / M) * rows + row + j % M] = edge[j];
                    }
                }
                subgroupBarrier();
            }
        }
    }
}
