// Shared by all shaders. Memory is reached through addresses in the push
// constants, so there are no descriptor sets.
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_control_flow_attributes : require
#extension GL_GOOGLE_include_directive : require

layout(buffer_reference, std430, buffer_reference_align = 4) buffer Floats { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) buffer Halves { float16_t v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) buffer Words { uint v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) buffer Shorts { uint16_t v[]; };
// The same memory, for loading more at once. With an alignment below 16, the
// compiler may split each load into four. Tensors start at multiples of 256
// bytes, so these hold wherever rows and blocks are multiples of 16 bytes.
layout(buffer_reference, std430, buffer_reference_align = 16) buffer Floats4 { vec4 v[]; };
// For rows whose length need not be a multiple of four.
layout(buffer_reference, std430, buffer_reference_align = 4) buffer AnyFloats4 { vec4 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 2) buffer Halves4 { f16vec4 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) buffer Words4 { uvec4 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 2) buffer Shorts4 { u16vec4 v[]; };

// What changes from run to run, written by the CPU.
layout(buffer_reference, std430, buffer_reference_align = 4) buffer Step {
    uint position;
};

// A dispatch has a limited size in x, so long ones continue in y.
#define GROUPS_X 32768
uint group_index() { return gl_WorkGroupID.y * GROUPS_X + gl_WorkGroupID.x; }
