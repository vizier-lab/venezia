// Matrix hardware takes 16-bit numbers, which is not exact enough: at a few
// positions, models magnify the rounding a hundred times. So each number is
// split into its 16-bit value and the rest. The rest is stored larger, to keep
// it away from the smallest 16-bit numbers.
#define REST 4096.0

// Rounds to the 11 binary digits of a 16-bit number. This works on the bits,
// because some drivers take a conversion to 16 bits and back for nothing.
float rounded(float v) {
    return uintBitsToFloat((floatBitsToUint(v) + 0x1000) & 0xffffe000);
}
vec4 rounded(vec4 v) {
    return uintBitsToFloat((floatBitsToUint(v) + 0x1000) & 0xffffe000);
}
