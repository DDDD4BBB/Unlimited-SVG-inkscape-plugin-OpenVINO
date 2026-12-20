#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable

// One SIMD16 subgroup per output row. Packed INT4 stores the two
// halves of each 128-element group in low and high nibbles.
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void routed(__global const half *x, __global const half *ids,
#if NUM_INPUTS == 3
                     __global const half *w,
#else
                     __global const uchar *w, __global const half *scale,
#if NUM_INPUTS == 5
                     __global const uchar *zero,
#endif
#endif
                     __global half *y) {
    const int lane = get_global_id(0) % 16;
    const int out = get_global_id(0) / 16;
    const int N = OUTPUT0_DIMS[3];
    const int K = INPUT0_DIMS[3];
    const int slot = out / N;
    const int row = (int)ids[slot] * N + out % N;
    x += slot * K;
    float4 acc = 0;
    for (int j = 0; j < K; j += 128) {
        const int offset = j + lane * 4;
#if NUM_INPUTS == 4
        uchar4 q = vload4(0, w + row*K/2 + j/2 + lane*4);
        half s = scale[row*(K/128) + j/128];
        half4 a = (convert_half4(q & (uchar)15) - 8.0h) * s;
        half4 b = (convert_half4(q >> 4) - 8.0h) * s;
#elif NUM_INPUTS == 5
        half z = convert_half(zero[row]);
        half4 a = (convert_half4(vload4(0,w+row*K+offset))-z)*scale[row];
        half4 b = (convert_half4(vload4(0,w+row*K+offset+64))-z)*scale[row];
#else
        half4 a = vload4(0,w+row*K+offset);
        half4 b = vload4(0,w+row*K+offset+64);
#endif
        acc = fma(convert_float4(a),convert_float4(vload4(0,x+offset)),acc);
        acc = fma(convert_float4(b),convert_float4(vload4(0,x+offset+64)),acc);
    }
    float sum = sub_group_reduce_add(acc.x+acc.y+acc.z+acc.w);
    if (!lane) y[out] = convert_half(sum);
}
