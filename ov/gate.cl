#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable

// One SIMD16 subgroup computes both projections of one expert channel.
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void gate(__global const half *x, __global const half *ids,
#if NUM_INPUTS == 4
                   __global const half *g, __global const half *u,
#else
                   __global const uchar *g, __global const half *gs, __global const uchar *gz,
                   __global const uchar *u, __global const half *us, __global const uchar *uz,
#endif
                   __global half *y) {
    const int lane = get_global_id(0) % 16;
    const int out = get_global_id(0) / 16;
    const int slot = out / 896;
    const int row = (int)ids[slot] * 896 + out % 896;
    x += slot * 1280;
    float4 ga = 0, ua = 0;
    for (int j = lane*4; j < 1280; j += 64) {
        const int offset = row*1280+j;
        float4 v = convert_float4(vload4(0,x+j));
#if NUM_INPUTS == 4
        half4 a = vload4(0,g+offset);
        half4 b = vload4(0,u+offset);
#else
        half4 a = (convert_half4(vload4(0,g+offset))-convert_half(gz[row]))*gs[row];
        half4 b = (convert_half4(vload4(0,u+offset))-convert_half(uz[row]))*us[row];
#endif
        ga = fma(convert_float4(a),v,ga);
        ua = fma(convert_float4(b),v,ua);
    }
    half a = convert_half(sub_group_reduce_add(ga.x+ga.y+ga.z+ga.w));
    half b = convert_half(sub_group_reduce_add(ua.x+ua.y+ua.z+ua.w));
    if (!lane) y[out] = (a / (1.0h + exp(-a))) * b;
}
