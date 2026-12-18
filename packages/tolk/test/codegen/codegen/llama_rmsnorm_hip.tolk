# tolk D25 D89 golden=94b94cf8a352cd0361c19ac42487d040
0 Ops.CONST dtypes.weakint [] 2
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.CAST dtypes.i32 [0] dtypes.i32
3 Ops.SPECIAL dtypes.i32 [2] "lidx0"
4 Ops.INDEX dtypes.f32 [1, 3]
5 Ops.CONST dtypes.weakint [] 16
6 Ops.PARAM dtypes.f32 [5] ParamArg(slot=1, dtype=dtypes.f32)
7 Ops.CONST dtypes.weakint [] 3
8 Ops.CAST dtypes.i32 [7] dtypes.i32
9 Ops.SHL dtypes.i32 [3, 8]
10 Ops.CONST dtypes.weakint [] 4
11 Ops.CAST dtypes.i32 [10] dtypes.i32
12 Ops.ADD dtypes.i32 [9, 11]
13 Ops.SHRINK dtypes.f32 [6, 12, 11]
14 Ops.LOAD dtypes.f32 [13]
15 Ops.INDEX dtypes.f32 [14, 8]
16 Ops.INDEX dtypes.f32 [14, 2]
17 Ops.CONST dtypes.weakint [] 1
18 Ops.CAST dtypes.i32 [17] dtypes.i32
19 Ops.INDEX dtypes.f32 [14, 18]
20 Ops.CONST dtypes.weakint [] 0
21 Ops.CAST dtypes.i32 [20] dtypes.i32
22 Ops.INDEX dtypes.f32 [14, 21]
23 Ops.SHRINK dtypes.f32 [6, 9, 11]
24 Ops.LOAD dtypes.f32 [23]
25 Ops.INDEX dtypes.f32 [24, 8]
26 Ops.INDEX dtypes.f32 [24, 2]
27 Ops.INDEX dtypes.f32 [24, 18]
28 Ops.INDEX dtypes.f32 [24, 21]
29 Ops.MUL dtypes.f32 [28, 28]
30 Ops.MULACC dtypes.f32 [27, 27, 29]
31 Ops.MULACC dtypes.f32 [26, 26, 30]
32 Ops.MULACC dtypes.f32 [25, 25, 31]
33 Ops.MULACC dtypes.f32 [22, 22, 32]
34 Ops.MULACC dtypes.f32 [19, 19, 33]
35 Ops.MULACC dtypes.f32 [16, 16, 34]
36 Ops.MULACC dtypes.f32 [15, 15, 35]
37 Ops.CONST dtypes.weakfloat [] 0.125
38 Ops.CAST dtypes.f32 [37] dtypes.f32
39 Ops.MUL dtypes.f32 [36, 38]
40 Ops.CONST dtypes.weakfloat [] 9.999999747378752e-06
41 Ops.CAST dtypes.f32 [40] dtypes.f32
42 Ops.ADD dtypes.f32 [39, 41]
43 Ops.SQRT dtypes.f32 [42]
44 Ops.RECIP dtypes.f32 [43]
45 Ops.STORE dtypes.void [4, 44]
46 Ops.SINK dtypes.void [45] KernelInfo(name="r_2_8", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(0, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=0, arg=(2, AxisType.LOCAL))), optimized=True)
47 Ops.SINK dtypes.void [45] KernelInfo(name="r_2_8", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(0, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=0, arg=(2, AxisType.LOCAL))), estimates=Estimates(ops=38, lds=72, mem=72), optimized=True)
48 Ops.LINEAR dtypes.void [0, 1, 5, 6, 2, 3, 7, 8, 9, 10, 11, 12, 13, 14, 23, 24, 4, 15, 16, 17, 18, 19, 20, 21, 22, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 47]
49 Ops.SOURCE dtypes.void [] "typedef long unsigned int size_t;\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_size(unsigned int);\nextern \"C\" __attribute__((device, const)) float __ocml_sqrt_f32(float);\ntypedef float float4 __attribute__((ext_vector_type(4)));\nstatic inline __attribute__((device)) float4 make_float4(float x, float y, float z, float w) { return { x, y, z, w }; }\nextern \"C\" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 2))) r_2_8(float* data0_2, float* data1_16) {\n  int lidx0 = __ockl_get_local_id(0); /* 2 */\n  int alu0 = (lidx0<<3);\n  float4 val0 = (*((float4*)((data1_16+(alu0+4)))));\n  float4 val1 = (*((float4*)((data1_16+alu0))));\n  *(data0_2+lidx0) = (1/__ocml_sqrt_f32(((__builtin_fmaf(val0.w,val0.w,__builtin_fmaf(val0.z,val0.z,__builtin_fmaf(val0.y,val0.y,__builtin_fmaf(val0.x,val0.x,__builtin_fmaf(val1.w,val1.w,__builtin_fmaf(val1.z,val1.z,__builtin_fmaf(val1.y,val1.y,(val1.x*val1.x))))))))*0.125f)+9.999999747378752e-06f)));\n}"
50 Ops.PROGRAM dtypes.void [47, 48, 49] ProgramInfo(local_size=(2, 1, 1), params=(%1, %6), globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="AMD", renderer="HIP", arch="gfx1100"))
51 Ops.SINK dtypes.void [46, 50]

