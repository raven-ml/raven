# tolk D88 golden=af19561fb53c4b13ab303a81fc27eb19
0 Ops.STACK dtypes.void []
1 Ops.CONST dtypes.weakint [] 32
2 Ops.PARAM dtypes.f32 [1] ParamArg(slot=0, dtype=dtypes.f32)
3 Ops.CONST dtypes.weakint [] 8
4 Ops.CAST dtypes.i32 [3] dtypes.i32
5 Ops.SPECIAL dtypes.i32 [4] "lidx0"
6 Ops.CONST dtypes.weakint [] 2
7 Ops.CAST dtypes.i32 [6] dtypes.i32
8 Ops.SHL dtypes.i32 [5, 7]
9 Ops.CONST dtypes.weakint [] 4
10 Ops.CAST dtypes.i32 [9] dtypes.i32
11 Ops.SHRINK dtypes.f32 [2, 8, 10]
12 Ops.CONST dtypes.weakfloat [] 0.0
13 Ops.CAST dtypes.f32 [12] dtypes.f32
14 Ops.PARAM dtypes.f32 [1] ParamArg(slot=1, dtype=dtypes.f32)
15 Ops.SHRINK dtypes.f32 [14, 8, 10]
16 Ops.LOAD dtypes.f32 [15]
17 Ops.CONST dtypes.weakint [] 0
18 Ops.CAST dtypes.i32 [17] dtypes.i32
19 Ops.INDEX dtypes.f32 [16, 18]
20 Ops.CMPLT dtypes.bool [13, 19]
21 Ops.PARAM dtypes.f32 [1] ParamArg(slot=2, dtype=dtypes.f32)
22 Ops.SHRINK dtypes.f32 [21, 8, 10]
23 Ops.LOAD dtypes.f32 [22]
24 Ops.INDEX dtypes.f32 [23, 18]
25 Ops.CONST dtypes.weakfloat [] 1.0
26 Ops.CAST dtypes.f32 [25] dtypes.f32
27 Ops.WHERE dtypes.f32 [20, 24, 26]
28 Ops.CONST dtypes.weakint [] 1
29 Ops.CAST dtypes.i32 [28] dtypes.i32
30 Ops.INDEX dtypes.f32 [16, 29]
31 Ops.CMPLT dtypes.bool [13, 30]
32 Ops.INDEX dtypes.f32 [23, 29]
33 Ops.WHERE dtypes.f32 [31, 32, 26]
34 Ops.INDEX dtypes.f32 [16, 7]
35 Ops.CMPLT dtypes.bool [13, 34]
36 Ops.INDEX dtypes.f32 [23, 7]
37 Ops.WHERE dtypes.f32 [35, 36, 26]
38 Ops.CONST dtypes.weakint [] 3
39 Ops.CAST dtypes.i32 [38] dtypes.i32
40 Ops.INDEX dtypes.f32 [16, 39]
41 Ops.CMPLT dtypes.bool [13, 40]
42 Ops.INDEX dtypes.f32 [23, 39]
43 Ops.WHERE dtypes.f32 [41, 42, 26]
44 Ops.STACK dtypes.f32 [27, 33, 37, 43]
45 Ops.STORE dtypes.void [11, 44]
46 Ops.AFTER dtypes.void [0, 45]
47 Ops.SINK dtypes.void [46] KernelInfo(name="E_8_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=0, arg=(8, AxisType.LOCAL))), optimized=True)
48 Ops.SINK dtypes.void [46] KernelInfo(name="E_8_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=0, arg=(8, AxisType.LOCAL))), estimates=Estimates(ops=64, lds=384, mem=384), optimized=True)
49 Ops.LINEAR dtypes.void [1, 2, 14, 21, 3, 4, 5, 6, 7, 9, 10, 8, 15, 16, 22, 23, 0, 17, 18, 19, 28, 29, 30, 34, 38, 39, 40, 24, 32, 36, 42, 12, 13, 25, 26, 20, 31, 35, 41, 27, 33, 37, 43, 44, 11, 45, 46, 48]
50 Ops.SOURCE dtypes.void [] "typedef long unsigned int size_t;\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_size(unsigned int);\ntypedef float float4 __attribute__((ext_vector_type(4)));\nstatic inline __attribute__((device)) float4 make_float4(float x, float y, float z, float w) { return { x, y, z, w }; }\nextern \"C\" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 8))) E_8_4(float* data0_32, float* data1_32, float* data2_32) {\n  int lidx0 = __ockl_get_local_id(0); /* 8 */\n  int alu0 = (lidx0<<2);\n  float4 val0 = (*((float4*)((data1_32+alu0))));\n  float4 val1 = (*((float4*)((data2_32+alu0))));\n  float alu1 = ((({float z = 0.0f; __asm__(\"\" : \"+v\"(z)); z;})<val0.x)?val1.x:1.0f);\n  float alu2 = ((({float z = 0.0f; __asm__(\"\" : \"+v\"(z)); z;})<val0.y)?val1.y:1.0f);\n  float alu3 = ((({float z = 0.0f; __asm__(\"\" : \"+v\"(z)); z;})<val0.z)?val1.z:1.0f);\n  float alu4 = ((({float z = 0.0f; __asm__(\"\" : \"+v\"(z)); z;})<val0.w)?val1.w:1.0f);\n  *((float4*)((data0_32+alu0))) = make_float4(alu1,alu2,alu3,alu4);\n}"
51 Ops.PROGRAM dtypes.void [48, 49, 50] ProgramInfo(local_size=(8, 1, 1), params=(%2, %14, %21), globals=(0, 1, 2), outs=(0,), ins=(1, 2), target=Target(device="AMD", renderer="HIP", arch="gfx1100"))
52 Ops.SINK dtypes.void [47, 51]

