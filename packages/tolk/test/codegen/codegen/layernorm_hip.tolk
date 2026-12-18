# tolk D486 golden=ab45f4a49e06523a01b9af09978aa8b7
0 Ops.STACK dtypes.void []
1 Ops.CONST dtypes.weakint [] 1024
2 Ops.PARAM dtypes.f32 [1] ParamArg(slot=0, dtype=dtypes.f32)
3 Ops.CONST dtypes.weakint [] 2
4 Ops.CAST dtypes.i32 [3] dtypes.i32
5 Ops.SPECIAL dtypes.i32 [4] "gidx0"
6 Ops.CONST dtypes.weakint [] 6
7 Ops.CAST dtypes.i32 [6] dtypes.i32
8 Ops.SHL dtypes.i32 [5, 7]
9 Ops.CONST dtypes.weakint [] 16
10 Ops.CAST dtypes.i32 [9] dtypes.i32
11 Ops.SPECIAL dtypes.i32 [10] "lidx0"
12 Ops.SHL dtypes.i32 [11, 4]
13 Ops.ADD dtypes.i32 [8, 12]
14 Ops.CONST dtypes.weakint [] 8
15 Ops.CAST dtypes.i32 [14] dtypes.i32
16 Ops.SPECIAL dtypes.i32 [15] "lidx1"
17 Ops.CONST dtypes.weakint [] 7
18 Ops.CAST dtypes.i32 [17] dtypes.i32
19 Ops.SHL dtypes.i32 [16, 18]
20 Ops.ADD dtypes.i32 [13, 19]
21 Ops.CONST dtypes.weakint [] 4
22 Ops.CAST dtypes.i32 [21] dtypes.i32
23 Ops.SHRINK dtypes.f32 [2, 20, 22]
24 Ops.PARAM dtypes.f32 [1] ParamArg(slot=1, dtype=dtypes.f32)
25 Ops.SHRINK dtypes.f32 [24, 20, 22]
26 Ops.LOAD dtypes.f32 [25]
27 Ops.CONST dtypes.weakint [] 0
28 Ops.CAST dtypes.i32 [27] dtypes.i32
29 Ops.INDEX dtypes.f32 [26, 28]
30 Ops.PARAM dtypes.f32 [14] ParamArg(slot=2, dtype=dtypes.f32)
31 Ops.INDEX dtypes.f32 [30, 16]
32 Ops.LOAD dtypes.f32 [31]
33 Ops.ADD dtypes.f32 [29, 32]
34 Ops.PARAM dtypes.f32 [14] ParamArg(slot=3, dtype=dtypes.f32)
35 Ops.INDEX dtypes.f32 [34, 16]
36 Ops.LOAD dtypes.f32 [35]
37 Ops.MUL dtypes.f32 [33, 36]
38 Ops.CONST dtypes.weakint [] 1
39 Ops.CAST dtypes.i32 [38] dtypes.i32
40 Ops.INDEX dtypes.f32 [26, 39]
41 Ops.ADD dtypes.f32 [40, 32]
42 Ops.MUL dtypes.f32 [41, 36]
43 Ops.INDEX dtypes.f32 [26, 4]
44 Ops.ADD dtypes.f32 [43, 32]
45 Ops.MUL dtypes.f32 [44, 36]
46 Ops.CONST dtypes.weakint [] 3
47 Ops.CAST dtypes.i32 [46] dtypes.i32
48 Ops.INDEX dtypes.f32 [26, 47]
49 Ops.ADD dtypes.f32 [48, 32]
50 Ops.MUL dtypes.f32 [49, 36]
51 Ops.STACK dtypes.f32 [37, 42, 45, 50]
52 Ops.STORE dtypes.void [23, 51]
53 Ops.AFTER dtypes.void [0, 52]
54 Ops.SINK dtypes.void [53] KernelInfo(name="E_2_16_8_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=1, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=0, arg=(8, AxisType.LOCAL))), optimized=True)
55 Ops.SINK dtypes.void [53] KernelInfo(name="E_2_16_8_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=1, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=0, arg=(8, AxisType.LOCAL))), estimates=Estimates(ops=2048, lds=10240, mem=8256), optimized=True)
56 Ops.LINEAR dtypes.void [1, 2, 24, 14, 30, 34, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 16, 17, 18, 19, 20, 21, 22, 25, 26, 31, 32, 35, 36, 0, 23, 27, 28, 29, 33, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 55]
57 Ops.SOURCE dtypes.void [] "typedef long unsigned int size_t;\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_size(unsigned int);\ntypedef float float4 __attribute__((ext_vector_type(4)));\nstatic inline __attribute__((device)) float4 make_float4(float x, float y, float z, float w) { return { x, y, z, w }; }\nextern \"C\" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 128))) E_2_16_8_4(float* data0_1024, float* data1_1024, float* data2_8, float* data3_8) {\n  int gidx0 = __ockl_get_group_id(0); /* 2 */\n  int lidx0 = __ockl_get_local_id(0); /* 16 */\n  int lidx1 = __ockl_get_local_id(1); /* 8 */\n  int alu0 = ((gidx0<<6)+(lidx0<<2)+(lidx1<<7));\n  float4 val0 = (*((float4*)((data1_1024+alu0))));\n  float val1 = (*(data2_8+lidx1));\n  float val2 = (*(data3_8+lidx1));\n  *((float4*)((data0_1024+alu0))) = make_float4(((val0.x+val1)*val2),((val0.y+val1)*val2),((val0.z+val1)*val2),((val0.w+val1)*val2));\n}"
58 Ops.PROGRAM dtypes.void [55, 56, 57] ProgramInfo(global_size=(2, 1, 1), local_size=(16, 8, 1), params=(%2, %24, %30, %34), globals=(0, 1, 2, 3), outs=(0,), ins=(1, 2, 3), target=Target(device="AMD", renderer="HIP", arch="gfx1100"))
59 Ops.SINK dtypes.void [54, 58]

