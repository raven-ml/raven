# tolk D486 golden=c8393f27f5b7f48bbc40e133bc7768ab
0 Ops.STACK dtypes.void []
1 Ops.CONST dtypes.weakint [] 256
2 Ops.PARAM dtypes.f32 [1] ParamArg(slot=0, dtype=dtypes.f32)
3 Ops.CONST dtypes.weakint [] 8
4 Ops.CAST dtypes.i32 [3] dtypes.i32
5 Ops.SPECIAL dtypes.i32 [4] "lidx0"
6 Ops.CONST dtypes.weakint [] 2
7 Ops.CAST dtypes.i32 [6] dtypes.i32
8 Ops.SHL dtypes.i32 [5, 7]
9 Ops.SPECIAL dtypes.i32 [4] "lidx1"
10 Ops.CONST dtypes.weakint [] 5
11 Ops.CAST dtypes.i32 [10] dtypes.i32
12 Ops.SHL dtypes.i32 [9, 11]
13 Ops.ADD dtypes.i32 [8, 12]
14 Ops.CONST dtypes.weakint [] 4
15 Ops.CAST dtypes.i32 [14] dtypes.i32
16 Ops.SHRINK dtypes.f32 [2, 13, 15]
17 Ops.PARAM dtypes.f32 [1] ParamArg(slot=1, dtype=dtypes.f32)
18 Ops.SHRINK dtypes.f32 [17, 13, 15]
19 Ops.LOAD dtypes.f32 [18]
20 Ops.CONST dtypes.weakint [] 0
21 Ops.CAST dtypes.i32 [20] dtypes.i32
22 Ops.INDEX dtypes.f32 [19, 21]
23 Ops.PARAM dtypes.f32 [3] ParamArg(slot=2, dtype=dtypes.f32)
24 Ops.INDEX dtypes.f32 [23, 9]
25 Ops.LOAD dtypes.f32 [24]
26 Ops.ADD dtypes.f32 [22, 25]
27 Ops.CONST dtypes.weakfloat [] 1.4426950216293335
28 Ops.CAST dtypes.f32 [27] dtypes.f32
29 Ops.MUL dtypes.f32 [26, 28]
30 Ops.EXP2 dtypes.f32 [29]
31 Ops.PARAM dtypes.f32 [3] ParamArg(slot=3, dtype=dtypes.f32)
32 Ops.INDEX dtypes.f32 [31, 9]
33 Ops.LOAD dtypes.f32 [32]
34 Ops.MUL dtypes.f32 [30, 33]
35 Ops.CONST dtypes.weakint [] 1
36 Ops.CAST dtypes.i32 [35] dtypes.i32
37 Ops.INDEX dtypes.f32 [19, 36]
38 Ops.ADD dtypes.f32 [37, 25]
39 Ops.MUL dtypes.f32 [38, 28]
40 Ops.EXP2 dtypes.f32 [39]
41 Ops.MUL dtypes.f32 [40, 33]
42 Ops.INDEX dtypes.f32 [19, 7]
43 Ops.ADD dtypes.f32 [42, 25]
44 Ops.MUL dtypes.f32 [43, 28]
45 Ops.EXP2 dtypes.f32 [44]
46 Ops.MUL dtypes.f32 [45, 33]
47 Ops.CONST dtypes.weakint [] 3
48 Ops.CAST dtypes.i32 [47] dtypes.i32
49 Ops.INDEX dtypes.f32 [19, 48]
50 Ops.ADD dtypes.f32 [49, 25]
51 Ops.MUL dtypes.f32 [50, 28]
52 Ops.EXP2 dtypes.f32 [51]
53 Ops.MUL dtypes.f32 [52, 33]
54 Ops.STACK dtypes.f32 [34, 41, 46, 53]
55 Ops.STORE dtypes.void [16, 54]
56 Ops.AFTER dtypes.void [0, 55]
57 Ops.SINK dtypes.void [56] KernelInfo(name="E_8_8_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=1, arg=(8, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=0, arg=(8, AxisType.LOCAL))), optimized=True)
58 Ops.SINK dtypes.void [56] KernelInfo(name="E_8_8_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=1, arg=(8, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=0, arg=(8, AxisType.LOCAL))), estimates=Estimates(ops=1024, lds=2560, mem=2112), optimized=True)
59 Ops.LINEAR dtypes.void [1, 2, 17, 3, 23, 31, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 18, 19, 24, 25, 32, 33, 0, 16, 20, 21, 22, 26, 27, 28, 29, 30, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 58]
60 Ops.SOURCE dtypes.void [] "typedef long unsigned int size_t;\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_size(unsigned int);\nextern \"C\" __attribute__((device, pure)) float __ocml_exp2_f32(float);\ntypedef float float4 __attribute__((ext_vector_type(4)));\nstatic inline __attribute__((device)) float4 make_float4(float x, float y, float z, float w) { return { x, y, z, w }; }\nextern \"C\" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 64))) E_8_8_4(float* data0_256, float* data1_256, float* data2_8, float* data3_8) {\n  int lidx0 = __ockl_get_local_id(0); /* 8 */\n  int lidx1 = __ockl_get_local_id(1); /* 8 */\n  int alu0 = ((lidx0<<2)+(lidx1<<5));\n  float4 val0 = (*((float4*)((data1_256+alu0))));\n  float val1 = (*(data2_8+lidx1));\n  float val2 = (*(data3_8+lidx1));\n  *((float4*)((data0_256+alu0))) = make_float4((__ocml_exp2_f32(((val0.x+val1)*1.4426950216293335f))*val2),(__ocml_exp2_f32(((val0.y+val1)*1.4426950216293335f))*val2),(__ocml_exp2_f32(((val0.z+val1)*1.4426950216293335f))*val2),(__ocml_exp2_f32(((val0.w+val1)*1.4426950216293335f))*val2));\n}"
61 Ops.PROGRAM dtypes.void [58, 59, 60] ProgramInfo(local_size=(8, 8, 1), params=(%2, %17, %23, %31), globals=(0, 1, 2, 3), outs=(0,), ins=(1, 2, 3), target=Target(device="AMD", renderer="HIP", arch="gfx1100"))
62 Ops.SINK dtypes.void [57, 61]

