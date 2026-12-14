# tolk D486 D501 golden=15fe807cdc2d8aceaa808c0d56b6bc7c
0 Ops.STACK dtypes.void []
1 Ops.CONST dtypes.weakint [] 288
2 Ops.PARAM dtypes.f32 [1] ParamArg(slot=0, dtype=dtypes.f32)
3 Ops.CONST dtypes.weakint [] 5
4 Ops.CAST dtypes.i32 [3] dtypes.i32
5 Ops.SPECIAL dtypes.i32 [4] "gidx0"
6 Ops.CONST dtypes.weakint [] 6
7 Ops.CAST dtypes.i32 [6] dtypes.i32
8 Ops.SHL dtypes.i32 [5, 7]
9 Ops.CONST dtypes.weakint [] 4
10 Ops.CAST dtypes.i32 [9] dtypes.i32
11 Ops.SPECIAL dtypes.i32 [10] "lidx1"
12 Ops.SHL dtypes.i32 [11, 10]
13 Ops.ADD dtypes.i32 [8, 12]
14 Ops.SPECIAL dtypes.i32 [10] "lidx0"
15 Ops.CONST dtypes.weakint [] 2
16 Ops.CAST dtypes.i32 [15] dtypes.i32
17 Ops.SHL dtypes.i32 [14, 16]
18 Ops.ADD dtypes.i32 [13, 17]
19 Ops.SHRINK dtypes.f32 [2, 18, 10]
20 Ops.CONST dtypes.weakint [] 225
21 Ops.PARAM dtypes.f32 [20] ParamArg(slot=1, dtype=dtypes.f32)
22 Ops.CONST dtypes.weakint [] 60
23 Ops.CAST dtypes.i32 [22] dtypes.i32
24 Ops.MUL dtypes.i32 [5, 23]
25 Ops.CONST dtypes.weakint [] 15
26 Ops.CAST dtypes.i32 [25] dtypes.i32
27 Ops.MUL dtypes.i32 [11, 26]
28 Ops.ADD dtypes.i32 [24, 27]
29 Ops.ADD dtypes.i32 [28, 17]
30 Ops.CONST dtypes.weakint [] -15
31 Ops.CAST dtypes.i32 [30] dtypes.i32
32 Ops.ADD dtypes.i32 [29, 31]
33 Ops.INDEX dtypes.f32 [21, 32]
34 Ops.CONST dtypes.weakfloat [] 0.0
35 Ops.CAST dtypes.f32 [34] dtypes.f32
36 Ops.CMPLT dtypes.bool [5, 10]
37 Ops.CONST dtypes.weakint [] 0
38 Ops.CAST dtypes.i32 [37] dtypes.i32
39 Ops.ADD dtypes.i32 [5, 11]
40 Ops.CMPLT dtypes.bool [38, 39]
41 Ops.AND dtypes.bool [36, 40]
42 Ops.LOAD dtypes.f32 [33, 35, 41]
43 Ops.CONST dtypes.weakfloat [] 2.0
44 Ops.CAST dtypes.f32 [43] dtypes.f32
45 Ops.MUL dtypes.f32 [42, 44]
46 Ops.CONST dtypes.weakint [] -14
47 Ops.CAST dtypes.i32 [46] dtypes.i32
48 Ops.ADD dtypes.i32 [29, 47]
49 Ops.INDEX dtypes.f32 [21, 48]
50 Ops.LOAD dtypes.f32 [49, 35, 41]
51 Ops.MUL dtypes.f32 [50, 44]
52 Ops.CONST dtypes.weakint [] -13
53 Ops.CAST dtypes.i32 [52] dtypes.i32
54 Ops.ADD dtypes.i32 [29, 53]
55 Ops.INDEX dtypes.f32 [21, 54]
56 Ops.LOAD dtypes.f32 [55, 35, 41]
57 Ops.MUL dtypes.f32 [56, 44]
58 Ops.CONST dtypes.weakint [] -12
59 Ops.CAST dtypes.i32 [58] dtypes.i32
60 Ops.ADD dtypes.i32 [29, 59]
61 Ops.INDEX dtypes.f32 [21, 60]
62 Ops.CONST dtypes.weakint [] 3
63 Ops.CAST dtypes.i32 [62] dtypes.i32
64 Ops.CMPLT dtypes.bool [14, 63]
65 Ops.AND dtypes.bool [41, 64]
66 Ops.LOAD dtypes.f32 [61, 35, 65]
67 Ops.MUL dtypes.f32 [66, 44]
68 Ops.STACK dtypes.f32 [45, 51, 57, 67]
69 Ops.SHL dtypes.i32 [5, 16]
70 Ops.ADD dtypes.i32 [69, 11]
71 Ops.CONST dtypes.weakint [] 18
72 Ops.CAST dtypes.i32 [71] dtypes.i32
73 Ops.CMPLT dtypes.bool [70, 72]
74 Ops.STORE dtypes.void [19, 68, 73]
75 Ops.AFTER dtypes.void [0, 74]
76 Ops.SINK dtypes.void [75] KernelInfo(name="E_5_4_4_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=1, arg=(4, AxisType.LOCAL)), Opt(op=OptOps.PADTO, axis=0, arg=4), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.LOCAL))), optimized=True)
77 Ops.STORE dtypes.void [19, 68]
78 Ops.AFTER dtypes.void [0, 77]
79 Ops.SINK dtypes.void [78] KernelInfo(name="E_5_4_4_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=1, arg=(4, AxisType.LOCAL)), Opt(op=OptOps.PADTO, axis=0, arg=4), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.LOCAL))), estimates=Estimates(ops=1040, lds=2560, mem=2052), optimized=True)
80 Ops.IF dtypes.void [73, 19]
81 Ops.ENDIF dtypes.void [80]
82 Ops.LINEAR dtypes.void [1, 2, 20, 21, 3, 4, 5, 9, 10, 14, 11, 58, 59, 25, 26, 15, 16, 22, 23, 24, 27, 28, 17, 29, 60, 61, 34, 35, 37, 38, 62, 63, 39, 36, 64, 40, 41, 65, 66, 52, 53, 54, 55, 56, 46, 47, 48, 49, 50, 30, 31, 32, 33, 42, 0, 43, 44, 67, 57, 51, 45, 68, 6, 7, 8, 12, 13, 18, 19, 71, 72, 69, 70, 73, 80, 77, 81, 78, 79]
83 Ops.SOURCE dtypes.void [] "typedef long unsigned int size_t;\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_size(unsigned int);\ntypedef float float4 __attribute__((ext_vector_type(4)));\nstatic inline __attribute__((device)) float4 make_float4(float x, float y, float z, float w) { return { x, y, z, w }; }\nextern \"C\" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 16))) E_5_4_4_4(float* data0_288, float* data1_225) {\n  int gidx0 = __ockl_get_group_id(0); /* 5 */\n  int lidx0 = __ockl_get_local_id(0); /* 4 */\n  int lidx1 = __ockl_get_local_id(1); /* 4 */\n  int alu0 = (lidx0<<2);\n  int alu1 = ((gidx0*60)+(lidx1*15)+alu0);\n  bool alu2 = ((gidx0<4)&(0<(gidx0+lidx1)));\n  float val0 = ((alu2&(lidx0<3))?*(data1_225+(alu1+-12)):0.0f);\n  float val1 = (alu2?*(data1_225+(alu1+-13)):0.0f);\n  float val2 = (alu2?*(data1_225+(alu1+-14)):0.0f);\n  float val3 = (alu2?*(data1_225+(alu1+-15)):0.0f);\n  if ((((gidx0<<2)+lidx1)<18)) {\n    *((float4*)((data0_288+((gidx0<<6)+(lidx1<<4)+alu0)))) = make_float4((val3*2.0f),(val2*2.0f),(val1*2.0f),(val0*2.0f));\n  }\n}"
84 Ops.PROGRAM dtypes.void [79, 82, 83] ProgramInfo(global_size=(5, 1, 1), local_size=(4, 4, 1), params=(%2, %21), globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="AMD", renderer="HIP", arch="gfx1100"))
85 Ops.SINK dtypes.void [76, 84]

