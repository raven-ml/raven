# tolk D486 D501 D563 golden=c3b7c9ec5405e00b23d26d5aa1aa2885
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
22 Ops.SHL dtypes.i32 [5, 16]
23 Ops.ADD dtypes.i32 [22, 11]
24 Ops.CONST dtypes.weakint [] 18
25 Ops.CAST dtypes.i32 [24] dtypes.i32
26 Ops.CMPLT dtypes.bool [23, 25]
27 Ops.CONST dtypes.weakint [] 1
28 Ops.CAST dtypes.i32 [27] dtypes.i32
29 Ops.CONST dtypes.weakint [] 0
30 Ops.CAST dtypes.i32 [29] dtypes.i32
31 Ops.WHERE dtypes.i32 [26, 28, 30]
32 Ops.AFTER dtypes.i32 [31, 5, 14, 11]
33 Ops.RANGE dtypes.i32 [32] (AxisType.LOOP, 2)
34 Ops.AFTER dtypes.f32 [21, 33]
35 Ops.CONST dtypes.weakint [] 60
36 Ops.CAST dtypes.i32 [35] dtypes.i32
37 Ops.MUL dtypes.i32 [5, 36]
38 Ops.CONST dtypes.weakint [] 15
39 Ops.CAST dtypes.i32 [38] dtypes.i32
40 Ops.MUL dtypes.i32 [11, 39]
41 Ops.ADD dtypes.i32 [37, 40]
42 Ops.ADD dtypes.i32 [41, 17]
43 Ops.CONST dtypes.weakint [] -15
44 Ops.CAST dtypes.i32 [43] dtypes.i32
45 Ops.ADD dtypes.i32 [42, 44]
46 Ops.INDEX dtypes.f32 [34, 45]
47 Ops.CONST dtypes.weakfloat [] 0.0
48 Ops.CAST dtypes.f32 [47] dtypes.f32
49 Ops.CMPLT dtypes.bool [5, 10]
50 Ops.ADD dtypes.i32 [5, 11]
51 Ops.CMPLT dtypes.bool [30, 50]
52 Ops.AND dtypes.bool [49, 51]
53 Ops.LOAD dtypes.f32 [46, 48, 52]
54 Ops.CONST dtypes.weakfloat [] 2.0
55 Ops.CAST dtypes.f32 [54] dtypes.f32
56 Ops.MUL dtypes.f32 [53, 55]
57 Ops.CONST dtypes.weakint [] -14
58 Ops.CAST dtypes.i32 [57] dtypes.i32
59 Ops.ADD dtypes.i32 [42, 58]
60 Ops.INDEX dtypes.f32 [34, 59]
61 Ops.LOAD dtypes.f32 [60, 48, 52]
62 Ops.MUL dtypes.f32 [61, 55]
63 Ops.CONST dtypes.weakint [] -13
64 Ops.CAST dtypes.i32 [63] dtypes.i32
65 Ops.ADD dtypes.i32 [42, 64]
66 Ops.INDEX dtypes.f32 [34, 65]
67 Ops.LOAD dtypes.f32 [66, 48, 52]
68 Ops.MUL dtypes.f32 [67, 55]
69 Ops.CONST dtypes.weakint [] -12
70 Ops.CAST dtypes.i32 [69] dtypes.i32
71 Ops.ADD dtypes.i32 [42, 70]
72 Ops.INDEX dtypes.f32 [34, 71]
73 Ops.CONST dtypes.weakint [] 3
74 Ops.CAST dtypes.i32 [73] dtypes.i32
75 Ops.CMPLT dtypes.bool [14, 74]
76 Ops.AND dtypes.bool [52, 75]
77 Ops.LOAD dtypes.f32 [72, 48, 76]
78 Ops.MUL dtypes.f32 [77, 55]
79 Ops.STACK dtypes.f32 [56, 62, 68, 78]
80 Ops.STORE dtypes.void [19, 79]
81 Ops.END dtypes.void [80, 33]
82 Ops.AFTER dtypes.void [0, 81]
83 Ops.SINK dtypes.void [82] KernelInfo(name="E_5_4_4_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=1, arg=(4, AxisType.LOCAL)), Opt(op=OptOps.PADTO, axis=0, arg=4), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.LOCAL))), optimized=True)
84 Ops.IF dtypes.void [26]
85 Ops.ENDIF dtypes.void [84]
86 Ops.AFTER dtypes.void [0, 85]
87 Ops.SINK dtypes.void [86] KernelInfo(name="E_5_4_4_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=1, arg=(4, AxisType.LOCAL)), Opt(op=OptOps.PADTO, axis=0, arg=4), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.LOCAL))), estimates=Estimates(ops=1040, lds=2560, mem=2052), optimized=True)
88 Ops.AFTER dtypes.i32 [30, 84]
89 Ops.AFTER dtypes.f32 [21, 88]
90 Ops.INDEX dtypes.f32 [89, 45]
91 Ops.LOAD dtypes.f32 [90, 48, 52]
92 Ops.INDEX dtypes.f32 [89, 59]
93 Ops.LOAD dtypes.f32 [92, 48, 52]
94 Ops.INDEX dtypes.f32 [89, 65]
95 Ops.LOAD dtypes.f32 [94, 48, 52]
96 Ops.INDEX dtypes.f32 [89, 71]
97 Ops.LOAD dtypes.f32 [96, 48, 76]
98 Ops.MUL dtypes.f32 [91, 55]
99 Ops.MUL dtypes.f32 [93, 55]
100 Ops.MUL dtypes.f32 [95, 55]
101 Ops.MUL dtypes.f32 [97, 55]
102 Ops.STACK dtypes.f32 [98, 99, 100, 101]
103 Ops.STORE dtypes.void [19, 102]
104 Ops.LINEAR dtypes.void [1, 2, 20, 21, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 22, 23, 24, 25, 26, 29, 30, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 47, 48, 49, 50, 51, 52, 54, 55, 57, 58, 59, 63, 64, 65, 69, 70, 71, 73, 74, 75, 76, 29, 30, 84, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 85, 0, 86, 87]
105 Ops.SOURCE dtypes.void [] "typedef long unsigned int size_t;\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_size(unsigned int);\ntypedef float float4 __attribute__((ext_vector_type(4)));\nstatic inline __attribute__((device)) float4 make_float4(float x, float y, float z, float w) { return { x, y, z, w }; }\nextern \"C\" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 16))) E_5_4_4_4(float* data0_288, float* data1_225) {\n  int gidx0 = __ockl_get_group_id(0); /* 5 */\n  int lidx1 = __ockl_get_local_id(1); /* 4 */\n  int lidx0 = __ockl_get_local_id(0); /* 4 */\n  int alu0 = (lidx0<<2);\n  int alu1 = ((gidx0*60)+(lidx1*15)+alu0);\n  bool alu2 = ((gidx0<4)&(0<(gidx0+lidx1)));\n  if ((((gidx0<<2)+lidx1)<18)) {\n    float val0 = (alu2?*(data1_225+(alu1+-15)):0.0f);\n    float val1 = (alu2?*(data1_225+(alu1+-14)):0.0f);\n    float val2 = (alu2?*(data1_225+(alu1+-13)):0.0f);\n    float val3 = ((alu2&(lidx0<3))?*(data1_225+(alu1+-12)):0.0f);\n    *((float4*)((data0_288+((gidx0<<6)+(lidx1<<4)+alu0)))) = make_float4((val0*2.0f),(val1*2.0f),(val2*2.0f),(val3*2.0f));\n  }\n}"
106 Ops.PROGRAM dtypes.void [87, 104, 105] ProgramInfo(global_size=(5, 1, 1), local_size=(4, 4, 1), params=(%2, %21), globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="AMD", renderer="HIP", arch="gfx1100"))
107 Ops.SINK dtypes.void [83, 106]

