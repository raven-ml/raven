# tolk D486 D501 D563 golden=714ceeae29a1dfadbebfc7fb5660c52e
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
88 Ops.CONST dtypes.weakint [] 16
89 Ops.PARAM dtypes.u8 [88] ParamArg(slot=0, dtype=dtypes.u8, name="args")
90 Ops.BITCAST dtypes.u64 [89] dtypes.u64
91 Ops.INDEX dtypes.u64 [90, 30]
92 Ops.LOAD dtypes.u64 [91]
93 Ops.INDEX dtypes.u64 [90, 28]
94 Ops.LOAD dtypes.u64 [93]
95 Ops.REFPARAM dtypes.f32 [1, 92] ParamArg(slot=0, dtype=dtypes.f32)
96 Ops.SHRINK dtypes.f32 [95, 18, 10]
97 Ops.REFPARAM dtypes.f32 [20, 94] ParamArg(slot=1, dtype=dtypes.f32)
98 Ops.AFTER dtypes.i32 [30, 84]
99 Ops.AFTER dtypes.f32 [97, 98]
100 Ops.INDEX dtypes.f32 [99, 45]
101 Ops.LOAD dtypes.f32 [100, 48, 52]
102 Ops.INDEX dtypes.f32 [99, 59]
103 Ops.LOAD dtypes.f32 [102, 48, 52]
104 Ops.INDEX dtypes.f32 [99, 65]
105 Ops.LOAD dtypes.f32 [104, 48, 52]
106 Ops.INDEX dtypes.f32 [99, 71]
107 Ops.LOAD dtypes.f32 [106, 48, 76]
108 Ops.MUL dtypes.f32 [101, 55]
109 Ops.MUL dtypes.f32 [103, 55]
110 Ops.MUL dtypes.f32 [105, 55]
111 Ops.MUL dtypes.f32 [107, 55]
112 Ops.STACK dtypes.f32 [108, 109, 110, 111]
113 Ops.STORE dtypes.void [96, 112]
114 Ops.LINEAR dtypes.void [88, 89, 90, 29, 30, 91, 92, 27, 28, 93, 94, 1, 95, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 96, 20, 97, 22, 23, 24, 25, 26, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 47, 48, 49, 50, 51, 52, 54, 55, 57, 58, 59, 63, 64, 65, 69, 70, 71, 73, 74, 75, 76, 29, 30, 84, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 85, 0, 86, 87]
115 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nkernel void E_5_4_4_4(device unsigned char* args_16, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  unsigned long val0 = (*(((device unsigned long*)(args_16))+0));\n  unsigned long val1 = (*(((device unsigned long*)(args_16))+1));\n  int gidx0 = gid.x; /* 5 */\n  int lidx1 = lid.y; /* 4 */\n  int lidx0 = lid.x; /* 4 */\n  int alu0 = (lidx0<<2);\n  int alu1 = ((gidx0*60)+(lidx1*15)+alu0);\n  bool alu2 = ((gidx0<4)&(0<(gidx0+lidx1)));\n  if ((((gidx0<<2)+lidx1)<18)) {\n    float val2 = (alu2?*(((device float*)(val1))+(alu1+-15)):0.0f);\n    float val3 = (alu2?*(((device float*)(val1))+(alu1+-14)):0.0f);\n    float val4 = (alu2?*(((device float*)(val1))+(alu1+-13)):0.0f);\n    float val5 = ((alu2&(lidx0<3))?*(((device float*)(val1))+(alu1+-12)):0.0f);\n    *((device float4*)((((device float*)(val0))+((gidx0<<6)+(lidx1<<4)+alu0)))) = float4((val2*2.0f),(val3*2.0f),(val4*2.0f),(val5*2.0f));\n  }\n}"
116 Ops.PROGRAM dtypes.void [87, 114, 115] ProgramInfo(global_size=(5, 1, 1), local_size=(4, 4, 1), params=(%2, %21), globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
117 Ops.SINK dtypes.void [83, 116]

