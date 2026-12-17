# tolk D88 golden=16b6ef39e837fad12c5353d8c0a5562a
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
48 Ops.CONST dtypes.weakint [] 24
49 Ops.PARAM dtypes.u8 [48] ParamArg(slot=0, dtype=dtypes.u8, name="args")
50 Ops.BITCAST dtypes.u64 [49] dtypes.u64
51 Ops.INDEX dtypes.u64 [50, 18]
52 Ops.LOAD dtypes.u64 [51]
53 Ops.REFPARAM dtypes.f32 [1, 52] ParamArg(slot=0, dtype=dtypes.f32)
54 Ops.SHRINK dtypes.f32 [53, 8, 10]
55 Ops.INDEX dtypes.u64 [50, 29]
56 Ops.LOAD dtypes.u64 [55]
57 Ops.REFPARAM dtypes.f32 [1, 56] ParamArg(slot=1, dtype=dtypes.f32)
58 Ops.SHRINK dtypes.f32 [57, 8, 10]
59 Ops.LOAD dtypes.f32 [58]
60 Ops.INDEX dtypes.f32 [59, 18]
61 Ops.CMPLT dtypes.bool [13, 60]
62 Ops.INDEX dtypes.u64 [50, 7]
63 Ops.LOAD dtypes.u64 [62]
64 Ops.REFPARAM dtypes.f32 [1, 63] ParamArg(slot=2, dtype=dtypes.f32)
65 Ops.SHRINK dtypes.f32 [64, 8, 10]
66 Ops.LOAD dtypes.f32 [65]
67 Ops.INDEX dtypes.f32 [66, 18]
68 Ops.WHERE dtypes.f32 [61, 67, 26]
69 Ops.INDEX dtypes.f32 [59, 29]
70 Ops.CMPLT dtypes.bool [13, 69]
71 Ops.INDEX dtypes.f32 [66, 29]
72 Ops.WHERE dtypes.f32 [70, 71, 26]
73 Ops.INDEX dtypes.f32 [59, 7]
74 Ops.CMPLT dtypes.bool [13, 73]
75 Ops.INDEX dtypes.f32 [66, 7]
76 Ops.WHERE dtypes.f32 [74, 75, 26]
77 Ops.INDEX dtypes.f32 [59, 39]
78 Ops.CMPLT dtypes.bool [13, 77]
79 Ops.INDEX dtypes.f32 [66, 39]
80 Ops.WHERE dtypes.f32 [78, 79, 26]
81 Ops.STACK dtypes.f32 [68, 72, 76, 80]
82 Ops.STORE dtypes.void [54, 81]
83 Ops.AFTER dtypes.void [0, 82]
84 Ops.SINK dtypes.void [83] KernelInfo(name="E_8_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=0, arg=(8, AxisType.LOCAL))), estimates=Estimates(ops=64, lds=384, mem=384), optimized=True)
85 Ops.LINEAR dtypes.void [48, 49, 17, 18, 50, 51, 52, 28, 29, 55, 56, 6, 7, 62, 63, 3, 4, 5, 1, 57, 9, 10, 8, 58, 59, 64, 65, 66, 53, 0, 60, 69, 73, 38, 39, 77, 67, 71, 75, 79, 12, 13, 25, 26, 61, 70, 74, 78, 68, 72, 76, 80, 81, 54, 82, 83, 84]
86 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nkernel void E_8_4(device unsigned char* args_24, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  unsigned long val0 = (*(((device unsigned long*)(args_24))+0));\n  unsigned long val1 = (*(((device unsigned long*)(args_24))+1));\n  unsigned long val2 = (*(((device unsigned long*)(args_24))+2));\n  int lidx0 = lid.x; /* 8 */\n  int alu0 = (lidx0<<2);\n  float4 val3 = (*((device float4*)((((device float*)(val1))+alu0))));\n  float4 val4 = (*((device float4*)((((device float*)(val2))+alu0))));\n  float alu1 = ((({volatile float z = 0.0f; z;})<val3.x)?val4.x:1.0f);\n  float alu2 = ((({volatile float z = 0.0f; z;})<val3.y)?val4.y:1.0f);\n  float alu3 = ((({volatile float z = 0.0f; z;})<val3.z)?val4.z:1.0f);\n  float alu4 = ((({volatile float z = 0.0f; z;})<val3.w)?val4.w:1.0f);\n  *((device float4*)((((device float*)(val0))+alu0))) = float4(alu1,alu2,alu3,alu4);\n}"
87 Ops.PROGRAM dtypes.void [84, 85, 86] ProgramInfo(local_size=(8, 1, 1), params=(%2, %14, %21), globals=(0, 1, 2), outs=(0,), ins=(1, 2), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
88 Ops.SINK dtypes.void [47, 87]

