# tolk D486 golden=0054c12cc56052a952f49628d3d96033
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
58 Ops.CONST dtypes.weakint [] 32
59 Ops.PARAM dtypes.u8 [58] ParamArg(slot=0, dtype=dtypes.u8, name="args")
60 Ops.BITCAST dtypes.u64 [59] dtypes.u64
61 Ops.INDEX dtypes.u64 [60, 21]
62 Ops.LOAD dtypes.u64 [61]
63 Ops.REFPARAM dtypes.f32 [1, 62] ParamArg(slot=0, dtype=dtypes.f32)
64 Ops.SHRINK dtypes.f32 [63, 13, 15]
65 Ops.INDEX dtypes.u64 [60, 36]
66 Ops.LOAD dtypes.u64 [65]
67 Ops.REFPARAM dtypes.f32 [1, 66] ParamArg(slot=1, dtype=dtypes.f32)
68 Ops.SHRINK dtypes.f32 [67, 13, 15]
69 Ops.LOAD dtypes.f32 [68]
70 Ops.INDEX dtypes.f32 [69, 21]
71 Ops.INDEX dtypes.u64 [60, 7]
72 Ops.LOAD dtypes.u64 [71]
73 Ops.REFPARAM dtypes.f32 [3, 72] ParamArg(slot=2, dtype=dtypes.f32)
74 Ops.INDEX dtypes.f32 [73, 9]
75 Ops.LOAD dtypes.f32 [74]
76 Ops.ADD dtypes.f32 [70, 75]
77 Ops.MUL dtypes.f32 [76, 28]
78 Ops.EXP2 dtypes.f32 [77]
79 Ops.INDEX dtypes.u64 [60, 48]
80 Ops.LOAD dtypes.u64 [79]
81 Ops.REFPARAM dtypes.f32 [3, 80] ParamArg(slot=3, dtype=dtypes.f32)
82 Ops.INDEX dtypes.f32 [81, 9]
83 Ops.LOAD dtypes.f32 [82]
84 Ops.MUL dtypes.f32 [78, 83]
85 Ops.INDEX dtypes.f32 [69, 36]
86 Ops.ADD dtypes.f32 [85, 75]
87 Ops.MUL dtypes.f32 [86, 28]
88 Ops.EXP2 dtypes.f32 [87]
89 Ops.MUL dtypes.f32 [88, 83]
90 Ops.INDEX dtypes.f32 [69, 7]
91 Ops.ADD dtypes.f32 [90, 75]
92 Ops.MUL dtypes.f32 [91, 28]
93 Ops.EXP2 dtypes.f32 [92]
94 Ops.MUL dtypes.f32 [93, 83]
95 Ops.INDEX dtypes.f32 [69, 48]
96 Ops.ADD dtypes.f32 [95, 75]
97 Ops.MUL dtypes.f32 [96, 28]
98 Ops.EXP2 dtypes.f32 [97]
99 Ops.MUL dtypes.f32 [98, 83]
100 Ops.STACK dtypes.f32 [84, 89, 94, 99]
101 Ops.STORE dtypes.void [64, 100]
102 Ops.AFTER dtypes.void [0, 101]
103 Ops.SINK dtypes.void [102] KernelInfo(name="E_8_8_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=1, arg=(8, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=0, arg=(8, AxisType.LOCAL))), estimates=Estimates(ops=1024, lds=2560, mem=2112), optimized=True)
104 Ops.LINEAR dtypes.void [58, 59, 60, 20, 21, 61, 62, 35, 36, 65, 66, 1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 67, 68, 69, 71, 72, 73, 74, 75, 47, 48, 79, 80, 81, 82, 83, 0, 63, 64, 70, 76, 27, 28, 77, 78, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103]
105 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nkernel void E_8_8_4(device unsigned char* args_32, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  unsigned long val0 = (*(((device unsigned long*)(args_32))+0));\n  unsigned long val1 = (*(((device unsigned long*)(args_32))+1));\n  int lidx0 = lid.x; /* 8 */\n  int lidx1 = lid.y; /* 8 */\n  int alu0 = ((lidx0<<2)+(lidx1<<5));\n  float4 val2 = (*((device float4*)((((device float*)(val1))+alu0))));\n  unsigned long val3 = (*(((device unsigned long*)(args_32))+2));\n  float val4 = (*(((device float*)(val3))+lidx1));\n  unsigned long val5 = (*(((device unsigned long*)(args_32))+3));\n  float val6 = (*(((device float*)(val5))+lidx1));\n  *((device float4*)((((device float*)(val0))+alu0))) = float4((exp2(((val2.x+val4)*1.4426950216293335f))*val6),(exp2(((val2.y+val4)*1.4426950216293335f))*val6),(exp2(((val2.z+val4)*1.4426950216293335f))*val6),(exp2(((val2.w+val4)*1.4426950216293335f))*val6));\n}"
106 Ops.PROGRAM dtypes.void [103, 104, 105] ProgramInfo(local_size=(8, 8, 1), params=(%2, %17, %23, %31), globals=(0, 1, 2, 3), outs=(0,), ins=(1, 2, 3), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
107 Ops.SINK dtypes.void [57, 106]

