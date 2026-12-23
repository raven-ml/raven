# tolk D89 D735 golden=6952c924a341efca7eee6f1444d1c6b0
0 Ops.CONST dtypes.weakint [] 1
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32)
2 Ops.CONST dtypes.weakint [] 0
3 Ops.CAST dtypes.i32 [2] dtypes.i32
4 Ops.INDEX dtypes.f32 [1, 3]
5 Ops.BUFFER dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32, addrspace=AddrSpace.REG)
6 Ops.INDEX dtypes.f32 [5, 3]
7 Ops.CONST dtypes.weakfloat [] -inf
8 Ops.CAST dtypes.f32 [7] dtypes.f32
9 Ops.STORE dtypes.void [6, 8]
10 Ops.CONST dtypes.weakint [] 16
11 Ops.CAST dtypes.i32 [10] dtypes.i32
12 Ops.RANGE dtypes.i32 [11] (AxisType.WEAK, 101)
13 Ops.AFTER dtypes.f32 [5, 9, 12]
14 Ops.INDEX dtypes.f32 [13, 3]
15 Ops.LOAD dtypes.f32 [14]
16 Ops.BUFFER dtypes.f32 [10] ParamArg(slot=3, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
17 Ops.SPECIAL dtypes.i32 [11] "lidx0"
18 Ops.INDEX dtypes.f32 [16, 17]
19 Ops.CONST dtypes.weakint [] 64
20 Ops.PARAM dtypes.f32 [19] ParamArg(slot=0, dtype=dtypes.f32)
21 Ops.INDEX dtypes.f32 [20, 17]
22 Ops.LOAD dtypes.f32 [21]
23 Ops.ADD dtypes.i32 [17, 11]
24 Ops.INDEX dtypes.f32 [20, 23]
25 Ops.LOAD dtypes.f32 [24]
26 Ops.CMPLT dtypes.bool [22, 25]
27 Ops.WHERE dtypes.f32 [26, 25, 22]
28 Ops.CONST dtypes.weakint [] 32
29 Ops.CAST dtypes.i32 [28] dtypes.i32
30 Ops.ADD dtypes.i32 [17, 29]
31 Ops.INDEX dtypes.f32 [20, 30]
32 Ops.LOAD dtypes.f32 [31]
33 Ops.CMPLT dtypes.bool [27, 32]
34 Ops.WHERE dtypes.f32 [33, 32, 27]
35 Ops.CONST dtypes.weakint [] 48
36 Ops.CAST dtypes.i32 [35] dtypes.i32
37 Ops.ADD dtypes.i32 [17, 36]
38 Ops.INDEX dtypes.f32 [20, 37]
39 Ops.LOAD dtypes.f32 [38]
40 Ops.CMPLT dtypes.bool [34, 39]
41 Ops.WHERE dtypes.f32 [40, 39, 34]
42 Ops.STORE dtypes.void [18, 41]
43 Ops.BARRIER dtypes.void [42]
44 Ops.AFTER dtypes.f32 [16, 43]
45 Ops.INDEX dtypes.f32 [44, 12]
46 Ops.LOAD dtypes.f32 [45]
47 Ops.CMPLT dtypes.bool [15, 46]
48 Ops.WHERE dtypes.f32 [47, 46, 15]
49 Ops.STORE dtypes.void [14, 48]
50 Ops.END dtypes.void [49, 12]
51 Ops.AFTER dtypes.f32 [5, 50]
52 Ops.INDEX dtypes.f32 [51, 3]
53 Ops.LOAD dtypes.f32 [52]
54 Ops.CMPEQ dtypes.bool [17, 3]
55 Ops.STORE dtypes.void [4, 53, 54]
56 Ops.SINK dtypes.void [55] KernelInfo(name="max_reduce", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=1, arg=(0, AxisType.UPCAST))), optimized=True)
57 Ops.PARAM dtypes.u8 [10] ParamArg(slot=0, dtype=dtypes.u8, name="args")
58 Ops.BITCAST dtypes.u64 [57] dtypes.u64
59 Ops.CAST dtypes.i32 [0] dtypes.i32
60 Ops.INDEX dtypes.u64 [58, 59]
61 Ops.LOAD dtypes.u64 [60]
62 Ops.REFPARAM dtypes.f32 [0, 61] ParamArg(slot=1, dtype=dtypes.f32)
63 Ops.INDEX dtypes.f32 [62, 3]
64 Ops.INDEX dtypes.u64 [58, 3]
65 Ops.LOAD dtypes.u64 [64]
66 Ops.REFPARAM dtypes.f32 [19, 65] ParamArg(slot=0, dtype=dtypes.f32)
67 Ops.INDEX dtypes.f32 [66, 17]
68 Ops.LOAD dtypes.f32 [67]
69 Ops.INDEX dtypes.f32 [66, 23]
70 Ops.LOAD dtypes.f32 [69]
71 Ops.CMPLT dtypes.bool [68, 70]
72 Ops.WHERE dtypes.f32 [71, 70, 68]
73 Ops.INDEX dtypes.f32 [66, 30]
74 Ops.LOAD dtypes.f32 [73]
75 Ops.CMPLT dtypes.bool [72, 74]
76 Ops.WHERE dtypes.f32 [75, 74, 72]
77 Ops.INDEX dtypes.f32 [66, 37]
78 Ops.LOAD dtypes.f32 [77]
79 Ops.CMPLT dtypes.bool [76, 78]
80 Ops.WHERE dtypes.f32 [79, 78, 76]
81 Ops.STORE dtypes.void [18, 80]
82 Ops.BARRIER dtypes.void [81]
83 Ops.AFTER dtypes.f32 [16, 82]
84 Ops.INDEX dtypes.f32 [83, 12]
85 Ops.LOAD dtypes.f32 [84]
86 Ops.CMPLT dtypes.bool [15, 85]
87 Ops.WHERE dtypes.f32 [86, 85, 15]
88 Ops.STORE dtypes.void [14, 87]
89 Ops.END dtypes.void [88, 12]
90 Ops.AFTER dtypes.f32 [5, 89]
91 Ops.INDEX dtypes.f32 [90, 3]
92 Ops.LOAD dtypes.f32 [91]
93 Ops.STORE dtypes.void [63, 92]
94 Ops.SINK dtypes.void [93] KernelInfo(name="max_reduce", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=1, arg=(0, AxisType.UPCAST))), estimates=Estimates(ops=624, lds=1408, mem=260), optimized=True)
95 Ops.IF dtypes.void [54, 63]
96 Ops.ENDIF dtypes.void [95]
97 Ops.LINEAR dtypes.void [10, 57, 0, 5, 16, 58, 2, 3, 64, 65, 11, 17, 19, 66, 67, 68, 23, 69, 70, 28, 29, 30, 73, 74, 35, 36, 37, 77, 78, 6, 7, 8, 18, 71, 72, 75, 76, 79, 80, 81, 82, 83, 9, 12, 13, 14, 15, 84, 85, 86, 87, 88, 89, 59, 60, 61, 90, 91, 92, 62, 63, 54, 95, 93, 96, 94]
98 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nkernel void max_reduce(device unsigned char* args_16, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  float buf0[1];\n  threadgroup __attribute__((aligned(16))) float buf1[16];\n  unsigned long val0 = (*(((device unsigned long*)(args_16))+0));\n  int lidx0 = lid.x; /* 16 */\n  float val1 = (*(((device float*)(val0))+lidx0));\n  float val2 = (*(((device float*)(val0))+(lidx0+16)));\n  float val3 = (*(((device float*)(val0))+(lidx0+32)));\n  float val4 = (*(((device float*)(val0))+(lidx0+48)));\n  float alu0 = ((val1<val2)?val2:val1);\n  float alu1 = ((alu0<val3)?val3:alu0);\n  float alu2 = ((alu1<val4)?val4:alu1);\n  *(buf1+lidx0) = alu2;\n  threadgroup_barrier(mem_flags::mem_threadgroup);\n  *(buf0+0) = ((float)(-INFINITY));\n  for (int Lidx101 = 0; Lidx101 < 16; Lidx101++) {\n    float val5 = (*(buf0+0));\n    float val6 = (*(buf1+Lidx101));\n    float alu6 = ((val5<val6)?val6:val5);\n    *(buf0+0) = alu6;\n  }\n  unsigned long val7 = (*(((device unsigned long*)(args_16))+1));\n  if ((lidx0==0)) {\n    *(((device float*)(val7))+0) = (*(buf0+0));\n  }\n}"
99 Ops.PROGRAM dtypes.void [94, 97, 98] ProgramInfo(local_size=(16, 1, 1), params=(%20, %1), globals=(0, 1), outs=(1,), ins=(0,), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
100 Ops.SINK dtypes.void [56, 99]

