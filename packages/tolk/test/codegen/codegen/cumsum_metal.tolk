# tolk D89 D735 golden=c7ccad0d541b605a3f358fab2a9b1cbf
0 Ops.CONST dtypes.weakint [] 64
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.CAST dtypes.i32 [0] dtypes.i32
3 Ops.SPECIAL dtypes.i32 [2] "gidx0"
4 Ops.INDEX dtypes.f32 [1, 3]
5 Ops.CONST dtypes.weakint [] 1
6 Ops.BUFFER dtypes.f32 [5] ParamArg(slot=1, dtype=dtypes.f32, addrspace=AddrSpace.REG)
7 Ops.AFTER dtypes.f32 [6, 3]
8 Ops.CONST dtypes.weakint [] 0
9 Ops.CAST dtypes.i32 [8] dtypes.i32
10 Ops.INDEX dtypes.f32 [7, 9]
11 Ops.CONST dtypes.weakfloat [] 0.0
12 Ops.CAST dtypes.f32 [11] dtypes.f32
13 Ops.STORE dtypes.void [10, 12]
14 Ops.CONST dtypes.weakint [] 16
15 Ops.CAST dtypes.i32 [14] dtypes.i32
16 Ops.RANGE dtypes.i32 [15] (AxisType.WEAK, 102)
17 Ops.AFTER dtypes.f32 [6, 13, 16]
18 Ops.INDEX dtypes.f32 [17, 9]
19 Ops.LOAD dtypes.f32 [18]
20 Ops.BUFFER dtypes.f32 [14] ParamArg(slot=3, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
21 Ops.SPECIAL dtypes.i32 [15] "lidx0"
22 Ops.INDEX dtypes.f32 [20, 21]
23 Ops.PARAM dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32)
24 Ops.ADD dtypes.i32 [3, 21]
25 Ops.CONST dtypes.weakint [] -63
26 Ops.CAST dtypes.i32 [25] dtypes.i32
27 Ops.ADD dtypes.i32 [24, 26]
28 Ops.INDEX dtypes.f32 [23, 27]
29 Ops.CONST dtypes.weakint [] 62
30 Ops.CAST dtypes.i32 [29] dtypes.i32
31 Ops.CMPLT dtypes.bool [30, 24]
32 Ops.LOAD dtypes.f32 [28, 12, 31]
33 Ops.CONST dtypes.weakint [] -47
34 Ops.CAST dtypes.i32 [33] dtypes.i32
35 Ops.ADD dtypes.i32 [24, 34]
36 Ops.INDEX dtypes.f32 [23, 35]
37 Ops.CONST dtypes.weakint [] 46
38 Ops.CAST dtypes.i32 [37] dtypes.i32
39 Ops.CMPLT dtypes.bool [38, 24]
40 Ops.LOAD dtypes.f32 [36, 12, 39]
41 Ops.ADD dtypes.f32 [32, 40]
42 Ops.CONST dtypes.weakint [] -31
43 Ops.CAST dtypes.i32 [42] dtypes.i32
44 Ops.ADD dtypes.i32 [24, 43]
45 Ops.INDEX dtypes.f32 [23, 44]
46 Ops.CONST dtypes.weakint [] 30
47 Ops.CAST dtypes.i32 [46] dtypes.i32
48 Ops.CMPLT dtypes.bool [47, 24]
49 Ops.LOAD dtypes.f32 [45, 12, 48]
50 Ops.ADD dtypes.f32 [41, 49]
51 Ops.CONST dtypes.weakint [] -15
52 Ops.CAST dtypes.i32 [51] dtypes.i32
53 Ops.ADD dtypes.i32 [24, 52]
54 Ops.INDEX dtypes.f32 [23, 53]
55 Ops.CONST dtypes.weakint [] 14
56 Ops.CAST dtypes.i32 [55] dtypes.i32
57 Ops.CMPLT dtypes.bool [56, 24]
58 Ops.LOAD dtypes.f32 [54, 12, 57]
59 Ops.ADD dtypes.f32 [50, 58]
60 Ops.STORE dtypes.void [22, 59]
61 Ops.BARRIER dtypes.void [60]
62 Ops.AFTER dtypes.f32 [20, 61]
63 Ops.INDEX dtypes.f32 [62, 16]
64 Ops.LOAD dtypes.f32 [63]
65 Ops.ADD dtypes.f32 [19, 64]
66 Ops.STORE dtypes.void [18, 65]
67 Ops.END dtypes.void [66, 16]
68 Ops.AFTER dtypes.f32 [6, 67]
69 Ops.INDEX dtypes.f32 [68, 9]
70 Ops.LOAD dtypes.f32 [69]
71 Ops.CMPEQ dtypes.bool [21, 9]
72 Ops.STORE dtypes.void [4, 70, 71]
73 Ops.SINK dtypes.void [72] KernelInfo(name="r_64_16_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=2, arg=(0, AxisType.UPCAST))), optimized=True)
74 Ops.PARAM dtypes.u8 [14] ParamArg(slot=0, dtype=dtypes.u8, name="args")
75 Ops.BITCAST dtypes.u64 [74] dtypes.u64
76 Ops.INDEX dtypes.u64 [75, 9]
77 Ops.LOAD dtypes.u64 [76]
78 Ops.REFPARAM dtypes.f32 [0, 77] ParamArg(slot=0, dtype=dtypes.f32)
79 Ops.INDEX dtypes.f32 [78, 3]
80 Ops.CAST dtypes.i32 [5] dtypes.i32
81 Ops.INDEX dtypes.u64 [75, 80]
82 Ops.LOAD dtypes.u64 [81]
83 Ops.REFPARAM dtypes.f32 [0, 82] ParamArg(slot=1, dtype=dtypes.f32)
84 Ops.INDEX dtypes.f32 [83, 27]
85 Ops.LOAD dtypes.f32 [84, 12, 31]
86 Ops.INDEX dtypes.f32 [83, 35]
87 Ops.LOAD dtypes.f32 [86, 12, 39]
88 Ops.ADD dtypes.f32 [85, 87]
89 Ops.INDEX dtypes.f32 [83, 44]
90 Ops.LOAD dtypes.f32 [89, 12, 48]
91 Ops.ADD dtypes.f32 [88, 90]
92 Ops.INDEX dtypes.f32 [83, 53]
93 Ops.LOAD dtypes.f32 [92, 12, 57]
94 Ops.ADD dtypes.f32 [91, 93]
95 Ops.STORE dtypes.void [22, 94]
96 Ops.BARRIER dtypes.void [95]
97 Ops.AFTER dtypes.f32 [20, 96]
98 Ops.INDEX dtypes.f32 [97, 16]
99 Ops.LOAD dtypes.f32 [98]
100 Ops.ADD dtypes.f32 [19, 99]
101 Ops.STORE dtypes.void [18, 100]
102 Ops.END dtypes.void [101, 16]
103 Ops.AFTER dtypes.f32 [6, 102]
104 Ops.INDEX dtypes.f32 [103, 9]
105 Ops.LOAD dtypes.f32 [104]
106 Ops.STORE dtypes.void [79, 105]
107 Ops.SINK dtypes.void [106] KernelInfo(name="r_64_16_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=2, arg=(0, AxisType.UPCAST))), estimates=Estimates(ops=24576, lds=90112, mem=512), optimized=True)
108 Ops.IF dtypes.void [71, 79]
109 Ops.ENDIF dtypes.void [108]
110 Ops.LINEAR dtypes.void [14, 74, 5, 6, 20, 75, 80, 81, 82, 0, 2, 3, 11, 12, 15, 21, 83, 24, 25, 26, 27, 84, 29, 30, 31, 85, 33, 34, 35, 86, 37, 38, 39, 87, 42, 43, 44, 89, 46, 47, 48, 90, 51, 52, 53, 92, 55, 56, 57, 93, 8, 9, 7, 10, 22, 88, 91, 94, 95, 96, 97, 13, 16, 17, 18, 19, 98, 99, 100, 101, 102, 76, 77, 103, 104, 105, 78, 79, 71, 108, 106, 109, 107]
111 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nkernel void r_64_16_4(device unsigned char* args_16, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  float buf0[1];\n  threadgroup __attribute__((aligned(16))) float buf1[16];\n  unsigned long val0 = (*(((device unsigned long*)(args_16))+1));\n  int gidx0 = gid.x; /* 64 */\n  int lidx0 = lid.x; /* 16 */\n  int alu0 = (gidx0+lidx0);\n  float val1 = ((62<alu0)?*(((device float*)(val0))+(alu0+-63)):0.0f);\n  float val2 = ((46<alu0)?*(((device float*)(val0))+(alu0+-47)):0.0f);\n  float val3 = ((30<alu0)?*(((device float*)(val0))+(alu0+-31)):0.0f);\n  float val4 = ((14<alu0)?*(((device float*)(val0))+(alu0+-15)):0.0f);\n  *(buf1+lidx0) = (val1+val2+val3+val4);\n  threadgroup_barrier(mem_flags::mem_threadgroup);\n  *(buf0+0) = 0.0f;\n  for (int Lidx102 = 0; Lidx102 < 16; Lidx102++) {\n    float val5 = (*(buf1+Lidx102));\n    *(buf0+0) = ((*(buf0+0))+val5);\n  }\n  unsigned long val6 = (*(((device unsigned long*)(args_16))+0));\n  if ((lidx0==0)) {\n    *(((device float*)(val6))+gidx0) = (*(buf0+0));\n  }\n}"
112 Ops.PROGRAM dtypes.void [107, 110, 111] ProgramInfo(global_size=(64, 1, 1), local_size=(16, 1, 1), params=(%1, %23), globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
113 Ops.SINK dtypes.void [73, 112]

