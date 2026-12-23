# tolk D89 D563 D735 golden=c7ccad0d541b605a3f358fab2a9b1cbf
0 Ops.CONST dtypes.weakint [] 64
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.CONST dtypes.weakint [] 16
3 Ops.CAST dtypes.i32 [2] dtypes.i32
4 Ops.SPECIAL dtypes.i32 [3] "lidx0"
5 Ops.AFTER dtypes.f32 [1, 4]
6 Ops.CAST dtypes.i32 [0] dtypes.i32
7 Ops.SPECIAL dtypes.i32 [6] "gidx0"
8 Ops.INDEX dtypes.f32 [5, 7]
9 Ops.CONST dtypes.weakint [] 1
10 Ops.BUFFER dtypes.f32 [9] ParamArg(slot=1, dtype=dtypes.f32, addrspace=AddrSpace.REG)
11 Ops.CONST dtypes.weakint [] 0
12 Ops.CAST dtypes.i32 [11] dtypes.i32
13 Ops.CMPEQ dtypes.bool [4, 12]
14 Ops.CAST dtypes.i32 [9] dtypes.i32
15 Ops.WHERE dtypes.i32 [13, 14, 12]
16 Ops.BUFFER dtypes.f32 [2] ParamArg(slot=3, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
17 Ops.INDEX dtypes.f32 [16, 4]
18 Ops.PARAM dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32)
19 Ops.ADD dtypes.i32 [7, 4]
20 Ops.CONST dtypes.weakint [] -63
21 Ops.CAST dtypes.i32 [20] dtypes.i32
22 Ops.ADD dtypes.i32 [19, 21]
23 Ops.INDEX dtypes.f32 [18, 22]
24 Ops.CONST dtypes.weakfloat [] 0.0
25 Ops.CAST dtypes.f32 [24] dtypes.f32
26 Ops.CONST dtypes.weakint [] 62
27 Ops.CAST dtypes.i32 [26] dtypes.i32
28 Ops.CMPLT dtypes.bool [27, 19]
29 Ops.LOAD dtypes.f32 [23, 25, 28]
30 Ops.CONST dtypes.weakint [] -47
31 Ops.CAST dtypes.i32 [30] dtypes.i32
32 Ops.ADD dtypes.i32 [19, 31]
33 Ops.INDEX dtypes.f32 [18, 32]
34 Ops.CONST dtypes.weakint [] 46
35 Ops.CAST dtypes.i32 [34] dtypes.i32
36 Ops.CMPLT dtypes.bool [35, 19]
37 Ops.LOAD dtypes.f32 [33, 25, 36]
38 Ops.ADD dtypes.f32 [29, 37]
39 Ops.CONST dtypes.weakint [] -31
40 Ops.CAST dtypes.i32 [39] dtypes.i32
41 Ops.ADD dtypes.i32 [19, 40]
42 Ops.INDEX dtypes.f32 [18, 41]
43 Ops.CONST dtypes.weakint [] 30
44 Ops.CAST dtypes.i32 [43] dtypes.i32
45 Ops.CMPLT dtypes.bool [44, 19]
46 Ops.LOAD dtypes.f32 [42, 25, 45]
47 Ops.ADD dtypes.f32 [38, 46]
48 Ops.CONST dtypes.weakint [] -15
49 Ops.CAST dtypes.i32 [48] dtypes.i32
50 Ops.ADD dtypes.i32 [19, 49]
51 Ops.INDEX dtypes.f32 [18, 50]
52 Ops.CONST dtypes.weakint [] 14
53 Ops.CAST dtypes.i32 [52] dtypes.i32
54 Ops.CMPLT dtypes.bool [53, 19]
55 Ops.LOAD dtypes.f32 [51, 25, 54]
56 Ops.ADD dtypes.f32 [47, 55]
57 Ops.STORE dtypes.void [17, 56]
58 Ops.BARRIER dtypes.void [57]
59 Ops.AFTER dtypes.i32 [15, 7, 4, 58]
60 Ops.RANGE dtypes.i32 [59] (AxisType.LOOP, 103)
61 Ops.AFTER dtypes.f32 [10, 7, 60]
62 Ops.INDEX dtypes.f32 [61, 12]
63 Ops.STORE dtypes.void [62, 25]
64 Ops.AFTER dtypes.i32 [3, 60]
65 Ops.AFTER dtypes.i32 [64, 60]
66 Ops.RANGE dtypes.i32 [65] (AxisType.WEAK, 102)
67 Ops.AFTER dtypes.f32 [10, 63, 66]
68 Ops.INDEX dtypes.f32 [67, 12]
69 Ops.LOAD dtypes.f32 [68]
70 Ops.AFTER dtypes.f32 [16, 58]
71 Ops.INDEX dtypes.f32 [70, 66]
72 Ops.LOAD dtypes.f32 [71]
73 Ops.ADD dtypes.f32 [69, 72]
74 Ops.STORE dtypes.void [68, 73]
75 Ops.END dtypes.void [74, 66]
76 Ops.AFTER dtypes.f32 [10, 75]
77 Ops.INDEX dtypes.f32 [76, 12]
78 Ops.LOAD dtypes.f32 [77]
79 Ops.STORE dtypes.void [8, 78]
80 Ops.END dtypes.void [79, 60]
81 Ops.SINK dtypes.void [80] KernelInfo(name="r_64_16_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=2, arg=(0, AxisType.UPCAST))), optimized=True)
82 Ops.PARAM dtypes.u8 [2] ParamArg(slot=0, dtype=dtypes.u8, name="args")
83 Ops.BITCAST dtypes.u64 [82] dtypes.u64
84 Ops.INDEX dtypes.u64 [83, 12]
85 Ops.LOAD dtypes.u64 [84]
86 Ops.REFPARAM dtypes.f32 [0, 85] ParamArg(slot=0, dtype=dtypes.f32)
87 Ops.AFTER dtypes.f32 [86, 4]
88 Ops.INDEX dtypes.f32 [87, 7]
89 Ops.INDEX dtypes.u64 [83, 14]
90 Ops.LOAD dtypes.u64 [89]
91 Ops.REFPARAM dtypes.f32 [0, 90] ParamArg(slot=1, dtype=dtypes.f32)
92 Ops.INDEX dtypes.f32 [91, 22]
93 Ops.LOAD dtypes.f32 [92, 25, 28]
94 Ops.INDEX dtypes.f32 [91, 32]
95 Ops.LOAD dtypes.f32 [94, 25, 36]
96 Ops.ADD dtypes.f32 [93, 95]
97 Ops.INDEX dtypes.f32 [91, 41]
98 Ops.LOAD dtypes.f32 [97, 25, 45]
99 Ops.ADD dtypes.f32 [96, 98]
100 Ops.INDEX dtypes.f32 [91, 50]
101 Ops.LOAD dtypes.f32 [100, 25, 54]
102 Ops.ADD dtypes.f32 [99, 101]
103 Ops.STORE dtypes.void [17, 102]
104 Ops.BARRIER dtypes.void [103]
105 Ops.AFTER dtypes.i32 [15, 7, 4, 104]
106 Ops.RANGE dtypes.i32 [105] (AxisType.LOOP, 103)
107 Ops.AFTER dtypes.f32 [10, 7, 106]
108 Ops.INDEX dtypes.f32 [107, 12]
109 Ops.STORE dtypes.void [108, 25]
110 Ops.AFTER dtypes.i32 [3, 106]
111 Ops.AFTER dtypes.i32 [110, 106]
112 Ops.RANGE dtypes.i32 [111] (AxisType.WEAK, 102)
113 Ops.AFTER dtypes.f32 [10, 109, 112]
114 Ops.INDEX dtypes.f32 [113, 12]
115 Ops.LOAD dtypes.f32 [114]
116 Ops.AFTER dtypes.f32 [16, 104]
117 Ops.INDEX dtypes.f32 [116, 112]
118 Ops.LOAD dtypes.f32 [117]
119 Ops.ADD dtypes.f32 [115, 118]
120 Ops.STORE dtypes.void [114, 119]
121 Ops.END dtypes.void [120, 112]
122 Ops.AFTER dtypes.f32 [10, 121]
123 Ops.INDEX dtypes.f32 [122, 12]
124 Ops.LOAD dtypes.f32 [123]
125 Ops.STORE dtypes.void [88, 124]
126 Ops.END dtypes.void [125, 106]
127 Ops.SINK dtypes.void [126] KernelInfo(name="r_64_16_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=2, arg=(0, AxisType.UPCAST))), estimates=Estimates(ops=25600, lds=90112, mem=512), optimized=True)
128 Ops.LINEAR dtypes.void [2, 82, 9, 10, 16, 83, 11, 12, 84, 85, 14, 89, 90, 0, 3, 4, 6, 7, 91, 19, 20, 21, 22, 92, 24, 25, 26, 27, 28, 93, 30, 31, 32, 94, 34, 35, 36, 95, 39, 40, 41, 97, 43, 44, 45, 98, 48, 49, 50, 100, 52, 53, 54, 101, 86, 87, 88, 13, 15, 17, 96, 99, 102, 103, 104, 105, 116, 106, 107, 108, 110, 111, 109, 112, 113, 114, 115, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127]
129 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nkernel void r_64_16_4(device unsigned char* args_16, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  float buf0[1];\n  threadgroup __attribute__((aligned(16))) float buf1[16];\n  unsigned long val0 = (*(((device unsigned long*)(args_16))+0));\n  unsigned long val1 = (*(((device unsigned long*)(args_16))+1));\n  int lidx0 = lid.x; /* 16 */\n  int gidx0 = gid.x; /* 64 */\n  int alu0 = (gidx0+lidx0);\n  float val2 = ((62<alu0)?*(((device float*)(val1))+(alu0+-63)):0.0f);\n  float val3 = ((46<alu0)?*(((device float*)(val1))+(alu0+-47)):0.0f);\n  float val4 = ((30<alu0)?*(((device float*)(val1))+(alu0+-31)):0.0f);\n  float val5 = ((14<alu0)?*(((device float*)(val1))+(alu0+-15)):0.0f);\n  int alu1 = ((lidx0==0)?1:0);\n  *(buf1+lidx0) = (val2+val3+val4+val5);\n  threadgroup_barrier(mem_flags::mem_threadgroup);\n  for (int Lidx103 = 0; Lidx103 < alu1; Lidx103++) {\n    *(buf0+0) = 0.0f;\n    for (int Lidx102 = 0; Lidx102 < 16; Lidx102++) {\n      float val6 = (*(buf1+Lidx102));\n      *(buf0+0) = ((*(buf0+0))+val6);\n    }\n    *(((device float*)(val0))+gidx0) = (*(buf0+0));\n  }\n}"
130 Ops.PROGRAM dtypes.void [127, 128, 129] ProgramInfo(global_size=(64, 1, 1), local_size=(16, 1, 1), params=(%1, %18), globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
131 Ops.SINK dtypes.void [81, 130]

