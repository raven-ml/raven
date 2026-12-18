# tolk D88 D89 golden=f99029f1927e96083c9ad030e3688fea
0 Ops.STACK dtypes.void []
1 Ops.CONST dtypes.weakint [] 128
2 Ops.PARAM dtypes.f32 [1] ParamArg(slot=0, dtype=dtypes.f32)
3 Ops.CONST dtypes.weakint [] 8
4 Ops.CAST dtypes.i32 [3] dtypes.i32
5 Ops.SPECIAL dtypes.i32 [4] "gidx0"
6 Ops.CONST dtypes.weakint [] 4
7 Ops.CAST dtypes.i32 [6] dtypes.i32
8 Ops.SHL dtypes.i32 [5, 7]
9 Ops.SPECIAL dtypes.i32 [4] "lidx0"
10 Ops.ADD dtypes.i32 [8, 9]
11 Ops.INDEX dtypes.f32 [2, 10]
12 Ops.CONST dtypes.weakfloat [] 0.0
13 Ops.CAST dtypes.f32 [12] dtypes.f32
14 Ops.CONST dtypes.weakint [] 2
15 Ops.BUFFER dtypes.f32 [14] ParamArg(slot=1, dtype=dtypes.f32, addrspace=AddrSpace.REG)
16 Ops.AFTER dtypes.f32 [15, 5, 9]
17 Ops.CONST dtypes.weakint [] 0
18 Ops.CAST dtypes.i32 [17] dtypes.i32
19 Ops.INDEX dtypes.f32 [16, 18]
20 Ops.STORE dtypes.void [19, 13]
21 Ops.CONST dtypes.weakint [] 1
22 Ops.CAST dtypes.i32 [21] dtypes.i32
23 Ops.INDEX dtypes.f32 [16, 22]
24 Ops.STORE dtypes.void [23, 13]
25 Ops.CAST dtypes.i32 [1] dtypes.i32
26 Ops.RANGE dtypes.i32 [25] (AxisType.WEAK, 104)
27 Ops.AFTER dtypes.f32 [15, 20, 24, 26]
28 Ops.INDEX dtypes.f32 [27, 18]
29 Ops.LOAD dtypes.f32 [28]
30 Ops.CONST dtypes.weakint [] 2048
31 Ops.BUFFER dtypes.f32 [30] ParamArg(slot=3, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
32 Ops.SHL dtypes.i32 [9, 4]
33 Ops.SPECIAL dtypes.i32 [25] "lidx1"
34 Ops.SHL dtypes.i32 [33, 22]
35 Ops.ADD dtypes.i32 [32, 34]
36 Ops.CAST dtypes.i32 [14] dtypes.i32
37 Ops.SHRINK dtypes.f32 [31, 35, 36]
38 Ops.PARAM dtypes.f32 [1] ParamArg(slot=1, dtype=dtypes.f32)
39 Ops.INDEX dtypes.f32 [38, 33]
40 Ops.LOAD dtypes.f32 [39]
41 Ops.CONST dtypes.weakint [] 16384
42 Ops.PARAM dtypes.f32 [41] ParamArg(slot=2, dtype=dtypes.f32)
43 Ops.CONST dtypes.weakint [] 7
44 Ops.CAST dtypes.i32 [43] dtypes.i32
45 Ops.SHL dtypes.i32 [33, 44]
46 Ops.ADD dtypes.i32 [10, 45]
47 Ops.INDEX dtypes.f32 [42, 46]
48 Ops.LOAD dtypes.f32 [47]
49 Ops.MUL dtypes.f32 [40, 48]
50 Ops.ADD dtypes.i32 [46, 4]
51 Ops.INDEX dtypes.f32 [42, 50]
52 Ops.LOAD dtypes.f32 [51]
53 Ops.MUL dtypes.f32 [40, 52]
54 Ops.STACK dtypes.f32 [49, 53]
55 Ops.STORE dtypes.void [37, 54]
56 Ops.AFTER dtypes.void [0, 55]
57 Ops.BARRIER dtypes.void [56]
58 Ops.AFTER dtypes.f32 [31, 57]
59 Ops.SHL dtypes.i32 [26, 22]
60 Ops.ADD dtypes.i32 [32, 59]
61 Ops.SHRINK dtypes.f32 [58, 60, 36]
62 Ops.LOAD dtypes.f32 [61]
63 Ops.INDEX dtypes.f32 [62, 18]
64 Ops.ADD dtypes.f32 [29, 63]
65 Ops.STORE dtypes.void [28, 64]
66 Ops.INDEX dtypes.f32 [27, 22]
67 Ops.LOAD dtypes.f32 [66]
68 Ops.INDEX dtypes.f32 [62, 22]
69 Ops.ADD dtypes.f32 [67, 68]
70 Ops.STORE dtypes.void [66, 69]
71 Ops.AFTER dtypes.void [0, 65, 70]
72 Ops.END dtypes.void [71, 26]
73 Ops.AFTER dtypes.f32 [15, 72]
74 Ops.INDEX dtypes.f32 [73, 18]
75 Ops.LOAD dtypes.f32 [74]
76 Ops.CMPLT dtypes.bool [13, 75]
77 Ops.WHERE dtypes.f32 [76, 75, 13]
78 Ops.CMPEQ dtypes.bool [33, 18]
79 Ops.STORE dtypes.void [11, 77, 78]
80 Ops.ADD dtypes.i32 [10, 4]
81 Ops.INDEX dtypes.f32 [2, 80]
82 Ops.INDEX dtypes.f32 [73, 22]
83 Ops.LOAD dtypes.f32 [82]
84 Ops.CMPLT dtypes.bool [13, 83]
85 Ops.WHERE dtypes.f32 [84, 83, 13]
86 Ops.STORE dtypes.void [81, 85, 78]
87 Ops.AFTER dtypes.void [0, 79, 86]
88 Ops.SINK dtypes.void [87] KernelInfo(name="r_8_8_128_2", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(8, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=0, arg=(2, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=3, arg=(128, AxisType.LOCAL))), optimized=True)
89 Ops.CONST dtypes.weakint [] 24
90 Ops.PARAM dtypes.u8 [89] ParamArg(slot=0, dtype=dtypes.u8, name="args")
91 Ops.BITCAST dtypes.u64 [90] dtypes.u64
92 Ops.INDEX dtypes.u64 [91, 18]
93 Ops.LOAD dtypes.u64 [92]
94 Ops.REFPARAM dtypes.f32 [1, 93] ParamArg(slot=0, dtype=dtypes.f32)
95 Ops.INDEX dtypes.f32 [94, 10]
96 Ops.INDEX dtypes.u64 [91, 22]
97 Ops.LOAD dtypes.u64 [96]
98 Ops.REFPARAM dtypes.f32 [1, 97] ParamArg(slot=1, dtype=dtypes.f32)
99 Ops.INDEX dtypes.f32 [98, 33]
100 Ops.LOAD dtypes.f32 [99]
101 Ops.INDEX dtypes.u64 [91, 36]
102 Ops.LOAD dtypes.u64 [101]
103 Ops.REFPARAM dtypes.f32 [41, 102] ParamArg(slot=2, dtype=dtypes.f32)
104 Ops.INDEX dtypes.f32 [103, 46]
105 Ops.LOAD dtypes.f32 [104]
106 Ops.MUL dtypes.f32 [100, 105]
107 Ops.INDEX dtypes.f32 [103, 50]
108 Ops.LOAD dtypes.f32 [107]
109 Ops.MUL dtypes.f32 [100, 108]
110 Ops.STACK dtypes.f32 [106, 109]
111 Ops.STORE dtypes.void [37, 110]
112 Ops.AFTER dtypes.void [0, 111]
113 Ops.BARRIER dtypes.void [112]
114 Ops.AFTER dtypes.f32 [31, 113]
115 Ops.SHRINK dtypes.f32 [114, 60, 36]
116 Ops.LOAD dtypes.f32 [115]
117 Ops.INDEX dtypes.f32 [116, 18]
118 Ops.ADD dtypes.f32 [29, 117]
119 Ops.STORE dtypes.void [28, 118]
120 Ops.INDEX dtypes.f32 [116, 22]
121 Ops.ADD dtypes.f32 [67, 120]
122 Ops.STORE dtypes.void [66, 121]
123 Ops.AFTER dtypes.void [0, 119, 122]
124 Ops.END dtypes.void [123, 26]
125 Ops.AFTER dtypes.f32 [15, 124]
126 Ops.INDEX dtypes.f32 [125, 18]
127 Ops.LOAD dtypes.f32 [126]
128 Ops.CMPLT dtypes.bool [13, 127]
129 Ops.WHERE dtypes.f32 [128, 127, 13]
130 Ops.STORE dtypes.void [95, 129]
131 Ops.INDEX dtypes.f32 [94, 80]
132 Ops.INDEX dtypes.f32 [125, 22]
133 Ops.LOAD dtypes.f32 [132]
134 Ops.CMPLT dtypes.bool [13, 133]
135 Ops.WHERE dtypes.f32 [134, 133, 13]
136 Ops.STORE dtypes.void [131, 135]
137 Ops.AFTER dtypes.void [0, 130, 136]
138 Ops.SINK dtypes.void [137] KernelInfo(name="r_8_8_128_2", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(8, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=0, arg=(2, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=3, arg=(128, AxisType.LOCAL))), estimates=Estimates(ops=2154496, lds=8585728, mem=66560), optimized=True)
139 Ops.IF dtypes.void [78, 95]
140 Ops.ENDIF dtypes.void [139]
141 Ops.IF dtypes.void [78, 131]
142 Ops.ENDIF dtypes.void [141]
143 Ops.LINEAR dtypes.void [89, 90, 14, 15, 30, 31, 91, 21, 22, 96, 97, 1, 25, 33, 98, 99, 100, 36, 101, 102, 3, 4, 5, 6, 7, 8, 9, 10, 41, 103, 43, 44, 45, 46, 104, 105, 50, 107, 108, 0, 17, 18, 12, 13, 16, 19, 23, 32, 34, 35, 37, 106, 109, 110, 111, 112, 113, 114, 20, 24, 26, 27, 28, 29, 59, 60, 115, 116, 66, 67, 117, 118, 120, 121, 119, 122, 123, 124, 92, 93, 125, 126, 127, 132, 133, 94, 95, 128, 129, 78, 80, 131, 134, 135, 139, 130, 140, 141, 136, 142, 137, 138]
144 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nkernel void r_8_8_128_2(device unsigned char* args_24, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  float buf0[2];\n  threadgroup __attribute__((aligned(16))) float buf1[2048];\n  unsigned long val0 = (*(((device unsigned long*)(args_24))+1));\n  int lidx1 = lid.y; /* 128 */\n  float val1 = (*(((device float*)(val0))+lidx1));\n  unsigned long val2 = (*(((device unsigned long*)(args_24))+2));\n  int gidx0 = gid.x; /* 8 */\n  int lidx0 = lid.x; /* 8 */\n  int alu0 = ((gidx0<<4)+lidx0);\n  int alu1 = (alu0+(lidx1<<7));\n  float val3 = (*(((device float*)(val2))+alu1));\n  float val4 = (*(((device float*)(val2))+(alu1+8)));\n  int alu2 = (lidx0<<8);\n  *((threadgroup __attribute__((aligned(16))) float2*)((buf1+(alu2+(lidx1<<1))))) = float2((val1*val3),(val1*val4));\n  threadgroup_barrier(mem_flags::mem_threadgroup);\n  *(buf0+0) = 0.0f;\n  *(buf0+1) = 0.0f;\n  for (int Lidx104 = 0; Lidx104 < 128; Lidx104++) {\n    float2 val5 = (*((threadgroup __attribute__((aligned(16))) float2*)((buf1+(alu2+(Lidx104<<1))))));\n    *(buf0+0) = ((*(buf0+0))+val5.x);\n    *(buf0+1) = ((*(buf0+1))+val5.y);\n  }\n  unsigned long val6 = (*(((device unsigned long*)(args_24))+0));\n  float val7 = (*(buf0+0));\n  float val8 = (*(buf0+1));\n  float alu10 = ((({volatile float z = 0.0f; z;})<val7)?val7:0.0f);\n  bool alu11 = (lidx1==0);\n  float alu12 = ((({volatile float z = 0.0f; z;})<val8)?val8:0.0f);\n  if (alu11) {\n    *(((device float*)(val6))+alu0) = alu10;\n  }\n  if (alu11) {\n    *(((device float*)(val6))+(alu0+8)) = alu12;\n  }\n}"
145 Ops.PROGRAM dtypes.void [138, 143, 144] ProgramInfo(global_size=(8, 1, 1), local_size=(8, 128, 1), params=(%2, %38, %42), globals=(0, 1, 2), outs=(0,), ins=(1, 2), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
146 Ops.SINK dtypes.void [88, 145]

