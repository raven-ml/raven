# tolk D89 golden=c83a8b5c8444271f9b6d27cd829f761c
0 Ops.CONST dtypes.weakint [] 32
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.CONST dtypes.weakint [] 2
3 Ops.CAST dtypes.i32 [2] dtypes.i32
4 Ops.SPECIAL dtypes.i32 [3] "gidx0"
5 Ops.CONST dtypes.weakint [] 4
6 Ops.CAST dtypes.i32 [5] dtypes.i32
7 Ops.SHL dtypes.i32 [4, 6]
8 Ops.CONST dtypes.weakint [] 16
9 Ops.CAST dtypes.i32 [8] dtypes.i32
10 Ops.SPECIAL dtypes.i32 [9] "lidx0"
11 Ops.ADD dtypes.i32 [7, 10]
12 Ops.INDEX dtypes.f32 [1, 11]
13 Ops.CONST dtypes.weakint [] 1
14 Ops.BUFFER dtypes.f32 [13] ParamArg(slot=2, dtype=dtypes.f32, addrspace=AddrSpace.REG)
15 Ops.AFTER dtypes.f32 [14, 4, 10]
16 Ops.CONST dtypes.weakint [] 0
17 Ops.CAST dtypes.i32 [16] dtypes.i32
18 Ops.INDEX dtypes.f32 [15, 17]
19 Ops.CONST dtypes.weakfloat [] -inf
20 Ops.CAST dtypes.f32 [19] dtypes.f32
21 Ops.STORE dtypes.void [18, 20]
22 Ops.BUFFER dtypes.f32 [13] ParamArg(slot=3, dtype=dtypes.f32, addrspace=AddrSpace.REG)
23 Ops.SPECIAL dtypes.i32 [9] "lidx1"
24 Ops.AFTER dtypes.f32 [22, 4, 10, 23]
25 Ops.INDEX dtypes.f32 [24, 17]
26 Ops.STORE dtypes.void [25, 20]
27 Ops.RANGE dtypes.i32 [3] (AxisType.WEAK, 0)
28 Ops.AFTER dtypes.f32 [22, 26, 27]
29 Ops.INDEX dtypes.f32 [28, 17]
30 Ops.LOAD dtypes.f32 [29]
31 Ops.CONST dtypes.weakint [] 1024
32 Ops.PARAM dtypes.f32 [31] ParamArg(slot=1, dtype=dtypes.f32)
33 Ops.CONST dtypes.weakint [] 5
34 Ops.CAST dtypes.i32 [33] dtypes.i32
35 Ops.SHL dtypes.i32 [23, 34]
36 Ops.CONST dtypes.weakint [] 9
37 Ops.CAST dtypes.i32 [36] dtypes.i32
38 Ops.SHL dtypes.i32 [27, 37]
39 Ops.ADD dtypes.i32 [35, 38]
40 Ops.ADD dtypes.i32 [11, 39]
41 Ops.INDEX dtypes.f32 [32, 40]
42 Ops.LOAD dtypes.f32 [41]
43 Ops.CMPLT dtypes.bool [30, 42]
44 Ops.WHERE dtypes.f32 [43, 42, 30]
45 Ops.STORE dtypes.void [29, 44]
46 Ops.END dtypes.void [45, 27]
47 Ops.AFTER dtypes.i32 [9, 46]
48 Ops.RANGE dtypes.i32 [47] (AxisType.WEAK, 103)
49 Ops.AFTER dtypes.f32 [14, 21, 48]
50 Ops.INDEX dtypes.f32 [49, 17]
51 Ops.LOAD dtypes.f32 [50]
52 Ops.CONST dtypes.weakint [] 256
53 Ops.BUFFER dtypes.f32 [52] ParamArg(slot=5, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
54 Ops.SHL dtypes.i32 [10, 6]
55 Ops.ADD dtypes.i32 [54, 23]
56 Ops.INDEX dtypes.f32 [53, 55]
57 Ops.AFTER dtypes.f32 [22, 46]
58 Ops.INDEX dtypes.f32 [57, 17]
59 Ops.LOAD dtypes.f32 [58]
60 Ops.STORE dtypes.void [56, 59]
61 Ops.BARRIER dtypes.void [60]
62 Ops.AFTER dtypes.f32 [53, 61]
63 Ops.ADD dtypes.i32 [54, 48]
64 Ops.INDEX dtypes.f32 [62, 63]
65 Ops.LOAD dtypes.f32 [64]
66 Ops.CMPLT dtypes.bool [51, 65]
67 Ops.WHERE dtypes.f32 [66, 65, 51]
68 Ops.STORE dtypes.void [50, 67]
69 Ops.END dtypes.void [68, 48]
70 Ops.AFTER dtypes.f32 [14, 69]
71 Ops.INDEX dtypes.f32 [70, 17]
72 Ops.LOAD dtypes.f32 [71]
73 Ops.CMPEQ dtypes.bool [23, 17]
74 Ops.STORE dtypes.void [12, 72, 73]
75 Ops.SINK dtypes.void [74] KernelInfo(name="r_2_16_16_2", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=2, arg=(16, AxisType.LOCAL))), optimized=True)
76 Ops.PARAM dtypes.u8 [8] ParamArg(slot=0, dtype=dtypes.u8, name="args")
77 Ops.BITCAST dtypes.u64 [76] dtypes.u64
78 Ops.INDEX dtypes.u64 [77, 17]
79 Ops.LOAD dtypes.u64 [78]
80 Ops.REFPARAM dtypes.f32 [0, 79] ParamArg(slot=0, dtype=dtypes.f32)
81 Ops.INDEX dtypes.f32 [80, 11]
82 Ops.CAST dtypes.i32 [13] dtypes.i32
83 Ops.INDEX dtypes.u64 [77, 82]
84 Ops.LOAD dtypes.u64 [83]
85 Ops.REFPARAM dtypes.f32 [31, 84] ParamArg(slot=1, dtype=dtypes.f32)
86 Ops.INDEX dtypes.f32 [85, 40]
87 Ops.LOAD dtypes.f32 [86]
88 Ops.CMPLT dtypes.bool [30, 87]
89 Ops.WHERE dtypes.f32 [88, 87, 30]
90 Ops.STORE dtypes.void [29, 89]
91 Ops.END dtypes.void [90, 27]
92 Ops.AFTER dtypes.i32 [9, 91]
93 Ops.RANGE dtypes.i32 [92] (AxisType.WEAK, 103)
94 Ops.AFTER dtypes.f32 [14, 21, 93]
95 Ops.INDEX dtypes.f32 [94, 17]
96 Ops.LOAD dtypes.f32 [95]
97 Ops.AFTER dtypes.f32 [22, 91]
98 Ops.INDEX dtypes.f32 [97, 17]
99 Ops.LOAD dtypes.f32 [98]
100 Ops.STORE dtypes.void [56, 99]
101 Ops.BARRIER dtypes.void [100]
102 Ops.AFTER dtypes.f32 [53, 101]
103 Ops.ADD dtypes.i32 [54, 93]
104 Ops.INDEX dtypes.f32 [102, 103]
105 Ops.LOAD dtypes.f32 [104]
106 Ops.CMPLT dtypes.bool [96, 105]
107 Ops.WHERE dtypes.f32 [106, 105, 96]
108 Ops.STORE dtypes.void [95, 107]
109 Ops.END dtypes.void [108, 93]
110 Ops.AFTER dtypes.f32 [14, 109]
111 Ops.INDEX dtypes.f32 [110, 17]
112 Ops.LOAD dtypes.f32 [111]
113 Ops.STORE dtypes.void [81, 112]
114 Ops.SINK dtypes.void [113] KernelInfo(name="r_2_16_16_2", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=2, arg=(16, AxisType.LOCAL))), estimates=Estimates(ops=18944, lds=40960, mem=4224), optimized=True)
115 Ops.IF dtypes.void [73, 81]
116 Ops.ENDIF dtypes.void [115]
117 Ops.LINEAR dtypes.void [8, 76, 13, 14, 22, 52, 53, 77, 82, 83, 84, 16, 17, 2, 3, 4, 5, 6, 7, 9, 10, 11, 19, 20, 23, 24, 25, 31, 85, 33, 34, 35, 36, 37, 26, 27, 28, 29, 30, 38, 39, 40, 86, 87, 88, 89, 90, 91, 97, 98, 99, 15, 18, 92, 54, 55, 56, 100, 101, 102, 21, 93, 94, 95, 96, 103, 104, 105, 106, 107, 108, 109, 78, 79, 110, 111, 112, 0, 80, 81, 73, 115, 113, 116, 114]
118 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nkernel void r_2_16_16_2(device unsigned char* args_16, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  float buf0[1];\n  float buf1[1];\n  threadgroup __attribute__((aligned(16))) float buf2[256];\n  unsigned long val0 = (*(((device unsigned long*)(args_16))+1));\n  int gidx0 = gid.x; /* 2 */\n  int lidx0 = lid.x; /* 16 */\n  int alu0 = ((gidx0<<4)+lidx0);\n  int lidx1 = lid.y; /* 16 */\n  *(buf1+0) = ((float)(-INFINITY));\n  for (int Lidx0 = 0; Lidx0 < 2; Lidx0++) {\n    float val1 = (*(buf1+0));\n    float val2 = (*(((device float*)(val0))+(alu0+((lidx1<<5)+(Lidx0<<9)))));\n    float alu2 = ((val1<val2)?val2:val1);\n    *(buf1+0) = alu2;\n  }\n  int alu5 = (lidx0<<4);\n  *(buf2+(alu5+lidx1)) = (*(buf1+0));\n  threadgroup_barrier(mem_flags::mem_threadgroup);\n  *(buf0+0) = ((float)(-INFINITY));\n  for (int Lidx103 = 0; Lidx103 < 16; Lidx103++) {\n    float val3 = (*(buf0+0));\n    float val4 = (*(buf2+(alu5+Lidx103)));\n    float alu9 = ((val3<val4)?val4:val3);\n    *(buf0+0) = alu9;\n  }\n  unsigned long val5 = (*(((device unsigned long*)(args_16))+0));\n  if ((lidx1==0)) {\n    *(((device float*)(val5))+alu0) = (*(buf0+0));\n  }\n}"
119 Ops.PROGRAM dtypes.void [114, 117, 118] ProgramInfo(global_size=(2, 1, 1), local_size=(16, 16, 1), params=(%1, %32), globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
120 Ops.SINK dtypes.void [75, 119]

