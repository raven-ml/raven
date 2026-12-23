# tolk D89 D563 D735 golden=6952c924a341efca7eee6f1444d1c6b0
0 Ops.CONST dtypes.weakint [] 1
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32)
2 Ops.CONST dtypes.weakint [] 16
3 Ops.CAST dtypes.i32 [2] dtypes.i32
4 Ops.SPECIAL dtypes.i32 [3] "lidx0"
5 Ops.AFTER dtypes.f32 [1, 4]
6 Ops.CONST dtypes.weakint [] 0
7 Ops.CAST dtypes.i32 [6] dtypes.i32
8 Ops.INDEX dtypes.f32 [5, 7]
9 Ops.BUFFER dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32, addrspace=AddrSpace.REG)
10 Ops.CMPEQ dtypes.bool [4, 7]
11 Ops.CAST dtypes.i32 [0] dtypes.i32
12 Ops.WHERE dtypes.i32 [10, 11, 7]
13 Ops.BUFFER dtypes.f32 [2] ParamArg(slot=3, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
14 Ops.INDEX dtypes.f32 [13, 4]
15 Ops.CONST dtypes.weakint [] 64
16 Ops.PARAM dtypes.f32 [15] ParamArg(slot=0, dtype=dtypes.f32)
17 Ops.INDEX dtypes.f32 [16, 4]
18 Ops.LOAD dtypes.f32 [17]
19 Ops.ADD dtypes.i32 [4, 3]
20 Ops.INDEX dtypes.f32 [16, 19]
21 Ops.LOAD dtypes.f32 [20]
22 Ops.CMPLT dtypes.bool [18, 21]
23 Ops.WHERE dtypes.f32 [22, 21, 18]
24 Ops.CONST dtypes.weakint [] 32
25 Ops.CAST dtypes.i32 [24] dtypes.i32
26 Ops.ADD dtypes.i32 [4, 25]
27 Ops.INDEX dtypes.f32 [16, 26]
28 Ops.LOAD dtypes.f32 [27]
29 Ops.CMPLT dtypes.bool [23, 28]
30 Ops.WHERE dtypes.f32 [29, 28, 23]
31 Ops.CONST dtypes.weakint [] 48
32 Ops.CAST dtypes.i32 [31] dtypes.i32
33 Ops.ADD dtypes.i32 [4, 32]
34 Ops.INDEX dtypes.f32 [16, 33]
35 Ops.LOAD dtypes.f32 [34]
36 Ops.CMPLT dtypes.bool [30, 35]
37 Ops.WHERE dtypes.f32 [36, 35, 30]
38 Ops.STORE dtypes.void [14, 37]
39 Ops.BARRIER dtypes.void [38]
40 Ops.AFTER dtypes.i32 [12, 4, 39]
41 Ops.RANGE dtypes.i32 [40] (AxisType.LOOP, 102)
42 Ops.AFTER dtypes.f32 [9, 41]
43 Ops.INDEX dtypes.f32 [42, 7]
44 Ops.CONST dtypes.weakfloat [] -inf
45 Ops.CAST dtypes.f32 [44] dtypes.f32
46 Ops.STORE dtypes.void [43, 45]
47 Ops.AFTER dtypes.i32 [3, 41]
48 Ops.AFTER dtypes.i32 [47, 41]
49 Ops.RANGE dtypes.i32 [48] (AxisType.WEAK, 101)
50 Ops.AFTER dtypes.f32 [9, 46, 49]
51 Ops.INDEX dtypes.f32 [50, 7]
52 Ops.LOAD dtypes.f32 [51]
53 Ops.AFTER dtypes.f32 [13, 39]
54 Ops.INDEX dtypes.f32 [53, 49]
55 Ops.LOAD dtypes.f32 [54]
56 Ops.CMPLT dtypes.bool [52, 55]
57 Ops.WHERE dtypes.f32 [56, 55, 52]
58 Ops.STORE dtypes.void [51, 57]
59 Ops.END dtypes.void [58, 49]
60 Ops.AFTER dtypes.f32 [9, 59]
61 Ops.INDEX dtypes.f32 [60, 7]
62 Ops.LOAD dtypes.f32 [61]
63 Ops.STORE dtypes.void [8, 62]
64 Ops.END dtypes.void [63, 41]
65 Ops.SINK dtypes.void [64] KernelInfo(name="max_reduce", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=1, arg=(0, AxisType.UPCAST))), optimized=True)
66 Ops.PARAM dtypes.u8 [2] ParamArg(slot=0, dtype=dtypes.u8, name="args")
67 Ops.BITCAST dtypes.u64 [66] dtypes.u64
68 Ops.INDEX dtypes.u64 [67, 11]
69 Ops.LOAD dtypes.u64 [68]
70 Ops.REFPARAM dtypes.f32 [0, 69] ParamArg(slot=1, dtype=dtypes.f32)
71 Ops.AFTER dtypes.f32 [70, 4]
72 Ops.INDEX dtypes.f32 [71, 7]
73 Ops.INDEX dtypes.u64 [67, 7]
74 Ops.LOAD dtypes.u64 [73]
75 Ops.REFPARAM dtypes.f32 [15, 74] ParamArg(slot=0, dtype=dtypes.f32)
76 Ops.INDEX dtypes.f32 [75, 4]
77 Ops.LOAD dtypes.f32 [76]
78 Ops.INDEX dtypes.f32 [75, 19]
79 Ops.LOAD dtypes.f32 [78]
80 Ops.CMPLT dtypes.bool [77, 79]
81 Ops.WHERE dtypes.f32 [80, 79, 77]
82 Ops.INDEX dtypes.f32 [75, 26]
83 Ops.LOAD dtypes.f32 [82]
84 Ops.CMPLT dtypes.bool [81, 83]
85 Ops.WHERE dtypes.f32 [84, 83, 81]
86 Ops.INDEX dtypes.f32 [75, 33]
87 Ops.LOAD dtypes.f32 [86]
88 Ops.CMPLT dtypes.bool [85, 87]
89 Ops.WHERE dtypes.f32 [88, 87, 85]
90 Ops.STORE dtypes.void [14, 89]
91 Ops.BARRIER dtypes.void [90]
92 Ops.AFTER dtypes.i32 [12, 4, 91]
93 Ops.RANGE dtypes.i32 [92] (AxisType.LOOP, 102)
94 Ops.AFTER dtypes.f32 [9, 93]
95 Ops.INDEX dtypes.f32 [94, 7]
96 Ops.STORE dtypes.void [95, 45]
97 Ops.AFTER dtypes.i32 [3, 93]
98 Ops.AFTER dtypes.i32 [97, 93]
99 Ops.RANGE dtypes.i32 [98] (AxisType.WEAK, 101)
100 Ops.AFTER dtypes.f32 [9, 96, 99]
101 Ops.INDEX dtypes.f32 [100, 7]
102 Ops.LOAD dtypes.f32 [101]
103 Ops.AFTER dtypes.f32 [13, 91]
104 Ops.INDEX dtypes.f32 [103, 99]
105 Ops.LOAD dtypes.f32 [104]
106 Ops.CMPLT dtypes.bool [102, 105]
107 Ops.WHERE dtypes.f32 [106, 105, 102]
108 Ops.STORE dtypes.void [101, 107]
109 Ops.END dtypes.void [108, 99]
110 Ops.AFTER dtypes.f32 [9, 109]
111 Ops.INDEX dtypes.f32 [110, 7]
112 Ops.LOAD dtypes.f32 [111]
113 Ops.STORE dtypes.void [72, 112]
114 Ops.END dtypes.void [113, 93]
115 Ops.SINK dtypes.void [114] KernelInfo(name="max_reduce", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=1, arg=(0, AxisType.UPCAST))), estimates=Estimates(ops=640, lds=1408, mem=260), optimized=True)
116 Ops.LINEAR dtypes.void [2, 66, 0, 9, 13, 67, 11, 68, 69, 6, 7, 73, 74, 3, 4, 15, 75, 76, 77, 19, 78, 79, 24, 25, 26, 82, 83, 31, 32, 33, 86, 87, 70, 71, 72, 10, 12, 14, 80, 81, 84, 85, 88, 89, 90, 91, 92, 44, 45, 103, 93, 94, 95, 97, 98, 96, 99, 100, 101, 102, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115]
117 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nkernel void max_reduce(device unsigned char* args_16, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  float buf0[1];\n  threadgroup __attribute__((aligned(16))) float buf1[16];\n  unsigned long val0 = (*(((device unsigned long*)(args_16))+1));\n  unsigned long val1 = (*(((device unsigned long*)(args_16))+0));\n  int lidx0 = lid.x; /* 16 */\n  float val2 = (*(((device float*)(val1))+lidx0));\n  float val3 = (*(((device float*)(val1))+(lidx0+16)));\n  float val4 = (*(((device float*)(val1))+(lidx0+32)));\n  float val5 = (*(((device float*)(val1))+(lidx0+48)));\n  int alu0 = ((lidx0==0)?1:0);\n  float alu1 = ((val2<val3)?val3:val2);\n  float alu2 = ((alu1<val4)?val4:alu1);\n  float alu3 = ((alu2<val5)?val5:alu2);\n  *(buf1+lidx0) = alu3;\n  threadgroup_barrier(mem_flags::mem_threadgroup);\n  for (int Lidx102 = 0; Lidx102 < alu0; Lidx102++) {\n    *(buf0+0) = ((float)(-INFINITY));\n    for (int Lidx101 = 0; Lidx101 < 16; Lidx101++) {\n      float val6 = (*(buf0+0));\n      float val7 = (*(buf1+Lidx101));\n      float alu7 = ((val6<val7)?val7:val6);\n      *(buf0+0) = alu7;\n    }\n    *(((device float*)(val0))+0) = (*(buf0+0));\n  }\n}"
118 Ops.PROGRAM dtypes.void [115, 116, 117] ProgramInfo(local_size=(16, 1, 1), params=(%16, %1), globals=(0, 1), outs=(1,), ins=(0,), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
119 Ops.SINK dtypes.void [65, 118]

