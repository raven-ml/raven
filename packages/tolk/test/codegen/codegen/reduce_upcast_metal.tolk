# tolk D88 D89 D563 golden=747fd14e1cd4ba83962f120f58ea6717
0 Ops.CONST dtypes.weakint [] 4
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.CONST dtypes.weakint [] 2
3 Ops.CAST dtypes.i32 [2] dtypes.i32
4 Ops.SPECIAL dtypes.i32 [3] "lidx0"
5 Ops.AFTER dtypes.f32 [1, 4]
6 Ops.CAST dtypes.i32 [0] dtypes.i32
7 Ops.SPECIAL dtypes.i32 [6] "lidx1"
8 Ops.INDEX dtypes.f32 [5, 7]
9 Ops.CONST dtypes.weakfloat [] 0.0
10 Ops.CAST dtypes.f32 [9] dtypes.f32
11 Ops.CONST dtypes.weakint [] 1
12 Ops.BUFFER dtypes.f32 [11] ParamArg(slot=1, dtype=dtypes.f32, addrspace=AddrSpace.REG)
13 Ops.CONST dtypes.weakint [] 0
14 Ops.CAST dtypes.i32 [13] dtypes.i32
15 Ops.CMPEQ dtypes.bool [4, 14]
16 Ops.CAST dtypes.i32 [11] dtypes.i32
17 Ops.WHERE dtypes.i32 [15, 16, 14]
18 Ops.CONST dtypes.weakint [] 8
19 Ops.BUFFER dtypes.f32 [18] ParamArg(slot=3, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
20 Ops.SHL dtypes.i32 [7, 16]
21 Ops.ADD dtypes.i32 [20, 4]
22 Ops.INDEX dtypes.f32 [19, 21]
23 Ops.CONST dtypes.weakint [] 3
24 Ops.PARAM dtypes.f32 [23] ParamArg(slot=1, dtype=dtypes.f32)
25 Ops.ADD dtypes.i32 [4, 7]
26 Ops.CONST dtypes.weakint [] -1
27 Ops.CAST dtypes.i32 [26] dtypes.i32
28 Ops.ADD dtypes.i32 [25, 27]
29 Ops.INDEX dtypes.f32 [24, 28]
30 Ops.CMPLT dtypes.bool [14, 25]
31 Ops.CMPLT dtypes.bool [25, 6]
32 Ops.AND dtypes.bool [30, 31]
33 Ops.LOAD dtypes.f32 [29, 10, 32]
34 Ops.PARAM dtypes.f32 [2] ParamArg(slot=2, dtype=dtypes.f32)
35 Ops.INDEX dtypes.f32 [34, 4]
36 Ops.LOAD dtypes.f32 [35]
37 Ops.MUL dtypes.f32 [33, 36]
38 Ops.STORE dtypes.void [22, 37]
39 Ops.BARRIER dtypes.void [38]
40 Ops.AFTER dtypes.i32 [17, 7, 4, 39]
41 Ops.RANGE dtypes.i32 [40] (AxisType.LOOP, 103)
42 Ops.AFTER dtypes.f32 [12, 7, 41]
43 Ops.INDEX dtypes.f32 [42, 14]
44 Ops.STORE dtypes.void [43, 10]
45 Ops.AFTER dtypes.i32 [3, 41]
46 Ops.AFTER dtypes.i32 [45, 41]
47 Ops.RANGE dtypes.i32 [46] (AxisType.WEAK, 102)
48 Ops.AFTER dtypes.f32 [12, 44, 47]
49 Ops.INDEX dtypes.f32 [48, 14]
50 Ops.LOAD dtypes.f32 [49]
51 Ops.AFTER dtypes.f32 [19, 39]
52 Ops.ADD dtypes.i32 [20, 47]
53 Ops.INDEX dtypes.f32 [51, 52]
54 Ops.LOAD dtypes.f32 [53]
55 Ops.ADD dtypes.f32 [50, 54]
56 Ops.STORE dtypes.void [49, 55]
57 Ops.END dtypes.void [56, 47]
58 Ops.AFTER dtypes.f32 [12, 57]
59 Ops.INDEX dtypes.f32 [58, 14]
60 Ops.LOAD dtypes.f32 [59]
61 Ops.CMPLT dtypes.bool [10, 60]
62 Ops.WHERE dtypes.f32 [61, 60, 10]
63 Ops.STORE dtypes.void [8, 62]
64 Ops.END dtypes.void [63, 41]
65 Ops.SINK dtypes.void [64] KernelInfo(name="r_2_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(2, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.LOCAL))), optimized=True)
66 Ops.CONST dtypes.weakint [] 24
67 Ops.PARAM dtypes.u8 [66] ParamArg(slot=0, dtype=dtypes.u8, name="args")
68 Ops.BITCAST dtypes.u64 [67] dtypes.u64
69 Ops.INDEX dtypes.u64 [68, 14]
70 Ops.LOAD dtypes.u64 [69]
71 Ops.REFPARAM dtypes.f32 [0, 70] ParamArg(slot=0, dtype=dtypes.f32)
72 Ops.AFTER dtypes.f32 [71, 4]
73 Ops.INDEX dtypes.f32 [72, 7]
74 Ops.INDEX dtypes.u64 [68, 16]
75 Ops.LOAD dtypes.u64 [74]
76 Ops.REFPARAM dtypes.f32 [23, 75] ParamArg(slot=1, dtype=dtypes.f32)
77 Ops.INDEX dtypes.f32 [76, 28]
78 Ops.LOAD dtypes.f32 [77, 10, 32]
79 Ops.INDEX dtypes.u64 [68, 3]
80 Ops.LOAD dtypes.u64 [79]
81 Ops.REFPARAM dtypes.f32 [2, 80] ParamArg(slot=2, dtype=dtypes.f32)
82 Ops.INDEX dtypes.f32 [81, 4]
83 Ops.LOAD dtypes.f32 [82]
84 Ops.MUL dtypes.f32 [78, 83]
85 Ops.STORE dtypes.void [22, 84]
86 Ops.BARRIER dtypes.void [85]
87 Ops.AFTER dtypes.i32 [17, 7, 4, 86]
88 Ops.RANGE dtypes.i32 [87] (AxisType.LOOP, 103)
89 Ops.AFTER dtypes.f32 [12, 7, 88]
90 Ops.INDEX dtypes.f32 [89, 14]
91 Ops.STORE dtypes.void [90, 10]
92 Ops.AFTER dtypes.i32 [3, 88]
93 Ops.AFTER dtypes.i32 [92, 88]
94 Ops.RANGE dtypes.i32 [93] (AxisType.WEAK, 102)
95 Ops.AFTER dtypes.f32 [12, 91, 94]
96 Ops.INDEX dtypes.f32 [95, 14]
97 Ops.LOAD dtypes.f32 [96]
98 Ops.AFTER dtypes.f32 [19, 86]
99 Ops.ADD dtypes.i32 [20, 94]
100 Ops.INDEX dtypes.f32 [98, 99]
101 Ops.LOAD dtypes.f32 [100]
102 Ops.ADD dtypes.f32 [97, 101]
103 Ops.STORE dtypes.void [96, 102]
104 Ops.END dtypes.void [103, 94]
105 Ops.AFTER dtypes.f32 [12, 104]
106 Ops.INDEX dtypes.f32 [105, 14]
107 Ops.LOAD dtypes.f32 [106]
108 Ops.CMPLT dtypes.bool [10, 107]
109 Ops.WHERE dtypes.f32 [108, 107, 10]
110 Ops.STORE dtypes.void [73, 109]
111 Ops.END dtypes.void [110, 88]
112 Ops.SINK dtypes.void [111] KernelInfo(name="r_2_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(2, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.LOCAL))), estimates=Estimates(ops=80, lds=192, mem=36), optimized=True)
113 Ops.LINEAR dtypes.void [66, 67, 11, 12, 18, 19, 68, 13, 14, 69, 70, 16, 74, 75, 0, 2, 3, 4, 6, 7, 9, 10, 23, 76, 25, 26, 27, 28, 77, 30, 31, 32, 78, 79, 80, 81, 82, 83, 71, 72, 73, 15, 17, 20, 21, 22, 84, 85, 86, 87, 98, 88, 89, 90, 92, 93, 91, 94, 95, 96, 97, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112]
114 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nkernel void r_2_4(device unsigned char* args_24, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  float buf0[1];\n  threadgroup __attribute__((aligned(16))) float buf1[8];\n  unsigned long val0 = (*(((device unsigned long*)(args_24))+0));\n  unsigned long val1 = (*(((device unsigned long*)(args_24))+1));\n  int lidx0 = lid.x; /* 2 */\n  int lidx1 = lid.y; /* 4 */\n  int alu0 = (lidx0+lidx1);\n  float val2 = (((0<alu0)&(alu0<4))?*(((device float*)(val1))+(alu0+-1)):0.0f);\n  unsigned long val3 = (*(((device unsigned long*)(args_24))+2));\n  float val4 = (*(((device float*)(val3))+lidx0));\n  int alu1 = ((lidx0==0)?1:0);\n  int alu2 = (lidx1<<1);\n  *(buf1+(alu2+lidx0)) = (val2*val4);\n  threadgroup_barrier(mem_flags::mem_threadgroup);\n  for (int Lidx103 = 0; Lidx103 < alu1; Lidx103++) {\n    *(buf0+0) = 0.0f;\n    for (int Lidx102 = 0; Lidx102 < 2; Lidx102++) {\n      float val5 = (*(buf1+(alu2+Lidx102)));\n      *(buf0+0) = ((*(buf0+0))+val5);\n    }\n    float val6 = (*(buf0+0));\n    float alu8 = ((({volatile float z = 0.0f; z;})<val6)?val6:0.0f);\n    *(((device float*)(val0))+lidx1) = alu8;\n  }\n}"
115 Ops.PROGRAM dtypes.void [112, 113, 114] ProgramInfo(local_size=(2, 4, 1), params=(%1, %24, %34), globals=(0, 1, 2), outs=(0,), ins=(1, 2), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
116 Ops.SINK dtypes.void [65, 115]

