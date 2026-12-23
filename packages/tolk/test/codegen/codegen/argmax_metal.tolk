# tolk D89 D342 golden=772f2fe776d2b89f33f0bc4c161b228d
0 Ops.CONST dtypes.weakint [] 32
1 Ops.PARAM dtypes.i32 [0] ParamArg(slot=0, dtype=dtypes.i32)
2 Ops.CONST dtypes.weakint [] 16
3 Ops.CAST dtypes.i32 [2] dtypes.i32
4 Ops.SPECIAL dtypes.i32 [3] "lidx0"
5 Ops.AFTER dtypes.i32 [1, 4]
6 Ops.CAST dtypes.i32 [0] dtypes.i32
7 Ops.SPECIAL dtypes.i32 [6] "gidx0"
8 Ops.INDEX dtypes.i32 [5, 7]
9 Ops.CAST dtypes.u32 [2] dtypes.u32
10 Ops.CONST dtypes.weakint [] 1
11 Ops.BUFFER dtypes.i32 [10] ParamArg(slot=1, dtype=dtypes.i32, addrspace=AddrSpace.REG)
12 Ops.CONST dtypes.weakint [] 0
13 Ops.CAST dtypes.i32 [12] dtypes.i32
14 Ops.CMPEQ dtypes.bool [4, 13]
15 Ops.CAST dtypes.i32 [10] dtypes.i32
16 Ops.WHERE dtypes.i32 [14, 15, 13]
17 Ops.BUFFER dtypes.i32 [2] ParamArg(slot=3, dtype=dtypes.i32, addrspace=AddrSpace.LOCAL)
18 Ops.INDEX dtypes.i32 [17, 4]
19 Ops.CONST dtypes.weakint [] 512
20 Ops.PARAM dtypes.f32 [19] ParamArg(slot=1, dtype=dtypes.f32)
21 Ops.CONST dtypes.weakint [] 4
22 Ops.CAST dtypes.i32 [21] dtypes.i32
23 Ops.SHL dtypes.i32 [7, 22]
24 Ops.ADD dtypes.i32 [23, 4]
25 Ops.INDEX dtypes.f32 [20, 24]
26 Ops.LOAD dtypes.f32 [25]
27 Ops.PARAM dtypes.f32 [0] ParamArg(slot=2, dtype=dtypes.f32)
28 Ops.INDEX dtypes.f32 [27, 7]
29 Ops.LOAD dtypes.f32 [28]
30 Ops.CMPEQ dtypes.bool [26, 29]
31 Ops.CAST dtypes.i32 [30] dtypes.i32
32 Ops.SUB dtypes.i32 [3, 4]
33 Ops.MUL dtypes.i32 [31, 32]
34 Ops.STORE dtypes.void [18, 33]
35 Ops.BARRIER dtypes.void [34]
36 Ops.AFTER dtypes.i32 [16, 7, 4, 35]
37 Ops.RANGE dtypes.i32 [36] (AxisType.LOOP, 103)
38 Ops.AFTER dtypes.i32 [11, 7, 37]
39 Ops.INDEX dtypes.i32 [38, 13]
40 Ops.CONST dtypes.weakint [] -2147483648
41 Ops.CAST dtypes.i32 [40] dtypes.i32
42 Ops.STORE dtypes.void [39, 41]
43 Ops.AFTER dtypes.i32 [3, 37]
44 Ops.AFTER dtypes.i32 [43, 37]
45 Ops.RANGE dtypes.i32 [44] (AxisType.WEAK, 102)
46 Ops.AFTER dtypes.i32 [11, 42, 45]
47 Ops.INDEX dtypes.i32 [46, 13]
48 Ops.LOAD dtypes.i32 [47]
49 Ops.AFTER dtypes.i32 [17, 35]
50 Ops.INDEX dtypes.i32 [49, 45]
51 Ops.LOAD dtypes.i32 [50]
52 Ops.CMPLT dtypes.bool [48, 51]
53 Ops.WHERE dtypes.i32 [52, 51, 48]
54 Ops.STORE dtypes.void [47, 53]
55 Ops.END dtypes.void [54, 45]
56 Ops.AFTER dtypes.i32 [11, 55]
57 Ops.INDEX dtypes.i32 [56, 13]
58 Ops.LOAD dtypes.i32 [57]
59 Ops.CAST dtypes.u32 [58] dtypes.u32
60 Ops.SUB dtypes.u32 [9, 59]
61 Ops.CAST dtypes.i32 [60] dtypes.i32
62 Ops.STORE dtypes.void [8, 61]
63 Ops.END dtypes.void [62, 37]
64 Ops.SINK dtypes.void [63] KernelInfo(name="r_32_16", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(16, AxisType.LOCAL)),), optimized=True)
65 Ops.CONST dtypes.weakint [] 24
66 Ops.PARAM dtypes.u8 [65] ParamArg(slot=0, dtype=dtypes.u8, name="args")
67 Ops.BITCAST dtypes.u64 [66] dtypes.u64
68 Ops.INDEX dtypes.u64 [67, 13]
69 Ops.LOAD dtypes.u64 [68]
70 Ops.REFPARAM dtypes.i32 [0, 69] ParamArg(slot=0, dtype=dtypes.i32)
71 Ops.AFTER dtypes.i32 [70, 4]
72 Ops.INDEX dtypes.i32 [71, 7]
73 Ops.INDEX dtypes.u64 [67, 15]
74 Ops.LOAD dtypes.u64 [73]
75 Ops.REFPARAM dtypes.f32 [19, 74] ParamArg(slot=1, dtype=dtypes.f32)
76 Ops.INDEX dtypes.f32 [75, 24]
77 Ops.LOAD dtypes.f32 [76]
78 Ops.CONST dtypes.weakint [] 2
79 Ops.CAST dtypes.i32 [78] dtypes.i32
80 Ops.INDEX dtypes.u64 [67, 79]
81 Ops.LOAD dtypes.u64 [80]
82 Ops.REFPARAM dtypes.f32 [0, 81] ParamArg(slot=2, dtype=dtypes.f32)
83 Ops.INDEX dtypes.f32 [82, 7]
84 Ops.LOAD dtypes.f32 [83]
85 Ops.CMPEQ dtypes.bool [77, 84]
86 Ops.CAST dtypes.i32 [85] dtypes.i32
87 Ops.MUL dtypes.i32 [86, 32]
88 Ops.STORE dtypes.void [18, 87]
89 Ops.BARRIER dtypes.void [88]
90 Ops.AFTER dtypes.i32 [16, 7, 4, 89]
91 Ops.RANGE dtypes.i32 [90] (AxisType.LOOP, 103)
92 Ops.AFTER dtypes.i32 [11, 7, 91]
93 Ops.INDEX dtypes.i32 [92, 13]
94 Ops.STORE dtypes.void [93, 41]
95 Ops.AFTER dtypes.i32 [3, 91]
96 Ops.AFTER dtypes.i32 [95, 91]
97 Ops.RANGE dtypes.i32 [96] (AxisType.WEAK, 102)
98 Ops.AFTER dtypes.i32 [11, 94, 97]
99 Ops.INDEX dtypes.i32 [98, 13]
100 Ops.LOAD dtypes.i32 [99]
101 Ops.AFTER dtypes.i32 [17, 89]
102 Ops.INDEX dtypes.i32 [101, 97]
103 Ops.LOAD dtypes.i32 [102]
104 Ops.CMPLT dtypes.bool [100, 103]
105 Ops.WHERE dtypes.i32 [104, 103, 100]
106 Ops.STORE dtypes.void [99, 105]
107 Ops.END dtypes.void [106, 97]
108 Ops.AFTER dtypes.i32 [11, 107]
109 Ops.INDEX dtypes.i32 [108, 13]
110 Ops.LOAD dtypes.i32 [109]
111 Ops.CAST dtypes.u32 [110] dtypes.u32
112 Ops.SUB dtypes.u32 [9, 111]
113 Ops.CAST dtypes.i32 [112] dtypes.i32
114 Ops.STORE dtypes.void [72, 113]
115 Ops.END dtypes.void [114, 91]
116 Ops.SINK dtypes.void [115] KernelInfo(name="r_32_16", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(16, AxisType.LOCAL)),), estimates=Estimates(ops=19456, lds=40960, mem=2304), optimized=True)
117 Ops.LINEAR dtypes.void [65, 66, 10, 11, 2, 17, 67, 12, 13, 68, 69, 15, 73, 74, 0, 3, 4, 6, 7, 19, 75, 21, 22, 23, 24, 76, 77, 78, 79, 80, 81, 82, 83, 84, 70, 71, 72, 9, 14, 16, 18, 85, 86, 32, 87, 88, 89, 90, 40, 41, 101, 91, 92, 93, 95, 96, 94, 97, 98, 99, 100, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116]
118 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nkernel void r_32_16(device unsigned char* args_24, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  int buf0[1];\n  threadgroup __attribute__((aligned(16))) int buf1[16];\n  unsigned long val0 = (*(((device unsigned long*)(args_24))+0));\n  unsigned long val1 = (*(((device unsigned long*)(args_24))+1));\n  int lidx0 = lid.x; /* 16 */\n  int gidx0 = gid.x; /* 32 */\n  float val2 = (*(((device float*)(val1))+((gidx0<<4)+lidx0)));\n  unsigned long val3 = (*(((device unsigned long*)(args_24))+2));\n  float val4 = (*(((device float*)(val3))+gidx0));\n  int alu0 = ((lidx0==0)?1:0);\n  *(buf1+lidx0) = (((int)((val2==val4)))*(16-lidx0));\n  threadgroup_barrier(mem_flags::mem_threadgroup);\n  for (int Lidx103 = 0; Lidx103 < alu0; Lidx103++) {\n    *(buf0+0) = -2147483648;\n    for (int Lidx102 = 0; Lidx102 < 16; Lidx102++) {\n      int val5 = (*(buf0+0));\n      int val6 = (*(buf1+Lidx102));\n      int alu4 = ((val5<val6)?val6:val5);\n      *(buf0+0) = alu4;\n    }\n    *(((device int*)(val0))+gidx0) = ((int)((16u-((uint)((*(buf0+0)))))));\n  }\n}"
119 Ops.PROGRAM dtypes.void [116, 117, 118] ProgramInfo(global_size=(32, 1, 1), local_size=(16, 1, 1), params=(%1, %20, %27), globals=(0, 1, 2), outs=(0,), ins=(1, 2), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
120 Ops.SINK dtypes.void [64, 119]

