# tolk D738 golden=ecc67fb9e302f8b4c6a10c3ecd38a184
0 Ops.CONST dtypes.weakint [] 4
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=2, dtype=dtypes.f32)
2 Ops.CAST dtypes.i32 [0] dtypes.i32
3 Ops.RANGE dtypes.i32 [2] (AxisType.LOOP, 0)
4 Ops.INDEX dtypes.f32 [1, 3]
5 Ops.CONST dtypes.weakint [] 1
6 Ops.BUFFER dtypes.f32 [5] ParamArg(slot=2, dtype=dtypes.f32, addrspace=AddrSpace.REG)
7 Ops.AFTER dtypes.f32 [6, 3]
8 Ops.CONST dtypes.weakint [] 0
9 Ops.CAST dtypes.i32 [8] dtypes.i32
10 Ops.INDEX dtypes.f32 [7, 9]
11 Ops.CONST dtypes.weakfloat [] 0.0
12 Ops.CAST dtypes.f32 [11] dtypes.f32
13 Ops.STORE dtypes.void [10, 12]
14 Ops.CONST dtypes.weakint [] 8
15 Ops.CAST dtypes.i32 [14] dtypes.i32
16 Ops.AFTER dtypes.i32 [15, 3]
17 Ops.RANGE dtypes.i32 [16] (AxisType.WEAK, 2)
18 Ops.AFTER dtypes.f32 [6, 13, 17]
19 Ops.INDEX dtypes.f32 [18, 9]
20 Ops.LOAD dtypes.f32 [19]
21 Ops.CONST dtypes.weakint [] 32
22 Ops.PARAM dtypes.f32 [21] ParamArg(slot=0, dtype=dtypes.f32)
23 Ops.CONST dtypes.weakint [] 3
24 Ops.CAST dtypes.i32 [23] dtypes.i32
25 Ops.SHL dtypes.i32 [3, 24]
26 Ops.ADD dtypes.i32 [25, 17]
27 Ops.INDEX dtypes.f32 [22, 26]
28 Ops.LOAD dtypes.f32 [27]
29 Ops.ADD dtypes.f32 [20, 28]
30 Ops.STORE dtypes.void [19, 29]
31 Ops.END dtypes.void [30, 17]
32 Ops.AFTER dtypes.f32 [6, 31]
33 Ops.INDEX dtypes.f32 [32, 9]
34 Ops.LOAD dtypes.f32 [33]
35 Ops.STORE dtypes.void [4, 34]
36 Ops.END dtypes.void [35, 3]
37 Ops.PARAM dtypes.f32 [0] ParamArg(slot=3, dtype=dtypes.f32)
38 Ops.AFTER dtypes.i32 [2, 36]
39 Ops.RANGE dtypes.i32 [38] (AxisType.LOOP, 1)
40 Ops.INDEX dtypes.f32 [37, 39]
41 Ops.BUFFER dtypes.f32 [5] ParamArg(slot=3, dtype=dtypes.f32, addrspace=AddrSpace.REG)
42 Ops.AFTER dtypes.f32 [41, 39]
43 Ops.INDEX dtypes.f32 [42, 9]
44 Ops.STORE dtypes.void [43, 12]
45 Ops.AFTER dtypes.i32 [15, 39]
46 Ops.RANGE dtypes.i32 [45] (AxisType.WEAK, 2, -1)
47 Ops.AFTER dtypes.f32 [41, 44, 46]
48 Ops.INDEX dtypes.f32 [47, 9]
49 Ops.LOAD dtypes.f32 [48]
50 Ops.PARAM dtypes.f32 [21] ParamArg(slot=1, dtype=dtypes.f32)
51 Ops.SHL dtypes.i32 [39, 24]
52 Ops.ADD dtypes.i32 [51, 46]
53 Ops.INDEX dtypes.f32 [50, 52]
54 Ops.LOAD dtypes.f32 [53]
55 Ops.ADD dtypes.f32 [49, 54]
56 Ops.STORE dtypes.void [48, 55]
57 Ops.END dtypes.void [56, 46]
58 Ops.AFTER dtypes.f32 [41, 57]
59 Ops.INDEX dtypes.f32 [58, 9]
60 Ops.LOAD dtypes.f32 [59]
61 Ops.STORE dtypes.void [40, 60]
62 Ops.END dtypes.void [61, 39]
63 Ops.SINK dtypes.void [36, 62] KernelInfo(name="r_4_4_8", optimized=True)
64 Ops.PARAM dtypes.u8 [21] ParamArg(slot=0, dtype=dtypes.u8, name="args")
65 Ops.BITCAST dtypes.u64 [64] dtypes.u64
66 Ops.CONST dtypes.weakint [] 2
67 Ops.CAST dtypes.i32 [66] dtypes.i32
68 Ops.INDEX dtypes.u64 [65, 67]
69 Ops.LOAD dtypes.u64 [68]
70 Ops.REFPARAM dtypes.f32 [0, 69] ParamArg(slot=2, dtype=dtypes.f32)
71 Ops.INDEX dtypes.f32 [70, 3]
72 Ops.INDEX dtypes.u64 [65, 9]
73 Ops.LOAD dtypes.u64 [72]
74 Ops.REFPARAM dtypes.f32 [21, 73] ParamArg(slot=0, dtype=dtypes.f32)
75 Ops.INDEX dtypes.f32 [74, 26]
76 Ops.LOAD dtypes.f32 [75]
77 Ops.ADD dtypes.f32 [20, 76]
78 Ops.STORE dtypes.void [19, 77]
79 Ops.END dtypes.void [78, 17]
80 Ops.AFTER dtypes.f32 [6, 79]
81 Ops.INDEX dtypes.f32 [80, 9]
82 Ops.LOAD dtypes.f32 [81]
83 Ops.STORE dtypes.void [71, 82]
84 Ops.END dtypes.void [83, 3]
85 Ops.INDEX dtypes.u64 [65, 24]
86 Ops.LOAD dtypes.u64 [85]
87 Ops.REFPARAM dtypes.f32 [0, 86] ParamArg(slot=3, dtype=dtypes.f32)
88 Ops.AFTER dtypes.i32 [2, 84]
89 Ops.RANGE dtypes.i32 [88] (AxisType.LOOP, 1)
90 Ops.INDEX dtypes.f32 [87, 89]
91 Ops.AFTER dtypes.f32 [41, 89]
92 Ops.INDEX dtypes.f32 [91, 9]
93 Ops.STORE dtypes.void [92, 12]
94 Ops.AFTER dtypes.i32 [15, 89]
95 Ops.RANGE dtypes.i32 [94] (AxisType.WEAK, 2, -1)
96 Ops.AFTER dtypes.f32 [41, 93, 95]
97 Ops.INDEX dtypes.f32 [96, 9]
98 Ops.LOAD dtypes.f32 [97]
99 Ops.CAST dtypes.i32 [5] dtypes.i32
100 Ops.INDEX dtypes.u64 [65, 99]
101 Ops.LOAD dtypes.u64 [100]
102 Ops.REFPARAM dtypes.f32 [21, 101] ParamArg(slot=1, dtype=dtypes.f32)
103 Ops.SHL dtypes.i32 [89, 24]
104 Ops.ADD dtypes.i32 [103, 95]
105 Ops.INDEX dtypes.f32 [102, 104]
106 Ops.LOAD dtypes.f32 [105]
107 Ops.ADD dtypes.f32 [98, 106]
108 Ops.STORE dtypes.void [97, 107]
109 Ops.END dtypes.void [108, 95]
110 Ops.AFTER dtypes.f32 [41, 109]
111 Ops.INDEX dtypes.f32 [110, 9]
112 Ops.LOAD dtypes.f32 [111]
113 Ops.STORE dtypes.void [90, 112]
114 Ops.END dtypes.void [113, 89]
115 Ops.SINK dtypes.void [84, 114] KernelInfo(name="r_4_4_8", estimates=Estimates(ops=64, lds=288, mem=288), optimized=True)
116 Ops.LINEAR dtypes.void [21, 64, 5, 6, 41, 65, 66, 67, 68, 69, 8, 9, 72, 73, 0, 70, 2, 11, 12, 14, 15, 74, 23, 24, 3, 7, 10, 16, 25, 13, 17, 18, 19, 20, 26, 75, 76, 77, 78, 79, 80, 81, 82, 71, 83, 84, 85, 86, 99, 100, 101, 87, 88, 102, 89, 91, 92, 94, 103, 93, 95, 96, 97, 98, 104, 105, 106, 107, 108, 109, 110, 111, 112, 90, 113, 114, 115]
117 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nkernel void r_4_4_8(device unsigned char* args_32, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  float buf0[1];\n  float buf1[1];\n  unsigned long val0 = (*(((device unsigned long*)(args_32))+2));\n  unsigned long val1 = (*(((device unsigned long*)(args_32))+0));\n  for (int Lidx0 = 0; Lidx0 < 4; Lidx0++) {\n    *(buf0+0) = 0.0f;\n    for (int Lidx2 = 0; Lidx2 < 8; Lidx2++) {\n      float val2 = (*(((device float*)(val1))+((Lidx0<<3)+Lidx2)));\n      *(buf0+0) = ((*(buf0+0))+val2);\n    }\n    *(((device float*)(val0))+Lidx0) = (*(buf0+0));\n  }\n  unsigned long val3 = (*(((device unsigned long*)(args_32))+3));\n  unsigned long val4 = (*(((device unsigned long*)(args_32))+1));\n  for (int Lidx1 = 0; Lidx1 < 4; Lidx1++) {\n    *(buf1+0) = 0.0f;\n    for (int Lidx2_m1 = 0; Lidx2_m1 < 8; Lidx2_m1++) {\n      float val5 = (*(((device float*)(val4))+((Lidx1<<3)+Lidx2_m1)));\n      *(buf1+0) = ((*(buf1+0))+val5);\n    }\n    *(((device float*)(val3))+Lidx1) = (*(buf1+0));\n  }\n}"
118 Ops.PROGRAM dtypes.void [115, 116, 117] ProgramInfo(params=(%22, %50, %1, %37), globals=(0, 1, 2, 3), outs=(2, 3), ins=(0, 1), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
119 Ops.SINK dtypes.void [63, 118]

