# tolk D25 D89 golden=f6ea19437a9a9f8c1901df1750d1ccb4
0 Ops.CONST dtypes.weakint [] 1
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=2, dtype=dtypes.f32)
2 Ops.CONST dtypes.weakint [] 0
3 Ops.CAST dtypes.i32 [2] dtypes.i32
4 Ops.INDEX dtypes.f32 [1, 3]
5 Ops.BUFFER dtypes.f32 [0] ParamArg(slot=2, dtype=dtypes.f32, addrspace=AddrSpace.REG)
6 Ops.INDEX dtypes.f32 [5, 3]
7 Ops.CONST dtypes.weakfloat [] 0.0
8 Ops.CAST dtypes.f32 [7] dtypes.f32
9 Ops.STORE dtypes.void [6, 8]
10 Ops.CONST dtypes.weakint [] 16
11 Ops.CAST dtypes.i32 [10] dtypes.i32
12 Ops.BUFFER dtypes.f32 [0] ParamArg(slot=3, dtype=dtypes.f32, addrspace=AddrSpace.REG)
13 Ops.SPECIAL dtypes.i32 [11] "lidx0"
14 Ops.AFTER dtypes.f32 [12, 13]
15 Ops.INDEX dtypes.f32 [14, 3]
16 Ops.STORE dtypes.void [15, 8]
17 Ops.CONST dtypes.weakint [] 8
18 Ops.CAST dtypes.i32 [17] dtypes.i32
19 Ops.RANGE dtypes.i32 [18] (AxisType.WEAK, 0)
20 Ops.AFTER dtypes.f32 [12, 16, 19]
21 Ops.INDEX dtypes.f32 [20, 3]
22 Ops.CONST dtypes.weakint [] 128
23 Ops.PARAM dtypes.f32 [22] ParamArg(slot=0, dtype=dtypes.f32)
24 Ops.CONST dtypes.weakint [] 4
25 Ops.CAST dtypes.i32 [24] dtypes.i32
26 Ops.SHL dtypes.i32 [19, 25]
27 Ops.ADD dtypes.i32 [26, 13]
28 Ops.INDEX dtypes.f32 [23, 27]
29 Ops.LOAD dtypes.f32 [28]
30 Ops.PARAM dtypes.f32 [22] ParamArg(slot=1, dtype=dtypes.f32)
31 Ops.INDEX dtypes.f32 [30, 27]
32 Ops.LOAD dtypes.f32 [31]
33 Ops.LOAD dtypes.f32 [21]
34 Ops.MULACC dtypes.f32 [29, 32, 33]
35 Ops.STORE dtypes.void [21, 34]
36 Ops.END dtypes.void [35, 19]
37 Ops.AFTER dtypes.i32 [11, 36]
38 Ops.RANGE dtypes.i32 [37] (AxisType.WEAK, 101)
39 Ops.AFTER dtypes.f32 [5, 9, 38]
40 Ops.INDEX dtypes.f32 [39, 3]
41 Ops.LOAD dtypes.f32 [40]
42 Ops.BUFFER dtypes.f32 [10] ParamArg(slot=5, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
43 Ops.INDEX dtypes.f32 [42, 13]
44 Ops.AFTER dtypes.f32 [12, 36]
45 Ops.INDEX dtypes.f32 [44, 3]
46 Ops.LOAD dtypes.f32 [45]
47 Ops.STORE dtypes.void [43, 46]
48 Ops.BARRIER dtypes.void [47]
49 Ops.AFTER dtypes.f32 [42, 48]
50 Ops.INDEX dtypes.f32 [49, 38]
51 Ops.LOAD dtypes.f32 [50]
52 Ops.ADD dtypes.f32 [41, 51]
53 Ops.STORE dtypes.void [40, 52]
54 Ops.END dtypes.void [53, 38]
55 Ops.AFTER dtypes.f32 [5, 54]
56 Ops.INDEX dtypes.f32 [55, 3]
57 Ops.LOAD dtypes.f32 [56]
58 Ops.CMPEQ dtypes.bool [13, 3]
59 Ops.STORE dtypes.void [4, 57, 58]
60 Ops.SINK dtypes.void [59] KernelInfo(name="dot_product", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.LOCAL)),), optimized=True)
61 Ops.CONST dtypes.weakint [] 24
62 Ops.PARAM dtypes.u8 [61] ParamArg(slot=0, dtype=dtypes.u8, name="args")
63 Ops.BITCAST dtypes.u64 [62] dtypes.u64
64 Ops.CONST dtypes.weakint [] 2
65 Ops.CAST dtypes.i32 [64] dtypes.i32
66 Ops.INDEX dtypes.u64 [63, 65]
67 Ops.LOAD dtypes.u64 [66]
68 Ops.REFPARAM dtypes.f32 [0, 67] ParamArg(slot=2, dtype=dtypes.f32)
69 Ops.INDEX dtypes.f32 [68, 3]
70 Ops.INDEX dtypes.u64 [63, 3]
71 Ops.LOAD dtypes.u64 [70]
72 Ops.REFPARAM dtypes.f32 [22, 71] ParamArg(slot=0, dtype=dtypes.f32)
73 Ops.INDEX dtypes.f32 [72, 27]
74 Ops.LOAD dtypes.f32 [73]
75 Ops.CAST dtypes.i32 [0] dtypes.i32
76 Ops.INDEX dtypes.u64 [63, 75]
77 Ops.LOAD dtypes.u64 [76]
78 Ops.REFPARAM dtypes.f32 [22, 77] ParamArg(slot=1, dtype=dtypes.f32)
79 Ops.INDEX dtypes.f32 [78, 27]
80 Ops.LOAD dtypes.f32 [79]
81 Ops.MULACC dtypes.f32 [74, 80, 33]
82 Ops.STORE dtypes.void [21, 81]
83 Ops.END dtypes.void [82, 19]
84 Ops.AFTER dtypes.i32 [11, 83]
85 Ops.RANGE dtypes.i32 [84] (AxisType.WEAK, 101)
86 Ops.AFTER dtypes.f32 [5, 9, 85]
87 Ops.INDEX dtypes.f32 [86, 3]
88 Ops.LOAD dtypes.f32 [87]
89 Ops.AFTER dtypes.f32 [12, 83]
90 Ops.INDEX dtypes.f32 [89, 3]
91 Ops.LOAD dtypes.f32 [90]
92 Ops.STORE dtypes.void [43, 91]
93 Ops.BARRIER dtypes.void [92]
94 Ops.AFTER dtypes.f32 [42, 93]
95 Ops.INDEX dtypes.f32 [94, 85]
96 Ops.LOAD dtypes.f32 [95]
97 Ops.ADD dtypes.f32 [88, 96]
98 Ops.STORE dtypes.void [87, 97]
99 Ops.END dtypes.void [98, 85]
100 Ops.AFTER dtypes.f32 [5, 99]
101 Ops.INDEX dtypes.f32 [100, 3]
102 Ops.LOAD dtypes.f32 [101]
103 Ops.STORE dtypes.void [69, 102]
104 Ops.SINK dtypes.void [103] KernelInfo(name="dot_product", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.LOCAL)),), estimates=Estimates(ops=528, lds=2176, mem=1028), optimized=True)
105 Ops.IF dtypes.void [58, 69]
106 Ops.ENDIF dtypes.void [105]
107 Ops.LINEAR dtypes.void [61, 62, 0, 5, 12, 10, 42, 63, 2, 3, 70, 71, 75, 76, 77, 7, 8, 11, 13, 14, 15, 17, 18, 22, 72, 24, 25, 78, 16, 19, 26, 27, 73, 74, 79, 80, 20, 21, 33, 81, 82, 83, 89, 90, 91, 6, 84, 43, 92, 93, 94, 9, 85, 86, 87, 88, 95, 96, 97, 98, 99, 64, 65, 66, 67, 100, 101, 102, 68, 69, 58, 105, 103, 106, 104]
108 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nkernel void dot_product(device unsigned char* args_24, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  float buf0[1];\n  float buf1[1];\n  threadgroup __attribute__((aligned(16))) float buf2[16];\n  unsigned long val0 = (*(((device unsigned long*)(args_24))+0));\n  unsigned long val1 = (*(((device unsigned long*)(args_24))+1));\n  int lidx0 = lid.x; /* 16 */\n  *(buf1+0) = 0.0f;\n  for (int Lidx0 = 0; Lidx0 < 8; Lidx0++) {\n    int alu1 = ((Lidx0<<4)+lidx0);\n    float val2 = (*(((device float*)(val0))+alu1));\n    float val3 = (*(((device float*)(val1))+alu1));\n    *(buf1+0) = fma(val2,val3,(*(buf1+0)));\n  }\n  *(buf2+lidx0) = (*(buf1+0));\n  threadgroup_barrier(mem_flags::mem_threadgroup);\n  *(buf0+0) = 0.0f;\n  for (int Lidx101 = 0; Lidx101 < 16; Lidx101++) {\n    float val4 = (*(buf2+Lidx101));\n    *(buf0+0) = ((*(buf0+0))+val4);\n  }\n  unsigned long val5 = (*(((device unsigned long*)(args_24))+2));\n  if ((lidx0==0)) {\n    *(((device float*)(val5))+0) = (*(buf0+0));\n  }\n}"
109 Ops.PROGRAM dtypes.void [104, 107, 108] ProgramInfo(local_size=(16, 1, 1), params=(%23, %30, %1), globals=(0, 1, 2), outs=(2,), ins=(0, 1), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
110 Ops.SINK dtypes.void [60, 109]

