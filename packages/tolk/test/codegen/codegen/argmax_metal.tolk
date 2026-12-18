# tolk D89 D342 golden=772f2fe776d2b89f33f0bc4c161b228d
0 Ops.CONST dtypes.weakint [] 32
1 Ops.PARAM dtypes.i32 [0] ParamArg(slot=0, dtype=dtypes.i32)
2 Ops.CAST dtypes.i32 [0] dtypes.i32
3 Ops.SPECIAL dtypes.i32 [2] "gidx0"
4 Ops.INDEX dtypes.i32 [1, 3]
5 Ops.CONST dtypes.weakint [] 16
6 Ops.CAST dtypes.u32 [5] dtypes.u32
7 Ops.CONST dtypes.weakint [] 1
8 Ops.BUFFER dtypes.i32 [7] ParamArg(slot=1, dtype=dtypes.i32, addrspace=AddrSpace.REG)
9 Ops.AFTER dtypes.i32 [8, 3]
10 Ops.CONST dtypes.weakint [] 0
11 Ops.CAST dtypes.i32 [10] dtypes.i32
12 Ops.INDEX dtypes.i32 [9, 11]
13 Ops.CONST dtypes.weakint [] -2147483648
14 Ops.CAST dtypes.i32 [13] dtypes.i32
15 Ops.STORE dtypes.void [12, 14]
16 Ops.CAST dtypes.i32 [5] dtypes.i32
17 Ops.RANGE dtypes.i32 [16] (AxisType.WEAK, 102)
18 Ops.AFTER dtypes.i32 [8, 15, 17]
19 Ops.INDEX dtypes.i32 [18, 11]
20 Ops.LOAD dtypes.i32 [19]
21 Ops.BUFFER dtypes.i32 [5] ParamArg(slot=3, dtype=dtypes.i32, addrspace=AddrSpace.LOCAL)
22 Ops.SPECIAL dtypes.i32 [16] "lidx0"
23 Ops.INDEX dtypes.i32 [21, 22]
24 Ops.CONST dtypes.weakint [] 512
25 Ops.PARAM dtypes.f32 [24] ParamArg(slot=1, dtype=dtypes.f32)
26 Ops.CONST dtypes.weakint [] 4
27 Ops.CAST dtypes.i32 [26] dtypes.i32
28 Ops.SHL dtypes.i32 [3, 27]
29 Ops.ADD dtypes.i32 [28, 22]
30 Ops.INDEX dtypes.f32 [25, 29]
31 Ops.LOAD dtypes.f32 [30]
32 Ops.PARAM dtypes.f32 [0] ParamArg(slot=2, dtype=dtypes.f32)
33 Ops.INDEX dtypes.f32 [32, 3]
34 Ops.LOAD dtypes.f32 [33]
35 Ops.CMPEQ dtypes.bool [31, 34]
36 Ops.CAST dtypes.i32 [35] dtypes.i32
37 Ops.SUB dtypes.i32 [16, 22]
38 Ops.MUL dtypes.i32 [36, 37]
39 Ops.STORE dtypes.void [23, 38]
40 Ops.BARRIER dtypes.void [39]
41 Ops.AFTER dtypes.i32 [21, 40]
42 Ops.INDEX dtypes.i32 [41, 17]
43 Ops.LOAD dtypes.i32 [42]
44 Ops.CMPLT dtypes.bool [20, 43]
45 Ops.WHERE dtypes.i32 [44, 43, 20]
46 Ops.STORE dtypes.void [19, 45]
47 Ops.END dtypes.void [46, 17]
48 Ops.AFTER dtypes.i32 [8, 47]
49 Ops.INDEX dtypes.i32 [48, 11]
50 Ops.LOAD dtypes.i32 [49]
51 Ops.CAST dtypes.u32 [50] dtypes.u32
52 Ops.SUB dtypes.u32 [6, 51]
53 Ops.CAST dtypes.i32 [52] dtypes.i32
54 Ops.CMPEQ dtypes.bool [22, 11]
55 Ops.STORE dtypes.void [4, 53, 54]
56 Ops.SINK dtypes.void [55] KernelInfo(name="r_32_16", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(16, AxisType.LOCAL)),), optimized=True)
57 Ops.CONST dtypes.weakint [] 24
58 Ops.PARAM dtypes.u8 [57] ParamArg(slot=0, dtype=dtypes.u8, name="args")
59 Ops.BITCAST dtypes.u64 [58] dtypes.u64
60 Ops.INDEX dtypes.u64 [59, 11]
61 Ops.LOAD dtypes.u64 [60]
62 Ops.REFPARAM dtypes.i32 [0, 61] ParamArg(slot=0, dtype=dtypes.i32)
63 Ops.INDEX dtypes.i32 [62, 3]
64 Ops.CAST dtypes.i32 [7] dtypes.i32
65 Ops.INDEX dtypes.u64 [59, 64]
66 Ops.LOAD dtypes.u64 [65]
67 Ops.REFPARAM dtypes.f32 [24, 66] ParamArg(slot=1, dtype=dtypes.f32)
68 Ops.INDEX dtypes.f32 [67, 29]
69 Ops.LOAD dtypes.f32 [68]
70 Ops.CONST dtypes.weakint [] 2
71 Ops.CAST dtypes.i32 [70] dtypes.i32
72 Ops.INDEX dtypes.u64 [59, 71]
73 Ops.LOAD dtypes.u64 [72]
74 Ops.REFPARAM dtypes.f32 [0, 73] ParamArg(slot=2, dtype=dtypes.f32)
75 Ops.INDEX dtypes.f32 [74, 3]
76 Ops.LOAD dtypes.f32 [75]
77 Ops.CMPEQ dtypes.bool [69, 76]
78 Ops.CAST dtypes.i32 [77] dtypes.i32
79 Ops.MUL dtypes.i32 [78, 37]
80 Ops.STORE dtypes.void [23, 79]
81 Ops.BARRIER dtypes.void [80]
82 Ops.AFTER dtypes.i32 [21, 81]
83 Ops.INDEX dtypes.i32 [82, 17]
84 Ops.LOAD dtypes.i32 [83]
85 Ops.CMPLT dtypes.bool [20, 84]
86 Ops.WHERE dtypes.i32 [85, 84, 20]
87 Ops.STORE dtypes.void [19, 86]
88 Ops.END dtypes.void [87, 17]
89 Ops.AFTER dtypes.i32 [8, 88]
90 Ops.INDEX dtypes.i32 [89, 11]
91 Ops.LOAD dtypes.i32 [90]
92 Ops.CAST dtypes.u32 [91] dtypes.u32
93 Ops.SUB dtypes.u32 [6, 92]
94 Ops.CAST dtypes.i32 [93] dtypes.i32
95 Ops.STORE dtypes.void [63, 94]
96 Ops.SINK dtypes.void [95] KernelInfo(name="r_32_16", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(16, AxisType.LOCAL)),), estimates=Estimates(ops=18944, lds=40960, mem=2304), optimized=True)
97 Ops.IF dtypes.void [54, 63]
98 Ops.ENDIF dtypes.void [97]
99 Ops.LINEAR dtypes.void [57, 58, 7, 8, 5, 21, 59, 64, 65, 66, 0, 2, 3, 16, 22, 24, 67, 26, 27, 28, 29, 68, 69, 70, 71, 72, 73, 74, 75, 76, 10, 11, 9, 12, 13, 14, 23, 77, 78, 37, 79, 80, 81, 82, 15, 17, 18, 19, 20, 83, 84, 85, 86, 87, 88, 60, 61, 89, 90, 91, 62, 63, 6, 92, 93, 94, 54, 97, 95, 98, 96]
100 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nkernel void r_32_16(device unsigned char* args_24, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  int buf0[1];\n  threadgroup __attribute__((aligned(16))) int buf1[16];\n  unsigned long val0 = (*(((device unsigned long*)(args_24))+1));\n  int gidx0 = gid.x; /* 32 */\n  int lidx0 = lid.x; /* 16 */\n  float val1 = (*(((device float*)(val0))+((gidx0<<4)+lidx0)));\n  unsigned long val2 = (*(((device unsigned long*)(args_24))+2));\n  float val3 = (*(((device float*)(val2))+gidx0));\n  *(buf1+lidx0) = (((int)((val1==val3)))*(16-lidx0));\n  threadgroup_barrier(mem_flags::mem_threadgroup);\n  *(buf0+0) = -2147483648;\n  for (int Lidx102 = 0; Lidx102 < 16; Lidx102++) {\n    int val4 = (*(buf0+0));\n    int val5 = (*(buf1+Lidx102));\n    int alu3 = ((val4<val5)?val5:val4);\n    *(buf0+0) = alu3;\n  }\n  unsigned long val6 = (*(((device unsigned long*)(args_24))+0));\n  if ((lidx0==0)) {\n    *(((device int*)(val6))+gidx0) = ((int)((16u-((uint)((*(buf0+0)))))));\n  }\n}"
101 Ops.PROGRAM dtypes.void [96, 99, 100] ProgramInfo(global_size=(32, 1, 1), local_size=(16, 1, 1), params=(%1, %25, %32), globals=(0, 1, 2), outs=(0,), ins=(1, 2), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
102 Ops.SINK dtypes.void [56, 101]

