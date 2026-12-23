# tolk D89 D563 D735 golden=9db0b2960ab2399ffdfad4c99145efb0
0 Ops.CONST dtypes.weakint [] 8
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32)
2 Ops.CONST dtypes.weakint [] 16
3 Ops.CAST dtypes.i32 [2] dtypes.i32
4 Ops.SPECIAL dtypes.i32 [3] "lidx0"
5 Ops.AFTER dtypes.f32 [1, 4]
6 Ops.CAST dtypes.i32 [0] dtypes.i32
7 Ops.RANGE dtypes.i32 [6] (AxisType.LOOP, 0)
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
18 Ops.CONST dtypes.weakint [] 256
19 Ops.PARAM dtypes.f32 [18] ParamArg(slot=0, dtype=dtypes.f32)
20 Ops.CONST dtypes.weakint [] 5
21 Ops.CAST dtypes.i32 [20] dtypes.i32
22 Ops.SHL dtypes.i32 [7, 21]
23 Ops.ADD dtypes.i32 [22, 4]
24 Ops.INDEX dtypes.f32 [19, 23]
25 Ops.LOAD dtypes.f32 [24]
26 Ops.ADD dtypes.i32 [23, 3]
27 Ops.INDEX dtypes.f32 [19, 26]
28 Ops.LOAD dtypes.f32 [27]
29 Ops.ADD dtypes.f32 [25, 28]
30 Ops.STORE dtypes.void [17, 29]
31 Ops.BARRIER dtypes.void [30]
32 Ops.AFTER dtypes.i32 [15, 7, 4, 31]
33 Ops.AFTER dtypes.i32 [32, 7]
34 Ops.RANGE dtypes.i32 [33] (AxisType.LOOP, 103)
35 Ops.AFTER dtypes.f32 [10, 7, 34]
36 Ops.INDEX dtypes.f32 [35, 12]
37 Ops.CONST dtypes.weakfloat [] 0.0
38 Ops.CAST dtypes.f32 [37] dtypes.f32
39 Ops.STORE dtypes.void [36, 38]
40 Ops.AFTER dtypes.i32 [3, 34]
41 Ops.AFTER dtypes.i32 [40, 34]
42 Ops.RANGE dtypes.i32 [41] (AxisType.WEAK, 102)
43 Ops.AFTER dtypes.f32 [10, 39, 42]
44 Ops.INDEX dtypes.f32 [43, 12]
45 Ops.LOAD dtypes.f32 [44]
46 Ops.AFTER dtypes.f32 [16, 31]
47 Ops.INDEX dtypes.f32 [46, 42]
48 Ops.LOAD dtypes.f32 [47]
49 Ops.ADD dtypes.f32 [45, 48]
50 Ops.STORE dtypes.void [44, 49]
51 Ops.END dtypes.void [50, 42]
52 Ops.AFTER dtypes.f32 [10, 51]
53 Ops.INDEX dtypes.f32 [52, 12]
54 Ops.LOAD dtypes.f32 [53]
55 Ops.STORE dtypes.void [8, 54]
56 Ops.END dtypes.void [55, 34]
57 Ops.BARRIER dtypes.void [56]
58 Ops.END dtypes.void [57, 7]
59 Ops.SINK dtypes.void [58] KernelInfo(name="reduce_rows", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=2, arg=(0, AxisType.UPCAST))), optimized=True)
60 Ops.PARAM dtypes.u8 [2] ParamArg(slot=0, dtype=dtypes.u8, name="args")
61 Ops.BITCAST dtypes.u64 [60] dtypes.u64
62 Ops.INDEX dtypes.u64 [61, 14]
63 Ops.LOAD dtypes.u64 [62]
64 Ops.REFPARAM dtypes.f32 [0, 63] ParamArg(slot=1, dtype=dtypes.f32)
65 Ops.AFTER dtypes.f32 [64, 4]
66 Ops.INDEX dtypes.f32 [65, 7]
67 Ops.INDEX dtypes.u64 [61, 12]
68 Ops.LOAD dtypes.u64 [67]
69 Ops.REFPARAM dtypes.f32 [18, 68] ParamArg(slot=0, dtype=dtypes.f32)
70 Ops.INDEX dtypes.f32 [69, 23]
71 Ops.LOAD dtypes.f32 [70]
72 Ops.INDEX dtypes.f32 [69, 26]
73 Ops.LOAD dtypes.f32 [72]
74 Ops.ADD dtypes.f32 [71, 73]
75 Ops.STORE dtypes.void [17, 74]
76 Ops.BARRIER dtypes.void [75]
77 Ops.AFTER dtypes.i32 [15, 7, 4, 76]
78 Ops.AFTER dtypes.i32 [77, 7]
79 Ops.RANGE dtypes.i32 [78] (AxisType.LOOP, 103)
80 Ops.AFTER dtypes.f32 [10, 7, 79]
81 Ops.INDEX dtypes.f32 [80, 12]
82 Ops.STORE dtypes.void [81, 38]
83 Ops.AFTER dtypes.i32 [3, 79]
84 Ops.AFTER dtypes.i32 [83, 79]
85 Ops.RANGE dtypes.i32 [84] (AxisType.WEAK, 102)
86 Ops.AFTER dtypes.f32 [10, 82, 85]
87 Ops.INDEX dtypes.f32 [86, 12]
88 Ops.LOAD dtypes.f32 [87]
89 Ops.AFTER dtypes.f32 [16, 76]
90 Ops.INDEX dtypes.f32 [89, 85]
91 Ops.LOAD dtypes.f32 [90]
92 Ops.ADD dtypes.f32 [88, 91]
93 Ops.STORE dtypes.void [87, 92]
94 Ops.END dtypes.void [93, 85]
95 Ops.AFTER dtypes.f32 [10, 94]
96 Ops.INDEX dtypes.f32 [95, 12]
97 Ops.LOAD dtypes.f32 [96]
98 Ops.STORE dtypes.void [66, 97]
99 Ops.END dtypes.void [98, 79]
100 Ops.BARRIER dtypes.void [99]
101 Ops.END dtypes.void [100, 7]
102 Ops.SINK dtypes.void [101] KernelInfo(name="reduce_rows", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=2, arg=(0, AxisType.UPCAST))), estimates=Estimates(ops=2208, lds=10240, mem=1056), optimized=True)
103 Ops.LINEAR dtypes.void [2, 60, 9, 10, 16, 61, 14, 62, 63, 11, 12, 67, 68, 0, 64, 3, 4, 65, 6, 13, 15, 17, 18, 69, 20, 21, 37, 38, 7, 22, 23, 70, 71, 26, 72, 73, 66, 74, 75, 76, 77, 78, 89, 79, 80, 81, 83, 84, 82, 85, 86, 87, 88, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102]
104 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nkernel void reduce_rows(device unsigned char* args_16, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  float buf0[1];\n  threadgroup __attribute__((aligned(16))) float buf1[16];\n  unsigned long val0 = (*(((device unsigned long*)(args_16))+1));\n  unsigned long val1 = (*(((device unsigned long*)(args_16))+0));\n  int lidx0 = lid.x; /* 16 */\n  int alu0 = ((lidx0==0)?1:0);\n  for (int Lidx0 = 0; Lidx0 < 8; Lidx0++) {\n    int alu1 = ((Lidx0<<5)+lidx0);\n    float val2 = (*(((device float*)(val1))+alu1));\n    float val3 = (*(((device float*)(val1))+(alu1+16)));\n    *(buf1+lidx0) = (val2+val3);\n    threadgroup_barrier(mem_flags::mem_threadgroup);\n    for (int Lidx103 = 0; Lidx103 < alu0; Lidx103++) {\n      *(buf0+0) = 0.0f;\n      for (int Lidx102 = 0; Lidx102 < 16; Lidx102++) {\n        float val4 = (*(buf1+Lidx102));\n        *(buf0+0) = ((*(buf0+0))+val4);\n      }\n      *(((device float*)(val0))+Lidx0) = (*(buf0+0));\n    }\n    threadgroup_barrier(mem_flags::mem_threadgroup);\n  }\n}"
105 Ops.PROGRAM dtypes.void [102, 103, 104] ProgramInfo(local_size=(16, 1, 1), params=(%19, %1), globals=(0, 1), outs=(1,), ins=(0,), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
106 Ops.SINK dtypes.void [59, 105]

