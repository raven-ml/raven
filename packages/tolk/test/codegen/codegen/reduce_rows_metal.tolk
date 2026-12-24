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
60 Ops.IF dtypes.void [13]
61 Ops.ENDIF dtypes.void [60]
62 Ops.BARRIER dtypes.void [61]
63 Ops.END dtypes.void [62, 7]
64 Ops.SINK dtypes.void [63] KernelInfo(name="reduce_rows", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=2, arg=(0, AxisType.UPCAST))), estimates=Estimates(ops=2192, lds=10240, mem=1056), optimized=True)
65 Ops.PARAM dtypes.u8 [2] ParamArg(slot=0, dtype=dtypes.u8, name="args")
66 Ops.BITCAST dtypes.u64 [65] dtypes.u64
67 Ops.INDEX dtypes.u64 [66, 14]
68 Ops.LOAD dtypes.u64 [67]
69 Ops.INDEX dtypes.u64 [66, 12]
70 Ops.LOAD dtypes.u64 [69]
71 Ops.REFPARAM dtypes.f32 [0, 68] ParamArg(slot=1, dtype=dtypes.f32)
72 Ops.AFTER dtypes.f32 [71, 4]
73 Ops.REFPARAM dtypes.f32 [18, 70] ParamArg(slot=0, dtype=dtypes.f32)
74 Ops.INDEX dtypes.f32 [73, 23]
75 Ops.LOAD dtypes.f32 [74]
76 Ops.INDEX dtypes.f32 [73, 26]
77 Ops.LOAD dtypes.f32 [76]
78 Ops.INDEX dtypes.f32 [72, 7]
79 Ops.ADD dtypes.f32 [75, 77]
80 Ops.STORE dtypes.void [17, 79]
81 Ops.BARRIER dtypes.void [80]
82 Ops.AFTER dtypes.f32 [16, 81]
83 Ops.AFTER dtypes.i32 [12, 60]
84 Ops.AFTER dtypes.f32 [10, 7, 83]
85 Ops.INDEX dtypes.f32 [84, 12]
86 Ops.AFTER dtypes.i32 [3, 83]
87 Ops.AFTER dtypes.i32 [86, 83]
88 Ops.STORE dtypes.void [85, 38]
89 Ops.RANGE dtypes.i32 [87] (AxisType.WEAK, 102)
90 Ops.AFTER dtypes.f32 [10, 88, 89]
91 Ops.INDEX dtypes.f32 [90, 12]
92 Ops.LOAD dtypes.f32 [91]
93 Ops.INDEX dtypes.f32 [82, 89]
94 Ops.LOAD dtypes.f32 [93]
95 Ops.ADD dtypes.f32 [92, 94]
96 Ops.STORE dtypes.void [91, 95]
97 Ops.END dtypes.void [96, 89]
98 Ops.AFTER dtypes.f32 [10, 97]
99 Ops.INDEX dtypes.f32 [98, 12]
100 Ops.LOAD dtypes.f32 [99]
101 Ops.STORE dtypes.void [78, 100]
102 Ops.LINEAR dtypes.void [2, 65, 9, 10, 16, 66, 14, 67, 68, 11, 12, 69, 70, 0, 71, 3, 4, 72, 6, 13, 17, 18, 73, 20, 21, 37, 38, 7, 22, 23, 74, 75, 26, 76, 77, 78, 79, 80, 81, 82, 11, 12, 60, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 61, 62, 63, 64]
103 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nkernel void reduce_rows(device unsigned char* args_16, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  float buf0[1];\n  threadgroup __attribute__((aligned(16))) float buf1[16];\n  unsigned long val0 = (*(((device unsigned long*)(args_16))+1));\n  unsigned long val1 = (*(((device unsigned long*)(args_16))+0));\n  int lidx0 = lid.x; /* 16 */\n  for (int Lidx0 = 0; Lidx0 < 8; Lidx0++) {\n    int alu0 = ((Lidx0<<5)+lidx0);\n    float val2 = (*(((device float*)(val1))+alu0));\n    float val3 = (*(((device float*)(val1))+(alu0+16)));\n    *(buf1+lidx0) = (val2+val3);\n    threadgroup_barrier(mem_flags::mem_threadgroup);\n    if ((lidx0==0)) {\n      *(buf0+0) = 0.0f;\n      for (int Lidx102 = 0; Lidx102 < 16; Lidx102++) {\n        float val4 = (*(buf1+Lidx102));\n        *(buf0+0) = ((*(buf0+0))+val4);\n      }\n      *(((device float*)(val0))+Lidx0) = (*(buf0+0));\n    }\n    threadgroup_barrier(mem_flags::mem_threadgroup);\n  }\n}"
104 Ops.PROGRAM dtypes.void [64, 102, 103] ProgramInfo(local_size=(16, 1, 1), params=(%19, %1), globals=(0, 1), outs=(1,), ins=(0,), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
105 Ops.SINK dtypes.void [59, 104]

