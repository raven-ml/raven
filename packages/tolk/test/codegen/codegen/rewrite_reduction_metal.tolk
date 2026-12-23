# tolk D25 D89 D735 golden=347a160454e764f2a015153ed4619c4c
0 Ops.CONST dtypes.weakint [] 64
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.CAST dtypes.i32 [0] dtypes.i32
3 Ops.SPECIAL dtypes.i32 [2] "gidx0"
4 Ops.INDEX dtypes.f32 [1, 3]
5 Ops.CONST dtypes.weakint [] 1
6 Ops.BUFFER dtypes.f32 [5] ParamArg(slot=1, dtype=dtypes.f32, addrspace=AddrSpace.REG)
7 Ops.AFTER dtypes.f32 [6, 3]
8 Ops.CONST dtypes.weakint [] 0
9 Ops.CAST dtypes.i32 [8] dtypes.i32
10 Ops.INDEX dtypes.f32 [7, 9]
11 Ops.CONST dtypes.weakfloat [] 0.0
12 Ops.CAST dtypes.f32 [11] dtypes.f32
13 Ops.STORE dtypes.void [10, 12]
14 Ops.CONST dtypes.weakint [] 16
15 Ops.CAST dtypes.i32 [14] dtypes.i32
16 Ops.RANGE dtypes.i32 [15] (AxisType.WEAK, 102)
17 Ops.AFTER dtypes.f32 [6, 13, 16]
18 Ops.INDEX dtypes.f32 [17, 9]
19 Ops.LOAD dtypes.f32 [18]
20 Ops.BUFFER dtypes.f32 [14] ParamArg(slot=3, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
21 Ops.SPECIAL dtypes.i32 [15] "lidx0"
22 Ops.INDEX dtypes.f32 [20, 21]
23 Ops.CONST dtypes.weakint [] 4096
24 Ops.PARAM dtypes.f32 [23] ParamArg(slot=1, dtype=dtypes.f32)
25 Ops.CONST dtypes.weakint [] 6
26 Ops.CAST dtypes.i32 [25] dtypes.i32
27 Ops.SHL dtypes.i32 [3, 26]
28 Ops.ADD dtypes.i32 [27, 21]
29 Ops.CONST dtypes.weakint [] 48
30 Ops.CAST dtypes.i32 [29] dtypes.i32
31 Ops.ADD dtypes.i32 [28, 30]
32 Ops.INDEX dtypes.f32 [24, 31]
33 Ops.LOAD dtypes.f32 [32]
34 Ops.CONST dtypes.weakfloat [] 2.0
35 Ops.CAST dtypes.f32 [34] dtypes.f32
36 Ops.CONST dtypes.weakint [] 32
37 Ops.CAST dtypes.i32 [36] dtypes.i32
38 Ops.ADD dtypes.i32 [28, 37]
39 Ops.INDEX dtypes.f32 [24, 38]
40 Ops.LOAD dtypes.f32 [39]
41 Ops.ADD dtypes.i32 [28, 15]
42 Ops.INDEX dtypes.f32 [24, 41]
43 Ops.LOAD dtypes.f32 [42]
44 Ops.INDEX dtypes.f32 [24, 28]
45 Ops.LOAD dtypes.f32 [44]
46 Ops.MUL dtypes.f32 [45, 35]
47 Ops.MULACC dtypes.f32 [43, 35, 46]
48 Ops.MULACC dtypes.f32 [40, 35, 47]
49 Ops.MULACC dtypes.f32 [33, 35, 48]
50 Ops.STORE dtypes.void [22, 49]
51 Ops.BARRIER dtypes.void [50]
52 Ops.AFTER dtypes.f32 [20, 51]
53 Ops.INDEX dtypes.f32 [52, 16]
54 Ops.LOAD dtypes.f32 [53]
55 Ops.ADD dtypes.f32 [19, 54]
56 Ops.STORE dtypes.void [18, 55]
57 Ops.END dtypes.void [56, 16]
58 Ops.AFTER dtypes.f32 [6, 57]
59 Ops.INDEX dtypes.f32 [58, 9]
60 Ops.LOAD dtypes.f32 [59]
61 Ops.CMPEQ dtypes.bool [21, 9]
62 Ops.STORE dtypes.void [4, 60, 61]
63 Ops.SINK dtypes.void [62] KernelInfo(name="r_64_16_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=2, arg=(0, AxisType.UPCAST))), optimized=True)
64 Ops.PARAM dtypes.u8 [14] ParamArg(slot=0, dtype=dtypes.u8, name="args")
65 Ops.BITCAST dtypes.u64 [64] dtypes.u64
66 Ops.INDEX dtypes.u64 [65, 9]
67 Ops.LOAD dtypes.u64 [66]
68 Ops.REFPARAM dtypes.f32 [0, 67] ParamArg(slot=0, dtype=dtypes.f32)
69 Ops.INDEX dtypes.f32 [68, 3]
70 Ops.CAST dtypes.i32 [5] dtypes.i32
71 Ops.INDEX dtypes.u64 [65, 70]
72 Ops.LOAD dtypes.u64 [71]
73 Ops.REFPARAM dtypes.f32 [23, 72] ParamArg(slot=1, dtype=dtypes.f32)
74 Ops.INDEX dtypes.f32 [73, 31]
75 Ops.LOAD dtypes.f32 [74]
76 Ops.INDEX dtypes.f32 [73, 38]
77 Ops.LOAD dtypes.f32 [76]
78 Ops.INDEX dtypes.f32 [73, 41]
79 Ops.LOAD dtypes.f32 [78]
80 Ops.INDEX dtypes.f32 [73, 28]
81 Ops.LOAD dtypes.f32 [80]
82 Ops.MUL dtypes.f32 [81, 35]
83 Ops.MULACC dtypes.f32 [79, 35, 82]
84 Ops.MULACC dtypes.f32 [77, 35, 83]
85 Ops.MULACC dtypes.f32 [75, 35, 84]
86 Ops.STORE dtypes.void [22, 85]
87 Ops.BARRIER dtypes.void [86]
88 Ops.AFTER dtypes.f32 [20, 87]
89 Ops.INDEX dtypes.f32 [88, 16]
90 Ops.LOAD dtypes.f32 [89]
91 Ops.ADD dtypes.f32 [19, 90]
92 Ops.STORE dtypes.void [18, 91]
93 Ops.END dtypes.void [92, 16]
94 Ops.AFTER dtypes.f32 [6, 93]
95 Ops.INDEX dtypes.f32 [94, 9]
96 Ops.LOAD dtypes.f32 [95]
97 Ops.STORE dtypes.void [69, 96]
98 Ops.SINK dtypes.void [97] KernelInfo(name="r_64_16_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=2, arg=(0, AxisType.UPCAST))), estimates=Estimates(ops=24576, lds=90112, mem=16640), optimized=True)
99 Ops.IF dtypes.void [61, 69]
100 Ops.ENDIF dtypes.void [99]
101 Ops.LINEAR dtypes.void [14, 64, 5, 6, 20, 65, 70, 71, 72, 0, 2, 3, 15, 21, 23, 73, 25, 26, 27, 28, 29, 30, 31, 74, 75, 36, 37, 38, 76, 77, 41, 78, 79, 80, 81, 8, 9, 7, 10, 11, 12, 22, 34, 35, 82, 83, 84, 85, 86, 87, 88, 13, 16, 17, 18, 19, 89, 90, 91, 92, 93, 66, 67, 94, 95, 96, 68, 69, 61, 99, 97, 100, 98]
102 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nkernel void r_64_16_4(device unsigned char* args_16, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  float buf0[1];\n  threadgroup __attribute__((aligned(16))) float buf1[16];\n  unsigned long val0 = (*(((device unsigned long*)(args_16))+1));\n  int gidx0 = gid.x; /* 64 */\n  int lidx0 = lid.x; /* 16 */\n  int alu0 = ((gidx0<<6)+lidx0);\n  float val1 = (*(((device float*)(val0))+(alu0+48)));\n  float val2 = (*(((device float*)(val0))+(alu0+32)));\n  float val3 = (*(((device float*)(val0))+(alu0+16)));\n  float val4 = (*(((device float*)(val0))+alu0));\n  *(buf1+lidx0) = fma(val1,2.0f,fma(val2,2.0f,fma(val3,2.0f,(val4*2.0f))));\n  threadgroup_barrier(mem_flags::mem_threadgroup);\n  *(buf0+0) = 0.0f;\n  for (int Lidx102 = 0; Lidx102 < 16; Lidx102++) {\n    float val5 = (*(buf1+Lidx102));\n    *(buf0+0) = ((*(buf0+0))+val5);\n  }\n  unsigned long val6 = (*(((device unsigned long*)(args_16))+0));\n  if ((lidx0==0)) {\n    *(((device float*)(val6))+gidx0) = (*(buf0+0));\n  }\n}"
103 Ops.PROGRAM dtypes.void [98, 101, 102] ProgramInfo(global_size=(64, 1, 1), local_size=(16, 1, 1), params=(%1, %24), globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
104 Ops.SINK dtypes.void [63, 103]

