# tolk D89 D735 golden=f31459811937a3fe36d97a4f8351c7dd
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
29 Ops.INDEX dtypes.f32 [24, 28]
30 Ops.LOAD dtypes.f32 [29]
31 Ops.ADD dtypes.i32 [28, 15]
32 Ops.INDEX dtypes.f32 [24, 31]
33 Ops.LOAD dtypes.f32 [32]
34 Ops.ADD dtypes.f32 [30, 33]
35 Ops.CONST dtypes.weakint [] 32
36 Ops.CAST dtypes.i32 [35] dtypes.i32
37 Ops.ADD dtypes.i32 [28, 36]
38 Ops.INDEX dtypes.f32 [24, 37]
39 Ops.LOAD dtypes.f32 [38]
40 Ops.ADD dtypes.f32 [34, 39]
41 Ops.CONST dtypes.weakint [] 48
42 Ops.CAST dtypes.i32 [41] dtypes.i32
43 Ops.ADD dtypes.i32 [28, 42]
44 Ops.INDEX dtypes.f32 [24, 43]
45 Ops.LOAD dtypes.f32 [44]
46 Ops.ADD dtypes.f32 [40, 45]
47 Ops.STORE dtypes.void [22, 46]
48 Ops.BARRIER dtypes.void [47]
49 Ops.AFTER dtypes.f32 [20, 48]
50 Ops.INDEX dtypes.f32 [49, 16]
51 Ops.LOAD dtypes.f32 [50]
52 Ops.ADD dtypes.f32 [19, 51]
53 Ops.STORE dtypes.void [18, 52]
54 Ops.END dtypes.void [53, 16]
55 Ops.AFTER dtypes.f32 [6, 54]
56 Ops.INDEX dtypes.f32 [55, 9]
57 Ops.LOAD dtypes.f32 [56]
58 Ops.CMPEQ dtypes.bool [21, 9]
59 Ops.STORE dtypes.void [4, 57, 58]
60 Ops.SINK dtypes.void [59] KernelInfo(name="r_64_16_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=2, arg=(0, AxisType.UPCAST))), optimized=True)
61 Ops.PARAM dtypes.u8 [14] ParamArg(slot=0, dtype=dtypes.u8, name="args")
62 Ops.BITCAST dtypes.u64 [61] dtypes.u64
63 Ops.INDEX dtypes.u64 [62, 9]
64 Ops.LOAD dtypes.u64 [63]
65 Ops.REFPARAM dtypes.f32 [0, 64] ParamArg(slot=0, dtype=dtypes.f32)
66 Ops.INDEX dtypes.f32 [65, 3]
67 Ops.CAST dtypes.i32 [5] dtypes.i32
68 Ops.INDEX dtypes.u64 [62, 67]
69 Ops.LOAD dtypes.u64 [68]
70 Ops.REFPARAM dtypes.f32 [23, 69] ParamArg(slot=1, dtype=dtypes.f32)
71 Ops.INDEX dtypes.f32 [70, 28]
72 Ops.LOAD dtypes.f32 [71]
73 Ops.INDEX dtypes.f32 [70, 31]
74 Ops.LOAD dtypes.f32 [73]
75 Ops.ADD dtypes.f32 [72, 74]
76 Ops.INDEX dtypes.f32 [70, 37]
77 Ops.LOAD dtypes.f32 [76]
78 Ops.ADD dtypes.f32 [75, 77]
79 Ops.INDEX dtypes.f32 [70, 43]
80 Ops.LOAD dtypes.f32 [79]
81 Ops.ADD dtypes.f32 [78, 80]
82 Ops.STORE dtypes.void [22, 81]
83 Ops.BARRIER dtypes.void [82]
84 Ops.AFTER dtypes.f32 [20, 83]
85 Ops.INDEX dtypes.f32 [84, 16]
86 Ops.LOAD dtypes.f32 [85]
87 Ops.ADD dtypes.f32 [19, 86]
88 Ops.STORE dtypes.void [18, 87]
89 Ops.END dtypes.void [88, 16]
90 Ops.AFTER dtypes.f32 [6, 89]
91 Ops.INDEX dtypes.f32 [90, 9]
92 Ops.LOAD dtypes.f32 [91]
93 Ops.STORE dtypes.void [66, 92]
94 Ops.SINK dtypes.void [93] KernelInfo(name="r_64_16_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=2, arg=(0, AxisType.UPCAST))), estimates=Estimates(ops=20480, lds=90112, mem=16640), optimized=True)
95 Ops.IF dtypes.void [58, 66]
96 Ops.ENDIF dtypes.void [95]
97 Ops.LINEAR dtypes.void [14, 61, 5, 6, 20, 62, 67, 68, 69, 0, 2, 3, 15, 21, 23, 70, 25, 26, 27, 28, 71, 72, 31, 73, 74, 35, 36, 37, 76, 77, 41, 42, 43, 79, 80, 8, 9, 7, 10, 11, 12, 22, 75, 78, 81, 82, 83, 84, 13, 16, 17, 18, 19, 85, 86, 87, 88, 89, 63, 64, 90, 91, 92, 65, 66, 58, 95, 93, 96, 94]
98 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nkernel void r_64_16_4(device unsigned char* args_16, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  float buf0[1];\n  threadgroup __attribute__((aligned(16))) float buf1[16];\n  unsigned long val0 = (*(((device unsigned long*)(args_16))+1));\n  int gidx0 = gid.x; /* 64 */\n  int lidx0 = lid.x; /* 16 */\n  int alu0 = ((gidx0<<6)+lidx0);\n  float val1 = (*(((device float*)(val0))+alu0));\n  float val2 = (*(((device float*)(val0))+(alu0+16)));\n  float val3 = (*(((device float*)(val0))+(alu0+32)));\n  float val4 = (*(((device float*)(val0))+(alu0+48)));\n  *(buf1+lidx0) = (val1+val2+val3+val4);\n  threadgroup_barrier(mem_flags::mem_threadgroup);\n  *(buf0+0) = 0.0f;\n  for (int Lidx102 = 0; Lidx102 < 16; Lidx102++) {\n    float val5 = (*(buf1+Lidx102));\n    *(buf0+0) = ((*(buf0+0))+val5);\n  }\n  unsigned long val6 = (*(((device unsigned long*)(args_16))+0));\n  if ((lidx0==0)) {\n    *(((device float*)(val6))+gidx0) = (*(buf0+0));\n  }\n}"
99 Ops.PROGRAM dtypes.void [94, 97, 98] ProgramInfo(global_size=(64, 1, 1), local_size=(16, 1, 1), params=(%1, %24), globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
100 Ops.SINK dtypes.void [60, 99]

