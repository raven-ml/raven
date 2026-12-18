# tolk D89 golden=f31459811937a3fe36d97a4f8351c7dd
0 Ops.CONST dtypes.weakint [] 64
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.CAST dtypes.i32 [0] dtypes.i32
3 Ops.SPECIAL dtypes.i32 [2] "gidx0"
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
14 Ops.CONST dtypes.weakint [] 16
15 Ops.CAST dtypes.i32 [14] dtypes.i32
16 Ops.BUFFER dtypes.f32 [5] ParamArg(slot=3, dtype=dtypes.f32, addrspace=AddrSpace.REG)
17 Ops.SPECIAL dtypes.i32 [15] "lidx0"
18 Ops.AFTER dtypes.f32 [16, 17, 3]
19 Ops.INDEX dtypes.f32 [18, 9]
20 Ops.STORE dtypes.void [19, 12]
21 Ops.CONST dtypes.weakint [] 4
22 Ops.CAST dtypes.i32 [21] dtypes.i32
23 Ops.RANGE dtypes.i32 [22] (AxisType.WEAK, 0)
24 Ops.AFTER dtypes.f32 [16, 20, 23]
25 Ops.INDEX dtypes.f32 [24, 9]
26 Ops.LOAD dtypes.f32 [25]
27 Ops.CONST dtypes.weakint [] 4096
28 Ops.PARAM dtypes.f32 [27] ParamArg(slot=1, dtype=dtypes.f32)
29 Ops.SHL dtypes.i32 [23, 22]
30 Ops.ADD dtypes.i32 [29, 17]
31 Ops.CONST dtypes.weakint [] 6
32 Ops.CAST dtypes.i32 [31] dtypes.i32
33 Ops.SHL dtypes.i32 [3, 32]
34 Ops.ADD dtypes.i32 [30, 33]
35 Ops.INDEX dtypes.f32 [28, 34]
36 Ops.LOAD dtypes.f32 [35]
37 Ops.ADD dtypes.f32 [26, 36]
38 Ops.STORE dtypes.void [25, 37]
39 Ops.END dtypes.void [38, 23]
40 Ops.AFTER dtypes.i32 [15, 39]
41 Ops.RANGE dtypes.i32 [40] (AxisType.WEAK, 102)
42 Ops.AFTER dtypes.f32 [6, 13, 41]
43 Ops.INDEX dtypes.f32 [42, 9]
44 Ops.LOAD dtypes.f32 [43]
45 Ops.BUFFER dtypes.f32 [14] ParamArg(slot=5, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
46 Ops.INDEX dtypes.f32 [45, 17]
47 Ops.AFTER dtypes.f32 [16, 39]
48 Ops.INDEX dtypes.f32 [47, 9]
49 Ops.LOAD dtypes.f32 [48]
50 Ops.STORE dtypes.void [46, 49]
51 Ops.BARRIER dtypes.void [50]
52 Ops.AFTER dtypes.f32 [45, 51]
53 Ops.INDEX dtypes.f32 [52, 41]
54 Ops.LOAD dtypes.f32 [53]
55 Ops.ADD dtypes.f32 [44, 54]
56 Ops.STORE dtypes.void [43, 55]
57 Ops.END dtypes.void [56, 41]
58 Ops.AFTER dtypes.f32 [6, 57]
59 Ops.INDEX dtypes.f32 [58, 9]
60 Ops.LOAD dtypes.f32 [59]
61 Ops.CMPEQ dtypes.bool [17, 9]
62 Ops.STORE dtypes.void [4, 60, 61]
63 Ops.SINK dtypes.void [62] KernelInfo(name="r_64_16_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(16, AxisType.LOCAL)),), optimized=True)
64 Ops.PARAM dtypes.u8 [14] ParamArg(slot=0, dtype=dtypes.u8, name="args")
65 Ops.BITCAST dtypes.u64 [64] dtypes.u64
66 Ops.INDEX dtypes.u64 [65, 9]
67 Ops.LOAD dtypes.u64 [66]
68 Ops.REFPARAM dtypes.f32 [0, 67] ParamArg(slot=0, dtype=dtypes.f32)
69 Ops.INDEX dtypes.f32 [68, 3]
70 Ops.CAST dtypes.i32 [5] dtypes.i32
71 Ops.INDEX dtypes.u64 [65, 70]
72 Ops.LOAD dtypes.u64 [71]
73 Ops.REFPARAM dtypes.f32 [27, 72] ParamArg(slot=1, dtype=dtypes.f32)
74 Ops.INDEX dtypes.f32 [73, 34]
75 Ops.LOAD dtypes.f32 [74]
76 Ops.ADD dtypes.f32 [26, 75]
77 Ops.STORE dtypes.void [25, 76]
78 Ops.END dtypes.void [77, 23]
79 Ops.AFTER dtypes.i32 [15, 78]
80 Ops.RANGE dtypes.i32 [79] (AxisType.WEAK, 102)
81 Ops.AFTER dtypes.f32 [6, 13, 80]
82 Ops.INDEX dtypes.f32 [81, 9]
83 Ops.LOAD dtypes.f32 [82]
84 Ops.AFTER dtypes.f32 [16, 78]
85 Ops.INDEX dtypes.f32 [84, 9]
86 Ops.LOAD dtypes.f32 [85]
87 Ops.STORE dtypes.void [46, 86]
88 Ops.BARRIER dtypes.void [87]
89 Ops.AFTER dtypes.f32 [45, 88]
90 Ops.INDEX dtypes.f32 [89, 80]
91 Ops.LOAD dtypes.f32 [90]
92 Ops.ADD dtypes.f32 [83, 91]
93 Ops.STORE dtypes.void [82, 92]
94 Ops.END dtypes.void [93, 80]
95 Ops.AFTER dtypes.f32 [6, 94]
96 Ops.INDEX dtypes.f32 [95, 9]
97 Ops.LOAD dtypes.f32 [96]
98 Ops.STORE dtypes.void [69, 97]
99 Ops.SINK dtypes.void [98] KernelInfo(name="r_64_16_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(16, AxisType.LOCAL)),), estimates=Estimates(ops=21504, lds=90112, mem=16640), optimized=True)
100 Ops.IF dtypes.void [61, 69]
101 Ops.ENDIF dtypes.void [100]
102 Ops.LINEAR dtypes.void [14, 64, 5, 6, 16, 45, 65, 70, 71, 72, 0, 8, 9, 2, 3, 11, 12, 15, 17, 18, 19, 21, 22, 27, 73, 31, 32, 33, 20, 23, 24, 25, 26, 29, 30, 34, 74, 75, 76, 77, 78, 84, 85, 86, 7, 10, 79, 46, 87, 88, 89, 13, 80, 81, 82, 83, 90, 91, 92, 93, 94, 66, 67, 95, 96, 97, 68, 69, 61, 100, 98, 101, 99]
103 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nkernel void r_64_16_4(device unsigned char* args_16, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  float buf0[1];\n  float buf1[1];\n  threadgroup __attribute__((aligned(16))) float buf2[16];\n  unsigned long val0 = (*(((device unsigned long*)(args_16))+1));\n  int gidx0 = gid.x; /* 64 */\n  int lidx0 = lid.x; /* 16 */\n  *(buf1+0) = 0.0f;\n  for (int Lidx0 = 0; Lidx0 < 4; Lidx0++) {\n    float val1 = (*(((device float*)(val0))+((Lidx0<<4)+lidx0+(gidx0<<6))));\n    *(buf1+0) = ((*(buf1+0))+val1);\n  }\n  *(buf2+lidx0) = (*(buf1+0));\n  threadgroup_barrier(mem_flags::mem_threadgroup);\n  *(buf0+0) = 0.0f;\n  for (int Lidx102 = 0; Lidx102 < 16; Lidx102++) {\n    float val2 = (*(buf2+Lidx102));\n    *(buf0+0) = ((*(buf0+0))+val2);\n  }\n  unsigned long val3 = (*(((device unsigned long*)(args_16))+0));\n  if ((lidx0==0)) {\n    *(((device float*)(val3))+gidx0) = (*(buf0+0));\n  }\n}"
104 Ops.PROGRAM dtypes.void [99, 102, 103] ProgramInfo(global_size=(64, 1, 1), local_size=(16, 1, 1), params=(%1, %28), globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
105 Ops.SINK dtypes.void [63, 104]

