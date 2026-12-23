# tolk D89 D563 D735 golden=c83a8b5c8444271f9b6d27cd829f761c
0 Ops.CONST dtypes.weakint [] 32
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.CONST dtypes.weakint [] 16
3 Ops.CAST dtypes.i32 [2] dtypes.i32
4 Ops.SPECIAL dtypes.i32 [3] "lidx1"
5 Ops.AFTER dtypes.f32 [1, 4]
6 Ops.CONST dtypes.weakint [] 2
7 Ops.CAST dtypes.i32 [6] dtypes.i32
8 Ops.SPECIAL dtypes.i32 [7] "gidx0"
9 Ops.CONST dtypes.weakint [] 4
10 Ops.CAST dtypes.i32 [9] dtypes.i32
11 Ops.SHL dtypes.i32 [8, 10]
12 Ops.SPECIAL dtypes.i32 [3] "lidx0"
13 Ops.ADD dtypes.i32 [11, 12]
14 Ops.INDEX dtypes.f32 [5, 13]
15 Ops.CONST dtypes.weakint [] 1
16 Ops.BUFFER dtypes.f32 [15] ParamArg(slot=1, dtype=dtypes.f32, addrspace=AddrSpace.REG)
17 Ops.CONST dtypes.weakint [] 0
18 Ops.CAST dtypes.i32 [17] dtypes.i32
19 Ops.CMPEQ dtypes.bool [4, 18]
20 Ops.CAST dtypes.i32 [15] dtypes.i32
21 Ops.WHERE dtypes.i32 [19, 20, 18]
22 Ops.CONST dtypes.weakint [] 256
23 Ops.BUFFER dtypes.f32 [22] ParamArg(slot=3, dtype=dtypes.f32, addrspace=AddrSpace.LOCAL)
24 Ops.SHL dtypes.i32 [12, 10]
25 Ops.ADD dtypes.i32 [24, 4]
26 Ops.INDEX dtypes.f32 [23, 25]
27 Ops.CONST dtypes.weakint [] 1024
28 Ops.PARAM dtypes.f32 [27] ParamArg(slot=1, dtype=dtypes.f32)
29 Ops.CONST dtypes.weakint [] 5
30 Ops.CAST dtypes.i32 [29] dtypes.i32
31 Ops.SHL dtypes.i32 [4, 30]
32 Ops.ADD dtypes.i32 [13, 31]
33 Ops.INDEX dtypes.f32 [28, 32]
34 Ops.LOAD dtypes.f32 [33]
35 Ops.CONST dtypes.weakint [] 512
36 Ops.CAST dtypes.i32 [35] dtypes.i32
37 Ops.ADD dtypes.i32 [32, 36]
38 Ops.INDEX dtypes.f32 [28, 37]
39 Ops.LOAD dtypes.f32 [38]
40 Ops.CMPLT dtypes.bool [34, 39]
41 Ops.WHERE dtypes.f32 [40, 39, 34]
42 Ops.STORE dtypes.void [26, 41]
43 Ops.BARRIER dtypes.void [42]
44 Ops.AFTER dtypes.i32 [21, 8, 12, 4, 43]
45 Ops.RANGE dtypes.i32 [44] (AxisType.LOOP, 104)
46 Ops.AFTER dtypes.f32 [16, 8, 12, 45]
47 Ops.INDEX dtypes.f32 [46, 18]
48 Ops.CONST dtypes.weakfloat [] -inf
49 Ops.CAST dtypes.f32 [48] dtypes.f32
50 Ops.STORE dtypes.void [47, 49]
51 Ops.AFTER dtypes.i32 [3, 45]
52 Ops.AFTER dtypes.i32 [51, 45]
53 Ops.RANGE dtypes.i32 [52] (AxisType.WEAK, 103)
54 Ops.AFTER dtypes.f32 [16, 50, 53]
55 Ops.INDEX dtypes.f32 [54, 18]
56 Ops.LOAD dtypes.f32 [55]
57 Ops.AFTER dtypes.f32 [23, 43]
58 Ops.ADD dtypes.i32 [24, 53]
59 Ops.INDEX dtypes.f32 [57, 58]
60 Ops.LOAD dtypes.f32 [59]
61 Ops.CMPLT dtypes.bool [56, 60]
62 Ops.WHERE dtypes.f32 [61, 60, 56]
63 Ops.STORE dtypes.void [55, 62]
64 Ops.END dtypes.void [63, 53]
65 Ops.AFTER dtypes.f32 [16, 64]
66 Ops.INDEX dtypes.f32 [65, 18]
67 Ops.LOAD dtypes.f32 [66]
68 Ops.STORE dtypes.void [14, 67]
69 Ops.END dtypes.void [68, 45]
70 Ops.SINK dtypes.void [69] KernelInfo(name="r_2_16_16_2", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=2, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=3, arg=(0, AxisType.UPCAST))), optimized=True)
71 Ops.PARAM dtypes.u8 [2] ParamArg(slot=0, dtype=dtypes.u8, name="args")
72 Ops.BITCAST dtypes.u64 [71] dtypes.u64
73 Ops.INDEX dtypes.u64 [72, 18]
74 Ops.LOAD dtypes.u64 [73]
75 Ops.REFPARAM dtypes.f32 [0, 74] ParamArg(slot=0, dtype=dtypes.f32)
76 Ops.AFTER dtypes.f32 [75, 4]
77 Ops.INDEX dtypes.f32 [76, 13]
78 Ops.INDEX dtypes.u64 [72, 20]
79 Ops.LOAD dtypes.u64 [78]
80 Ops.REFPARAM dtypes.f32 [27, 79] ParamArg(slot=1, dtype=dtypes.f32)
81 Ops.INDEX dtypes.f32 [80, 32]
82 Ops.LOAD dtypes.f32 [81]
83 Ops.INDEX dtypes.f32 [80, 37]
84 Ops.LOAD dtypes.f32 [83]
85 Ops.CMPLT dtypes.bool [82, 84]
86 Ops.WHERE dtypes.f32 [85, 84, 82]
87 Ops.STORE dtypes.void [26, 86]
88 Ops.BARRIER dtypes.void [87]
89 Ops.AFTER dtypes.i32 [21, 8, 12, 4, 88]
90 Ops.RANGE dtypes.i32 [89] (AxisType.LOOP, 104)
91 Ops.AFTER dtypes.f32 [16, 8, 12, 90]
92 Ops.INDEX dtypes.f32 [91, 18]
93 Ops.STORE dtypes.void [92, 49]
94 Ops.AFTER dtypes.i32 [3, 90]
95 Ops.AFTER dtypes.i32 [94, 90]
96 Ops.RANGE dtypes.i32 [95] (AxisType.WEAK, 103)
97 Ops.AFTER dtypes.f32 [16, 93, 96]
98 Ops.INDEX dtypes.f32 [97, 18]
99 Ops.LOAD dtypes.f32 [98]
100 Ops.AFTER dtypes.f32 [23, 88]
101 Ops.ADD dtypes.i32 [24, 96]
102 Ops.INDEX dtypes.f32 [100, 101]
103 Ops.LOAD dtypes.f32 [102]
104 Ops.CMPLT dtypes.bool [99, 103]
105 Ops.WHERE dtypes.f32 [104, 103, 99]
106 Ops.STORE dtypes.void [98, 105]
107 Ops.END dtypes.void [106, 96]
108 Ops.AFTER dtypes.f32 [16, 107]
109 Ops.INDEX dtypes.f32 [108, 18]
110 Ops.LOAD dtypes.f32 [109]
111 Ops.STORE dtypes.void [77, 110]
112 Ops.END dtypes.void [111, 90]
113 Ops.SINK dtypes.void [112] KernelInfo(name="r_2_16_16_2", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=2, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=3, arg=(0, AxisType.UPCAST))), estimates=Estimates(ops=18432, lds=40960, mem=4224), optimized=True)
114 Ops.LINEAR dtypes.void [2, 71, 15, 16, 22, 23, 72, 17, 18, 73, 74, 20, 78, 79, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 27, 80, 29, 30, 31, 32, 81, 82, 35, 36, 37, 83, 84, 0, 75, 76, 77, 19, 21, 24, 25, 26, 85, 86, 87, 88, 89, 48, 49, 100, 90, 91, 92, 94, 95, 93, 96, 97, 98, 99, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113]
115 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nkernel void r_2_16_16_2(device unsigned char* args_16, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  float buf0[1];\n  threadgroup __attribute__((aligned(16))) float buf1[256];\n  unsigned long val0 = (*(((device unsigned long*)(args_16))+0));\n  unsigned long val1 = (*(((device unsigned long*)(args_16))+1));\n  int lidx1 = lid.y; /* 16 */\n  int gidx0 = gid.x; /* 2 */\n  int lidx0 = lid.x; /* 16 */\n  int alu0 = ((gidx0<<4)+lidx0);\n  int alu1 = (alu0+(lidx1<<5));\n  float val2 = (*(((device float*)(val1))+alu1));\n  float val3 = (*(((device float*)(val1))+(alu1+512)));\n  int alu2 = ((lidx1==0)?1:0);\n  int alu3 = (lidx0<<4);\n  float alu4 = ((val2<val3)?val3:val2);\n  *(buf1+(alu3+lidx1)) = alu4;\n  threadgroup_barrier(mem_flags::mem_threadgroup);\n  for (int Lidx104 = 0; Lidx104 < alu2; Lidx104++) {\n    *(buf0+0) = ((float)(-INFINITY));\n    for (int Lidx103 = 0; Lidx103 < 16; Lidx103++) {\n      float val4 = (*(buf0+0));\n      float val5 = (*(buf1+(alu3+Lidx103)));\n      float alu8 = ((val4<val5)?val5:val4);\n      *(buf0+0) = alu8;\n    }\n    *(((device float*)(val0))+alu0) = (*(buf0+0));\n  }\n}"
116 Ops.PROGRAM dtypes.void [113, 114, 115] ProgramInfo(global_size=(2, 1, 1), local_size=(16, 16, 1), params=(%1, %28), globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
117 Ops.SINK dtypes.void [70, 116]

