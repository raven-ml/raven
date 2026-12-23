# tolk D501 D527 D563 golden=2a4a15f8974211ead0918cb633b99e2f
0 Ops.STACK dtypes.void []
1 Ops.CONST dtypes.weakint [] 2049
2 Ops.PARAM dtypes.i64 [1] ParamArg(slot=0, dtype=dtypes.i64)
3 Ops.CONST dtypes.weakint [] 22
4 Ops.CAST dtypes.i32 [3] dtypes.i32
5 Ops.SPECIAL dtypes.i32 [4] "gidx0"
6 Ops.CONST dtypes.weakint [] 96
7 Ops.CAST dtypes.i32 [6] dtypes.i32
8 Ops.MUL dtypes.i32 [5, 7]
9 Ops.CONST dtypes.weakint [] 32
10 Ops.CAST dtypes.i32 [9] dtypes.i32
11 Ops.SPECIAL dtypes.i32 [10] "lidx0"
12 Ops.CONST dtypes.weakint [] 3
13 Ops.CAST dtypes.i32 [12] dtypes.i32
14 Ops.MUL dtypes.i32 [11, 13]
15 Ops.ADD dtypes.i32 [8, 14]
16 Ops.INDEX dtypes.i64 [2, 15]
17 Ops.CONST dtypes.weakint [] 1023
18 Ops.CAST dtypes.i32 [17] dtypes.i32
19 Ops.AND dtypes.i32 [15, 18]
20 Ops.CAST dtypes.i64 [19] dtypes.i64
21 Ops.CONST dtypes.weakint [] 1
22 Ops.PARAM dtypes.u32 [21] ParamArg(slot=1, dtype=dtypes.u32)
23 Ops.CONST dtypes.weakint [] 5
24 Ops.CAST dtypes.i32 [23] dtypes.i32
25 Ops.SHL dtypes.i32 [5, 24]
26 Ops.ADD dtypes.i32 [25, 11]
27 Ops.CONST dtypes.weakint [] 683
28 Ops.CAST dtypes.i32 [27] dtypes.i32
29 Ops.CMPLT dtypes.bool [26, 28]
30 Ops.CAST dtypes.i32 [21] dtypes.i32
31 Ops.CONST dtypes.weakint [] 0
32 Ops.CAST dtypes.i32 [31] dtypes.i32
33 Ops.WHERE dtypes.i32 [29, 30, 32]
34 Ops.AFTER dtypes.i32 [33, 5, 11]
35 Ops.RANGE dtypes.i32 [34] (AxisType.LOOP, 1)
36 Ops.AFTER dtypes.u32 [22, 35]
37 Ops.INDEX dtypes.u32 [36, 32]
38 Ops.LOAD dtypes.u32 [37]
39 Ops.CAST dtypes.i64 [38] dtypes.i64
40 Ops.ADD dtypes.i64 [20, 39]
41 Ops.STORE dtypes.void [16, 40]
42 Ops.ADD dtypes.i32 [15, 30]
43 Ops.INDEX dtypes.i64 [2, 42]
44 Ops.AND dtypes.i32 [42, 18]
45 Ops.CAST dtypes.i64 [44] dtypes.i64
46 Ops.ADD dtypes.i64 [45, 39]
47 Ops.STORE dtypes.void [43, 46]
48 Ops.CONST dtypes.weakint [] 2
49 Ops.CAST dtypes.i32 [48] dtypes.i32
50 Ops.ADD dtypes.i32 [15, 49]
51 Ops.INDEX dtypes.i64 [2, 50]
52 Ops.CONST dtypes.weakint [] 682
53 Ops.CAST dtypes.i32 [52] dtypes.i32
54 Ops.CMPLT dtypes.bool [26, 53]
55 Ops.AND dtypes.i32 [50, 18]
56 Ops.CAST dtypes.i64 [55] dtypes.i64
57 Ops.ADD dtypes.i64 [56, 39]
58 Ops.CAST dtypes.i64 [31] dtypes.i64
59 Ops.WHERE dtypes.i64 [54, 57, 58]
60 Ops.PARAM dtypes.u32 [21] ParamArg(slot=2, dtype=dtypes.u32)
61 Ops.AFTER dtypes.u32 [60, 35]
62 Ops.INDEX dtypes.u32 [61, 32]
63 Ops.CAST dtypes.u32 [31] dtypes.u32
64 Ops.CONST dtypes.weakint [] 681
65 Ops.CAST dtypes.i32 [64] dtypes.i32
66 Ops.CMPLT dtypes.bool [65, 26]
67 Ops.LOAD dtypes.u32 [62, 63, 66]
68 Ops.CAST dtypes.i64 [67] dtypes.i64
69 Ops.ADD dtypes.i64 [59, 68]
70 Ops.STORE dtypes.void [51, 69]
71 Ops.AFTER dtypes.void [0, 41, 47, 70]
72 Ops.END dtypes.void [71, 35]
73 Ops.AFTER dtypes.void [0, 72, 72, 72]
74 Ops.SINK dtypes.void [73] KernelInfo(name="E_22_32_3", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(3, AxisType.UPCAST)), Opt(op=OptOps.PADTO, axis=0, arg=32), Opt(op=OptOps.SPLIT, axis=0, arg=(32, AxisType.LOCAL))), optimized=True)
75 Ops.CONST dtypes.weakint [] 24
76 Ops.PARAM dtypes.u8 [75] ParamArg(slot=0, dtype=dtypes.u8, name="args")
77 Ops.BITCAST dtypes.u64 [76] dtypes.u64
78 Ops.INDEX dtypes.u64 [77, 32]
79 Ops.LOAD dtypes.u64 [78]
80 Ops.REFPARAM dtypes.i64 [1, 79] ParamArg(slot=0, dtype=dtypes.i64)
81 Ops.INDEX dtypes.i64 [80, 15]
82 Ops.INDEX dtypes.u64 [77, 30]
83 Ops.LOAD dtypes.u64 [82]
84 Ops.REFPARAM dtypes.u32 [21, 83] ParamArg(slot=1, dtype=dtypes.u32)
85 Ops.AFTER dtypes.u32 [84, 35]
86 Ops.INDEX dtypes.u32 [85, 32]
87 Ops.LOAD dtypes.u32 [86]
88 Ops.CAST dtypes.i64 [87] dtypes.i64
89 Ops.ADD dtypes.i64 [20, 88]
90 Ops.STORE dtypes.void [81, 89]
91 Ops.INDEX dtypes.i64 [80, 42]
92 Ops.ADD dtypes.i64 [45, 88]
93 Ops.STORE dtypes.void [91, 92]
94 Ops.INDEX dtypes.i64 [80, 50]
95 Ops.ADD dtypes.i64 [56, 88]
96 Ops.WHERE dtypes.i64 [54, 95, 58]
97 Ops.INDEX dtypes.u64 [77, 49]
98 Ops.LOAD dtypes.u64 [97]
99 Ops.REFPARAM dtypes.u32 [21, 98] ParamArg(slot=2, dtype=dtypes.u32)
100 Ops.AFTER dtypes.u32 [99, 35]
101 Ops.INDEX dtypes.u32 [100, 32]
102 Ops.LOAD dtypes.u32 [101, 63, 66]
103 Ops.CAST dtypes.i64 [102] dtypes.i64
104 Ops.ADD dtypes.i64 [96, 103]
105 Ops.STORE dtypes.void [94, 104]
106 Ops.AFTER dtypes.void [0, 90, 93, 105]
107 Ops.END dtypes.void [106, 35]
108 Ops.AFTER dtypes.void [0, 107, 107, 107]
109 Ops.SINK dtypes.void [108] KernelInfo(name="E_22_32_3", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(3, AxisType.UPCAST)), Opt(op=OptOps.PADTO, axis=0, arg=32), Opt(op=OptOps.SPLIT, axis=0, arg=(32, AxisType.LOCAL))), estimates=Estimates(ops=9856, lds=22528, mem=16400), optimized=True)
110 Ops.LINEAR dtypes.void [75, 76, 77, 31, 32, 78, 79, 21, 30, 82, 83, 48, 49, 97, 98, 0, 1, 80, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 81, 17, 18, 19, 20, 84, 23, 24, 25, 26, 27, 28, 29, 33, 34, 42, 91, 44, 45, 50, 94, 52, 53, 54, 55, 56, 58, 99, 63, 64, 65, 66, 35, 85, 86, 87, 100, 101, 102, 88, 89, 92, 95, 96, 103, 104, 90, 93, 105, 106, 107, 108, 109]
111 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nkernel void E_22_32_3(device unsigned char* args_24, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  unsigned long val0 = (*(((device unsigned long*)(args_24))+0));\n  unsigned long val1 = (*(((device unsigned long*)(args_24))+1));\n  unsigned long val2 = (*(((device unsigned long*)(args_24))+2));\n  int gidx0 = gid.x; /* 22 */\n  int lidx0 = lid.x; /* 32 */\n  int alu0 = ((gidx0*96)+(lidx0*3));\n  int alu1 = ((gidx0<<5)+lidx0);\n  int alu2 = ((alu1<683)?1:0);\n  int alu3 = (alu0+1);\n  int alu4 = (alu0+2);\n  for (int Lidx1 = 0; Lidx1 < alu2; Lidx1++) {\n    uint val3 = (*(((device uint*)(val1))+0));\n    uint val4 = ((681<alu1)?*(((device uint*)(val2))+0):0u);\n    long cast0 = ((long)(val3));\n    long alu5 = ((alu1<682)?(((long)((alu4&1023)))+cast0):0l);\n    *(((device long*)(val0))+alu0) = (((long)((alu0&1023)))+cast0);\n    *(((device long*)(val0))+alu3) = (((long)((alu3&1023)))+cast0);\n    *(((device long*)(val0))+alu4) = (alu5+((long)(val4)));\n  }\n}"
112 Ops.PROGRAM dtypes.void [109, 110, 111] ProgramInfo(global_size=(22, 1, 1), local_size=(32, 1, 1), params=(%2, %22, %60), globals=(0, 1, 2), outs=(0,), ins=(1, 2), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
113 Ops.SINK dtypes.void [74, 112]

