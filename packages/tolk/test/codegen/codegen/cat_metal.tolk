# tolk D501 D527 golden=2a4a15f8974211ead0918cb633b99e2f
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
17 Ops.CONST dtypes.weakint [] 5
18 Ops.CAST dtypes.i32 [17] dtypes.i32
19 Ops.SHL dtypes.i32 [5, 18]
20 Ops.ADD dtypes.i32 [19, 11]
21 Ops.CONST dtypes.weakint [] 683
22 Ops.CAST dtypes.i32 [21] dtypes.i32
23 Ops.CMPLT dtypes.bool [20, 22]
24 Ops.CONST dtypes.weakint [] 1023
25 Ops.CAST dtypes.i32 [24] dtypes.i32
26 Ops.AND dtypes.i32 [15, 25]
27 Ops.CAST dtypes.i64 [26] dtypes.i64
28 Ops.CONST dtypes.weakint [] 1
29 Ops.PARAM dtypes.u32 [28] ParamArg(slot=1, dtype=dtypes.u32)
30 Ops.CONST dtypes.weakint [] 0
31 Ops.CAST dtypes.i32 [30] dtypes.i32
32 Ops.INDEX dtypes.u32 [29, 31]
33 Ops.LOAD dtypes.u32 [32]
34 Ops.CAST dtypes.i64 [33] dtypes.i64
35 Ops.ADD dtypes.i64 [27, 34]
36 Ops.CAST dtypes.i64 [30] dtypes.i64
37 Ops.WHERE dtypes.i64 [23, 35, 36]
38 Ops.STORE dtypes.void [16, 37, 23]
39 Ops.CAST dtypes.i32 [28] dtypes.i32
40 Ops.ADD dtypes.i32 [15, 39]
41 Ops.INDEX dtypes.i64 [2, 40]
42 Ops.AND dtypes.i32 [40, 25]
43 Ops.CAST dtypes.i64 [42] dtypes.i64
44 Ops.ADD dtypes.i64 [43, 34]
45 Ops.WHERE dtypes.i64 [23, 44, 36]
46 Ops.STORE dtypes.void [41, 45, 23]
47 Ops.CONST dtypes.weakint [] 2
48 Ops.CAST dtypes.i32 [47] dtypes.i32
49 Ops.ADD dtypes.i32 [15, 48]
50 Ops.INDEX dtypes.i64 [2, 49]
51 Ops.CONST dtypes.weakint [] 682
52 Ops.CAST dtypes.i32 [51] dtypes.i32
53 Ops.CMPLT dtypes.bool [20, 52]
54 Ops.AND dtypes.i32 [49, 25]
55 Ops.CAST dtypes.i64 [54] dtypes.i64
56 Ops.ADD dtypes.i64 [55, 34]
57 Ops.WHERE dtypes.i64 [53, 56, 36]
58 Ops.PARAM dtypes.u32 [28] ParamArg(slot=2, dtype=dtypes.u32)
59 Ops.INDEX dtypes.u32 [58, 31]
60 Ops.CAST dtypes.u32 [30] dtypes.u32
61 Ops.CONST dtypes.weakint [] 681
62 Ops.CAST dtypes.i32 [61] dtypes.i32
63 Ops.CMPLT dtypes.bool [62, 20]
64 Ops.AND dtypes.bool [63, 23]
65 Ops.LOAD dtypes.u32 [59, 60, 64]
66 Ops.CAST dtypes.i64 [65] dtypes.i64
67 Ops.ADD dtypes.i64 [57, 66]
68 Ops.STORE dtypes.void [50, 67, 23]
69 Ops.AFTER dtypes.void [0, 38, 46, 68]
70 Ops.SINK dtypes.void [69] KernelInfo(name="E_22_32_3", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(3, AxisType.UPCAST)), Opt(op=OptOps.PADTO, axis=0, arg=32), Opt(op=OptOps.SPLIT, axis=0, arg=(32, AxisType.LOCAL))), optimized=True)
71 Ops.CONST dtypes.weakint [] 24
72 Ops.PARAM dtypes.u8 [71] ParamArg(slot=0, dtype=dtypes.u8, name="args")
73 Ops.BITCAST dtypes.u64 [72] dtypes.u64
74 Ops.INDEX dtypes.u64 [73, 31]
75 Ops.LOAD dtypes.u64 [74]
76 Ops.REFPARAM dtypes.i64 [1, 75] ParamArg(slot=0, dtype=dtypes.i64)
77 Ops.INDEX dtypes.i64 [76, 15]
78 Ops.INDEX dtypes.u64 [73, 39]
79 Ops.LOAD dtypes.u64 [78]
80 Ops.REFPARAM dtypes.u32 [28, 79] ParamArg(slot=1, dtype=dtypes.u32)
81 Ops.INDEX dtypes.u32 [80, 31]
82 Ops.LOAD dtypes.u32 [81]
83 Ops.CAST dtypes.i64 [82] dtypes.i64
84 Ops.ADD dtypes.i64 [27, 83]
85 Ops.WHERE dtypes.i64 [23, 84, 36]
86 Ops.STORE dtypes.void [77, 85]
87 Ops.INDEX dtypes.i64 [76, 40]
88 Ops.ADD dtypes.i64 [43, 83]
89 Ops.WHERE dtypes.i64 [23, 88, 36]
90 Ops.STORE dtypes.void [87, 89]
91 Ops.INDEX dtypes.i64 [76, 49]
92 Ops.ADD dtypes.i64 [55, 83]
93 Ops.WHERE dtypes.i64 [53, 92, 36]
94 Ops.INDEX dtypes.u64 [73, 48]
95 Ops.LOAD dtypes.u64 [94]
96 Ops.REFPARAM dtypes.u32 [28, 95] ParamArg(slot=2, dtype=dtypes.u32)
97 Ops.INDEX dtypes.u32 [96, 31]
98 Ops.LOAD dtypes.u32 [97, 60, 64]
99 Ops.CAST dtypes.i64 [98] dtypes.i64
100 Ops.ADD dtypes.i64 [93, 99]
101 Ops.STORE dtypes.void [91, 100]
102 Ops.AFTER dtypes.void [0, 86, 90, 101]
103 Ops.SINK dtypes.void [102] KernelInfo(name="E_22_32_3", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(3, AxisType.UPCAST)), Opt(op=OptOps.PADTO, axis=0, arg=32), Opt(op=OptOps.SPLIT, axis=0, arg=(32, AxisType.LOCAL))), estimates=Estimates(ops=11264, lds=19716, mem=16400), optimized=True)
104 Ops.IF dtypes.void [23, 77]
105 Ops.ENDIF dtypes.void [104]
106 Ops.IF dtypes.void [23, 87]
107 Ops.ENDIF dtypes.void [106]
108 Ops.IF dtypes.void [23, 91]
109 Ops.ENDIF dtypes.void [108]
110 Ops.LINEAR dtypes.void [71, 72, 73, 30, 31, 74, 75, 28, 39, 78, 79, 80, 81, 82, 47, 48, 94, 95, 3, 4, 5, 9, 10, 11, 17, 18, 19, 20, 21, 22, 23, 96, 97, 60, 61, 62, 63, 64, 98, 0, 1, 76, 6, 7, 8, 12, 13, 14, 15, 77, 24, 25, 26, 27, 83, 84, 36, 85, 40, 87, 42, 43, 88, 89, 49, 91, 51, 52, 53, 54, 55, 92, 93, 99, 100, 104, 86, 105, 106, 90, 107, 108, 101, 109, 102, 103]
111 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nkernel void E_22_32_3(device unsigned char* args_24, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  unsigned long val0 = (*(((device unsigned long*)(args_24))+0));\n  unsigned long val1 = (*(((device unsigned long*)(args_24))+1));\n  uint val2 = (*(((device uint*)(val1))+0));\n  unsigned long val3 = (*(((device unsigned long*)(args_24))+2));\n  int gidx0 = gid.x; /* 22 */\n  int lidx0 = lid.x; /* 32 */\n  int alu0 = ((gidx0<<5)+lidx0);\n  bool alu1 = (alu0<683);\n  uint val4 = (((681<alu0)&alu1)?*(((device uint*)(val3))+0):0u);\n  int alu2 = ((gidx0*96)+(lidx0*3));\n  long cast0 = ((long)(val2));\n  long alu3 = (alu1?(((long)((alu2&1023)))+cast0):0l);\n  int alu4 = (alu2+1);\n  long alu5 = (alu1?(((long)((alu4&1023)))+cast0):0l);\n  int alu6 = (alu2+2);\n  long alu7 = ((alu0<682)?(((long)((alu6&1023)))+cast0):0l);\n  if (alu1) {\n    *(((device long*)(val0))+alu2) = alu3;\n  }\n  if (alu1) {\n    *(((device long*)(val0))+alu4) = alu5;\n  }\n  if (alu1) {\n    *(((device long*)(val0))+alu6) = (alu7+((long)(val4)));\n  }\n}"
112 Ops.PROGRAM dtypes.void [103, 110, 111] ProgramInfo(global_size=(22, 1, 1), local_size=(32, 1, 1), params=(%2, %29, %58), globals=(0, 1, 2), outs=(0,), ins=(1, 2), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
113 Ops.SINK dtypes.void [70, 112]

