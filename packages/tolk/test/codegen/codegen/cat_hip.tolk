# tolk D501 D527 golden=374ec0aa5dcf2617681e316f316a92e4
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
71 Ops.STORE dtypes.void [16, 37]
72 Ops.STORE dtypes.void [41, 45]
73 Ops.STORE dtypes.void [50, 67]
74 Ops.AFTER dtypes.void [0, 71, 72, 73]
75 Ops.SINK dtypes.void [74] KernelInfo(name="E_22_32_3", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(3, AxisType.UPCAST)), Opt(op=OptOps.PADTO, axis=0, arg=32), Opt(op=OptOps.SPLIT, axis=0, arg=(32, AxisType.LOCAL))), estimates=Estimates(ops=11264, lds=19716, mem=16400), optimized=True)
76 Ops.IF dtypes.void [23, 16]
77 Ops.ENDIF dtypes.void [76]
78 Ops.IF dtypes.void [23, 41]
79 Ops.ENDIF dtypes.void [78]
80 Ops.IF dtypes.void [23, 50]
81 Ops.ENDIF dtypes.void [80]
82 Ops.LINEAR dtypes.void [1, 2, 28, 29, 58, 30, 31, 32, 33, 3, 4, 5, 9, 10, 11, 17, 18, 19, 20, 21, 22, 23, 59, 60, 61, 62, 63, 64, 65, 0, 6, 7, 8, 12, 13, 14, 15, 16, 24, 25, 26, 27, 34, 35, 36, 37, 39, 40, 41, 42, 43, 44, 45, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 66, 67, 76, 71, 77, 78, 72, 79, 80, 73, 81, 74, 75]
83 Ops.SOURCE dtypes.void [] "typedef long unsigned int size_t;\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_size(unsigned int);\nextern \"C\" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 32))) E_22_32_3(long* data0_2049, unsigned int* data1_1, unsigned int* data2_1) {\n  unsigned int val0 = (*(data1_1+0));\n  int gidx0 = __ockl_get_group_id(0); /* 22 */\n  int lidx0 = __ockl_get_local_id(0); /* 32 */\n  int alu0 = ((gidx0<<5)+lidx0);\n  bool alu1 = (alu0<683);\n  unsigned int val1 = (((681<alu0)&alu1)?*(data2_1+0):0u);\n  int alu2 = ((gidx0*96)+(lidx0*3));\n  long cast0 = ((long)(val0));\n  long alu3 = (alu1?(((long)((alu2&1023)))+cast0):0l);\n  int alu4 = (alu2+1);\n  long alu5 = (alu1?(((long)((alu4&1023)))+cast0):0l);\n  int alu6 = (alu2+2);\n  long alu7 = ((alu0<682)?(((long)((alu6&1023)))+cast0):0l);\n  if (alu1) {\n    *(data0_2049+alu2) = alu3;\n  }\n  if (alu1) {\n    *(data0_2049+alu4) = alu5;\n  }\n  if (alu1) {\n    *(data0_2049+alu6) = (alu7+((long)(val1)));\n  }\n}"
84 Ops.PROGRAM dtypes.void [75, 82, 83] ProgramInfo(global_size=(22, 1, 1), local_size=(32, 1, 1), params=(%2, %29, %58), globals=(0, 1, 2), outs=(0,), ins=(1, 2), target=Target(device="AMD", renderer="HIP", arch="gfx1100"))
85 Ops.SINK dtypes.void [70, 84]

