# tolk D501 D527 D563 golden=374ec0aa5dcf2617681e316f316a92e4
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
75 Ops.IF dtypes.void [29]
76 Ops.ENDIF dtypes.void [75]
77 Ops.AFTER dtypes.void [0, 76, 76, 76]
78 Ops.SINK dtypes.void [77] KernelInfo(name="E_22_32_3", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(3, AxisType.UPCAST)), Opt(op=OptOps.PADTO, axis=0, arg=32), Opt(op=OptOps.SPLIT, axis=0, arg=(32, AxisType.LOCAL))), estimates=Estimates(ops=9152, lds=22528, mem=16400), optimized=True)
79 Ops.AFTER dtypes.i32 [32, 75]
80 Ops.AFTER dtypes.u32 [22, 79]
81 Ops.INDEX dtypes.u32 [80, 32]
82 Ops.LOAD dtypes.u32 [81]
83 Ops.AFTER dtypes.u32 [60, 79]
84 Ops.INDEX dtypes.u32 [83, 32]
85 Ops.LOAD dtypes.u32 [84, 63, 66]
86 Ops.CAST dtypes.i64 [82] dtypes.i64
87 Ops.ADD dtypes.i64 [20, 86]
88 Ops.ADD dtypes.i64 [45, 86]
89 Ops.ADD dtypes.i64 [56, 86]
90 Ops.WHERE dtypes.i64 [54, 89, 58]
91 Ops.CAST dtypes.i64 [85] dtypes.i64
92 Ops.ADD dtypes.i64 [90, 91]
93 Ops.STORE dtypes.void [16, 87]
94 Ops.STORE dtypes.void [43, 88]
95 Ops.STORE dtypes.void [51, 92]
96 Ops.AFTER dtypes.void [0, 93, 94, 95]
97 Ops.LINEAR dtypes.void [1, 2, 21, 22, 60, 0, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 42, 43, 44, 45, 48, 49, 50, 51, 52, 53, 54, 55, 56, 58, 63, 64, 65, 66, 31, 32, 75, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 76, 77, 78]
98 Ops.SOURCE dtypes.void [] "typedef long unsigned int size_t;\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_size(unsigned int);\nextern \"C\" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 32))) E_22_32_3(long* data0_2049, unsigned int* data1_1, unsigned int* data2_1) {\n  int gidx0 = __ockl_get_group_id(0); /* 22 */\n  int lidx0 = __ockl_get_local_id(0); /* 32 */\n  int alu0 = ((gidx0*96)+(lidx0*3));\n  int alu1 = ((gidx0<<5)+lidx0);\n  int alu2 = (alu0+1);\n  int alu3 = (alu0+2);\n  if ((alu1<683)) {\n    unsigned int val0 = (*(data1_1+0));\n    unsigned int val1 = ((681<alu1)?*(data2_1+0):0u);\n    long cast0 = ((long)(val0));\n    long alu5 = ((alu1<682)?(((long)((alu3&1023)))+cast0):0l);\n    *(data0_2049+alu0) = (((long)((alu0&1023)))+cast0);\n    *(data0_2049+alu2) = (((long)((alu2&1023)))+cast0);\n    *(data0_2049+alu3) = (alu5+((long)(val1)));\n  }\n}"
99 Ops.PROGRAM dtypes.void [78, 97, 98] ProgramInfo(global_size=(22, 1, 1), local_size=(32, 1, 1), params=(%2, %22, %60), globals=(0, 1, 2), outs=(0,), ins=(1, 2), target=Target(device="AMD", renderer="HIP", arch="gfx1100"))
100 Ops.SINK dtypes.void [74, 99]

