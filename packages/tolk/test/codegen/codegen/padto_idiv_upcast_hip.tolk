# tolk D89 D342 D563 golden=c32a8388816352b5258e2875f4e27c4f
0 Ops.STACK dtypes.void []
1 Ops.CONST dtypes.weakint [] 10
2 Ops.PARAM dtypes.i32 [1] ParamArg(slot=0, dtype=dtypes.i32)
3 Ops.CONST dtypes.weakint [] 4
4 Ops.CAST dtypes.i32 [3] dtypes.i32
5 Ops.SPECIAL dtypes.i32 [4] "gidx0"
6 Ops.CONST dtypes.weakint [] 2
7 Ops.CAST dtypes.i32 [6] dtypes.i32
8 Ops.SHL dtypes.i32 [5, 7]
9 Ops.SHRINK dtypes.i32 [2, 8, 7]
10 Ops.CONST dtypes.weakint [] 30
11 Ops.PARAM dtypes.i32 [10] ParamArg(slot=2, dtype=dtypes.i32)
12 Ops.CONST dtypes.weakint [] 3
13 Ops.CAST dtypes.i32 [12] dtypes.i32
14 Ops.CMPLT dtypes.bool [5, 13]
15 Ops.CONST dtypes.weakint [] 1
16 Ops.CAST dtypes.i32 [15] dtypes.i32
17 Ops.CONST dtypes.weakint [] 0
18 Ops.CAST dtypes.i32 [17] dtypes.i32
19 Ops.WHERE dtypes.i32 [14, 16, 18]
20 Ops.AFTER dtypes.i32 [19, 5]
21 Ops.RANGE dtypes.i32 [20] (AxisType.LOOP, 1)
22 Ops.AFTER dtypes.i32 [11, 21]
23 Ops.CONST dtypes.weakint [] 12
24 Ops.CAST dtypes.i32 [23] dtypes.i32
25 Ops.MUL dtypes.i32 [5, 24]
26 Ops.ADD dtypes.i32 [25, 16]
27 Ops.INDEX dtypes.i32 [22, 26]
28 Ops.LOAD dtypes.i32 [27]
29 Ops.CMPEQ dtypes.bool [28, 18]
30 Ops.PARAM dtypes.i32 [1] ParamArg(slot=1, dtype=dtypes.i32)
31 Ops.AFTER dtypes.i32 [30, 21]
32 Ops.SHRINK dtypes.i32 [31, 8, 7]
33 Ops.LOAD dtypes.i32 [32]
34 Ops.INDEX dtypes.i32 [33, 18]
35 Ops.CMPLT dtypes.bool [34, 18]
36 Ops.WHERE dtypes.i32 [29, 16, 28]
37 Ops.CMPLT dtypes.bool [36, 18]
38 Ops.CMPNE dtypes.bool [35, 37]
39 Ops.CAST dtypes.u32 [34] dtypes.u32
40 Ops.NEG dtypes.u32 [39]
41 Ops.WHERE dtypes.u32 [35, 40, 39]
42 Ops.CAST dtypes.u32 [36] dtypes.u32
43 Ops.NEG dtypes.u32 [42]
44 Ops.WHERE dtypes.u32 [37, 43, 42]
45 Ops.TRUNCDIV dtypes.u32 [41, 44]
46 Ops.NEG dtypes.u32 [45]
47 Ops.WHERE dtypes.u32 [38, 46, 45]
48 Ops.CAST dtypes.i32 [47] dtypes.i32
49 Ops.WHERE dtypes.i32 [29, 18, 48]
50 Ops.ADD dtypes.i32 [25, 4]
51 Ops.INDEX dtypes.i32 [22, 50]
52 Ops.LOAD dtypes.i32 [51]
53 Ops.CMPEQ dtypes.bool [52, 18]
54 Ops.INDEX dtypes.i32 [33, 16]
55 Ops.CMPLT dtypes.bool [54, 18]
56 Ops.WHERE dtypes.i32 [53, 16, 52]
57 Ops.CMPLT dtypes.bool [56, 18]
58 Ops.CMPNE dtypes.bool [55, 57]
59 Ops.CAST dtypes.u32 [54] dtypes.u32
60 Ops.NEG dtypes.u32 [59]
61 Ops.WHERE dtypes.u32 [55, 60, 59]
62 Ops.CAST dtypes.u32 [56] dtypes.u32
63 Ops.NEG dtypes.u32 [62]
64 Ops.WHERE dtypes.u32 [57, 63, 62]
65 Ops.TRUNCDIV dtypes.u32 [61, 64]
66 Ops.NEG dtypes.u32 [65]
67 Ops.WHERE dtypes.u32 [58, 66, 65]
68 Ops.CAST dtypes.i32 [67] dtypes.i32
69 Ops.WHERE dtypes.i32 [53, 18, 68]
70 Ops.STACK dtypes.i32 [49, 69]
71 Ops.STORE dtypes.void [9, 70]
72 Ops.END dtypes.void [71, 21]
73 Ops.ADD dtypes.i32 [8, 7]
74 Ops.SHRINK dtypes.i32 [2, 73, 7]
75 Ops.CMPLT dtypes.bool [5, 7]
76 Ops.WHERE dtypes.i32 [75, 16, 18]
77 Ops.AFTER dtypes.i32 [76, 5]
78 Ops.AFTER dtypes.i32 [77, 72]
79 Ops.RANGE dtypes.i32 [78] (AxisType.LOOP, 2)
80 Ops.AFTER dtypes.i32 [11, 79]
81 Ops.CONST dtypes.weakint [] 7
82 Ops.CAST dtypes.i32 [81] dtypes.i32
83 Ops.ADD dtypes.i32 [25, 82]
84 Ops.INDEX dtypes.i32 [80, 83]
85 Ops.LOAD dtypes.i32 [84]
86 Ops.CMPEQ dtypes.bool [85, 18]
87 Ops.AFTER dtypes.i32 [30, 79]
88 Ops.SHRINK dtypes.i32 [87, 73, 7]
89 Ops.LOAD dtypes.i32 [88]
90 Ops.INDEX dtypes.i32 [89, 18]
91 Ops.CMPLT dtypes.bool [90, 18]
92 Ops.WHERE dtypes.i32 [86, 16, 85]
93 Ops.CMPLT dtypes.bool [92, 18]
94 Ops.CMPNE dtypes.bool [91, 93]
95 Ops.CAST dtypes.u32 [90] dtypes.u32
96 Ops.NEG dtypes.u32 [95]
97 Ops.WHERE dtypes.u32 [91, 96, 95]
98 Ops.CAST dtypes.u32 [92] dtypes.u32
99 Ops.NEG dtypes.u32 [98]
100 Ops.WHERE dtypes.u32 [93, 99, 98]
101 Ops.TRUNCDIV dtypes.u32 [97, 100]
102 Ops.NEG dtypes.u32 [101]
103 Ops.WHERE dtypes.u32 [94, 102, 101]
104 Ops.CAST dtypes.i32 [103] dtypes.i32
105 Ops.WHERE dtypes.i32 [86, 18, 104]
106 Ops.CAST dtypes.i32 [1] dtypes.i32
107 Ops.ADD dtypes.i32 [25, 106]
108 Ops.INDEX dtypes.i32 [80, 107]
109 Ops.LOAD dtypes.i32 [108]
110 Ops.CMPEQ dtypes.bool [109, 18]
111 Ops.INDEX dtypes.i32 [89, 16]
112 Ops.CMPLT dtypes.bool [111, 18]
113 Ops.WHERE dtypes.i32 [110, 16, 109]
114 Ops.CMPLT dtypes.bool [113, 18]
115 Ops.CMPNE dtypes.bool [112, 114]
116 Ops.CAST dtypes.u32 [111] dtypes.u32
117 Ops.NEG dtypes.u32 [116]
118 Ops.WHERE dtypes.u32 [112, 117, 116]
119 Ops.CAST dtypes.u32 [113] dtypes.u32
120 Ops.NEG dtypes.u32 [119]
121 Ops.WHERE dtypes.u32 [114, 120, 119]
122 Ops.TRUNCDIV dtypes.u32 [118, 121]
123 Ops.NEG dtypes.u32 [122]
124 Ops.WHERE dtypes.u32 [115, 123, 122]
125 Ops.CAST dtypes.i32 [124] dtypes.i32
126 Ops.WHERE dtypes.i32 [110, 18, 125]
127 Ops.STACK dtypes.i32 [105, 126]
128 Ops.STORE dtypes.void [74, 127]
129 Ops.END dtypes.void [128, 79]
130 Ops.AFTER dtypes.void [0, 72, 129]
131 Ops.SINK dtypes.void [130] KernelInfo(name="E_4_4", applied_opts=(Opt(op=OptOps.PADTO, axis=0, arg=16), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST))), optimized=True)
132 Ops.SINK dtypes.void [130] KernelInfo(name="E_4_4", applied_opts=(Opt(op=OptOps.PADTO, axis=0, arg=16), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST))), estimates=Estimates(ops=224, lds=192, mem=144), optimized=True)
133 Ops.LINEAR dtypes.void [1, 2, 30, 10, 11, 3, 4, 5, 6, 7, 8, 9, 12, 13, 14, 15, 16, 17, 18, 19, 20, 23, 24, 25, 26, 50, 21, 22, 27, 28, 31, 32, 33, 51, 52, 29, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 81, 82, 83, 106, 107, 79, 80, 84, 85, 87, 88, 89, 108, 109, 86, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128, 129, 0, 130, 132]
134 Ops.SOURCE dtypes.void [] "typedef long unsigned int size_t;\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_size(unsigned int);\ntypedef int int2 __attribute__((ext_vector_type(2)));\nstatic inline __attribute__((device)) int2 make_int2(int x, int y) { return { x, y }; }\nextern \"C\" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 1))) E_4_4(int* data0_10, int* data1_10, int* data2_30) {\n  int gidx0 = __ockl_get_group_id(0); /* 4 */\n  int alu0 = (gidx0<<2);\n  int alu1 = ((gidx0<3)?1:0);\n  int alu2 = (gidx0*12);\n  for (int Lidx1 = 0; Lidx1 < alu1; Lidx1++) {\n    int val0 = (*(data2_30+(alu2+1)));\n    int2 val1 = (*((int2*)((data1_10+alu0))));\n    int val2 = (*(data2_30+(alu2+4)));\n    bool alu3 = (val0==0);\n    bool alu4 = (val1.x<0);\n    int alu5 = (alu3?1:val0);\n    bool alu6 = (alu5<0);\n    unsigned int cast0 = ((unsigned int)(val1.x));\n    unsigned int alu7 = (alu4?(-cast0):cast0);\n    unsigned int cast1 = ((unsigned int)(alu5));\n    unsigned int alu8 = (alu6?(-cast1):cast1);\n    unsigned int alu9 = (alu7/alu8);\n    unsigned int alu10 = ((alu4!=alu6)?(-alu9):alu9);\n    int alu11 = (alu3?0:((int)(alu10)));\n    bool alu12 = (val2==0);\n    bool alu13 = (val1.y<0);\n    int alu14 = (alu12?1:val2);\n    bool alu15 = (alu14<0);\n    unsigned int cast2 = ((unsigned int)(val1.y));\n    unsigned int alu16 = (alu13?(-cast2):cast2);\n    unsigned int cast3 = ((unsigned int)(alu14));\n    unsigned int alu17 = (alu15?(-cast3):cast3);\n    unsigned int alu18 = (alu16/alu17);\n    unsigned int alu19 = ((alu13!=alu15)?(-alu18):alu18);\n    int alu20 = (alu12?0:((int)(alu19)));\n    *((int2*)((data0_10+alu0))) = make_int2(alu11,alu20);\n  }\n  int alu23 = (alu0+2);\n  int alu24 = ((gidx0<2)?1:0);\n  for (int Lidx2 = 0; Lidx2 < alu24; Lidx2++) {\n    int val3 = (*(data2_30+(alu2+7)));\n    int2 val4 = (*((int2*)((data1_10+alu23))));\n    int val5 = (*(data2_30+(alu2+10)));\n    bool alu25 = (val3==0);\n    bool alu26 = (val4.x<0);\n    int alu27 = (alu25?1:val3);\n    bool alu28 = (alu27<0);\n    unsigned int cast4 = ((unsigned int)(val4.x));\n    unsigned int alu29 = (alu26?(-cast4):cast4);\n    unsigned int cast5 = ((unsigned int)(alu27));\n    unsigned int alu30 = (alu28?(-cast5):cast5);\n    unsigned int alu31 = (alu29/alu30);\n    unsigned int alu32 = ((alu26!=alu28)?(-alu31):alu31);\n    int alu33 = (alu25?0:((int)(alu32)));\n    bool alu34 = (val5==0);\n    bool alu35 = (val4.y<0);\n    int alu36 = (alu34?1:val5);\n    bool alu37 = (alu36<0);\n    unsigned int cast6 = ((unsigned int)(val4.y));\n    unsigned int alu38 = (alu35?(-cast6):cast6);\n    unsigned int cast7 = ((unsigned int)(alu36));\n    unsigned int alu39 = (alu37?(-cast7):cast7);\n    unsigned int alu40 = (alu38/alu39);\n    unsigned int alu41 = ((alu35!=alu37)?(-alu40):alu40);\n    int alu42 = (alu34?0:((int)(alu41)));\n    *((int2*)((data0_10+alu23))) = make_int2(alu33,alu42);\n  }\n}"
135 Ops.PROGRAM dtypes.void [132, 133, 134] ProgramInfo(global_size=(4, 1, 1), params=(%2, %30, %11), globals=(0, 1, 2), outs=(0,), ins=(1, 2), target=Target(device="AMD", renderer="HIP", arch="gfx1100"))
136 Ops.SINK dtypes.void [131, 135]

