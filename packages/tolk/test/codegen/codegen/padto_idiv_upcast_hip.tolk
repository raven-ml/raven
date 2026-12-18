# tolk D89 D342 golden=c32a8388816352b5258e2875f4e27c4f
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
12 Ops.CONST dtypes.weakint [] 12
13 Ops.CAST dtypes.i32 [12] dtypes.i32
14 Ops.MUL dtypes.i32 [5, 13]
15 Ops.CONST dtypes.weakint [] 1
16 Ops.CAST dtypes.i32 [15] dtypes.i32
17 Ops.ADD dtypes.i32 [14, 16]
18 Ops.INDEX dtypes.i32 [11, 17]
19 Ops.CONST dtypes.weakint [] 0
20 Ops.CAST dtypes.i32 [19] dtypes.i32
21 Ops.CONST dtypes.weakint [] 3
22 Ops.CAST dtypes.i32 [21] dtypes.i32
23 Ops.CMPLT dtypes.bool [5, 22]
24 Ops.LOAD dtypes.i32 [18, 20, 23]
25 Ops.CMPEQ dtypes.bool [24, 20]
26 Ops.PARAM dtypes.i32 [1] ParamArg(slot=1, dtype=dtypes.i32)
27 Ops.SHRINK dtypes.i32 [26, 8, 7]
28 Ops.STACK dtypes.i32 [20, 20]
29 Ops.LOAD dtypes.i32 [27, 28, 23]
30 Ops.INDEX dtypes.i32 [29, 20]
31 Ops.CMPLT dtypes.bool [30, 20]
32 Ops.WHERE dtypes.i32 [25, 16, 24]
33 Ops.CMPLT dtypes.bool [32, 20]
34 Ops.CMPNE dtypes.bool [31, 33]
35 Ops.CAST dtypes.u32 [30] dtypes.u32
36 Ops.NEG dtypes.u32 [35]
37 Ops.WHERE dtypes.u32 [31, 36, 35]
38 Ops.CAST dtypes.u32 [32] dtypes.u32
39 Ops.NEG dtypes.u32 [38]
40 Ops.WHERE dtypes.u32 [33, 39, 38]
41 Ops.TRUNCDIV dtypes.u32 [37, 40]
42 Ops.NEG dtypes.u32 [41]
43 Ops.WHERE dtypes.u32 [34, 42, 41]
44 Ops.CAST dtypes.i32 [43] dtypes.i32
45 Ops.WHERE dtypes.i32 [25, 20, 44]
46 Ops.ADD dtypes.i32 [14, 4]
47 Ops.INDEX dtypes.i32 [11, 46]
48 Ops.LOAD dtypes.i32 [47, 20, 23]
49 Ops.CMPEQ dtypes.bool [48, 20]
50 Ops.INDEX dtypes.i32 [29, 16]
51 Ops.CMPLT dtypes.bool [50, 20]
52 Ops.WHERE dtypes.i32 [49, 16, 48]
53 Ops.CMPLT dtypes.bool [52, 20]
54 Ops.CMPNE dtypes.bool [51, 53]
55 Ops.CAST dtypes.u32 [50] dtypes.u32
56 Ops.NEG dtypes.u32 [55]
57 Ops.WHERE dtypes.u32 [51, 56, 55]
58 Ops.CAST dtypes.u32 [52] dtypes.u32
59 Ops.NEG dtypes.u32 [58]
60 Ops.WHERE dtypes.u32 [53, 59, 58]
61 Ops.TRUNCDIV dtypes.u32 [57, 60]
62 Ops.NEG dtypes.u32 [61]
63 Ops.WHERE dtypes.u32 [54, 62, 61]
64 Ops.CAST dtypes.i32 [63] dtypes.i32
65 Ops.WHERE dtypes.i32 [49, 20, 64]
66 Ops.STACK dtypes.i32 [45, 65]
67 Ops.STORE dtypes.void [9, 66, 23]
68 Ops.ADD dtypes.i32 [8, 7]
69 Ops.SHRINK dtypes.i32 [2, 68, 7]
70 Ops.CONST dtypes.weakint [] 7
71 Ops.CAST dtypes.i32 [70] dtypes.i32
72 Ops.ADD dtypes.i32 [14, 71]
73 Ops.INDEX dtypes.i32 [11, 72]
74 Ops.CMPLT dtypes.bool [5, 7]
75 Ops.LOAD dtypes.i32 [73, 20, 74]
76 Ops.CMPEQ dtypes.bool [75, 20]
77 Ops.SHRINK dtypes.i32 [26, 68, 7]
78 Ops.LOAD dtypes.i32 [77, 28, 74]
79 Ops.INDEX dtypes.i32 [78, 20]
80 Ops.CMPLT dtypes.bool [79, 20]
81 Ops.WHERE dtypes.i32 [76, 16, 75]
82 Ops.CMPLT dtypes.bool [81, 20]
83 Ops.CMPNE dtypes.bool [80, 82]
84 Ops.CAST dtypes.u32 [79] dtypes.u32
85 Ops.NEG dtypes.u32 [84]
86 Ops.WHERE dtypes.u32 [80, 85, 84]
87 Ops.CAST dtypes.u32 [81] dtypes.u32
88 Ops.NEG dtypes.u32 [87]
89 Ops.WHERE dtypes.u32 [82, 88, 87]
90 Ops.TRUNCDIV dtypes.u32 [86, 89]
91 Ops.NEG dtypes.u32 [90]
92 Ops.WHERE dtypes.u32 [83, 91, 90]
93 Ops.CAST dtypes.i32 [92] dtypes.i32
94 Ops.WHERE dtypes.i32 [76, 20, 93]
95 Ops.CAST dtypes.i32 [1] dtypes.i32
96 Ops.ADD dtypes.i32 [14, 95]
97 Ops.INDEX dtypes.i32 [11, 96]
98 Ops.LOAD dtypes.i32 [97, 20, 74]
99 Ops.CMPEQ dtypes.bool [98, 20]
100 Ops.INDEX dtypes.i32 [78, 16]
101 Ops.CMPLT dtypes.bool [100, 20]
102 Ops.WHERE dtypes.i32 [99, 16, 98]
103 Ops.CMPLT dtypes.bool [102, 20]
104 Ops.CMPNE dtypes.bool [101, 103]
105 Ops.CAST dtypes.u32 [100] dtypes.u32
106 Ops.NEG dtypes.u32 [105]
107 Ops.WHERE dtypes.u32 [101, 106, 105]
108 Ops.CAST dtypes.u32 [102] dtypes.u32
109 Ops.NEG dtypes.u32 [108]
110 Ops.WHERE dtypes.u32 [103, 109, 108]
111 Ops.TRUNCDIV dtypes.u32 [107, 110]
112 Ops.NEG dtypes.u32 [111]
113 Ops.WHERE dtypes.u32 [104, 112, 111]
114 Ops.CAST dtypes.i32 [113] dtypes.i32
115 Ops.WHERE dtypes.i32 [99, 20, 114]
116 Ops.STACK dtypes.i32 [94, 115]
117 Ops.STORE dtypes.void [69, 116, 74]
118 Ops.AFTER dtypes.void [0, 67, 117]
119 Ops.SINK dtypes.void [118] KernelInfo(name="E_4_4", applied_opts=(Opt(op=OptOps.PADTO, axis=0, arg=16), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST))), optimized=True)
120 Ops.STORE dtypes.void [9, 66]
121 Ops.STORE dtypes.void [69, 116]
122 Ops.AFTER dtypes.void [0, 120, 121]
123 Ops.SINK dtypes.void [122] KernelInfo(name="E_4_4", applied_opts=(Opt(op=OptOps.PADTO, axis=0, arg=16), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST))), estimates=Estimates(ops=216, lds=192, mem=144), optimized=True)
124 Ops.IF dtypes.void [23, 9]
125 Ops.ENDIF dtypes.void [124]
126 Ops.IF dtypes.void [74, 69]
127 Ops.ENDIF dtypes.void [126]
128 Ops.LINEAR dtypes.void [1, 2, 26, 10, 11, 3, 4, 5, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 6, 7, 8, 27, 28, 29, 46, 47, 48, 70, 71, 72, 73, 74, 75, 68, 77, 78, 95, 96, 97, 98, 0, 9, 25, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 69, 76, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 124, 120, 125, 126, 121, 127, 122, 123]
129 Ops.SOURCE dtypes.void [] "typedef long unsigned int size_t;\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_size(unsigned int);\ntypedef int int2 __attribute__((ext_vector_type(2)));\nstatic inline __attribute__((device)) int2 make_int2(int x, int y) { return { x, y }; }\nextern \"C\" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 1))) E_4_4(int* data0_10, int* data1_10, int* data2_30) {\n  int gidx0 = __ockl_get_group_id(0); /* 4 */\n  int alu0 = (gidx0*12);\n  bool alu1 = (gidx0<3);\n  int val0 = (alu1?*(data2_30+(alu0+1)):0);\n  int alu2 = (gidx0<<2);\n  int2 cast0 = make_int2(0,0);\n  int2 val1 = (alu1?*((int2*)((data1_10+alu2))):cast0);\n  int val2 = (alu1?*(data2_30+(alu0+4)):0);\n  bool alu3 = (gidx0<2);\n  int val3 = (alu3?*(data2_30+(alu0+7)):0);\n  int alu4 = (alu2+2);\n  int2 val4 = (alu3?*((int2*)((data1_10+alu4))):cast0);\n  int val5 = (alu3?*(data2_30+(alu0+10)):0);\n  bool alu5 = (val0==0);\n  bool alu6 = (val1.x<0);\n  int alu7 = (alu5?1:val0);\n  bool alu8 = (alu7<0);\n  unsigned int cast1 = ((unsigned int)(val1.x));\n  unsigned int alu9 = (alu6?(-cast1):cast1);\n  unsigned int cast2 = ((unsigned int)(alu7));\n  unsigned int alu10 = (alu8?(-cast2):cast2);\n  unsigned int alu11 = (alu9/alu10);\n  unsigned int alu12 = ((alu6!=alu8)?(-alu11):alu11);\n  int alu13 = (alu5?0:((int)(alu12)));\n  bool alu14 = (val2==0);\n  bool alu15 = (val1.y<0);\n  int alu16 = (alu14?1:val2);\n  bool alu17 = (alu16<0);\n  unsigned int cast3 = ((unsigned int)(val1.y));\n  unsigned int alu18 = (alu15?(-cast3):cast3);\n  unsigned int cast4 = ((unsigned int)(alu16));\n  unsigned int alu19 = (alu17?(-cast4):cast4);\n  unsigned int alu20 = (alu18/alu19);\n  unsigned int alu21 = ((alu15!=alu17)?(-alu20):alu20);\n  int alu22 = (alu14?0:((int)(alu21)));\n  bool alu23 = (val3==0);\n  bool alu24 = (val4.x<0);\n  int alu25 = (alu23?1:val3);\n  bool alu26 = (alu25<0);\n  unsigned int cast5 = ((unsigned int)(val4.x));\n  unsigned int alu27 = (alu24?(-cast5):cast5);\n  unsigned int cast6 = ((unsigned int)(alu25));\n  unsigned int alu28 = (alu26?(-cast6):cast6);\n  unsigned int alu29 = (alu27/alu28);\n  unsigned int alu30 = ((alu24!=alu26)?(-alu29):alu29);\n  int alu31 = (alu23?0:((int)(alu30)));\n  bool alu32 = (val5==0);\n  bool alu33 = (val4.y<0);\n  int alu34 = (alu32?1:val5);\n  bool alu35 = (alu34<0);\n  unsigned int cast7 = ((unsigned int)(val4.y));\n  unsigned int alu36 = (alu33?(-cast7):cast7);\n  unsigned int cast8 = ((unsigned int)(alu34));\n  unsigned int alu37 = (alu35?(-cast8):cast8);\n  unsigned int alu38 = (alu36/alu37);\n  unsigned int alu39 = ((alu33!=alu35)?(-alu38):alu38);\n  int alu40 = (alu32?0:((int)(alu39)));\n  if (alu1) {\n    *((int2*)((data0_10+alu2))) = make_int2(alu13,alu22);\n  }\n  if (alu3) {\n    *((int2*)((data0_10+alu4))) = make_int2(alu31,alu40);\n  }\n}"
130 Ops.PROGRAM dtypes.void [123, 128, 129] ProgramInfo(global_size=(4, 1, 1), params=(%2, %26, %11), globals=(0, 1, 2), outs=(0,), ins=(1, 2), target=Target(device="AMD", renderer="HIP", arch="gfx1100"))
131 Ops.SINK dtypes.void [119, 130]

