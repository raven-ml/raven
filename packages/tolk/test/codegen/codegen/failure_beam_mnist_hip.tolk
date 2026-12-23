# tolk D89 D342 D563 golden=71bf7525ca44138994051ce89adb6264
0 Ops.CONST dtypes.weakint [] 4014080
1 Ops.PARAM dtypes.u8 [0] ParamArg(slot=0, dtype=dtypes.u8)
2 Ops.CONST dtypes.weakint [] 784
3 Ops.CAST dtypes.i32 [2] dtypes.i32
4 Ops.SPECIAL dtypes.i32 [3] "gidx1"
5 Ops.CONST dtypes.weakint [] 10
6 Ops.CAST dtypes.i32 [5] dtypes.i32
7 Ops.MUL dtypes.i32 [4, 6]
8 Ops.CONST dtypes.weakint [] 512
9 Ops.CAST dtypes.i32 [8] dtypes.i32
10 Ops.SPECIAL dtypes.i32 [9] "gidx2"
11 Ops.CONST dtypes.weakint [] 7840
12 Ops.CAST dtypes.i32 [11] dtypes.i32
13 Ops.MUL dtypes.i32 [10, 12]
14 Ops.ADD dtypes.i32 [7, 13]
15 Ops.SPECIAL dtypes.i32 [6] "gidx0"
16 Ops.ADD dtypes.i32 [14, 15]
17 Ops.INDEX dtypes.u8 [1, 16]
18 Ops.CONST dtypes.weakint [] 1
19 Ops.BUFFER dtypes.u8 [18] ParamArg(slot=3, dtype=dtypes.u8, addrspace=AddrSpace.REG)
20 Ops.AFTER dtypes.u8 [19, 10, 15, 4]
21 Ops.CONST dtypes.weakint [] 0
22 Ops.CAST dtypes.i32 [21] dtypes.i32
23 Ops.INDEX dtypes.u8 [20, 22]
24 Ops.CAST dtypes.u8 [21] dtypes.u8
25 Ops.STORE dtypes.void [23, 24]
26 Ops.CONST dtypes.weakint [] 6000
27 Ops.CAST dtypes.i32 [26] dtypes.i32
28 Ops.RANGE dtypes.i32 [27] (AxisType.WEAK, 1004)
29 Ops.AFTER dtypes.u8 [19, 25, 28]
30 Ops.INDEX dtypes.u8 [29, 22]
31 Ops.LOAD dtypes.u8 [30]
32 Ops.CAST dtypes.u32 [31] dtypes.u32
33 Ops.PARAM dtypes.i32 [8] ParamArg(slot=1, dtype=dtypes.i32)
34 Ops.INDEX dtypes.i32 [33, 10]
35 Ops.LOAD dtypes.i32 [34]
36 Ops.BUFFER dtypes.i32 [18] ParamArg(slot=4, dtype=dtypes.i32, addrspace=AddrSpace.REG)
37 Ops.AFTER dtypes.i32 [36, 15, 28]
38 Ops.INDEX dtypes.i32 [37, 22]
39 Ops.STORE dtypes.void [38, 22]
40 Ops.CONST dtypes.weakint [] 16
41 Ops.CAST dtypes.i32 [40] dtypes.i32
42 Ops.BUFFER dtypes.i32 [18] ParamArg(slot=5, dtype=dtypes.i32, addrspace=AddrSpace.REG)
43 Ops.SPECIAL dtypes.i32 [41] "lidx0"
44 Ops.AFTER dtypes.i32 [42, 15, 28, 43]
45 Ops.INDEX dtypes.i32 [44, 22]
46 Ops.STORE dtypes.void [45, 22]
47 Ops.CONST dtypes.weakint [] 3750
48 Ops.CAST dtypes.i32 [47] dtypes.i32
49 Ops.AFTER dtypes.i32 [48, 28]
50 Ops.RANGE dtypes.i32 [49] (AxisType.WEAK, 2006)
51 Ops.AFTER dtypes.i32 [42, 46, 50]
52 Ops.INDEX dtypes.i32 [51, 22]
53 Ops.LOAD dtypes.i32 [52]
54 Ops.CAST dtypes.u32 [53] dtypes.u32
55 Ops.MUL dtypes.i32 [15, 27]
56 Ops.ADD dtypes.i32 [55, 28]
57 Ops.CONST dtypes.weakint [] 4
58 Ops.CAST dtypes.i32 [57] dtypes.i32
59 Ops.SHL dtypes.i32 [50, 58]
60 Ops.ADD dtypes.i32 [59, 43]
61 Ops.ADD dtypes.i32 [56, 60]
62 Ops.CONST dtypes.weakint [] 59999
63 Ops.CAST dtypes.i32 [62] dtypes.i32
64 Ops.CMPLT dtypes.bool [61, 63]
65 Ops.CAST dtypes.i32 [18] dtypes.i32
66 Ops.WHERE dtypes.i32 [64, 22, 65]
67 Ops.CAST dtypes.u32 [66] dtypes.u32
68 Ops.ADD dtypes.u32 [54, 67]
69 Ops.CAST dtypes.i32 [68] dtypes.i32
70 Ops.STORE dtypes.void [52, 69]
71 Ops.END dtypes.void [70, 50]
72 Ops.AFTER dtypes.i32 [41, 71]
73 Ops.RANGE dtypes.i32 [72] (AxisType.WEAK, 2107)
74 Ops.AFTER dtypes.i32 [36, 39, 73]
75 Ops.INDEX dtypes.i32 [74, 22]
76 Ops.LOAD dtypes.i32 [75]
77 Ops.CAST dtypes.u32 [76] dtypes.u32
78 Ops.BUFFER dtypes.i32 [40] ParamArg(slot=7, dtype=dtypes.i32, addrspace=AddrSpace.LOCAL)
79 Ops.INDEX dtypes.i32 [78, 43]
80 Ops.AFTER dtypes.i32 [42, 71]
81 Ops.INDEX dtypes.i32 [80, 22]
82 Ops.LOAD dtypes.i32 [81]
83 Ops.STORE dtypes.void [79, 82]
84 Ops.BARRIER dtypes.void [83]
85 Ops.AFTER dtypes.i32 [78, 84]
86 Ops.INDEX dtypes.i32 [85, 73]
87 Ops.LOAD dtypes.i32 [86]
88 Ops.CAST dtypes.u32 [87] dtypes.u32
89 Ops.ADD dtypes.u32 [77, 88]
90 Ops.CAST dtypes.i32 [89] dtypes.i32
91 Ops.STORE dtypes.void [75, 90]
92 Ops.END dtypes.void [91, 73]
93 Ops.AFTER dtypes.i32 [36, 92]
94 Ops.INDEX dtypes.i32 [93, 22]
95 Ops.LOAD dtypes.i32 [94]
96 Ops.CAST dtypes.u32 [95] dtypes.u32
97 Ops.CONST dtypes.weakint [] 4294967295
98 Ops.CAST dtypes.u32 [97] dtypes.u32
99 Ops.ADD dtypes.u32 [96, 98]
100 Ops.CAST dtypes.i32 [99] dtypes.i32
101 Ops.CMPNE dtypes.bool [35, 100]
102 Ops.CONST dtypes.weakint [] 47040000
103 Ops.PARAM dtypes.u8 [102] ParamArg(slot=2, dtype=dtypes.u8)
104 Ops.CONST dtypes.weakint [] 4704000
105 Ops.CAST dtypes.i32 [104] dtypes.i32
106 Ops.MUL dtypes.i32 [15, 105]
107 Ops.ADD dtypes.i32 [106, 4]
108 Ops.MUL dtypes.i32 [28, 3]
109 Ops.ADD dtypes.i32 [107, 108]
110 Ops.INDEX dtypes.u8 [103, 109]
111 Ops.LOAD dtypes.u8 [110]
112 Ops.WHERE dtypes.u8 [101, 24, 111]
113 Ops.CAST dtypes.u32 [112] dtypes.u32
114 Ops.ADD dtypes.u32 [32, 113]
115 Ops.CAST dtypes.u8 [114] dtypes.u8
116 Ops.STORE dtypes.void [30, 115]
117 Ops.BARRIER dtypes.void [116]
118 Ops.END dtypes.void [117, 28]
119 Ops.AFTER dtypes.u8 [19, 118]
120 Ops.CMPEQ dtypes.bool [43, 22]
121 Ops.WHERE dtypes.i32 [120, 65, 22]
122 Ops.AFTER dtypes.i32 [121, 15, 4, 10, 43]
123 Ops.AFTER dtypes.i32 [122, 118]
124 Ops.RANGE dtypes.i32 [123] (AxisType.LOOP, 2108)
125 Ops.AFTER dtypes.u8 [119, 124]
126 Ops.INDEX dtypes.u8 [125, 22]
127 Ops.LOAD dtypes.u8 [126]
128 Ops.STORE dtypes.void [17, 127]
129 Ops.END dtypes.void [128, 124]
130 Ops.SINK dtypes.void [129] KernelInfo(name="r_512_784_10_16_6000_3750", applied_opts=(Opt(op=OptOps.SPLIT, axis=4, arg=(16, AxisType.LOCAL)),), optimized=True)
131 Ops.IF dtypes.void [120]
132 Ops.ENDIF dtypes.void [131]
133 Ops.SINK dtypes.void [132] KernelInfo(name="r_512_784_10_16_6000_3750", applied_opts=(Opt(op=OptOps.SPLIT, axis=4, arg=(16, AxisType.LOCAL)),), estimates=Estimates(ops=8678505313730560, lds=26589330147328, mem=51056128), optimized=True)
134 Ops.AFTER dtypes.i32 [22, 131]
135 Ops.AFTER dtypes.u8 [119, 134]
136 Ops.INDEX dtypes.u8 [135, 22]
137 Ops.LOAD dtypes.u8 [136]
138 Ops.STORE dtypes.void [17, 137]
139 Ops.LINEAR dtypes.void [0, 1, 8, 33, 102, 103, 18, 19, 36, 42, 40, 78, 9, 10, 34, 35, 2, 3, 4, 5, 6, 15, 20, 21, 22, 23, 24, 26, 27, 41, 43, 47, 48, 55, 57, 58, 62, 63, 65, 79, 97, 98, 104, 105, 106, 107, 25, 28, 44, 45, 49, 56, 46, 50, 51, 52, 53, 54, 59, 60, 61, 64, 66, 67, 68, 69, 70, 71, 80, 81, 82, 37, 38, 72, 83, 84, 85, 39, 73, 74, 75, 76, 86, 87, 77, 88, 89, 90, 91, 92, 29, 30, 31, 93, 94, 95, 108, 109, 110, 111, 32, 96, 99, 100, 101, 112, 113, 114, 115, 116, 117, 118, 7, 11, 12, 13, 14, 16, 17, 119, 120, 21, 22, 131, 134, 135, 136, 137, 138, 132, 133]
140 Ops.SOURCE dtypes.void [] "typedef long unsigned int size_t;\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_size(unsigned int);\nextern \"C\" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 16))) r_512_784_10_16_6000_3750(unsigned char* data0_4014080, int* data1_512, unsigned char* data2_47040000) {\n  unsigned char buf0[1];\n  int buf1[1];\n  int buf2[1];\n  __attribute__((shared, aligned(16)))int buf3[16];\n  int gidx2 = __ockl_get_group_id(2); /* 512 */\n  int val0 = (*(data1_512+gidx2));\n  int gidx1 = __ockl_get_group_id(1); /* 784 */\n  int gidx0 = __ockl_get_group_id(0); /* 10 */\n  int lidx0 = __ockl_get_local_id(0); /* 16 */\n  *(buf0+0) = ((unsigned char)(0u));\n  for (int Lidx1004 = 0; Lidx1004 < 6000; Lidx1004++) {\n    *(buf2+0) = 0;\n    for (int Lidx2006 = 0; Lidx2006 < 3750; Lidx2006++) {\n      int alu2 = ((((gidx0*6000)+Lidx1004+((Lidx2006<<4)+lidx0))<59999)?0:1);\n      *(buf2+0) = ((int)((((unsigned int)((*(buf2+0))))+((unsigned int)(alu2)))));\n    }\n    *(buf3+lidx0) = (*(buf2+0));\n    __builtin_amdgcn_fence(__ATOMIC_RELEASE, \"workgroup\");__builtin_amdgcn_s_barrier();__builtin_amdgcn_fence(__ATOMIC_ACQUIRE, \"workgroup\");\n    *(buf1+0) = 0;\n    for (int Lidx2107 = 0; Lidx2107 < 16; Lidx2107++) {\n      int val1 = (*(buf3+Lidx2107));\n      *(buf1+0) = ((int)((((unsigned int)((*(buf1+0))))+((unsigned int)(val1)))));\n    }\n    unsigned char val2 = (*(data2_47040000+((gidx0*4704000)+gidx1+(Lidx1004*784))));\n    unsigned char alu10 = ((val0!=((int)((((unsigned int)((*(buf1+0))))+4294967295u))))?((unsigned char)(0u)):val2);\n    *(buf0+0) = ((unsigned char)((((unsigned int)((*(buf0+0))))+((unsigned int)(alu10)))));\n    __builtin_amdgcn_fence(__ATOMIC_RELEASE, \"workgroup\");__builtin_amdgcn_s_barrier();__builtin_amdgcn_fence(__ATOMIC_ACQUIRE, \"workgroup\");\n  }\n  if ((lidx0==0)) {\n    *(data0_4014080+((gidx1*10)+(gidx2*7840)+gidx0)) = (*(buf0+0));\n  }\n}"
141 Ops.PROGRAM dtypes.void [133, 139, 140] ProgramInfo(global_size=(10, 784, 512), local_size=(16, 1, 1), params=(%1, %33, %103), globals=(0, 1, 2), outs=(0,), ins=(1, 2), target=Target(device="AMD", renderer="HIP", arch="gfx1100"))
142 Ops.SINK dtypes.void [130, 141]

