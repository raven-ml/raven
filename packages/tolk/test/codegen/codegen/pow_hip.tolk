# tolk D88 D89 D342 golden=68e69a83672f712f06f13f8019cba72d
0 Ops.STACK dtypes.void []
1 Ops.CONST dtypes.weakint [] 16
2 Ops.PARAM dtypes.f32 [1] ParamArg(slot=0, dtype=dtypes.f32)
3 Ops.CONST dtypes.weakint [] 4
4 Ops.CAST dtypes.i32 [3] dtypes.i32
5 Ops.SPECIAL dtypes.i32 [4] "lidx0"
6 Ops.CONST dtypes.weakint [] 2
7 Ops.CAST dtypes.i32 [6] dtypes.i32
8 Ops.SHL dtypes.i32 [5, 7]
9 Ops.SHRINK dtypes.f32 [2, 8, 4]
10 Ops.PARAM dtypes.f32 [1] ParamArg(slot=2, dtype=dtypes.f32)
11 Ops.SHRINK dtypes.f32 [10, 8, 4]
12 Ops.LOAD dtypes.f32 [11]
13 Ops.CONST dtypes.weakint [] 0
14 Ops.CAST dtypes.i32 [13] dtypes.i32
15 Ops.INDEX dtypes.f32 [12, 14]
16 Ops.CONST dtypes.weakfloat [] 0.0
17 Ops.CAST dtypes.f32 [16] dtypes.f32
18 Ops.CMPEQ dtypes.bool [15, 17]
19 Ops.CONST dtypes.weakfloat [] 1.0
20 Ops.CAST dtypes.f32 [19] dtypes.f32
21 Ops.PARAM dtypes.f32 [1] ParamArg(slot=1, dtype=dtypes.f32)
22 Ops.SHRINK dtypes.f32 [21, 8, 4]
23 Ops.LOAD dtypes.f32 [22]
24 Ops.INDEX dtypes.f32 [23, 14]
25 Ops.CMPLT dtypes.bool [24, 17]
26 Ops.CAST dtypes.i32 [15] dtypes.i32
27 Ops.CAST dtypes.f32 [26] dtypes.f32
28 Ops.CMPEQ dtypes.bool [15, 27]
29 Ops.CMPLT dtypes.bool [15, 17]
30 Ops.NEG dtypes.f32 [15]
31 Ops.WHERE dtypes.f32 [29, 30, 15]
32 Ops.CAST dtypes.i32 [31] dtypes.i32
33 Ops.CONST dtypes.weakint [] 1
34 Ops.CAST dtypes.i32 [33] dtypes.i32
35 Ops.AND dtypes.i32 [32, 34]
36 Ops.CMPEQ dtypes.bool [35, 14]
37 Ops.NEG dtypes.f32 [24]
38 Ops.WHERE dtypes.f32 [25, 37, 24]
39 Ops.LOG2 dtypes.f32 [38]
40 Ops.MUL dtypes.f32 [39, 15]
41 Ops.EXP2 dtypes.f32 [40]
42 Ops.NEG dtypes.f32 [41]
43 Ops.WHERE dtypes.f32 [36, 41, 42]
44 Ops.CONST dtypes.weakfloat [] -inf
45 Ops.CAST dtypes.f32 [44] dtypes.f32
46 Ops.CMPEQ dtypes.bool [24, 45]
47 Ops.CONST dtypes.weakfloat [] nan
48 Ops.CAST dtypes.f32 [47] dtypes.f32
49 Ops.WHERE dtypes.f32 [46, 41, 48]
50 Ops.WHERE dtypes.f32 [28, 43, 49]
51 Ops.WHERE dtypes.f32 [25, 50, 41]
52 Ops.WHERE dtypes.f32 [18, 20, 51]
53 Ops.INDEX dtypes.f32 [12, 34]
54 Ops.CMPEQ dtypes.bool [53, 17]
55 Ops.INDEX dtypes.f32 [23, 34]
56 Ops.CMPLT dtypes.bool [55, 17]
57 Ops.CAST dtypes.i32 [53] dtypes.i32
58 Ops.CAST dtypes.f32 [57] dtypes.f32
59 Ops.CMPEQ dtypes.bool [53, 58]
60 Ops.CMPLT dtypes.bool [53, 17]
61 Ops.NEG dtypes.f32 [53]
62 Ops.WHERE dtypes.f32 [60, 61, 53]
63 Ops.CAST dtypes.i32 [62] dtypes.i32
64 Ops.AND dtypes.i32 [63, 34]
65 Ops.CMPEQ dtypes.bool [64, 14]
66 Ops.NEG dtypes.f32 [55]
67 Ops.WHERE dtypes.f32 [56, 66, 55]
68 Ops.LOG2 dtypes.f32 [67]
69 Ops.MUL dtypes.f32 [68, 53]
70 Ops.EXP2 dtypes.f32 [69]
71 Ops.NEG dtypes.f32 [70]
72 Ops.WHERE dtypes.f32 [65, 70, 71]
73 Ops.CMPEQ dtypes.bool [55, 45]
74 Ops.WHERE dtypes.f32 [73, 70, 48]
75 Ops.WHERE dtypes.f32 [59, 72, 74]
76 Ops.WHERE dtypes.f32 [56, 75, 70]
77 Ops.WHERE dtypes.f32 [54, 20, 76]
78 Ops.INDEX dtypes.f32 [12, 7]
79 Ops.CMPEQ dtypes.bool [78, 17]
80 Ops.INDEX dtypes.f32 [23, 7]
81 Ops.CMPLT dtypes.bool [80, 17]
82 Ops.CAST dtypes.i32 [78] dtypes.i32
83 Ops.CAST dtypes.f32 [82] dtypes.f32
84 Ops.CMPEQ dtypes.bool [78, 83]
85 Ops.CMPLT dtypes.bool [78, 17]
86 Ops.NEG dtypes.f32 [78]
87 Ops.WHERE dtypes.f32 [85, 86, 78]
88 Ops.CAST dtypes.i32 [87] dtypes.i32
89 Ops.AND dtypes.i32 [88, 34]
90 Ops.CMPEQ dtypes.bool [89, 14]
91 Ops.NEG dtypes.f32 [80]
92 Ops.WHERE dtypes.f32 [81, 91, 80]
93 Ops.LOG2 dtypes.f32 [92]
94 Ops.MUL dtypes.f32 [93, 78]
95 Ops.EXP2 dtypes.f32 [94]
96 Ops.NEG dtypes.f32 [95]
97 Ops.WHERE dtypes.f32 [90, 95, 96]
98 Ops.CMPEQ dtypes.bool [80, 45]
99 Ops.WHERE dtypes.f32 [98, 95, 48]
100 Ops.WHERE dtypes.f32 [84, 97, 99]
101 Ops.WHERE dtypes.f32 [81, 100, 95]
102 Ops.WHERE dtypes.f32 [79, 20, 101]
103 Ops.CONST dtypes.weakint [] 3
104 Ops.CAST dtypes.i32 [103] dtypes.i32
105 Ops.INDEX dtypes.f32 [12, 104]
106 Ops.CMPEQ dtypes.bool [105, 17]
107 Ops.INDEX dtypes.f32 [23, 104]
108 Ops.CMPLT dtypes.bool [107, 17]
109 Ops.CAST dtypes.i32 [105] dtypes.i32
110 Ops.CAST dtypes.f32 [109] dtypes.f32
111 Ops.CMPEQ dtypes.bool [105, 110]
112 Ops.CMPLT dtypes.bool [105, 17]
113 Ops.NEG dtypes.f32 [105]
114 Ops.WHERE dtypes.f32 [112, 113, 105]
115 Ops.CAST dtypes.i32 [114] dtypes.i32
116 Ops.AND dtypes.i32 [115, 34]
117 Ops.CMPEQ dtypes.bool [116, 14]
118 Ops.NEG dtypes.f32 [107]
119 Ops.WHERE dtypes.f32 [108, 118, 107]
120 Ops.LOG2 dtypes.f32 [119]
121 Ops.MUL dtypes.f32 [120, 105]
122 Ops.EXP2 dtypes.f32 [121]
123 Ops.NEG dtypes.f32 [122]
124 Ops.WHERE dtypes.f32 [117, 122, 123]
125 Ops.CMPEQ dtypes.bool [107, 45]
126 Ops.WHERE dtypes.f32 [125, 122, 48]
127 Ops.WHERE dtypes.f32 [111, 124, 126]
128 Ops.WHERE dtypes.f32 [108, 127, 122]
129 Ops.WHERE dtypes.f32 [106, 20, 128]
130 Ops.STACK dtypes.f32 [52, 77, 102, 129]
131 Ops.STORE dtypes.void [9, 130]
132 Ops.AFTER dtypes.void [0, 131]
133 Ops.SINK dtypes.void [132] KernelInfo(name="E_4_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.LOCAL))), optimized=True)
134 Ops.SINK dtypes.void [132] KernelInfo(name="E_4_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.LOCAL))), estimates=Estimates(ops=320, lds=192, mem=192), optimized=True)
135 Ops.LINEAR dtypes.void [1, 2, 21, 10, 3, 4, 5, 6, 7, 8, 11, 12, 22, 23, 0, 9, 13, 14, 15, 16, 17, 18, 19, 20, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128, 129, 130, 131, 132, 134]
136 Ops.SOURCE dtypes.void [] "#define INFINITY (__builtin_inff())\n#define NAN (__builtin_nanf(\"\"))\ntypedef long unsigned int size_t;\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_size(unsigned int);\nextern \"C\" __attribute__((device, pure)) float __ocml_log2_f32(float);\nextern \"C\" __attribute__((device, pure)) float __ocml_exp2_f32(float);\ntypedef float float4 __attribute__((ext_vector_type(4)));\nstatic inline __attribute__((device)) float4 make_float4(float x, float y, float z, float w) { return { x, y, z, w }; }\nextern \"C\" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 4))) E_4_4(float* data0_16, float* data1_16, float* data2_16) {\n  int lidx0 = __ockl_get_local_id(0); /* 4 */\n  int alu0 = (lidx0<<2);\n  float4 val0 = (*((float4*)((data2_16+alu0))));\n  float4 val1 = (*((float4*)((data1_16+alu0))));\n  bool alu1 = (val1.x<({float z = 0.0f; __asm__(\"\" : \"+v\"(z)); z;}));\n  float alu2 = ((val0.x<({float z = 0.0f; __asm__(\"\" : \"+v\"(z)); z;}))?(-val0.x):val0.x);\n  float alu3 = (alu1?(-val1.x):val1.x);\n  float alu4 = __ocml_exp2_f32((__ocml_log2_f32(alu3)*val0.x));\n  float alu5 = (((((int)(alu2))&1)==0)?alu4:(-alu4));\n  float alu6 = ((val1.x==((float)(-INFINITY)))?alu4:__builtin_bit_cast(float, (unsigned int)(0x7fc00000u)));\n  float alu7 = ((val0.x==((float)(((int)(val0.x)))))?alu5:alu6);\n  float alu8 = (alu1?alu7:alu4);\n  float alu9 = ((val0.x==({float z = 0.0f; __asm__(\"\" : \"+v\"(z)); z;}))?1.0f:alu8);\n  bool alu10 = (val1.y<({float z = 0.0f; __asm__(\"\" : \"+v\"(z)); z;}));\n  float alu11 = ((val0.y<({float z = 0.0f; __asm__(\"\" : \"+v\"(z)); z;}))?(-val0.y):val0.y);\n  float alu12 = (alu10?(-val1.y):val1.y);\n  float alu13 = __ocml_exp2_f32((__ocml_log2_f32(alu12)*val0.y));\n  float alu14 = (((((int)(alu11))&1)==0)?alu13:(-alu13));\n  float alu15 = ((val1.y==((float)(-INFINITY)))?alu13:__builtin_bit_cast(float, (unsigned int)(0x7fc00000u)));\n  float alu16 = ((val0.y==((float)(((int)(val0.y)))))?alu14:alu15);\n  float alu17 = (alu10?alu16:alu13);\n  float alu18 = ((val0.y==({float z = 0.0f; __asm__(\"\" : \"+v\"(z)); z;}))?1.0f:alu17);\n  bool alu19 = (val1.z<({float z = 0.0f; __asm__(\"\" : \"+v\"(z)); z;}));\n  float alu20 = ((val0.z<({float z = 0.0f; __asm__(\"\" : \"+v\"(z)); z;}))?(-val0.z):val0.z);\n  float alu21 = (alu19?(-val1.z):val1.z);\n  float alu22 = __ocml_exp2_f32((__ocml_log2_f32(alu21)*val0.z));\n  float alu23 = (((((int)(alu20))&1)==0)?alu22:(-alu22));\n  float alu24 = ((val1.z==((float)(-INFINITY)))?alu22:__builtin_bit_cast(float, (unsigned int)(0x7fc00000u)));\n  float alu25 = ((val0.z==((float)(((int)(val0.z)))))?alu23:alu24);\n  float alu26 = (alu19?alu25:alu22);\n  float alu27 = ((val0.z==({float z = 0.0f; __asm__(\"\" : \"+v\"(z)); z;}))?1.0f:alu26);\n  bool alu28 = (val1.w<({float z = 0.0f; __asm__(\"\" : \"+v\"(z)); z;}));\n  float alu29 = ((val0.w<({float z = 0.0f; __asm__(\"\" : \"+v\"(z)); z;}))?(-val0.w):val0.w);\n  float alu30 = (alu28?(-val1.w):val1.w);\n  float alu31 = __ocml_exp2_f32((__ocml_log2_f32(alu30)*val0.w));\n  float alu32 = (((((int)(alu29))&1)==0)?alu31:(-alu31));\n  float alu33 = ((val1.w==((float)(-INFINITY)))?alu31:__builtin_bit_cast(float, (unsigned int)(0x7fc00000u)));\n  float alu34 = ((val0.w==((float)(((int)(val0.w)))))?alu32:alu33);\n  float alu35 = (alu28?alu34:alu31);\n  float alu36 = ((val0.w==({float z = 0.0f; __asm__(\"\" : \"+v\"(z)); z;}))?1.0f:alu35);\n  *((float4*)((data0_16+alu0))) = make_float4(alu9,alu18,alu27,alu36);\n}"
137 Ops.PROGRAM dtypes.void [134, 135, 136] ProgramInfo(local_size=(4, 1, 1), params=(%2, %21, %10), globals=(0, 1, 2), outs=(0,), ins=(1, 2), target=Target(device="AMD", renderer="HIP", arch="gfx1100"))
138 Ops.SINK dtypes.void [133, 137]

