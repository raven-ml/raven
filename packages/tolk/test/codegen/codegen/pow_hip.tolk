# tolk D88 D89 D342 D757 golden=68e69a83672f712f06f13f8019cba72d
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
26 Ops.TRUNC dtypes.f32 [15]
27 Ops.CMPEQ dtypes.bool [15, 26]
28 Ops.CONST dtypes.weakfloat [] 0.5
29 Ops.CAST dtypes.f32 [28] dtypes.f32
30 Ops.MUL dtypes.f32 [15, 29]
31 Ops.TRUNC dtypes.f32 [30]
32 Ops.CMPEQ dtypes.bool [30, 31]
33 Ops.NEG dtypes.f32 [24]
34 Ops.WHERE dtypes.f32 [25, 33, 24]
35 Ops.LOG2 dtypes.f32 [34]
36 Ops.MUL dtypes.f32 [35, 15]
37 Ops.EXP2 dtypes.f32 [36]
38 Ops.NEG dtypes.f32 [37]
39 Ops.WHERE dtypes.f32 [32, 37, 38]
40 Ops.CONST dtypes.weakfloat [] -inf
41 Ops.CAST dtypes.f32 [40] dtypes.f32
42 Ops.CMPEQ dtypes.bool [24, 41]
43 Ops.CONST dtypes.weakfloat [] nan
44 Ops.CAST dtypes.f32 [43] dtypes.f32
45 Ops.WHERE dtypes.f32 [42, 37, 44]
46 Ops.WHERE dtypes.f32 [27, 39, 45]
47 Ops.WHERE dtypes.f32 [25, 46, 37]
48 Ops.WHERE dtypes.f32 [18, 20, 47]
49 Ops.CONST dtypes.weakint [] 1
50 Ops.CAST dtypes.i32 [49] dtypes.i32
51 Ops.INDEX dtypes.f32 [12, 50]
52 Ops.CMPEQ dtypes.bool [51, 17]
53 Ops.INDEX dtypes.f32 [23, 50]
54 Ops.CMPLT dtypes.bool [53, 17]
55 Ops.TRUNC dtypes.f32 [51]
56 Ops.CMPEQ dtypes.bool [51, 55]
57 Ops.MUL dtypes.f32 [51, 29]
58 Ops.TRUNC dtypes.f32 [57]
59 Ops.CMPEQ dtypes.bool [57, 58]
60 Ops.NEG dtypes.f32 [53]
61 Ops.WHERE dtypes.f32 [54, 60, 53]
62 Ops.LOG2 dtypes.f32 [61]
63 Ops.MUL dtypes.f32 [62, 51]
64 Ops.EXP2 dtypes.f32 [63]
65 Ops.NEG dtypes.f32 [64]
66 Ops.WHERE dtypes.f32 [59, 64, 65]
67 Ops.CMPEQ dtypes.bool [53, 41]
68 Ops.WHERE dtypes.f32 [67, 64, 44]
69 Ops.WHERE dtypes.f32 [56, 66, 68]
70 Ops.WHERE dtypes.f32 [54, 69, 64]
71 Ops.WHERE dtypes.f32 [52, 20, 70]
72 Ops.INDEX dtypes.f32 [12, 7]
73 Ops.CMPEQ dtypes.bool [72, 17]
74 Ops.INDEX dtypes.f32 [23, 7]
75 Ops.CMPLT dtypes.bool [74, 17]
76 Ops.TRUNC dtypes.f32 [72]
77 Ops.CMPEQ dtypes.bool [72, 76]
78 Ops.MUL dtypes.f32 [72, 29]
79 Ops.TRUNC dtypes.f32 [78]
80 Ops.CMPEQ dtypes.bool [78, 79]
81 Ops.NEG dtypes.f32 [74]
82 Ops.WHERE dtypes.f32 [75, 81, 74]
83 Ops.LOG2 dtypes.f32 [82]
84 Ops.MUL dtypes.f32 [83, 72]
85 Ops.EXP2 dtypes.f32 [84]
86 Ops.NEG dtypes.f32 [85]
87 Ops.WHERE dtypes.f32 [80, 85, 86]
88 Ops.CMPEQ dtypes.bool [74, 41]
89 Ops.WHERE dtypes.f32 [88, 85, 44]
90 Ops.WHERE dtypes.f32 [77, 87, 89]
91 Ops.WHERE dtypes.f32 [75, 90, 85]
92 Ops.WHERE dtypes.f32 [73, 20, 91]
93 Ops.CONST dtypes.weakint [] 3
94 Ops.CAST dtypes.i32 [93] dtypes.i32
95 Ops.INDEX dtypes.f32 [12, 94]
96 Ops.CMPEQ dtypes.bool [95, 17]
97 Ops.INDEX dtypes.f32 [23, 94]
98 Ops.CMPLT dtypes.bool [97, 17]
99 Ops.TRUNC dtypes.f32 [95]
100 Ops.CMPEQ dtypes.bool [95, 99]
101 Ops.MUL dtypes.f32 [95, 29]
102 Ops.TRUNC dtypes.f32 [101]
103 Ops.CMPEQ dtypes.bool [101, 102]
104 Ops.NEG dtypes.f32 [97]
105 Ops.WHERE dtypes.f32 [98, 104, 97]
106 Ops.LOG2 dtypes.f32 [105]
107 Ops.MUL dtypes.f32 [106, 95]
108 Ops.EXP2 dtypes.f32 [107]
109 Ops.NEG dtypes.f32 [108]
110 Ops.WHERE dtypes.f32 [103, 108, 109]
111 Ops.CMPEQ dtypes.bool [97, 41]
112 Ops.WHERE dtypes.f32 [111, 108, 44]
113 Ops.WHERE dtypes.f32 [100, 110, 112]
114 Ops.WHERE dtypes.f32 [98, 113, 108]
115 Ops.WHERE dtypes.f32 [96, 20, 114]
116 Ops.STACK dtypes.f32 [48, 71, 92, 115]
117 Ops.STORE dtypes.void [9, 116]
118 Ops.AFTER dtypes.void [0, 117]
119 Ops.SINK dtypes.void [118] KernelInfo(name="E_4_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.LOCAL))), optimized=True)
120 Ops.SINK dtypes.void [118] KernelInfo(name="E_4_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.LOCAL))), estimates=Estimates(ops=304, lds=192, mem=192), optimized=True)
121 Ops.LINEAR dtypes.void [1, 2, 21, 10, 3, 4, 5, 6, 7, 8, 11, 12, 22, 23, 0, 9, 13, 14, 15, 16, 17, 18, 19, 20, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 120]
122 Ops.SOURCE dtypes.void [] "#define INFINITY (__builtin_inff())\n#define NAN (__builtin_nanf(\"\"))\ntypedef long unsigned int size_t;\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_size(unsigned int);\nextern \"C\" __attribute__((device)) float __ocml_trunc_f32(float);\nextern \"C\" __attribute__((device, pure)) float __ocml_log2_f32(float);\nextern \"C\" __attribute__((device, pure)) float __ocml_exp2_f32(float);\ntypedef float float4 __attribute__((ext_vector_type(4)));\nstatic inline __attribute__((device)) float4 make_float4(float x, float y, float z, float w) { return { x, y, z, w }; }\nextern \"C\" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 4))) E_4_4(float* data0_16, float* data1_16, float* data2_16) {\n  int lidx0 = __ockl_get_local_id(0); /* 4 */\n  int alu0 = (lidx0<<2);\n  float4 val0 = (*((float4*)((data2_16+alu0))));\n  float4 val1 = (*((float4*)((data1_16+alu0))));\n  bool alu1 = (val1.x<({float z = 0.0f; __asm__(\"\" : \"+v\"(z)); z;}));\n  float alu2 = (val0.x*0.5f);\n  float alu3 = (alu1?(-val1.x):val1.x);\n  float alu4 = __ocml_exp2_f32((__ocml_log2_f32(alu3)*val0.x));\n  float alu5 = ((alu2==__ocml_trunc_f32(alu2))?alu4:(-alu4));\n  float alu6 = ((val1.x==((float)(-INFINITY)))?alu4:__builtin_bit_cast(float, (unsigned int)(0x7fc00000u)));\n  float alu7 = ((val0.x==__ocml_trunc_f32(val0.x))?alu5:alu6);\n  float alu8 = (alu1?alu7:alu4);\n  float alu9 = ((val0.x==({float z = 0.0f; __asm__(\"\" : \"+v\"(z)); z;}))?1.0f:alu8);\n  bool alu10 = (val1.y<({float z = 0.0f; __asm__(\"\" : \"+v\"(z)); z;}));\n  float alu11 = (val0.y*0.5f);\n  float alu12 = (alu10?(-val1.y):val1.y);\n  float alu13 = __ocml_exp2_f32((__ocml_log2_f32(alu12)*val0.y));\n  float alu14 = ((alu11==__ocml_trunc_f32(alu11))?alu13:(-alu13));\n  float alu15 = ((val1.y==((float)(-INFINITY)))?alu13:__builtin_bit_cast(float, (unsigned int)(0x7fc00000u)));\n  float alu16 = ((val0.y==__ocml_trunc_f32(val0.y))?alu14:alu15);\n  float alu17 = (alu10?alu16:alu13);\n  float alu18 = ((val0.y==({float z = 0.0f; __asm__(\"\" : \"+v\"(z)); z;}))?1.0f:alu17);\n  bool alu19 = (val1.z<({float z = 0.0f; __asm__(\"\" : \"+v\"(z)); z;}));\n  float alu20 = (val0.z*0.5f);\n  float alu21 = (alu19?(-val1.z):val1.z);\n  float alu22 = __ocml_exp2_f32((__ocml_log2_f32(alu21)*val0.z));\n  float alu23 = ((alu20==__ocml_trunc_f32(alu20))?alu22:(-alu22));\n  float alu24 = ((val1.z==((float)(-INFINITY)))?alu22:__builtin_bit_cast(float, (unsigned int)(0x7fc00000u)));\n  float alu25 = ((val0.z==__ocml_trunc_f32(val0.z))?alu23:alu24);\n  float alu26 = (alu19?alu25:alu22);\n  float alu27 = ((val0.z==({float z = 0.0f; __asm__(\"\" : \"+v\"(z)); z;}))?1.0f:alu26);\n  bool alu28 = (val1.w<({float z = 0.0f; __asm__(\"\" : \"+v\"(z)); z;}));\n  float alu29 = (val0.w*0.5f);\n  float alu30 = (alu28?(-val1.w):val1.w);\n  float alu31 = __ocml_exp2_f32((__ocml_log2_f32(alu30)*val0.w));\n  float alu32 = ((alu29==__ocml_trunc_f32(alu29))?alu31:(-alu31));\n  float alu33 = ((val1.w==((float)(-INFINITY)))?alu31:__builtin_bit_cast(float, (unsigned int)(0x7fc00000u)));\n  float alu34 = ((val0.w==__ocml_trunc_f32(val0.w))?alu32:alu33);\n  float alu35 = (alu28?alu34:alu31);\n  float alu36 = ((val0.w==({float z = 0.0f; __asm__(\"\" : \"+v\"(z)); z;}))?1.0f:alu35);\n  *((float4*)((data0_16+alu0))) = make_float4(alu9,alu18,alu27,alu36);\n}"
123 Ops.PROGRAM dtypes.void [120, 121, 122] ProgramInfo(local_size=(4, 1, 1), params=(%2, %21, %10), globals=(0, 1, 2), outs=(0,), ins=(1, 2), target=Target(device="AMD", renderer="HIP", arch="gfx1100"))
124 Ops.SINK dtypes.void [119, 123]

