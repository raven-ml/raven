# tolk D89 D430 D743 golden=1ca6787db97e3899a417829d8371ebb2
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
10 Ops.PARAM dtypes.bf16 [1] ParamArg(slot=1, dtype=dtypes.bf16)
11 Ops.SHRINK dtypes.bf16 [10, 8, 4]
12 Ops.LOAD dtypes.bf16 [11]
13 Ops.CONST dtypes.weakint [] 0
14 Ops.CAST dtypes.i32 [13] dtypes.i32
15 Ops.INDEX dtypes.bf16 [12, 14]
16 Ops.BITCAST dtypes.u16 [15] dtypes.u16
17 Ops.CAST dtypes.u32 [16] dtypes.u32
18 Ops.CAST dtypes.u32 [1] dtypes.u32
19 Ops.SHL dtypes.u32 [17, 18]
20 Ops.BITCAST dtypes.f32 [19] dtypes.f32
21 Ops.CONST dtypes.weakfloat [] 1.0
22 Ops.CAST dtypes.f32 [21] dtypes.f32
23 Ops.ADD dtypes.f32 [20, 22]
24 Ops.CMPNE dtypes.bool [23, 23]
25 Ops.BITCAST dtypes.u32 [23] dtypes.u32
26 Ops.CONST dtypes.weakint [] 4194304
27 Ops.CAST dtypes.u32 [26] dtypes.u32
28 Ops.OR dtypes.u32 [25, 27]
29 Ops.SHR dtypes.u32 [25, 18]
30 Ops.CONST dtypes.weakint [] 1
31 Ops.CAST dtypes.u32 [30] dtypes.u32
32 Ops.AND dtypes.u32 [29, 31]
33 Ops.ADD dtypes.u32 [25, 32]
34 Ops.CONST dtypes.weakint [] 32767
35 Ops.CAST dtypes.u32 [34] dtypes.u32
36 Ops.ADD dtypes.u32 [33, 35]
37 Ops.WHERE dtypes.u32 [24, 28, 36]
38 Ops.SHR dtypes.u32 [37, 18]
39 Ops.SHL dtypes.u32 [38, 18]
40 Ops.BITCAST dtypes.f32 [39] dtypes.f32
41 Ops.CAST dtypes.i32 [30] dtypes.i32
42 Ops.INDEX dtypes.bf16 [12, 41]
43 Ops.BITCAST dtypes.u16 [42] dtypes.u16
44 Ops.CAST dtypes.u32 [43] dtypes.u32
45 Ops.SHL dtypes.u32 [44, 18]
46 Ops.BITCAST dtypes.f32 [45] dtypes.f32
47 Ops.ADD dtypes.f32 [46, 22]
48 Ops.CMPNE dtypes.bool [47, 47]
49 Ops.BITCAST dtypes.u32 [47] dtypes.u32
50 Ops.OR dtypes.u32 [49, 27]
51 Ops.SHR dtypes.u32 [49, 18]
52 Ops.AND dtypes.u32 [51, 31]
53 Ops.ADD dtypes.u32 [49, 52]
54 Ops.ADD dtypes.u32 [53, 35]
55 Ops.WHERE dtypes.u32 [48, 50, 54]
56 Ops.SHR dtypes.u32 [55, 18]
57 Ops.SHL dtypes.u32 [56, 18]
58 Ops.BITCAST dtypes.f32 [57] dtypes.f32
59 Ops.INDEX dtypes.bf16 [12, 7]
60 Ops.BITCAST dtypes.u16 [59] dtypes.u16
61 Ops.CAST dtypes.u32 [60] dtypes.u32
62 Ops.SHL dtypes.u32 [61, 18]
63 Ops.BITCAST dtypes.f32 [62] dtypes.f32
64 Ops.ADD dtypes.f32 [63, 22]
65 Ops.CMPNE dtypes.bool [64, 64]
66 Ops.BITCAST dtypes.u32 [64] dtypes.u32
67 Ops.OR dtypes.u32 [66, 27]
68 Ops.SHR dtypes.u32 [66, 18]
69 Ops.AND dtypes.u32 [68, 31]
70 Ops.ADD dtypes.u32 [66, 69]
71 Ops.ADD dtypes.u32 [70, 35]
72 Ops.WHERE dtypes.u32 [65, 67, 71]
73 Ops.SHR dtypes.u32 [72, 18]
74 Ops.SHL dtypes.u32 [73, 18]
75 Ops.BITCAST dtypes.f32 [74] dtypes.f32
76 Ops.CONST dtypes.weakint [] 3
77 Ops.CAST dtypes.i32 [76] dtypes.i32
78 Ops.INDEX dtypes.bf16 [12, 77]
79 Ops.BITCAST dtypes.u16 [78] dtypes.u16
80 Ops.CAST dtypes.u32 [79] dtypes.u32
81 Ops.SHL dtypes.u32 [80, 18]
82 Ops.BITCAST dtypes.f32 [81] dtypes.f32
83 Ops.ADD dtypes.f32 [82, 22]
84 Ops.CMPNE dtypes.bool [83, 83]
85 Ops.BITCAST dtypes.u32 [83] dtypes.u32
86 Ops.OR dtypes.u32 [85, 27]
87 Ops.SHR dtypes.u32 [85, 18]
88 Ops.AND dtypes.u32 [87, 31]
89 Ops.ADD dtypes.u32 [85, 88]
90 Ops.ADD dtypes.u32 [89, 35]
91 Ops.WHERE dtypes.u32 [84, 86, 90]
92 Ops.SHR dtypes.u32 [91, 18]
93 Ops.SHL dtypes.u32 [92, 18]
94 Ops.BITCAST dtypes.f32 [93] dtypes.f32
95 Ops.STACK dtypes.f32 [40, 58, 75, 94]
96 Ops.STORE dtypes.void [9, 95]
97 Ops.AFTER dtypes.void [0, 96]
98 Ops.SINK dtypes.void [97] KernelInfo(name="E_4_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.LOCAL))), optimized=True)
99 Ops.SINK dtypes.void [97] KernelInfo(name="E_4_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.LOCAL))), estimates=Estimates(ops=176, lds=96, mem=96), optimized=True)
100 Ops.LINEAR dtypes.void [1, 2, 10, 3, 4, 5, 6, 7, 8, 11, 12, 0, 9, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 99]
101 Ops.SOURCE dtypes.void [] "typedef long unsigned int size_t;\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_size(unsigned int);\ntypedef __bf16 __bf164 __attribute__((ext_vector_type(4)));\nstatic inline __attribute__((device)) __bf164 make___bf164(__bf16 x, __bf16 y, __bf16 z, __bf16 w) { return { x, y, z, w }; }\ntypedef float float4 __attribute__((ext_vector_type(4)));\nstatic inline __attribute__((device)) float4 make_float4(float x, float y, float z, float w) { return { x, y, z, w }; }\nextern \"C\" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 4))) E_4_4(float* data0_16, __bf16* data1_16) {\n  int lidx0 = __ockl_get_local_id(0); /* 4 */\n  int alu0 = (lidx0<<2);\n  __bf164 val0 = (*((__bf164*)((data1_16+alu0))));\n  float alu1 = (__builtin_bit_cast(float, (unsigned int)((((unsigned int)(__builtin_bit_cast(unsigned short, (__bf16)(val0.x))))<<16u)))+1.0f);\n  unsigned int cast0 = __builtin_bit_cast(unsigned int, (float)(alu1));\n  unsigned int alu2 = ((alu1!=alu1)?(cast0|4194304u):(cast0+((cast0>>16u)&1u)+32767u));\n  float alu3 = (__builtin_bit_cast(float, (unsigned int)((((unsigned int)(__builtin_bit_cast(unsigned short, (__bf16)(val0.y))))<<16u)))+1.0f);\n  unsigned int cast1 = __builtin_bit_cast(unsigned int, (float)(alu3));\n  unsigned int alu4 = ((alu3!=alu3)?(cast1|4194304u):(cast1+((cast1>>16u)&1u)+32767u));\n  float alu5 = (__builtin_bit_cast(float, (unsigned int)((((unsigned int)(__builtin_bit_cast(unsigned short, (__bf16)(val0.z))))<<16u)))+1.0f);\n  unsigned int cast2 = __builtin_bit_cast(unsigned int, (float)(alu5));\n  unsigned int alu6 = ((alu5!=alu5)?(cast2|4194304u):(cast2+((cast2>>16u)&1u)+32767u));\n  float alu7 = (__builtin_bit_cast(float, (unsigned int)((((unsigned int)(__builtin_bit_cast(unsigned short, (__bf16)(val0.w))))<<16u)))+1.0f);\n  unsigned int cast3 = __builtin_bit_cast(unsigned int, (float)(alu7));\n  unsigned int alu8 = ((alu7!=alu7)?(cast3|4194304u):(cast3+((cast3>>16u)&1u)+32767u));\n  *((float4*)((data0_16+alu0))) = make_float4(__builtin_bit_cast(float, (unsigned int)(((alu2>>16u)<<16u))),__builtin_bit_cast(float, (unsigned int)(((alu4>>16u)<<16u))),__builtin_bit_cast(float, (unsigned int)(((alu6>>16u)<<16u))),__builtin_bit_cast(float, (unsigned int)(((alu8>>16u)<<16u))));\n}"
102 Ops.PROGRAM dtypes.void [99, 100, 101] ProgramInfo(local_size=(4, 1, 1), params=(%2, %10), globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="AMD", renderer="HIP", arch="gfx1100"))
103 Ops.SINK dtypes.void [98, 102]

