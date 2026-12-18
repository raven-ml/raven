# tolk D89 D210 golden=72ec1ec8783e2ef5696b6d07164aaf3d
0 Ops.STACK dtypes.void []
1 Ops.CONST dtypes.weakint [] 4096
2 Ops.PARAM dtypes.bf16 [1] ParamArg(slot=0, dtype=dtypes.bf16)
3 Ops.CONST dtypes.weakint [] 32
4 Ops.CAST dtypes.i32 [3] dtypes.i32
5 Ops.SPECIAL dtypes.i32 [4] "lidx0"
6 Ops.CONST dtypes.weakint [] 2
7 Ops.CAST dtypes.i32 [6] dtypes.i32
8 Ops.SHR dtypes.i32 [5, 7]
9 Ops.CONST dtypes.weakint [] 6
10 Ops.CAST dtypes.i32 [9] dtypes.i32
11 Ops.SHL dtypes.i32 [8, 10]
12 Ops.CONST dtypes.weakint [] 4
13 Ops.CAST dtypes.i32 [12] dtypes.i32
14 Ops.SPECIAL dtypes.i32 [13] "gidx1"
15 Ops.CONST dtypes.weakint [] 10
16 Ops.CAST dtypes.i32 [15] dtypes.i32
17 Ops.SHL dtypes.i32 [14, 16]
18 Ops.ADD dtypes.i32 [11, 17]
19 Ops.CONST dtypes.weakint [] 3
20 Ops.CAST dtypes.i32 [19] dtypes.i32
21 Ops.AND dtypes.i32 [5, 20]
22 Ops.CONST dtypes.weakint [] 1
23 Ops.CAST dtypes.i32 [22] dtypes.i32
24 Ops.SHL dtypes.i32 [21, 23]
25 Ops.CONST dtypes.weakint [] 8
26 Ops.CAST dtypes.i32 [25] dtypes.i32
27 Ops.SPECIAL dtypes.i32 [26] "gidx0"
28 Ops.SHL dtypes.i32 [27, 20]
29 Ops.ADD dtypes.i32 [24, 28]
30 Ops.ADD dtypes.i32 [18, 29]
31 Ops.SHRINK dtypes.bf16 [2, 30, 7]
32 Ops.BUFFER dtypes.f32 [12] ParamArg(slot=1, dtype=dtypes.f32, addrspace=AddrSpace.REG)
33 Ops.AFTER dtypes.f32 [32, 5, 14, 27]
34 Ops.CONST dtypes.weakint [] 0
35 Ops.CAST dtypes.i32 [34] dtypes.i32
36 Ops.INDEX dtypes.f32 [33, 35]
37 Ops.CONST dtypes.weakfloat [] 0.0
38 Ops.CAST dtypes.f32 [37] dtypes.f32
39 Ops.STORE dtypes.void [36, 38]
40 Ops.INDEX dtypes.f32 [33, 23]
41 Ops.STORE dtypes.void [40, 38]
42 Ops.INDEX dtypes.f32 [33, 7]
43 Ops.STORE dtypes.void [42, 38]
44 Ops.INDEX dtypes.f32 [33, 20]
45 Ops.STORE dtypes.void [44, 38]
46 Ops.RANGE dtypes.i32 [13] (AxisType.WEAK, 0)
47 Ops.AFTER dtypes.f32 [32, 39, 41, 43, 45, 46]
48 Ops.INDEX dtypes.f32 [47, 35]
49 Ops.PARAM dtypes.bf16 [1] ParamArg(slot=1, dtype=dtypes.bf16)
50 Ops.SHL dtypes.i32 [46, 13]
51 Ops.ADD dtypes.i32 [24, 50]
52 Ops.ADD dtypes.i32 [18, 51]
53 Ops.SHRINK dtypes.bf16 [49, 52, 7]
54 Ops.LOAD dtypes.bf16 [53]
55 Ops.INDEX dtypes.bf16 [54, 35]
56 Ops.INDEX dtypes.bf16 [54, 23]
57 Ops.CONST dtypes.weakint [] 512
58 Ops.CAST dtypes.i32 [57] dtypes.i32
59 Ops.ADD dtypes.i32 [52, 58]
60 Ops.SHRINK dtypes.bf16 [49, 59, 7]
61 Ops.LOAD dtypes.bf16 [60]
62 Ops.INDEX dtypes.bf16 [61, 35]
63 Ops.INDEX dtypes.bf16 [61, 23]
64 Ops.ADD dtypes.i32 [52, 26]
65 Ops.SHRINK dtypes.bf16 [49, 64, 7]
66 Ops.LOAD dtypes.bf16 [65]
67 Ops.INDEX dtypes.bf16 [66, 35]
68 Ops.INDEX dtypes.bf16 [66, 23]
69 Ops.CONST dtypes.weakint [] 520
70 Ops.CAST dtypes.i32 [69] dtypes.i32
71 Ops.ADD dtypes.i32 [52, 70]
72 Ops.SHRINK dtypes.bf16 [49, 71, 7]
73 Ops.LOAD dtypes.bf16 [72]
74 Ops.INDEX dtypes.bf16 [73, 35]
75 Ops.INDEX dtypes.bf16 [73, 23]
76 Ops.STACK dtypes.bf16 [55, 56, 62, 63, 67, 68, 74, 75]
77 Ops.PARAM dtypes.bf16 [1] ParamArg(slot=2, dtype=dtypes.bf16)
78 Ops.CONST dtypes.weakint [] 7
79 Ops.CAST dtypes.i32 [78] dtypes.i32
80 Ops.SHL dtypes.i32 [21, 79]
81 Ops.SHL dtypes.i32 [46, 16]
82 Ops.ADD dtypes.i32 [80, 81]
83 Ops.ADD dtypes.i32 [28, 8]
84 Ops.ADD dtypes.i32 [82, 83]
85 Ops.INDEX dtypes.bf16 [77, 84]
86 Ops.LOAD dtypes.bf16 [85]
87 Ops.CONST dtypes.weakint [] 64
88 Ops.CAST dtypes.i32 [87] dtypes.i32
89 Ops.ADD dtypes.i32 [84, 88]
90 Ops.INDEX dtypes.bf16 [77, 89]
91 Ops.LOAD dtypes.bf16 [90]
92 Ops.ADD dtypes.i32 [84, 58]
93 Ops.INDEX dtypes.bf16 [77, 92]
94 Ops.LOAD dtypes.bf16 [93]
95 Ops.CONST dtypes.weakint [] 576
96 Ops.CAST dtypes.i32 [95] dtypes.i32
97 Ops.ADD dtypes.i32 [84, 96]
98 Ops.INDEX dtypes.bf16 [77, 97]
99 Ops.LOAD dtypes.bf16 [98]
100 Ops.STACK dtypes.bf16 [86, 91, 94, 99]
101 Ops.LOAD dtypes.f32 [48]
102 Ops.INDEX dtypes.f32 [47, 23]
103 Ops.LOAD dtypes.f32 [102]
104 Ops.INDEX dtypes.f32 [47, 7]
105 Ops.LOAD dtypes.f32 [104]
106 Ops.INDEX dtypes.f32 [47, 20]
107 Ops.LOAD dtypes.f32 [106]
108 Ops.STACK dtypes.f32 [101, 103, 105, 107]
109 Ops.WMMA dtypes.f32 [76, 100, 108] ((8, 16, 16), dtypes.bf16, 32, None)
110 Ops.INDEX dtypes.f32 [109, 35]
111 Ops.STORE dtypes.void [48, 110]
112 Ops.INDEX dtypes.f32 [109, 23]
113 Ops.STORE dtypes.void [102, 112]
114 Ops.INDEX dtypes.f32 [109, 7]
115 Ops.STORE dtypes.void [104, 114]
116 Ops.INDEX dtypes.f32 [109, 20]
117 Ops.STORE dtypes.void [106, 116]
118 Ops.AFTER dtypes.void [0, 111, 113, 115, 117]
119 Ops.END dtypes.void [118, 46]
120 Ops.AFTER dtypes.f32 [32, 119]
121 Ops.INDEX dtypes.f32 [120, 35]
122 Ops.LOAD dtypes.f32 [121]
123 Ops.CAST dtypes.bf16 [122] dtypes.bf16
124 Ops.INDEX dtypes.f32 [120, 23]
125 Ops.LOAD dtypes.f32 [124]
126 Ops.CAST dtypes.bf16 [125] dtypes.bf16
127 Ops.STACK dtypes.bf16 [123, 126]
128 Ops.STORE dtypes.void [31, 127]
129 Ops.ADD dtypes.i32 [30, 58]
130 Ops.SHRINK dtypes.bf16 [2, 129, 7]
131 Ops.INDEX dtypes.f32 [120, 7]
132 Ops.LOAD dtypes.f32 [131]
133 Ops.CAST dtypes.bf16 [132] dtypes.bf16
134 Ops.INDEX dtypes.f32 [120, 20]
135 Ops.LOAD dtypes.f32 [134]
136 Ops.CAST dtypes.bf16 [135] dtypes.bf16
137 Ops.STACK dtypes.bf16 [133, 136]
138 Ops.STORE dtypes.void [130, 137]
139 Ops.AFTER dtypes.void [0, 128, 138]
140 Ops.SINK dtypes.void [139] KernelInfo(name="r_4_8_32_2_2_2_4", applied_opts=(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 1)),), optimized=True)
141 Ops.SINK dtypes.void [139] KernelInfo(name="r_4_8_32_2_2_2_4", applied_opts=(Opt(op=OptOps.TC, axis=0, arg=(-1, 0, 1)),), estimates=Estimates(ops=524288, lds=106496, mem=24576), optimized=True)
142 Ops.LINEAR dtypes.void [1, 2, 49, 77, 12, 32, 0, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 33, 34, 35, 36, 37, 38, 40, 42, 44, 57, 58, 69, 70, 78, 79, 80, 83, 87, 88, 95, 96, 39, 41, 43, 45, 46, 50, 51, 52, 53, 54, 59, 60, 61, 64, 65, 66, 71, 72, 73, 81, 82, 84, 85, 86, 89, 90, 91, 92, 93, 94, 97, 98, 99, 47, 48, 101, 102, 103, 104, 105, 106, 107, 55, 56, 62, 63, 67, 68, 74, 75, 76, 100, 108, 109, 110, 112, 114, 116, 111, 113, 115, 117, 118, 119, 120, 121, 122, 124, 125, 131, 132, 134, 135, 29, 30, 31, 123, 126, 127, 129, 130, 133, 136, 137, 128, 138, 139, 141]
143 Ops.SOURCE dtypes.void [] "typedef unsigned int uint;\n#define INFINITY (__int_as_float(0x7f800000))\n#define NAN (__int_as_float(0x7fffffff))\ntemplate <class T, class F> __device__ __forceinline__ T tg_bitcast(F v) { union U { F f; T t; }; U u; u.f = v; return u.t; }\n#include <cuda_bf16.h>\n#define make_nv_bfloat162 make_bfloat162\nstruct __align__(16) nv_bfloat168 { nv_bfloat16 x, y, z, w, a, b, c, d; }; __device__ nv_bfloat168 make_nv_bfloat168(nv_bfloat16 x, nv_bfloat16 y, nv_bfloat16 z, nv_bfloat16 w, nv_bfloat16 a, nv_bfloat16 b, nv_bfloat16 c, nv_bfloat16 d) { nv_bfloat168 r={x, y, z, w, a, b, c, d}; return r; }\nstruct __align__(8) nv_bfloat164 { nv_bfloat16 x, y, z, w; }; __device__ nv_bfloat164 make_nv_bfloat164(nv_bfloat16 x, nv_bfloat16 y, nv_bfloat16 z, nv_bfloat16 w) { nv_bfloat164 r={x, y, z, w}; return r; }\n__device__ float4 __WMMA_8_16_16_bf16_f32(nv_bfloat168 a, nv_bfloat164 b, float4 c){\n  int *a_pk = (int *)(&a), *b_pk = (int *)(&b), *c_pk = (int *)(&c);\n  asm(\"mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32\"\n      \"{%0, %1, %2, %3}, {%4, %5, %6, %7},\"\n      \"{%8, %9}, {%0, %1, %2, %3};\"\n    : \"+r\"(c_pk[0]), \"+r\"(c_pk[1]), \"+r\"(c_pk[2]), \"+r\"(c_pk[3])\n    : \"r\"(a_pk[0]), \"r\"(a_pk[1]), \"r\"(a_pk[2]), \"r\"(a_pk[3]), \"r\"(b_pk[0]), \"r\"(b_pk[1]));\n  return c;\n}\nextern \"C\" __global__ void __launch_bounds__(32) r_4_8_32_2_2_2_4(nv_bfloat16* data0_4096, nv_bfloat16* data1_4096, nv_bfloat16* data2_4096) {\n  float buf0[4];\n  int lidx0 = threadIdx.x; /* 32 */\n  int alu0 = (lidx0>>2);\n  int gidx1 = blockIdx.y; /* 4 */\n  int alu1 = ((alu0<<6)+(gidx1<<10));\n  int alu2 = (lidx0&3);\n  int alu3 = (alu2<<1);\n  int gidx0 = blockIdx.x; /* 8 */\n  int alu4 = (gidx0<<3);\n  *(buf0+0) = 0.0f;\n  *(buf0+1) = 0.0f;\n  *(buf0+2) = 0.0f;\n  *(buf0+3) = 0.0f;\n  for (int Lidx0 = 0; Lidx0 < 4; Lidx0++) {\n    int alu9 = (alu1+(alu3+(Lidx0<<4)));\n    nv_bfloat162 val0 = (*((nv_bfloat162*)((data1_4096+alu9))));\n    nv_bfloat162 val1 = (*((nv_bfloat162*)((data1_4096+(alu9+512)))));\n    nv_bfloat162 val2 = (*((nv_bfloat162*)((data1_4096+(alu9+8)))));\n    nv_bfloat162 val3 = (*((nv_bfloat162*)((data1_4096+(alu9+520)))));\n    int alu10 = ((alu2<<7)+(Lidx0<<10)+(alu4+alu0));\n    nv_bfloat16 val4 = (*(data2_4096+alu10));\n    nv_bfloat16 val5 = (*(data2_4096+(alu10+64)));\n    nv_bfloat16 val6 = (*(data2_4096+(alu10+512)));\n    nv_bfloat16 val7 = (*(data2_4096+(alu10+576)));\n    float4 wmma0 = __WMMA_8_16_16_bf16_f32(make_nv_bfloat168(val0.x,val0.y,val1.x,val1.y,val2.x,val2.y,val3.x,val3.y), make_nv_bfloat164(val4,val5,val6,val7), make_float4((*(buf0+0)),(*(buf0+1)),(*(buf0+2)),(*(buf0+3))));\n    *(buf0+0) = wmma0.x;\n    *(buf0+1) = wmma0.y;\n    *(buf0+2) = wmma0.z;\n    *(buf0+3) = wmma0.w;\n  }\n  int alu16 = (alu1+(alu3+alu4));\n  *((nv_bfloat162*)((data0_4096+alu16))) = make_nv_bfloat162(((nv_bfloat16)((*(buf0+0)))),((nv_bfloat16)((*(buf0+1)))));\n  *((nv_bfloat162*)((data0_4096+(alu16+512)))) = make_nv_bfloat162(((nv_bfloat16)((*(buf0+2)))),((nv_bfloat16)((*(buf0+3)))));\n}"
144 Ops.PROGRAM dtypes.void [141, 142, 143] ProgramInfo(global_size=(8, 4, 1), local_size=(32, 1, 1), params=(%2, %49, %77), globals=(0, 1, 2), outs=(0,), ins=(1, 2), target=Target(device="CUDA", renderer="CUDA", arch="sm_89"))
145 Ops.SINK dtypes.void [140, 144]

