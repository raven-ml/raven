# tolk D88 golden=94f4cff341c7e0193bdbe90afdcf956d
0 Ops.STACK dtypes.void []
1 Ops.CONST dtypes.weakint [] 16
2 Ops.PARAM dtypes.u8 [1] ParamArg(slot=0, dtype=dtypes.u8)
3 Ops.CONST dtypes.weakint [] 4
4 Ops.CAST dtypes.i32 [3] dtypes.i32
5 Ops.SPECIAL dtypes.i32 [4] "lidx0"
6 Ops.CONST dtypes.weakint [] 2
7 Ops.CAST dtypes.i32 [6] dtypes.i32
8 Ops.SHL dtypes.i32 [5, 7]
9 Ops.INDEX dtypes.u8 [2, 8]
10 Ops.CONST dtypes.weakfloat [] 0.0
11 Ops.CAST dtypes.f32 [10] dtypes.f32
12 Ops.PARAM dtypes.f32 [1] ParamArg(slot=1, dtype=dtypes.f32)
13 Ops.SHRINK dtypes.f32 [12, 8, 4]
14 Ops.LOAD dtypes.f32 [13]
15 Ops.CONST dtypes.weakint [] 0
16 Ops.CAST dtypes.i32 [15] dtypes.i32
17 Ops.INDEX dtypes.f32 [14, 16]
18 Ops.CMPLT dtypes.bool [11, 17]
19 Ops.PARAM dtypes.f32 [1] ParamArg(slot=2, dtype=dtypes.f32)
20 Ops.SHRINK dtypes.f32 [19, 8, 4]
21 Ops.LOAD dtypes.f32 [20]
22 Ops.INDEX dtypes.f32 [21, 16]
23 Ops.CONST dtypes.weakfloat [] 1.0
24 Ops.CAST dtypes.f32 [23] dtypes.f32
25 Ops.CMPLT dtypes.bool [22, 24]
26 Ops.AND dtypes.bool [18, 25]
27 Ops.PARAM dtypes.f32 [1] ParamArg(slot=3, dtype=dtypes.f32)
28 Ops.SHRINK dtypes.f32 [27, 8, 4]
29 Ops.LOAD dtypes.f32 [28]
30 Ops.INDEX dtypes.f32 [29, 16]
31 Ops.CONST dtypes.weakfloat [] 0.5
32 Ops.CAST dtypes.f32 [31] dtypes.f32
33 Ops.CMPEQ dtypes.bool [30, 32]
34 Ops.OR dtypes.bool [26, 33]
35 Ops.CAST dtypes.u8 [34] dtypes.u8
36 Ops.STORE dtypes.void [9, 35]
37 Ops.CONST dtypes.weakint [] 1
38 Ops.CAST dtypes.i32 [37] dtypes.i32
39 Ops.ADD dtypes.i32 [8, 38]
40 Ops.INDEX dtypes.u8 [2, 39]
41 Ops.INDEX dtypes.f32 [14, 38]
42 Ops.CMPLT dtypes.bool [11, 41]
43 Ops.INDEX dtypes.f32 [21, 38]
44 Ops.CMPLT dtypes.bool [43, 24]
45 Ops.AND dtypes.bool [42, 44]
46 Ops.INDEX dtypes.f32 [29, 38]
47 Ops.CMPEQ dtypes.bool [46, 32]
48 Ops.OR dtypes.bool [45, 47]
49 Ops.CAST dtypes.u8 [48] dtypes.u8
50 Ops.STORE dtypes.void [40, 49]
51 Ops.ADD dtypes.i32 [8, 7]
52 Ops.INDEX dtypes.u8 [2, 51]
53 Ops.INDEX dtypes.f32 [14, 7]
54 Ops.CMPLT dtypes.bool [11, 53]
55 Ops.INDEX dtypes.f32 [21, 7]
56 Ops.CMPLT dtypes.bool [55, 24]
57 Ops.AND dtypes.bool [54, 56]
58 Ops.INDEX dtypes.f32 [29, 7]
59 Ops.CMPEQ dtypes.bool [58, 32]
60 Ops.OR dtypes.bool [57, 59]
61 Ops.CAST dtypes.u8 [60] dtypes.u8
62 Ops.STORE dtypes.void [52, 61]
63 Ops.CONST dtypes.weakint [] 3
64 Ops.CAST dtypes.i32 [63] dtypes.i32
65 Ops.ADD dtypes.i32 [8, 64]
66 Ops.INDEX dtypes.u8 [2, 65]
67 Ops.INDEX dtypes.f32 [14, 64]
68 Ops.CMPLT dtypes.bool [11, 67]
69 Ops.INDEX dtypes.f32 [21, 64]
70 Ops.CMPLT dtypes.bool [69, 24]
71 Ops.AND dtypes.bool [68, 70]
72 Ops.INDEX dtypes.f32 [29, 64]
73 Ops.CMPEQ dtypes.bool [72, 32]
74 Ops.OR dtypes.bool [71, 73]
75 Ops.CAST dtypes.u8 [74] dtypes.u8
76 Ops.STORE dtypes.void [66, 75]
77 Ops.AFTER dtypes.void [0, 36, 50, 62, 76]
78 Ops.SINK dtypes.void [77] KernelInfo(name="E_4_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.LOCAL))), optimized=True)
79 Ops.SINK dtypes.void [77] KernelInfo(name="E_4_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.LOCAL))), estimates=Estimates(ops=80, lds=208, mem=208), optimized=True)
80 Ops.LINEAR dtypes.void [1, 2, 12, 19, 27, 3, 4, 5, 6, 7, 8, 13, 14, 20, 21, 28, 29, 0, 9, 10, 11, 15, 16, 17, 18, 22, 23, 24, 25, 26, 30, 31, 32, 33, 34, 35, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 36, 50, 62, 76, 77, 79]
81 Ops.SOURCE dtypes.void [] "typedef long unsigned int size_t;\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_size(unsigned int);\ntypedef float float4 __attribute__((ext_vector_type(4)));\nstatic inline __attribute__((device)) float4 make_float4(float x, float y, float z, float w) { return { x, y, z, w }; }\nextern \"C\" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 4))) E_4_4(unsigned char* data0_16, float* data1_16, float* data2_16, float* data3_16) {\n  int lidx0 = __ockl_get_local_id(0); /* 4 */\n  int alu0 = (lidx0<<2);\n  float4 val0 = (*((float4*)((data1_16+alu0))));\n  float4 val1 = (*((float4*)((data2_16+alu0))));\n  float4 val2 = (*((float4*)((data3_16+alu0))));\n  *(data0_16+alu0) = ((unsigned char)((((({float z = 0.0f; __asm__(\"\" : \"+v\"(z)); z;})<val0.x)&(val1.x<1.0f))|(val2.x==0.5f))));\n  *(data0_16+(alu0+1)) = ((unsigned char)((((({float z = 0.0f; __asm__(\"\" : \"+v\"(z)); z;})<val0.y)&(val1.y<1.0f))|(val2.y==0.5f))));\n  *(data0_16+(alu0+2)) = ((unsigned char)((((({float z = 0.0f; __asm__(\"\" : \"+v\"(z)); z;})<val0.z)&(val1.z<1.0f))|(val2.z==0.5f))));\n  *(data0_16+(alu0+3)) = ((unsigned char)((((({float z = 0.0f; __asm__(\"\" : \"+v\"(z)); z;})<val0.w)&(val1.w<1.0f))|(val2.w==0.5f))));\n}"
82 Ops.PROGRAM dtypes.void [79, 80, 81] ProgramInfo(local_size=(4, 1, 1), params=(%2, %12, %19, %27), globals=(0, 1, 2, 3), outs=(0,), ins=(1, 2, 3), target=Target(device="AMD", renderer="HIP", arch="gfx1100"))
83 Ops.SINK dtypes.void [78, 82]

