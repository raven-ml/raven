# tolk D88 golden=a39eef08a4889320a11021b3831f4527
0 Ops.STACK dtypes.void []
1 Ops.CONST dtypes.weakint [] 16
2 Ops.PARAM dtypes.bool [1] ParamArg(slot=0, dtype=dtypes.bool)
3 Ops.CONST dtypes.weakint [] 4
4 Ops.CAST dtypes.i32 [3] dtypes.i32
5 Ops.SPECIAL dtypes.i32 [4] "lidx0"
6 Ops.CONST dtypes.weakint [] 2
7 Ops.CAST dtypes.i32 [6] dtypes.i32
8 Ops.SHL dtypes.i32 [5, 7]
9 Ops.INDEX dtypes.bool [2, 8]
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
35 Ops.STORE dtypes.void [9, 34]
36 Ops.CONST dtypes.weakint [] 1
37 Ops.CAST dtypes.i32 [36] dtypes.i32
38 Ops.ADD dtypes.i32 [8, 37]
39 Ops.INDEX dtypes.bool [2, 38]
40 Ops.INDEX dtypes.f32 [14, 37]
41 Ops.CMPLT dtypes.bool [11, 40]
42 Ops.INDEX dtypes.f32 [21, 37]
43 Ops.CMPLT dtypes.bool [42, 24]
44 Ops.AND dtypes.bool [41, 43]
45 Ops.INDEX dtypes.f32 [29, 37]
46 Ops.CMPEQ dtypes.bool [45, 32]
47 Ops.OR dtypes.bool [44, 46]
48 Ops.STORE dtypes.void [39, 47]
49 Ops.ADD dtypes.i32 [8, 7]
50 Ops.INDEX dtypes.bool [2, 49]
51 Ops.INDEX dtypes.f32 [14, 7]
52 Ops.CMPLT dtypes.bool [11, 51]
53 Ops.INDEX dtypes.f32 [21, 7]
54 Ops.CMPLT dtypes.bool [53, 24]
55 Ops.AND dtypes.bool [52, 54]
56 Ops.INDEX dtypes.f32 [29, 7]
57 Ops.CMPEQ dtypes.bool [56, 32]
58 Ops.OR dtypes.bool [55, 57]
59 Ops.STORE dtypes.void [50, 58]
60 Ops.CONST dtypes.weakint [] 3
61 Ops.CAST dtypes.i32 [60] dtypes.i32
62 Ops.ADD dtypes.i32 [8, 61]
63 Ops.INDEX dtypes.bool [2, 62]
64 Ops.INDEX dtypes.f32 [14, 61]
65 Ops.CMPLT dtypes.bool [11, 64]
66 Ops.INDEX dtypes.f32 [21, 61]
67 Ops.CMPLT dtypes.bool [66, 24]
68 Ops.AND dtypes.bool [65, 67]
69 Ops.INDEX dtypes.f32 [29, 61]
70 Ops.CMPEQ dtypes.bool [69, 32]
71 Ops.OR dtypes.bool [68, 70]
72 Ops.STORE dtypes.void [63, 71]
73 Ops.AFTER dtypes.void [0, 35, 48, 59, 72]
74 Ops.SINK dtypes.void [73] KernelInfo(name="E_4_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.LOCAL))), optimized=True)
75 Ops.SINK dtypes.void [73] KernelInfo(name="E_4_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.LOCAL))), estimates=Estimates(ops=80, lds=208, mem=208), optimized=True)
76 Ops.LINEAR dtypes.void [1, 2, 12, 19, 27, 3, 4, 5, 6, 7, 8, 13, 14, 20, 21, 28, 29, 0, 36, 37, 38, 39, 49, 50, 60, 61, 62, 63, 9, 15, 16, 17, 40, 51, 64, 22, 42, 53, 66, 30, 45, 56, 69, 10, 11, 31, 32, 23, 24, 25, 43, 54, 67, 18, 41, 52, 65, 33, 46, 57, 70, 26, 34, 44, 47, 55, 58, 68, 71, 48, 59, 72, 35, 73, 75]
77 Ops.SOURCE dtypes.void [] "typedef long unsigned int size_t;\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_size(unsigned int);\ntypedef float float4 __attribute__((ext_vector_type(4)));\nstatic inline __attribute__((device)) float4 make_float4(float x, float y, float z, float w) { return { x, y, z, w }; }\nextern \"C\" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 4))) E_4_4(bool* data0_16, float* data1_16, float* data2_16, float* data3_16) {\n  int lidx0 = __ockl_get_local_id(0); /* 4 */\n  int alu0 = (lidx0<<2);\n  float4 val0 = (*((float4*)((data1_16+alu0))));\n  float4 val1 = (*((float4*)((data2_16+alu0))));\n  float4 val2 = (*((float4*)((data3_16+alu0))));\n  *(data0_16+(alu0+1)) = (((({float z = 0.0f; __asm__(\"\" : \"+v\"(z)); z;})<val0.y)&(val1.y<1.0f))|(val2.y==0.5f));\n  *(data0_16+(alu0+2)) = (((({float z = 0.0f; __asm__(\"\" : \"+v\"(z)); z;})<val0.z)&(val1.z<1.0f))|(val2.z==0.5f));\n  *(data0_16+(alu0+3)) = (((({float z = 0.0f; __asm__(\"\" : \"+v\"(z)); z;})<val0.w)&(val1.w<1.0f))|(val2.w==0.5f));\n  *(data0_16+alu0) = (((({float z = 0.0f; __asm__(\"\" : \"+v\"(z)); z;})<val0.x)&(val1.x<1.0f))|(val2.x==0.5f));\n}"
78 Ops.PROGRAM dtypes.void [75, 76, 77] ProgramInfo(local_size=(4, 1, 1), params=(%2, %12, %19, %27), globals=(0, 1, 2, 3), outs=(0,), ins=(1, 2, 3), target=Target(device="AMD", renderer="HIP", arch="gfx1100"))
79 Ops.SINK dtypes.void [74, 78]

