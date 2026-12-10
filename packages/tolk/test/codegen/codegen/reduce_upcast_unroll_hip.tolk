# tolk D25 D88 D89 golden=ac5f7c0cdda8706b80518b1888af838e
0 Ops.CONST dtypes.weakint [] 4
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.CONST dtypes.weakint [] 0
3 Ops.CAST dtypes.i32 [2] dtypes.i32
4 Ops.CAST dtypes.i32 [0] dtypes.i32
5 Ops.SHRINK dtypes.f32 [1, 3, 4]
6 Ops.CONST dtypes.weakfloat [] 0.0
7 Ops.CAST dtypes.f32 [6] dtypes.f32
8 Ops.CONST dtypes.weakint [] 3
9 Ops.PARAM dtypes.f32 [8] ParamArg(slot=1, dtype=dtypes.f32)
10 Ops.CONST dtypes.weakint [] 2
11 Ops.CAST dtypes.i32 [10] dtypes.i32
12 Ops.SHRINK dtypes.f32 [9, 3, 11]
13 Ops.LOAD dtypes.f32 [12]
14 Ops.INDEX dtypes.f32 [13, 3]
15 Ops.PARAM dtypes.f32 [10] ParamArg(slot=2, dtype=dtypes.f32)
16 Ops.SHRINK dtypes.f32 [15, 3, 11]
17 Ops.LOAD dtypes.f32 [16]
18 Ops.CONST dtypes.weakint [] 1
19 Ops.CAST dtypes.i32 [18] dtypes.i32
20 Ops.INDEX dtypes.f32 [17, 19]
21 Ops.INDEX dtypes.f32 [17, 3]
22 Ops.MUL dtypes.f32 [7, 21]
23 Ops.MULACC dtypes.f32 [14, 20, 22]
24 Ops.CMPLT dtypes.bool [7, 23]
25 Ops.WHERE dtypes.f32 [24, 23, 7]
26 Ops.INDEX dtypes.f32 [13, 19]
27 Ops.MUL dtypes.f32 [14, 21]
28 Ops.MULACC dtypes.f32 [26, 20, 27]
29 Ops.CMPLT dtypes.bool [7, 28]
30 Ops.WHERE dtypes.f32 [29, 28, 7]
31 Ops.INDEX dtypes.f32 [9, 11]
32 Ops.LOAD dtypes.f32 [31]
33 Ops.MUL dtypes.f32 [26, 21]
34 Ops.MULACC dtypes.f32 [32, 20, 33]
35 Ops.CMPLT dtypes.bool [7, 34]
36 Ops.WHERE dtypes.f32 [35, 34, 7]
37 Ops.MUL dtypes.f32 [32, 21]
38 Ops.MULACC dtypes.f32 [7, 20, 37]
39 Ops.CMPLT dtypes.bool [7, 38]
40 Ops.WHERE dtypes.f32 [39, 38, 7]
41 Ops.STACK dtypes.f32 [25, 30, 36, 40]
42 Ops.STORE dtypes.void [5, 41]
43 Ops.SINK dtypes.void [42, 42, 42, 42] KernelInfo(name="r_4_2", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(0, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=1, arg=(0, AxisType.UPCAST))), optimized=True)
44 Ops.SINK dtypes.void [42, 42, 42, 42] KernelInfo(name="r_4_2", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(0, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=1, arg=(0, AxisType.UPCAST))), estimates=Estimates(ops=20, lds=36, mem=36), optimized=True)
45 Ops.LINEAR dtypes.void [0, 1, 8, 9, 10, 15, 11, 31, 32, 2, 3, 12, 13, 16, 17, 14, 18, 19, 26, 21, 20, 6, 7, 27, 33, 37, 22, 23, 24, 28, 29, 34, 35, 38, 39, 25, 30, 36, 40, 41, 4, 5, 42, 44]
46 Ops.SOURCE dtypes.void [] "typedef float float2 __attribute__((ext_vector_type(2)));\nstatic inline __attribute__((device)) float2 make_float2(float x, float y) { return { x, y }; }\ntypedef float float4 __attribute__((ext_vector_type(4)));\nstatic inline __attribute__((device)) float4 make_float4(float x, float y, float z, float w) { return { x, y, z, w }; }\nextern \"C\" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 1))) r_4_2(float* data0_4, float* data1_3, float* data2_2) {\n  float val0 = (*(data1_3+2));\n  float2 val1 = (*((float2*)((data1_3+0))));\n  float2 val2 = (*((float2*)((data2_2+0))));\n  float alu0 = __builtin_fmaf(val1.x,val2.y,(0.0f*val2.x));\n  float alu1 = __builtin_fmaf(val1.y,val2.y,(val1.x*val2.x));\n  float alu2 = __builtin_fmaf(val0,val2.y,(val1.y*val2.x));\n  float alu3 = __builtin_fmaf(0.0f,val2.y,(val0*val2.x));\n  float alu4 = ((({float z = 0.0f; __asm__(\"\" : \"+v\"(z)); z;})<alu0)?alu0:0.0f);\n  float alu5 = ((({float z = 0.0f; __asm__(\"\" : \"+v\"(z)); z;})<alu1)?alu1:0.0f);\n  float alu6 = ((({float z = 0.0f; __asm__(\"\" : \"+v\"(z)); z;})<alu2)?alu2:0.0f);\n  float alu7 = ((({float z = 0.0f; __asm__(\"\" : \"+v\"(z)); z;})<alu3)?alu3:0.0f);\n  *((float4*)((data0_4+0))) = make_float4(alu4,alu5,alu6,alu7);\n}"
47 Ops.PROGRAM dtypes.void [44, 45, 46] ProgramInfo(params=(%1, %9, %15), globals=(0, 1, 2), outs=(0,), ins=(1, 2), target=Target(device="AMD", renderer="HIP", arch="gfx1100"))
48 Ops.SINK dtypes.void [43, 47]

