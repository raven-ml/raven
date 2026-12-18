# tolk D501 D527 golden=ce81c607321d21ec11ad5acf195c4dea
0 Ops.STACK dtypes.void []
1 Ops.CONST dtypes.weakint [] 60
2 Ops.PARAM dtypes.f32 [1] ParamArg(slot=0, dtype=dtypes.f32)
3 Ops.CONST dtypes.weakint [] 16
4 Ops.CAST dtypes.i32 [3] dtypes.i32
5 Ops.SPECIAL dtypes.i32 [4] "lidx0"
6 Ops.CONST dtypes.weakint [] 2
7 Ops.CAST dtypes.i32 [6] dtypes.i32
8 Ops.SHL dtypes.i32 [5, 7]
9 Ops.CONST dtypes.weakint [] 4
10 Ops.CAST dtypes.i32 [9] dtypes.i32
11 Ops.SHRINK dtypes.f32 [2, 8, 10]
12 Ops.CONST dtypes.weakint [] 28
13 Ops.PARAM dtypes.f32 [12] ParamArg(slot=1, dtype=dtypes.f32)
14 Ops.CONST dtypes.weakint [] -12
15 Ops.CAST dtypes.i32 [14] dtypes.i32
16 Ops.ADD dtypes.i32 [8, 15]
17 Ops.SHRINK dtypes.f32 [13, 16, 10]
18 Ops.CONST dtypes.weakfloat [] 0.0
19 Ops.CAST dtypes.f32 [18] dtypes.f32
20 Ops.STACK dtypes.f32 [19, 19, 19, 19]
21 Ops.CMPLT dtypes.bool [7, 5]
22 Ops.CONST dtypes.weakint [] 10
23 Ops.CAST dtypes.i32 [22] dtypes.i32
24 Ops.CMPLT dtypes.bool [5, 23]
25 Ops.AND dtypes.bool [21, 24]
26 Ops.LOAD dtypes.f32 [17, 20, 25]
27 Ops.CONST dtypes.weakint [] 15
28 Ops.CAST dtypes.i32 [27] dtypes.i32
29 Ops.CMPLT dtypes.bool [5, 28]
30 Ops.STORE dtypes.void [11, 26, 29]
31 Ops.AFTER dtypes.void [0, 30]
32 Ops.SINK dtypes.void [31] KernelInfo(name="E_16_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.PADTO, axis=0, arg=16), Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.LOCAL))), optimized=True)
33 Ops.STORE dtypes.void [11, 26]
34 Ops.AFTER dtypes.void [0, 33]
35 Ops.SINK dtypes.void [34] KernelInfo(name="E_16_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.PADTO, axis=0, arg=16), Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.LOCAL))), estimates=Estimates(ops=64, lds=512, mem=352), optimized=True)
36 Ops.IF dtypes.void [29, 11]
37 Ops.ENDIF dtypes.void [36]
38 Ops.LINEAR dtypes.void [1, 2, 12, 13, 3, 4, 5, 6, 7, 8, 9, 10, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 0, 11, 27, 28, 29, 36, 33, 37, 34, 35]
39 Ops.SOURCE dtypes.void [] "typedef long unsigned int size_t;\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_size(unsigned int);\ntypedef float float4 __attribute__((ext_vector_type(4)));\nstatic inline __attribute__((device)) float4 make_float4(float x, float y, float z, float w) { return { x, y, z, w }; }\nextern \"C\" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 16))) E_16_4(float* data0_60, float* data1_28) {\n  int lidx0 = __ockl_get_local_id(0); /* 16 */\n  int alu0 = (lidx0<<2);\n  float4 val0 = (((2<lidx0)&(lidx0<10))?*((float4*)((data1_28+(alu0+-12)))):make_float4(0.0f,0.0f,0.0f,0.0f));\n  if ((lidx0<15)) {\n    *((float4*)((data0_60+alu0))) = val0;\n  }\n}"
40 Ops.PROGRAM dtypes.void [35, 38, 39] ProgramInfo(local_size=(16, 1, 1), params=(%2, %13), globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="AMD", renderer="HIP", arch="gfx1100"))
41 Ops.SINK dtypes.void [32, 40]

