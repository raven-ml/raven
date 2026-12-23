# tolk D501 D527 D563 golden=ce81c607321d21ec11ad5acf195c4dea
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
14 Ops.CONST dtypes.weakint [] 15
15 Ops.CAST dtypes.i32 [14] dtypes.i32
16 Ops.CMPLT dtypes.bool [5, 15]
17 Ops.CONST dtypes.weakint [] 1
18 Ops.CAST dtypes.i32 [17] dtypes.i32
19 Ops.CONST dtypes.weakint [] 0
20 Ops.CAST dtypes.i32 [19] dtypes.i32
21 Ops.WHERE dtypes.i32 [16, 18, 20]
22 Ops.AFTER dtypes.i32 [21, 5]
23 Ops.RANGE dtypes.i32 [22] (AxisType.LOOP, 1)
24 Ops.AFTER dtypes.f32 [13, 23]
25 Ops.CONST dtypes.weakint [] -12
26 Ops.CAST dtypes.i32 [25] dtypes.i32
27 Ops.ADD dtypes.i32 [8, 26]
28 Ops.SHRINK dtypes.f32 [24, 27, 10]
29 Ops.CONST dtypes.weakfloat [] 0.0
30 Ops.CAST dtypes.f32 [29] dtypes.f32
31 Ops.STACK dtypes.f32 [30, 30, 30, 30]
32 Ops.CMPLT dtypes.bool [7, 5]
33 Ops.CONST dtypes.weakint [] 10
34 Ops.CAST dtypes.i32 [33] dtypes.i32
35 Ops.CMPLT dtypes.bool [5, 34]
36 Ops.AND dtypes.bool [32, 35]
37 Ops.LOAD dtypes.f32 [28, 31, 36]
38 Ops.STORE dtypes.void [11, 37]
39 Ops.END dtypes.void [38, 23]
40 Ops.AFTER dtypes.void [0, 39]
41 Ops.SINK dtypes.void [40] KernelInfo(name="E_16_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.PADTO, axis=0, arg=16), Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.LOCAL))), optimized=True)
42 Ops.IF dtypes.void [16]
43 Ops.ENDIF dtypes.void [42]
44 Ops.AFTER dtypes.void [0, 43]
45 Ops.SINK dtypes.void [44] KernelInfo(name="E_16_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.PADTO, axis=0, arg=16), Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.LOCAL))), estimates=Estimates(ops=64, lds=512, mem=352), optimized=True)
46 Ops.AFTER dtypes.i32 [20, 42]
47 Ops.AFTER dtypes.f32 [13, 46]
48 Ops.SHRINK dtypes.f32 [47, 27, 10]
49 Ops.LOAD dtypes.f32 [48, 31, 36]
50 Ops.STORE dtypes.void [11, 49]
51 Ops.LINEAR dtypes.void [1, 2, 12, 13, 3, 4, 5, 6, 7, 8, 9, 10, 11, 14, 15, 16, 19, 20, 25, 26, 27, 29, 30, 31, 32, 33, 34, 35, 36, 19, 20, 42, 46, 47, 48, 49, 50, 43, 0, 44, 45]
52 Ops.SOURCE dtypes.void [] "typedef long unsigned int size_t;\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_size(unsigned int);\ntypedef float float4 __attribute__((ext_vector_type(4)));\nstatic inline __attribute__((device)) float4 make_float4(float x, float y, float z, float w) { return { x, y, z, w }; }\nextern \"C\" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 16))) E_16_4(float* data0_60, float* data1_28) {\n  int lidx0 = __ockl_get_local_id(0); /* 16 */\n  int alu0 = (lidx0<<2);\n  if ((lidx0<15)) {\n    float4 val0 = (((2<lidx0)&(lidx0<10))?*((float4*)((data1_28+(alu0+-12)))):make_float4(0.0f,0.0f,0.0f,0.0f));\n    *((float4*)((data0_60+alu0))) = val0;\n  }\n}"
53 Ops.PROGRAM dtypes.void [45, 51, 52] ProgramInfo(local_size=(16, 1, 1), params=(%2, %13), globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="AMD", renderer="HIP", arch="gfx1100"))
54 Ops.SINK dtypes.void [41, 53]

