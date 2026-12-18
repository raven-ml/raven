# tolk D501 golden=2c2e21942adddee90232e7ac26852518
0 Ops.CONST dtypes.weakint [] 299
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.CONST dtypes.weakint [] 10
3 Ops.CAST dtypes.i32 [2] dtypes.i32
4 Ops.SPECIAL dtypes.i32 [3] "gidx0"
5 Ops.CONST dtypes.weakint [] 5
6 Ops.CAST dtypes.i32 [5] dtypes.i32
7 Ops.SHL dtypes.i32 [4, 6]
8 Ops.CONST dtypes.weakint [] 32
9 Ops.CAST dtypes.i32 [8] dtypes.i32
10 Ops.SPECIAL dtypes.i32 [9] "lidx0"
11 Ops.ADD dtypes.i32 [7, 10]
12 Ops.INDEX dtypes.f32 [1, 11]
13 Ops.CONST dtypes.weakint [] 1
14 Ops.CAST dtypes.i32 [13] dtypes.i32
15 Ops.ADD dtypes.i32 [11, 14]
16 Ops.CAST dtypes.f32 [15] dtypes.f32
17 Ops.CONST dtypes.weakfloat [] 3.5
18 Ops.CAST dtypes.f32 [17] dtypes.f32
19 Ops.MUL dtypes.f32 [16, 18]
20 Ops.CONST dtypes.weakfloat [] 2.0
21 Ops.CAST dtypes.f32 [20] dtypes.f32
22 Ops.ADD dtypes.f32 [19, 21]
23 Ops.CAST dtypes.i32 [0] dtypes.i32
24 Ops.CMPLT dtypes.bool [11, 23]
25 Ops.STORE dtypes.void [12, 22, 24]
26 Ops.SINK dtypes.void [25] KernelInfo(name="E_10_32", applied_opts=(Opt(op=OptOps.PADTO, axis=0, arg=32), Opt(op=OptOps.SPLIT, axis=0, arg=(32, AxisType.LOCAL))), optimized=True)
27 Ops.STORE dtypes.void [12, 22]
28 Ops.SINK dtypes.void [27] KernelInfo(name="E_10_32", applied_opts=(Opt(op=OptOps.PADTO, axis=0, arg=32), Opt(op=OptOps.SPLIT, axis=0, arg=(32, AxisType.LOCAL))), estimates=Estimates(ops=1280, lds=1280, mem=1196), optimized=True)
29 Ops.IF dtypes.void [24, 12]
30 Ops.ENDIF dtypes.void [29]
31 Ops.LINEAR dtypes.void [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 29, 27, 30, 28]
32 Ops.SOURCE dtypes.void [] "typedef long unsigned int size_t;\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_size(unsigned int);\nextern \"C\" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 32))) E_10_32(float* data0_299) {\n  int gidx0 = __ockl_get_group_id(0); /* 10 */\n  int lidx0 = __ockl_get_local_id(0); /* 32 */\n  int alu0 = ((gidx0<<5)+lidx0);\n  if ((alu0<299)) {\n    *(data0_299+alu0) = ((((float)((alu0+1)))*3.5f)+2.0f);\n  }\n}"
33 Ops.PROGRAM dtypes.void [28, 31, 32] ProgramInfo(global_size=(10, 1, 1), local_size=(32, 1, 1), params=(%1,), globals=(0,), outs=(0,), target=Target(device="AMD", renderer="HIP", arch="gfx1100"))
34 Ops.SINK dtypes.void [26, 33]

