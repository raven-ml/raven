# tolk D501 D563 golden=2c2e21942adddee90232e7ac26852518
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
12 Ops.CAST dtypes.i32 [0] dtypes.i32
13 Ops.CMPLT dtypes.bool [11, 12]
14 Ops.CONST dtypes.weakint [] 1
15 Ops.CAST dtypes.i32 [14] dtypes.i32
16 Ops.CONST dtypes.weakint [] 0
17 Ops.CAST dtypes.i32 [16] dtypes.i32
18 Ops.WHERE dtypes.i32 [13, 15, 17]
19 Ops.AFTER dtypes.i32 [18, 4, 10]
20 Ops.RANGE dtypes.i32 [19] (AxisType.LOOP, 1)
21 Ops.AFTER dtypes.f32 [1, 20]
22 Ops.INDEX dtypes.f32 [21, 11]
23 Ops.ADD dtypes.i32 [11, 15]
24 Ops.CAST dtypes.f32 [23] dtypes.f32
25 Ops.CONST dtypes.weakfloat [] 3.5
26 Ops.CAST dtypes.f32 [25] dtypes.f32
27 Ops.MUL dtypes.f32 [24, 26]
28 Ops.CONST dtypes.weakfloat [] 2.0
29 Ops.CAST dtypes.f32 [28] dtypes.f32
30 Ops.ADD dtypes.f32 [27, 29]
31 Ops.STORE dtypes.void [22, 30]
32 Ops.END dtypes.void [31, 20]
33 Ops.SINK dtypes.void [32] KernelInfo(name="E_10_32", applied_opts=(Opt(op=OptOps.PADTO, axis=0, arg=32), Opt(op=OptOps.SPLIT, axis=0, arg=(32, AxisType.LOCAL))), optimized=True)
34 Ops.IF dtypes.void [13]
35 Ops.ENDIF dtypes.void [34]
36 Ops.SINK dtypes.void [35] KernelInfo(name="E_10_32", applied_opts=(Opt(op=OptOps.PADTO, axis=0, arg=32), Opt(op=OptOps.SPLIT, axis=0, arg=(32, AxisType.LOCAL))), estimates=Estimates(ops=1280, lds=1280, mem=1196), optimized=True)
37 Ops.AFTER dtypes.i32 [17, 34]
38 Ops.AFTER dtypes.f32 [1, 37]
39 Ops.INDEX dtypes.f32 [38, 11]
40 Ops.STORE dtypes.void [39, 30]
41 Ops.LINEAR dtypes.void [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 23, 24, 25, 26, 27, 28, 29, 30, 16, 17, 34, 37, 38, 39, 40, 35, 36]
42 Ops.SOURCE dtypes.void [] "typedef long unsigned int size_t;\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_group_id(unsigned int);\nextern \"C\" __attribute__((device, const)) size_t __ockl_get_local_size(unsigned int);\nextern \"C\" __attribute__((global)) void __attribute__((amdgpu_flat_work_group_size(1, 32))) E_10_32(float* data0_299) {\n  int gidx0 = __ockl_get_group_id(0); /* 10 */\n  int lidx0 = __ockl_get_local_id(0); /* 32 */\n  int alu0 = ((gidx0<<5)+lidx0);\n  if ((alu0<299)) {\n    *(data0_299+alu0) = ((((float)((alu0+1)))*3.5f)+2.0f);\n  }\n}"
43 Ops.PROGRAM dtypes.void [36, 41, 42] ProgramInfo(global_size=(10, 1, 1), local_size=(32, 1, 1), params=(%1,), globals=(0,), outs=(0,), target=Target(device="AMD", renderer="HIP", arch="gfx1100"))
44 Ops.SINK dtypes.void [33, 43]

