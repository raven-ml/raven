# tolk D501 D563 golden=bb60ce105e980e125dc7e24ba26d4844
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
37 Ops.CONST dtypes.weakint [] 8
38 Ops.PARAM dtypes.u8 [37] ParamArg(slot=0, dtype=dtypes.u8, name="args")
39 Ops.BITCAST dtypes.u64 [38] dtypes.u64
40 Ops.INDEX dtypes.u64 [39, 17]
41 Ops.LOAD dtypes.u64 [40]
42 Ops.REFPARAM dtypes.f32 [0, 41] ParamArg(slot=0, dtype=dtypes.f32)
43 Ops.AFTER dtypes.i32 [17, 34]
44 Ops.AFTER dtypes.f32 [42, 43]
45 Ops.INDEX dtypes.f32 [44, 11]
46 Ops.STORE dtypes.void [45, 30]
47 Ops.LINEAR dtypes.void [37, 38, 39, 16, 17, 40, 41, 0, 42, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 23, 24, 25, 26, 27, 28, 29, 30, 16, 17, 34, 43, 44, 45, 46, 35, 36]
48 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nkernel void E_10_32(device unsigned char* args_8, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  unsigned long val0 = (*(((device unsigned long*)(args_8))+0));\n  int gidx0 = gid.x; /* 10 */\n  int lidx0 = lid.x; /* 32 */\n  int alu0 = ((gidx0<<5)+lidx0);\n  if ((alu0<299)) {\n    *(((device float*)(val0))+alu0) = ((((float)((alu0+1)))*3.5f)+2.0f);\n  }\n}"
49 Ops.PROGRAM dtypes.void [36, 47, 48] ProgramInfo(global_size=(10, 1, 1), local_size=(32, 1, 1), params=(%1,), globals=(0,), outs=(0,), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
50 Ops.SINK dtypes.void [33, 49]

