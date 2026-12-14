# tolk D501 golden=1365006913598bdd9a456e0cb109db7b
0 Ops.CONST dtypes.weakint [] 255
1 Ops.PARAM dtypes.i32 [0] ParamArg(slot=0, dtype=dtypes.i32)
2 Ops.CONST dtypes.weakint [] 8
3 Ops.CAST dtypes.i32 [2] dtypes.i32
4 Ops.SPECIAL dtypes.i32 [3] "gidx0"
5 Ops.CONST dtypes.weakint [] 5
6 Ops.CAST dtypes.i32 [5] dtypes.i32
7 Ops.SHL dtypes.i32 [4, 6]
8 Ops.CONST dtypes.weakint [] 32
9 Ops.CAST dtypes.i32 [8] dtypes.i32
10 Ops.SPECIAL dtypes.i32 [9] "lidx0"
11 Ops.ADD dtypes.i32 [7, 10]
12 Ops.INDEX dtypes.i32 [1, 11]
13 Ops.CAST dtypes.i32 [0] dtypes.i32
14 Ops.CMPLT dtypes.bool [11, 13]
15 Ops.STORE dtypes.void [12, 11, 14]
16 Ops.SINK dtypes.void [15] KernelInfo(name="E_8_32", applied_opts=(Opt(op=OptOps.PADTO, axis=0, arg=32), Opt(op=OptOps.SPLIT, axis=0, arg=(32, AxisType.LOCAL))), optimized=True)
17 Ops.PARAM dtypes.u8 [2] ParamArg(slot=0, dtype=dtypes.u8, name="args")
18 Ops.BITCAST dtypes.u64 [17] dtypes.u64
19 Ops.CONST dtypes.weakint [] 0
20 Ops.CAST dtypes.i32 [19] dtypes.i32
21 Ops.INDEX dtypes.u64 [18, 20]
22 Ops.LOAD dtypes.u64 [21]
23 Ops.REFPARAM dtypes.i32 [0, 22] ParamArg(slot=0, dtype=dtypes.i32)
24 Ops.INDEX dtypes.i32 [23, 11]
25 Ops.STORE dtypes.void [24, 11]
26 Ops.SINK dtypes.void [25] KernelInfo(name="E_8_32", applied_opts=(Opt(op=OptOps.PADTO, axis=0, arg=32), Opt(op=OptOps.SPLIT, axis=0, arg=(32, AxisType.LOCAL))), estimates=Estimates(ops=256, lds=1024, mem=1020), optimized=True)
27 Ops.IF dtypes.void [14, 24]
28 Ops.ENDIF dtypes.void [27]
29 Ops.LINEAR dtypes.void [2, 17, 19, 20, 18, 21, 22, 3, 4, 8, 9, 10, 0, 23, 5, 6, 7, 11, 24, 13, 14, 27, 25, 28, 26]
30 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nkernel void E_8_32(device unsigned char* args_8, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  unsigned long val0 = (*(((device unsigned long*)(args_8))+0));\n  int gidx0 = gid.x; /* 8 */\n  int lidx0 = lid.x; /* 32 */\n  int alu0 = ((gidx0<<5)+lidx0);\n  if ((alu0<255)) {\n    *(((device int*)(val0))+alu0) = alu0;\n  }\n}"
31 Ops.PROGRAM dtypes.void [26, 29, 30] ProgramInfo(global_size=(8, 1, 1), local_size=(32, 1, 1), params=(%1,), globals=(0,), outs=(0,), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
32 Ops.SINK dtypes.void [16, 31]

