# tolk D563 golden=d413e4012650b9f670d2358951d92c63
0 Ops.CONST dtypes.weakint [] 4
1 Ops.PARAM dtypes.i32 [0] ParamArg(slot=0, dtype=dtypes.i32)
2 Ops.CAST dtypes.i32 [0] dtypes.i32
3 Ops.SPECIAL dtypes.i32 [2] "lidx0"
4 Ops.CONST dtypes.weakint [] 0
5 Ops.CAST dtypes.i32 [4] dtypes.i32
6 Ops.CMPNE dtypes.bool [3, 5]
7 Ops.CONST dtypes.weakint [] 1
8 Ops.CAST dtypes.i32 [7] dtypes.i32
9 Ops.WHERE dtypes.i32 [6, 8, 5]
10 Ops.RANGE dtypes.i32 [9] (AxisType.LOOP, 0)
11 Ops.AFTER dtypes.i32 [1, 10]
12 Ops.INDEX dtypes.i32 [11, 3]
13 Ops.STORE dtypes.void [12, 8]
14 Ops.END dtypes.void [13, 10]
15 Ops.SINK dtypes.void [14] KernelInfo(optimized=True)
16 Ops.IF dtypes.void [6]
17 Ops.ENDIF dtypes.void [16]
18 Ops.SINK dtypes.void [17] KernelInfo(estimates=Estimates(ops=4, lds=16, mem=16), optimized=True)
19 Ops.CONST dtypes.weakint [] 8
20 Ops.PARAM dtypes.u8 [19] ParamArg(slot=0, dtype=dtypes.u8, name="args")
21 Ops.BITCAST dtypes.u64 [20] dtypes.u64
22 Ops.INDEX dtypes.u64 [21, 5]
23 Ops.LOAD dtypes.u64 [22]
24 Ops.REFPARAM dtypes.i32 [0, 23] ParamArg(slot=0, dtype=dtypes.i32)
25 Ops.AFTER dtypes.i32 [5, 16]
26 Ops.AFTER dtypes.i32 [24, 25]
27 Ops.INDEX dtypes.i32 [26, 3]
28 Ops.STORE dtypes.void [27, 8]
29 Ops.LINEAR dtypes.void [19, 20, 21, 4, 5, 22, 23, 0, 24, 2, 3, 6, 7, 8, 4, 5, 16, 25, 26, 27, 28, 17, 18]
30 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nkernel void test(device unsigned char* args_8, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  unsigned long val0 = (*(((device unsigned long*)(args_8))+0));\n  int lidx0 = lid.x; /* 4 */\n  if ((lidx0!=0)) {\n    *(((device int*)(val0))+lidx0) = 1;\n  }\n}"
31 Ops.PROGRAM dtypes.void [18, 29, 30] ProgramInfo(local_size=(4, 1, 1), params=(%1,), globals=(0,), outs=(0,), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
32 Ops.SINK dtypes.void [15, 31]

