# tolk D563 golden=c0df46d3e230b751c4ef7f04c88395f2
0 Ops.CONST dtypes.weakint [] 16
1 Ops.PARAM dtypes.i32 [0] ParamArg(slot=0, dtype=dtypes.i32)
2 Ops.CAST dtypes.i32 [0] dtypes.i32
3 Ops.RANGE dtypes.i32 [2] (AxisType.LOOP, 0)
4 Ops.CONST dtypes.weakint [] 8
5 Ops.CAST dtypes.i32 [4] dtypes.i32
6 Ops.CMPLT dtypes.bool [3, 5]
7 Ops.CONST dtypes.weakint [] 1
8 Ops.CAST dtypes.i32 [7] dtypes.i32
9 Ops.CONST dtypes.weakint [] 0
10 Ops.CAST dtypes.i32 [9] dtypes.i32
11 Ops.WHERE dtypes.i32 [6, 8, 10]
12 Ops.AFTER dtypes.i32 [11, 3]
13 Ops.AFTER dtypes.i32 [12, 3]
14 Ops.RANGE dtypes.i32 [13] (AxisType.LOOP, 1)
15 Ops.AFTER dtypes.i32 [1, 14]
16 Ops.INDEX dtypes.i32 [15, 3]
17 Ops.STORE dtypes.void [16, 3]
18 Ops.END dtypes.void [17, 14]
19 Ops.END dtypes.void [18, 3]
20 Ops.SINK dtypes.void [19] KernelInfo(optimized=True)
21 Ops.IF dtypes.void [6]
22 Ops.ENDIF dtypes.void [21]
23 Ops.END dtypes.void [22, 3]
24 Ops.SINK dtypes.void [23] KernelInfo(estimates=Estimates(ops=16, lds=64, mem=64), optimized=True)
25 Ops.PARAM dtypes.u8 [4] ParamArg(slot=0, dtype=dtypes.u8, name="args")
26 Ops.BITCAST dtypes.u64 [25] dtypes.u64
27 Ops.INDEX dtypes.u64 [26, 10]
28 Ops.LOAD dtypes.u64 [27]
29 Ops.REFPARAM dtypes.i32 [0, 28] ParamArg(slot=0, dtype=dtypes.i32)
30 Ops.AFTER dtypes.i32 [10, 21]
31 Ops.AFTER dtypes.i32 [29, 30]
32 Ops.INDEX dtypes.i32 [31, 3]
33 Ops.STORE dtypes.void [32, 3]
34 Ops.LINEAR dtypes.void [4, 25, 26, 9, 10, 27, 28, 0, 29, 2, 5, 3, 6, 9, 10, 21, 30, 31, 32, 33, 22, 23, 24]
35 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nkernel void test(device unsigned char* args_8, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  unsigned long val0 = (*(((device unsigned long*)(args_8))+0));\n  for (int Lidx0 = 0; Lidx0 < 16; Lidx0++) {\n    if ((Lidx0<8)) {\n      *(((device int*)(val0))+Lidx0) = Lidx0;\n    }\n  }\n}"
36 Ops.PROGRAM dtypes.void [24, 34, 35] ProgramInfo(params=(%1,), globals=(0,), outs=(0,), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
37 Ops.SINK dtypes.void [20, 36]

