# tolk D501 D527 golden=c4fa2a7945e530de25d0978cc435de32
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
33 Ops.PARAM dtypes.u8 [3] ParamArg(slot=0, dtype=dtypes.u8, name="args")
34 Ops.BITCAST dtypes.u64 [33] dtypes.u64
35 Ops.CONST dtypes.weakint [] 0
36 Ops.CAST dtypes.i32 [35] dtypes.i32
37 Ops.INDEX dtypes.u64 [34, 36]
38 Ops.LOAD dtypes.u64 [37]
39 Ops.REFPARAM dtypes.f32 [1, 38] ParamArg(slot=0, dtype=dtypes.f32)
40 Ops.SHRINK dtypes.f32 [39, 8, 10]
41 Ops.CONST dtypes.weakint [] 1
42 Ops.CAST dtypes.i32 [41] dtypes.i32
43 Ops.INDEX dtypes.u64 [34, 42]
44 Ops.LOAD dtypes.u64 [43]
45 Ops.REFPARAM dtypes.f32 [12, 44] ParamArg(slot=1, dtype=dtypes.f32)
46 Ops.SHRINK dtypes.f32 [45, 16, 10]
47 Ops.LOAD dtypes.f32 [46, 20, 25]
48 Ops.STORE dtypes.void [40, 47]
49 Ops.AFTER dtypes.void [0, 48]
50 Ops.SINK dtypes.void [49] KernelInfo(name="E_16_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.PADTO, axis=0, arg=16), Opt(op=OptOps.SPLIT, axis=0, arg=(16, AxisType.LOCAL))), estimates=Estimates(ops=64, lds=512, mem=352), optimized=True)
51 Ops.IF dtypes.void [29, 40]
52 Ops.ENDIF dtypes.void [51]
53 Ops.LINEAR dtypes.void [3, 33, 34, 35, 36, 37, 38, 41, 42, 43, 44, 4, 5, 6, 7, 8, 9, 10, 12, 45, 14, 15, 16, 46, 18, 19, 20, 21, 22, 23, 24, 25, 47, 0, 1, 39, 40, 27, 28, 29, 51, 48, 52, 49, 50]
54 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nkernel void E_16_4(device unsigned char* args_16, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  unsigned long val0 = (*(((device unsigned long*)(args_16))+0));\n  unsigned long val1 = (*(((device unsigned long*)(args_16))+1));\n  int lidx0 = lid.x; /* 16 */\n  int alu0 = (lidx0<<2);\n  float4 val2 = (((2<lidx0)&(lidx0<10))?*((device float4*)((((device float*)(val1))+(alu0+-12)))):float4(0.0f,0.0f,0.0f,0.0f));\n  if ((lidx0<15)) {\n    *((device float4*)((((device float*)(val0))+alu0))) = val2;\n  }\n}"
55 Ops.PROGRAM dtypes.void [50, 53, 54] ProgramInfo(local_size=(16, 1, 1), params=(%2, %13), globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
56 Ops.SINK dtypes.void [32, 55]

