# tolk D501 D527 D563 golden=c4fa2a7945e530de25d0978cc435de32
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
46 Ops.PARAM dtypes.u8 [3] ParamArg(slot=0, dtype=dtypes.u8, name="args")
47 Ops.BITCAST dtypes.u64 [46] dtypes.u64
48 Ops.INDEX dtypes.u64 [47, 20]
49 Ops.LOAD dtypes.u64 [48]
50 Ops.INDEX dtypes.u64 [47, 18]
51 Ops.LOAD dtypes.u64 [50]
52 Ops.REFPARAM dtypes.f32 [1, 49] ParamArg(slot=0, dtype=dtypes.f32)
53 Ops.SHRINK dtypes.f32 [52, 8, 10]
54 Ops.REFPARAM dtypes.f32 [12, 51] ParamArg(slot=1, dtype=dtypes.f32)
55 Ops.AFTER dtypes.i32 [20, 42]
56 Ops.AFTER dtypes.f32 [54, 55]
57 Ops.SHRINK dtypes.f32 [56, 27, 10]
58 Ops.LOAD dtypes.f32 [57, 31, 36]
59 Ops.STORE dtypes.void [53, 58]
60 Ops.LINEAR dtypes.void [3, 46, 47, 19, 20, 48, 49, 17, 18, 50, 51, 1, 52, 4, 5, 6, 7, 8, 9, 10, 53, 12, 54, 14, 15, 16, 25, 26, 27, 29, 30, 31, 32, 33, 34, 35, 36, 19, 20, 42, 55, 56, 57, 58, 59, 43, 0, 44, 45]
61 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nkernel void E_16_4(device unsigned char* args_16, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  unsigned long val0 = (*(((device unsigned long*)(args_16))+0));\n  unsigned long val1 = (*(((device unsigned long*)(args_16))+1));\n  int lidx0 = lid.x; /* 16 */\n  int alu0 = (lidx0<<2);\n  if ((lidx0<15)) {\n    float4 val2 = (((2<lidx0)&(lidx0<10))?*((device float4*)((((device float*)(val1))+(alu0+-12)))):float4(0.0f,0.0f,0.0f,0.0f));\n    *((device float4*)((((device float*)(val0))+alu0))) = val2;\n  }\n}"
62 Ops.PROGRAM dtypes.void [45, 60, 61] ProgramInfo(local_size=(16, 1, 1), params=(%2, %13), globals=(0, 1), outs=(0,), ins=(1,), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
63 Ops.SINK dtypes.void [41, 62]

