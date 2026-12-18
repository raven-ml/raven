# tolk D486 golden=17533ba54ff6ee5cb7e7192e07455d7c
0 Ops.STACK dtypes.void []
1 Ops.CONST dtypes.weakint [] 256
2 Ops.PARAM dtypes.f32 [1] ParamArg(slot=0, dtype=dtypes.f32)
3 Ops.CONST dtypes.weakint [] 16
4 Ops.CAST dtypes.i32 [3] dtypes.i32
5 Ops.SPECIAL dtypes.i32 [4] "lidx0"
6 Ops.CONST dtypes.weakint [] 2
7 Ops.CAST dtypes.i32 [6] dtypes.i32
8 Ops.SHL dtypes.i32 [5, 7]
9 Ops.CONST dtypes.weakint [] 4
10 Ops.CAST dtypes.i32 [9] dtypes.i32
11 Ops.SPECIAL dtypes.i32 [10] "lidx1"
12 Ops.CONST dtypes.weakint [] 6
13 Ops.CAST dtypes.i32 [12] dtypes.i32
14 Ops.SHL dtypes.i32 [11, 13]
15 Ops.ADD dtypes.i32 [8, 14]
16 Ops.SHRINK dtypes.f32 [2, 15, 10]
17 Ops.PARAM dtypes.f32 [1] ParamArg(slot=1, dtype=dtypes.f32)
18 Ops.SHRINK dtypes.f32 [17, 15, 10]
19 Ops.LOAD dtypes.f32 [18]
20 Ops.CONST dtypes.weakint [] 0
21 Ops.CAST dtypes.i32 [20] dtypes.i32
22 Ops.INDEX dtypes.f32 [19, 21]
23 Ops.PARAM dtypes.f32 [9] ParamArg(slot=2, dtype=dtypes.f32)
24 Ops.INDEX dtypes.f32 [23, 11]
25 Ops.LOAD dtypes.f32 [24]
26 Ops.MUL dtypes.f32 [22, 25]
27 Ops.CONST dtypes.weakint [] 1
28 Ops.CAST dtypes.i32 [27] dtypes.i32
29 Ops.INDEX dtypes.f32 [19, 28]
30 Ops.MUL dtypes.f32 [29, 25]
31 Ops.INDEX dtypes.f32 [19, 7]
32 Ops.MUL dtypes.f32 [31, 25]
33 Ops.CONST dtypes.weakint [] 3
34 Ops.CAST dtypes.i32 [33] dtypes.i32
35 Ops.INDEX dtypes.f32 [19, 34]
36 Ops.MUL dtypes.f32 [35, 25]
37 Ops.STACK dtypes.f32 [26, 30, 32, 36]
38 Ops.STORE dtypes.void [16, 37]
39 Ops.AFTER dtypes.void [0, 38]
40 Ops.SINK dtypes.void [39] KernelInfo(name="E_16_4_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=1, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.LOCAL))), optimized=True)
41 Ops.CONST dtypes.weakint [] 24
42 Ops.PARAM dtypes.u8 [41] ParamArg(slot=0, dtype=dtypes.u8, name="args")
43 Ops.BITCAST dtypes.u64 [42] dtypes.u64
44 Ops.INDEX dtypes.u64 [43, 21]
45 Ops.LOAD dtypes.u64 [44]
46 Ops.REFPARAM dtypes.f32 [1, 45] ParamArg(slot=0, dtype=dtypes.f32)
47 Ops.SHRINK dtypes.f32 [46, 15, 10]
48 Ops.INDEX dtypes.u64 [43, 28]
49 Ops.LOAD dtypes.u64 [48]
50 Ops.REFPARAM dtypes.f32 [1, 49] ParamArg(slot=1, dtype=dtypes.f32)
51 Ops.SHRINK dtypes.f32 [50, 15, 10]
52 Ops.LOAD dtypes.f32 [51]
53 Ops.INDEX dtypes.f32 [52, 21]
54 Ops.INDEX dtypes.u64 [43, 7]
55 Ops.LOAD dtypes.u64 [54]
56 Ops.REFPARAM dtypes.f32 [9, 55] ParamArg(slot=2, dtype=dtypes.f32)
57 Ops.INDEX dtypes.f32 [56, 11]
58 Ops.LOAD dtypes.f32 [57]
59 Ops.MUL dtypes.f32 [53, 58]
60 Ops.INDEX dtypes.f32 [52, 28]
61 Ops.MUL dtypes.f32 [60, 58]
62 Ops.INDEX dtypes.f32 [52, 7]
63 Ops.MUL dtypes.f32 [62, 58]
64 Ops.INDEX dtypes.f32 [52, 34]
65 Ops.MUL dtypes.f32 [64, 58]
66 Ops.STACK dtypes.f32 [59, 61, 63, 65]
67 Ops.STORE dtypes.void [47, 66]
68 Ops.AFTER dtypes.void [0, 67]
69 Ops.SINK dtypes.void [68] KernelInfo(name="E_16_4_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=1, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=1, arg=(16, AxisType.LOCAL)), Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.LOCAL))), estimates=Estimates(ops=256, lds=2304, mem=2064), optimized=True)
70 Ops.LINEAR dtypes.void [41, 42, 43, 20, 21, 44, 45, 27, 28, 48, 49, 1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 50, 51, 52, 54, 55, 56, 57, 58, 0, 46, 47, 53, 59, 60, 61, 62, 63, 33, 34, 64, 65, 66, 67, 68, 69]
71 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nkernel void E_16_4_4(device unsigned char* args_24, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  unsigned long val0 = (*(((device unsigned long*)(args_24))+0));\n  unsigned long val1 = (*(((device unsigned long*)(args_24))+1));\n  int lidx0 = lid.x; /* 16 */\n  int lidx1 = lid.y; /* 4 */\n  int alu0 = ((lidx0<<2)+(lidx1<<6));\n  float4 val2 = (*((device float4*)((((device float*)(val1))+alu0))));\n  unsigned long val3 = (*(((device unsigned long*)(args_24))+2));\n  float val4 = (*(((device float*)(val3))+lidx1));\n  *((device float4*)((((device float*)(val0))+alu0))) = float4((val2.x*val4),(val2.y*val4),(val2.z*val4),(val2.w*val4));\n}"
72 Ops.PROGRAM dtypes.void [69, 70, 71] ProgramInfo(local_size=(16, 4, 1), params=(%2, %17, %23), globals=(0, 1, 2), outs=(0,), ins=(1, 2), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
73 Ops.SINK dtypes.void [40, 72]

