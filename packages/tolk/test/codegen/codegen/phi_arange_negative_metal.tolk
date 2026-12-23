# tolk D501 D563 golden=d8af3eb9d8b2b980caff26e2eb1afcf3
0 Ops.STACK dtypes.void []
1 Ops.CONST dtypes.weakint [] 20
2 Ops.PARAM dtypes.i32 [1] ParamArg(slot=0, dtype=dtypes.i32)
3 Ops.CONST dtypes.weakint [] 2
4 Ops.CAST dtypes.i32 [3] dtypes.i32
5 Ops.SPECIAL dtypes.i32 [4] "gidx0"
6 Ops.CONST dtypes.weakint [] 3
7 Ops.CAST dtypes.i32 [6] dtypes.i32
8 Ops.MUL dtypes.i32 [5, 7]
9 Ops.SPECIAL dtypes.i32 [7] "lidx0"
10 Ops.ADD dtypes.i32 [8, 9]
11 Ops.CONST dtypes.weakint [] 5
12 Ops.CAST dtypes.i32 [11] dtypes.i32
13 Ops.CMPLT dtypes.bool [10, 12]
14 Ops.CONST dtypes.weakint [] 1
15 Ops.CAST dtypes.i32 [14] dtypes.i32
16 Ops.CONST dtypes.weakint [] 0
17 Ops.CAST dtypes.i32 [16] dtypes.i32
18 Ops.WHERE dtypes.i32 [13, 15, 17]
19 Ops.AFTER dtypes.i32 [18, 5, 9]
20 Ops.RANGE dtypes.i32 [19] (AxisType.LOOP, 1)
21 Ops.AFTER dtypes.i32 [2, 20]
22 Ops.CONST dtypes.weakint [] 12
23 Ops.CAST dtypes.i32 [22] dtypes.i32
24 Ops.MUL dtypes.i32 [5, 23]
25 Ops.SHL dtypes.i32 [9, 4]
26 Ops.ADD dtypes.i32 [24, 25]
27 Ops.CONST dtypes.weakint [] 4
28 Ops.CAST dtypes.i32 [27] dtypes.i32
29 Ops.SHRINK dtypes.i32 [21, 26, 28]
30 Ops.CONST dtypes.weakint [] -5
31 Ops.CAST dtypes.i32 [30] dtypes.i32
32 Ops.MUL dtypes.i32 [26, 31]
33 Ops.CONST dtypes.weakint [] -1
34 Ops.CAST dtypes.i32 [33] dtypes.i32
35 Ops.ADD dtypes.i32 [32, 34]
36 Ops.CONST dtypes.weakint [] -6
37 Ops.CAST dtypes.i32 [36] dtypes.i32
38 Ops.ADD dtypes.i32 [32, 37]
39 Ops.CONST dtypes.weakint [] -11
40 Ops.CAST dtypes.i32 [39] dtypes.i32
41 Ops.ADD dtypes.i32 [32, 40]
42 Ops.CONST dtypes.weakint [] -16
43 Ops.CAST dtypes.i32 [42] dtypes.i32
44 Ops.ADD dtypes.i32 [32, 43]
45 Ops.STACK dtypes.i32 [35, 38, 41, 44]
46 Ops.STORE dtypes.void [29, 45]
47 Ops.END dtypes.void [46, 20]
48 Ops.AFTER dtypes.void [0, 47]
49 Ops.SINK dtypes.void [48] KernelInfo(name="E_2_3_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.PADTO, axis=0, arg=3), Opt(op=OptOps.SPLIT, axis=0, arg=(3, AxisType.LOCAL))), optimized=True)
50 Ops.CONST dtypes.weakint [] 8
51 Ops.PARAM dtypes.u8 [50] ParamArg(slot=0, dtype=dtypes.u8, name="args")
52 Ops.BITCAST dtypes.u64 [51] dtypes.u64
53 Ops.INDEX dtypes.u64 [52, 17]
54 Ops.LOAD dtypes.u64 [53]
55 Ops.REFPARAM dtypes.i32 [1, 54] ParamArg(slot=0, dtype=dtypes.i32)
56 Ops.AFTER dtypes.i32 [55, 20]
57 Ops.SHRINK dtypes.i32 [56, 26, 28]
58 Ops.STORE dtypes.void [57, 45]
59 Ops.END dtypes.void [58, 20]
60 Ops.AFTER dtypes.void [0, 59]
61 Ops.SINK dtypes.void [60] KernelInfo(name="E_2_3_4", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.PADTO, axis=0, arg=3), Opt(op=OptOps.SPLIT, axis=0, arg=(3, AxisType.LOCAL))), estimates=Estimates(ops=50, lds=96, mem=80), optimized=True)
62 Ops.LINEAR dtypes.void [50, 51, 52, 16, 17, 53, 54, 1, 55, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 18, 19, 22, 23, 24, 25, 26, 27, 28, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 20, 56, 57, 58, 59, 0, 60, 61]
63 Ops.SOURCE dtypes.void [] "#include <metal_stdlib>\nusing namespace metal;\nkernel void E_2_3_4(device unsigned char* args_8, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n  unsigned long val0 = (*(((device unsigned long*)(args_8))+0));\n  int gidx0 = gid.x; /* 2 */\n  int lidx0 = lid.x; /* 3 */\n  int alu0 = ((((gidx0*3)+lidx0)<5)?1:0);\n  int alu1 = ((gidx0*12)+(lidx0<<2));\n  int alu2 = (alu1*-5);\n  for (int Lidx1 = 0; Lidx1 < alu0; Lidx1++) {\n    *((device int4*)((((device int*)(val0))+alu1))) = int4((alu2+-1),(alu2+-6),(alu2+-11),(alu2+-16));\n  }\n}"
64 Ops.PROGRAM dtypes.void [61, 62, 63] ProgramInfo(global_size=(2, 1, 1), local_size=(3, 1, 1), params=(%2,), globals=(0,), outs=(0,), target=Target(device="METAL", renderer="METAL", arch="Apple9"))
65 Ops.SINK dtypes.void [49, 64]

