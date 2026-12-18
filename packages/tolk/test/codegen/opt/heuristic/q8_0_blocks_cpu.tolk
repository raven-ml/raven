# tolk D141 D188 golden=94816b5fb97e3cfe8f35f394983be008
0 Ops.CONST dtypes.weakint [] 64
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.CONST dtypes.weakint [] 8
3 Ops.RANGE dtypes.weakint [2] (AxisType.WEAK, 1)
4 Ops.CONST dtypes.weakint [] 2
5 Ops.MUL dtypes.weakint [3, 4]
6 Ops.RANGE dtypes.weakint [4] (AxisType.UPCAST, 3)
7 Ops.ADD dtypes.weakint [5, 6]
8 Ops.CONST dtypes.weakint [] 4
9 Ops.MUL dtypes.weakint [7, 8]
10 Ops.RANGE dtypes.weakint [8] (AxisType.UPCAST, 2)
11 Ops.ADD dtypes.weakint [9, 10]
12 Ops.INDEX dtypes.f32 [1, 11]
13 Ops.CONST dtypes.weakint [] 256
14 Ops.PARAM dtypes.f32 [13] ParamArg(slot=1, dtype=dtypes.f32)
15 Ops.RANGE dtypes.weakint [2] (AxisType.WEAK, 0, 0)
16 Ops.CONST dtypes.weakint [] 32
17 Ops.MUL dtypes.weakint [15, 16]
18 Ops.RANGE dtypes.weakint [16] (AxisType.WEAK, 0, 1)
19 Ops.ADD dtypes.weakint [17, 18]
20 Ops.INDEX dtypes.f32 [14, 19]
21 Ops.CONST dtypes.weakint [] 17408
22 Ops.PARAM dtypes.u8 [21] ParamArg(slot=2, dtype=dtypes.u8)
23 Ops.CONST dtypes.weakint [] 34
24 Ops.MUL dtypes.weakint [15, 23]
25 Ops.ADD dtypes.weakint [24, 18]
26 Ops.CONST dtypes.weakint [] 272
27 Ops.MUL dtypes.weakint [11, 26]
28 Ops.ADD dtypes.weakint [25, 27]
29 Ops.ADD dtypes.weakint [28, 4]
30 Ops.INDEX dtypes.u8 [22, 29]
31 Ops.BITCAST dtypes.i8 [30] dtypes.i8
32 Ops.CAST dtypes.f32 [31] dtypes.f32
33 Ops.ADD dtypes.weakint [24, 27]
34 Ops.INDEX dtypes.u8 [22, 33]
35 Ops.CAST dtypes.u16 [34] dtypes.u16
36 Ops.CONST dtypes.weakint [] 1
37 Ops.ADD dtypes.weakint [33, 36]
38 Ops.INDEX dtypes.u8 [22, 37]
39 Ops.CAST dtypes.u16 [38] dtypes.u16
40 Ops.MUL dtypes.u16 [39, 13]
41 Ops.OR dtypes.u16 [35, 40]
42 Ops.BITCAST dtypes.f16 [41] dtypes.f16
43 Ops.CAST dtypes.f32 [42] dtypes.f32
44 Ops.MUL dtypes.f32 [32, 43]
45 Ops.MUL dtypes.f32 [20, 44]
46 Ops.REDUCE dtypes.f32 [45, 15, 18] (Ops.ADD, 0)
47 Ops.STORE dtypes.void [12, 46]
48 Ops.END dtypes.void [47, 3, 6, 10]
49 Ops.SINK dtypes.void [48] KernelInfo(name="r_8_4_2_8_32", applied_opts=(Opt(op=OptOps.SPLIT, axis=0, arg=(4, AxisType.UPCAST)), Opt(op=OptOps.SPLIT, axis=0, arg=(2, AxisType.UPCAST))), optimized=True)

