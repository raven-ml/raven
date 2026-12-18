# tolk D512 golden=2b70f2444f6e61dcafed380c7b091080
0 Ops.CONST dtypes.weakint [] 1
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.CONST dtypes.weakint [] 0
3 Ops.INDEX dtypes.f32 [1, 2]
4 Ops.CONST dtypes.weakint [] 16
5 Ops.PARAM dtypes.f32 [4] ParamArg(slot=1, dtype=dtypes.f32)
6 Ops.CONST dtypes.weakint [] 4
7 Ops.RANGE dtypes.weakint [6] (AxisType.WEAK, 0)
8 Ops.MUL dtypes.weakint [7, 6]
9 Ops.RANGE dtypes.weakint [6] (AxisType.WEAK, 1)
10 Ops.ADD dtypes.weakint [8, 9]
11 Ops.INDEX dtypes.f32 [5, 10]
12 Ops.REDUCE dtypes.f32 [11, 7, 9] (Ops.ADD, 0)
13 Ops.STORE dtypes.void [3, 12]
14 Ops.SINK dtypes.void [13] KernelInfo()
15 Ops.CONST dtypes.weakint [] 256
16 Ops.ALLOC dtypes.i8 [15] ParamArg(slot=170, dtype=dtypes.i8, device="CPU")
17 Ops.SHRINK dtypes.i8 [16, 2, 6]
18 Ops.BITCAST dtypes.f32 [17] dtypes.f32
19 Ops.EXTERN dtypes.f32 [4] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
20 Ops.CALL dtypes.void [14, 18, 19] CallInfo()
21 Ops.PARAM dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32)
22 Ops.INDEX dtypes.f32 [21, 2]
23 Ops.EXP2 dtypes.f32 [22]
24 Ops.STORE dtypes.void [3, 23]
25 Ops.SINK dtypes.void [24] KernelInfo()
26 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
27 Ops.CALL dtypes.void [25, 26, 18] CallInfo()
28 Ops.PARAM dtypes.f32 [0] ParamArg(slot=2, dtype=dtypes.f32)
29 Ops.INDEX dtypes.f32 [28, 2]
30 Ops.ADD dtypes.f32 [22, 29]
31 Ops.STORE dtypes.void [3, 30]
32 Ops.SINK dtypes.void [31] KernelInfo()
33 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=2, dtype=dtypes.f32, device="CPU")
34 Ops.CALL dtypes.void [32, 33, 18, 26] CallInfo()
35 Ops.LINEAR dtypes.void [20, 27, 34]

