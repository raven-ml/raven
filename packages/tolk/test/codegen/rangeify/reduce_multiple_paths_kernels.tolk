# tolk D512 golden=4fdae575c7fa4192466b917405a8a651
0 Ops.CONST dtypes.weakint [] 1
1 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
2 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
3 Ops.CONST dtypes.weakint [] 0
4 Ops.INDEX dtypes.f32 [2, 3]
5 Ops.PARAM dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32)
6 Ops.INDEX dtypes.f32 [5, 3]
7 Ops.EXP2 dtypes.f32 [6]
8 Ops.STORE dtypes.void [4, 7]
9 Ops.SINK dtypes.void [8] KernelInfo()
10 Ops.ALLOC dtypes.f32 [0] ParamArg(slot=148, dtype=dtypes.f32, device="CPU")
11 Ops.CONST dtypes.weakint [] 16
12 Ops.PARAM dtypes.f32 [11] ParamArg(slot=1, dtype=dtypes.f32)
13 Ops.CONST dtypes.weakint [] 4
14 Ops.RANGE dtypes.weakint [13] (AxisType.WEAK, 0)
15 Ops.MUL dtypes.weakint [14, 13]
16 Ops.RANGE dtypes.weakint [13] (AxisType.WEAK, 1)
17 Ops.ADD dtypes.weakint [15, 16]
18 Ops.INDEX dtypes.f32 [12, 17]
19 Ops.REDUCE dtypes.f32 [18, 14, 16] (Ops.ADD, 0)
20 Ops.STORE dtypes.void [4, 19]
21 Ops.SINK dtypes.void [20] KernelInfo()
22 Ops.EXTERN dtypes.f32 [11] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
23 Ops.CALL dtypes.void [21, 10, 22] CallInfo()
24 Ops.AFTER dtypes.f32 [10, 23]
25 Ops.CALL dtypes.void [9, 1, 24] CallInfo()
26 Ops.AFTER dtypes.f32 [1, 25]
27 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=2, dtype=dtypes.f32, device="CPU")
28 Ops.PARAM dtypes.f32 [0] ParamArg(slot=2, dtype=dtypes.f32)
29 Ops.INDEX dtypes.f32 [28, 3]
30 Ops.ADD dtypes.f32 [6, 29]
31 Ops.STORE dtypes.void [4, 30]
32 Ops.SINK dtypes.void [31] KernelInfo()
33 Ops.CALL dtypes.void [32, 27, 24, 26] CallInfo()
34 Ops.AFTER dtypes.f32 [27, 33]
35 Ops.SINK dtypes.void [26, 34]

