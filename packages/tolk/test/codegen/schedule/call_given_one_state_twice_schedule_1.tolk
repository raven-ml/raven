# tolk D160 golden=315d5be64c5f271cb9c5c5574a5c8c53
0 Ops.CONST dtypes.weakint [] 4
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.RANGE dtypes.weakint [0] (AxisType.WEAK, 0)
3 Ops.INDEX dtypes.f32 [1, 2]
4 Ops.PARAM dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32)
5 Ops.INDEX dtypes.f32 [4, 2]
6 Ops.STORE dtypes.void [3, 5]
7 Ops.END dtypes.void [6, 2]
8 Ops.SINK dtypes.void [7] KernelInfo()
9 Ops.ALLOC dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
10 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
11 Ops.CALL dtypes.void [8, 9, 10] CallInfo()
12 Ops.CONST dtypes.weakint [] -1
13 Ops.MUL dtypes.weakint [2, 12]
14 Ops.CONST dtypes.weakint [] 3
15 Ops.ADD dtypes.weakint [13, 14]
16 Ops.INDEX dtypes.f32 [4, 15]
17 Ops.STORE dtypes.void [3, 16]
18 Ops.END dtypes.void [17, 2]
19 Ops.SINK dtypes.void [18] KernelInfo()
20 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
21 Ops.PARAM dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
22 Ops.CALL dtypes.void [19, 20, 21] CallInfo()
23 Ops.LINEAR dtypes.void [22]
24 Ops.CALL dtypes.void [23, 10, 9] CallInfo(precompile=True)
25 Ops.LINEAR dtypes.void [11, 24]

