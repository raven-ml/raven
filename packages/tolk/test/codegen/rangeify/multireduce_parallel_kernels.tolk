# tolk D137 golden=a1b9a23a6dac2402faa7ce767eafa4e3
0 Ops.CONST dtypes.weakint [] 4
1 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
2 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
3 Ops.RANGE dtypes.weakint [0] (AxisType.WEAK, 1)
4 Ops.INDEX dtypes.f32 [2, 3]
5 Ops.CONST dtypes.weakint [] 128
6 Ops.PARAM dtypes.f32 [5] ParamArg(slot=1, dtype=dtypes.f32)
7 Ops.CONST dtypes.weakint [] 32
8 Ops.MUL dtypes.weakint [3, 7]
9 Ops.RANGE dtypes.weakint [7] (AxisType.WEAK, 0)
10 Ops.ADD dtypes.weakint [8, 9]
11 Ops.INDEX dtypes.f32 [6, 10]
12 Ops.REDUCE dtypes.f32 [11, 9] (Ops.ADD, 0)
13 Ops.PARAM dtypes.f32 [5] ParamArg(slot=2, dtype=dtypes.f32)
14 Ops.INDEX dtypes.f32 [13, 10]
15 Ops.REDUCE dtypes.f32 [14, 9] (Ops.ADD, 0)
16 Ops.ADD dtypes.f32 [12, 15]
17 Ops.STORE dtypes.void [4, 16]
18 Ops.END dtypes.void [17, 3]
19 Ops.SINK dtypes.void [18] KernelInfo()
20 Ops.EXTERN dtypes.f32 [5] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
21 Ops.EXTERN dtypes.f32 [5] ParamArg(slot=2, dtype=dtypes.f32, device="CPU")
22 Ops.CALL dtypes.void [19, 1, 20, 21] CallInfo()
23 Ops.AFTER dtypes.f32 [1, 22]
24 Ops.SINK dtypes.void [23]

