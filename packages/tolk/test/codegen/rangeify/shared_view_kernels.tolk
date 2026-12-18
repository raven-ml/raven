# tolk D525 golden=a6e6856ebd98906709d662904fb945f5
0 Ops.CONST dtypes.weakint [] 16
1 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
2 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
3 Ops.RANGE dtypes.weakint [0] (AxisType.WEAK, 0)
4 Ops.INDEX dtypes.f32 [2, 3]
5 Ops.PARAM dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32)
6 Ops.INDEX dtypes.f32 [5, 3]
7 Ops.CONST dtypes.weakfloat [] 2.0
8 Ops.MUL dtypes.f32 [6, 7]
9 Ops.CONST dtypes.weakint [] 4
10 Ops.MOD dtypes.weakint [3, 9]
11 Ops.MUL dtypes.weakint [10, 9]
12 Ops.DIV dtypes.weakint [3, 9]
13 Ops.ADD dtypes.weakint [11, 12]
14 Ops.INDEX dtypes.f32 [5, 13]
15 Ops.MUL dtypes.f32 [14, 7]
16 Ops.ADD dtypes.f32 [8, 15]
17 Ops.STORE dtypes.void [4, 16]
18 Ops.END dtypes.void [17, 3]
19 Ops.SINK dtypes.void [18] KernelInfo()
20 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
21 Ops.CALL dtypes.void [19, 1, 20] CallInfo()
22 Ops.AFTER dtypes.f32 [1, 21]
23 Ops.SINK dtypes.void [22]

