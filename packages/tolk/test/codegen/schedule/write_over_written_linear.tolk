# tolk D24 golden=1892705b0e5558f3bdf58bcdea53d050
0 Ops.CONST dtypes.weakint [] 1
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.CONST dtypes.weakint [] 0
3 Ops.INDEX dtypes.f32 [1, 2]
4 Ops.CONST dtypes.weakfloat [] 1.0
5 Ops.CAST dtypes.f32 [4] dtypes.f32
6 Ops.STORE dtypes.void [3, 5]
7 Ops.SINK dtypes.void [6] KernelInfo()
8 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
9 Ops.CALL dtypes.void [7, 8] CallInfo()
10 Ops.PARAM dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32)
11 Ops.INDEX dtypes.f32 [10, 2]
12 Ops.CONST dtypes.weakfloat [] 0.0
13 Ops.ADD dtypes.f32 [11, 12]
14 Ops.STORE dtypes.void [3, 13]
15 Ops.SINK dtypes.void [14] KernelInfo()
16 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=2, dtype=dtypes.f32, device="CPU")
17 Ops.CALL dtypes.void [15, 16, 8] CallInfo()
18 Ops.CONST dtypes.weakfloat [] 2.0
19 Ops.CAST dtypes.f32 [18] dtypes.f32
20 Ops.STORE dtypes.void [3, 19]
21 Ops.SINK dtypes.void [20] KernelInfo()
22 Ops.CALL dtypes.void [21, 8] CallInfo()
23 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
24 Ops.CALL dtypes.void [15, 23, 8] CallInfo()
25 Ops.LINEAR dtypes.void [9, 17, 22, 24]

