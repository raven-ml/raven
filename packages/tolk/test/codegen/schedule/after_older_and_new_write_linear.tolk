# tolk D24 golden=2044c315f9cd2533eabfedc1a11bf3f3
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
10 Ops.CONST dtypes.weakfloat [] 3.0
11 Ops.CAST dtypes.f32 [10] dtypes.f32
12 Ops.STORE dtypes.void [3, 11]
13 Ops.SINK dtypes.void [12] KernelInfo()
14 Ops.CALL dtypes.void [13, 8] CallInfo()
15 Ops.PARAM dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32)
16 Ops.INDEX dtypes.f32 [15, 2]
17 Ops.CONST dtypes.weakfloat [] 0.0
18 Ops.ADD dtypes.f32 [16, 17]
19 Ops.STORE dtypes.void [3, 18]
20 Ops.SINK dtypes.void [19] KernelInfo()
21 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
22 Ops.CALL dtypes.void [20, 21, 8] CallInfo()
23 Ops.CONST dtypes.weakfloat [] 4.0
24 Ops.CAST dtypes.f32 [23] dtypes.f32
25 Ops.STORE dtypes.void [3, 24]
26 Ops.SINK dtypes.void [25] KernelInfo()
27 Ops.CALL dtypes.void [26, 8] CallInfo()
28 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=2, dtype=dtypes.f32, device="CPU")
29 Ops.CALL dtypes.void [20, 28, 8] CallInfo()
30 Ops.LINEAR dtypes.void [9, 14, 22, 27, 29]

