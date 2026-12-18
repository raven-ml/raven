# tolk D137 D512 golden=c7fdfd2aa4a36dc9cd910313adf2452f
0 Ops.CONST dtypes.weakint [] 1
1 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
2 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
3 Ops.CONST dtypes.weakint [] 0
4 Ops.INDEX dtypes.f32 [2, 3]
5 Ops.PARAM dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32)
6 Ops.INDEX dtypes.f32 [5, 3]
7 Ops.CONST dtypes.weakfloat [] 2.0
8 Ops.ADD dtypes.f32 [6, 7]
9 Ops.STORE dtypes.void [4, 8]
10 Ops.SINK dtypes.void [9] KernelInfo()
11 Ops.ALLOC dtypes.f32 [0] ParamArg(slot=124, dtype=dtypes.f32, device="CPU")
12 Ops.CONST dtypes.weakint [] 256
13 Ops.PARAM dtypes.f32 [12] ParamArg(slot=1, dtype=dtypes.f32)
14 Ops.CONST dtypes.weakint [] 16
15 Ops.RANGE dtypes.weakint [14] (AxisType.WEAK, 0)
16 Ops.MUL dtypes.weakint [15, 14]
17 Ops.RANGE dtypes.weakint [14] (AxisType.WEAK, 1)
18 Ops.ADD dtypes.weakint [16, 17]
19 Ops.INDEX dtypes.f32 [13, 18]
20 Ops.REDUCE dtypes.f32 [19, 15, 17] (Ops.ADD, 0)
21 Ops.STORE dtypes.void [4, 20]
22 Ops.SINK dtypes.void [21] KernelInfo()
23 Ops.EXTERN dtypes.f32 [12] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
24 Ops.CALL dtypes.void [22, 11, 23] CallInfo()
25 Ops.AFTER dtypes.f32 [11, 24]
26 Ops.CALL dtypes.void [10, 1, 25] CallInfo()
27 Ops.AFTER dtypes.f32 [1, 26]
28 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=2, dtype=dtypes.f32, device="CPU")
29 Ops.PARAM dtypes.f32 [12] ParamArg(slot=2, dtype=dtypes.f32)
30 Ops.INDEX dtypes.f32 [29, 18]
31 Ops.REDUCE dtypes.f32 [30, 15, 17] (Ops.ADD, 0)
32 Ops.CONST dtypes.weakfloat [] -1.0
33 Ops.MUL dtypes.f32 [31, 32]
34 Ops.ADD dtypes.f32 [6, 33]
35 Ops.CONST dtypes.weakfloat [] 4.0
36 Ops.MUL dtypes.f32 [34, 35]
37 Ops.STORE dtypes.void [4, 36]
38 Ops.SINK dtypes.void [37] KernelInfo()
39 Ops.EXTERN dtypes.f32 [12] ParamArg(slot=3, dtype=dtypes.f32, device="CPU")
40 Ops.CALL dtypes.void [38, 28, 25, 39] CallInfo()
41 Ops.AFTER dtypes.f32 [28, 40]
42 Ops.SINK dtypes.void [27, 41]

