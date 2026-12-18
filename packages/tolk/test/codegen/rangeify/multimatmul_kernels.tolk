# tolk D137 golden=82a69509d92b99ba63ae51d235150dec
0 Ops.CONST dtypes.weakint [] 32
1 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
2 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
3 Ops.CONST dtypes.weakint [] 4
4 Ops.RANGE dtypes.weakint [3] (AxisType.WEAK, 1)
5 Ops.CONST dtypes.weakint [] 8
6 Ops.MUL dtypes.weakint [4, 5]
7 Ops.RANGE dtypes.weakint [5] (AxisType.WEAK, 2)
8 Ops.ADD dtypes.weakint [6, 7]
9 Ops.INDEX dtypes.f32 [2, 8]
10 Ops.CONST dtypes.weakint [] 256
11 Ops.PARAM dtypes.f32 [10] ParamArg(slot=1, dtype=dtypes.f32)
12 Ops.CONST dtypes.weakint [] 64
13 Ops.MUL dtypes.weakint [4, 12]
14 Ops.RANGE dtypes.weakint [12] (AxisType.WEAK, 0)
15 Ops.ADD dtypes.weakint [13, 14]
16 Ops.INDEX dtypes.f32 [11, 15]
17 Ops.CONST dtypes.weakint [] 512
18 Ops.PARAM dtypes.f32 [17] ParamArg(slot=2, dtype=dtypes.f32)
19 Ops.MUL dtypes.weakint [14, 5]
20 Ops.ADD dtypes.weakint [19, 7]
21 Ops.INDEX dtypes.f32 [18, 20]
22 Ops.MUL dtypes.f32 [16, 21]
23 Ops.REDUCE dtypes.f32 [22, 14] (Ops.ADD, 0)
24 Ops.PARAM dtypes.f32 [10] ParamArg(slot=3, dtype=dtypes.f32)
25 Ops.INDEX dtypes.f32 [24, 15]
26 Ops.PARAM dtypes.f32 [17] ParamArg(slot=4, dtype=dtypes.f32)
27 Ops.INDEX dtypes.f32 [26, 20]
28 Ops.MUL dtypes.f32 [25, 27]
29 Ops.REDUCE dtypes.f32 [28, 14] (Ops.ADD, 0)
30 Ops.ADD dtypes.f32 [23, 29]
31 Ops.STORE dtypes.void [9, 30]
32 Ops.END dtypes.void [31, 4, 7]
33 Ops.SINK dtypes.void [32] KernelInfo()
34 Ops.EXTERN dtypes.f32 [10] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
35 Ops.EXTERN dtypes.f32 [17] ParamArg(slot=2, dtype=dtypes.f32, device="CPU")
36 Ops.EXTERN dtypes.f32 [10] ParamArg(slot=3, dtype=dtypes.f32, device="CPU")
37 Ops.EXTERN dtypes.f32 [17] ParamArg(slot=4, dtype=dtypes.f32, device="CPU")
38 Ops.CALL dtypes.void [33, 1, 34, 35, 36, 37] CallInfo()
39 Ops.AFTER dtypes.f32 [1, 38]
40 Ops.SINK dtypes.void [39]

