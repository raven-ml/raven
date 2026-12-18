# tolk D525 golden=8adbb4f30d778185e1912f61f3f18a8b
0 Ops.CONST dtypes.weakint [] 32
1 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
2 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
3 Ops.CONST dtypes.weakint [] 4
4 Ops.RANGE dtypes.weakint [3] (AxisType.WEAK, 3)
5 Ops.MUL dtypes.weakint [4, 3]
6 Ops.RANGE dtypes.weakint [3] (AxisType.WEAK, 4)
7 Ops.ADD dtypes.weakint [5, 6]
8 Ops.CONST dtypes.weakint [] 2
9 Ops.RANGE dtypes.weakint [8] (AxisType.WEAK, 2)
10 Ops.CONST dtypes.weakint [] 16
11 Ops.MUL dtypes.weakint [9, 10]
12 Ops.ADD dtypes.weakint [7, 11]
13 Ops.INDEX dtypes.f32 [2, 12]
14 Ops.CONST dtypes.weakint [] 128
15 Ops.PARAM dtypes.f32 [14] ParamArg(slot=1, dtype=dtypes.f32)
16 Ops.MUL dtypes.weakint [6, 8]
17 Ops.RANGE dtypes.weakint [8] (AxisType.WEAK, 1)
18 Ops.ADD dtypes.weakint [16, 17]
19 Ops.MUL dtypes.weakint [4, 8]
20 Ops.RANGE dtypes.weakint [8] (AxisType.WEAK, 0)
21 Ops.ADD dtypes.weakint [19, 20]
22 Ops.CONST dtypes.weakint [] 8
23 Ops.MUL dtypes.weakint [21, 22]
24 Ops.ADD dtypes.weakint [18, 23]
25 Ops.CONST dtypes.weakint [] 64
26 Ops.MUL dtypes.weakint [9, 25]
27 Ops.ADD dtypes.weakint [24, 26]
28 Ops.INDEX dtypes.f32 [15, 27]
29 Ops.REDUCE dtypes.f32 [28, 20, 17] (Ops.MAX, 0)
30 Ops.STORE dtypes.void [13, 29]
31 Ops.END dtypes.void [30, 9, 4, 6]
32 Ops.SINK dtypes.void [31] KernelInfo()
33 Ops.EXTERN dtypes.f32 [14] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
34 Ops.CALL dtypes.void [32, 1, 33] CallInfo()
35 Ops.AFTER dtypes.f32 [1, 34]
36 Ops.SINK dtypes.void [35]

