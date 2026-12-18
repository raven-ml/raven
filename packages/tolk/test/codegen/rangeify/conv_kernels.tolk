# tolk D525 golden=b7dcfd88a4dc21351d001d50b5f796a2
0 Ops.CONST dtypes.weakint [] 108
1 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
2 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
3 Ops.CONST dtypes.weakint [] 6
4 Ops.RANGE dtypes.weakint [3] (AxisType.WEAK, 4)
5 Ops.MUL dtypes.weakint [4, 3]
6 Ops.RANGE dtypes.weakint [3] (AxisType.WEAK, 5)
7 Ops.ADD dtypes.weakint [5, 6]
8 Ops.CONST dtypes.weakint [] 3
9 Ops.RANGE dtypes.weakint [8] (AxisType.WEAK, 3)
10 Ops.CONST dtypes.weakint [] 36
11 Ops.MUL dtypes.weakint [9, 10]
12 Ops.ADD dtypes.weakint [7, 11]
13 Ops.INDEX dtypes.f32 [2, 12]
14 Ops.CONST dtypes.weakint [] 128
15 Ops.PARAM dtypes.f32 [14] ParamArg(slot=1, dtype=dtypes.f32)
16 Ops.RANGE dtypes.weakint [8] (AxisType.WEAK, 2)
17 Ops.ADD dtypes.weakint [6, 16]
18 Ops.RANGE dtypes.weakint [8] (AxisType.WEAK, 1)
19 Ops.ADD dtypes.weakint [4, 18]
20 Ops.CONST dtypes.weakint [] 8
21 Ops.MUL dtypes.weakint [19, 20]
22 Ops.ADD dtypes.weakint [17, 21]
23 Ops.CONST dtypes.weakint [] 2
24 Ops.RANGE dtypes.weakint [23] (AxisType.WEAK, 0)
25 Ops.CONST dtypes.weakint [] 64
26 Ops.MUL dtypes.weakint [24, 25]
27 Ops.ADD dtypes.weakint [22, 26]
28 Ops.INDEX dtypes.f32 [15, 27]
29 Ops.CONST dtypes.weakint [] 54
30 Ops.PARAM dtypes.f32 [29] ParamArg(slot=2, dtype=dtypes.f32)
31 Ops.MUL dtypes.weakint [18, 8]
32 Ops.ADD dtypes.weakint [31, 16]
33 Ops.CONST dtypes.weakint [] 9
34 Ops.MUL dtypes.weakint [24, 33]
35 Ops.ADD dtypes.weakint [32, 34]
36 Ops.CONST dtypes.weakint [] 18
37 Ops.MUL dtypes.weakint [9, 36]
38 Ops.ADD dtypes.weakint [35, 37]
39 Ops.INDEX dtypes.f32 [30, 38]
40 Ops.MUL dtypes.f32 [28, 39]
41 Ops.REDUCE dtypes.f32 [40, 24, 18, 16] (Ops.ADD, 0)
42 Ops.STORE dtypes.void [13, 41]
43 Ops.END dtypes.void [42, 9, 4, 6]
44 Ops.SINK dtypes.void [43] KernelInfo()
45 Ops.EXTERN dtypes.f32 [14] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
46 Ops.EXTERN dtypes.f32 [29] ParamArg(slot=2, dtype=dtypes.f32, device="CPU")
47 Ops.CALL dtypes.void [44, 1, 45, 46] CallInfo()
48 Ops.AFTER dtypes.f32 [1, 47]
49 Ops.SINK dtypes.void [48]

