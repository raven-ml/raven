# tolk D525 golden=5558a66e7589eb027deb7580f83ff0b9
0 Ops.CONST dtypes.weakint [] 108
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.CONST dtypes.weakint [] 6
3 Ops.RANGE dtypes.weakint [2] (AxisType.WEAK, 4)
4 Ops.MUL dtypes.weakint [3, 2]
5 Ops.RANGE dtypes.weakint [2] (AxisType.WEAK, 5)
6 Ops.ADD dtypes.weakint [4, 5]
7 Ops.CONST dtypes.weakint [] 3
8 Ops.RANGE dtypes.weakint [7] (AxisType.WEAK, 3)
9 Ops.CONST dtypes.weakint [] 36
10 Ops.MUL dtypes.weakint [8, 9]
11 Ops.ADD dtypes.weakint [6, 10]
12 Ops.INDEX dtypes.f32 [1, 11]
13 Ops.CONST dtypes.weakint [] 128
14 Ops.PARAM dtypes.f32 [13] ParamArg(slot=1, dtype=dtypes.f32)
15 Ops.RANGE dtypes.weakint [7] (AxisType.WEAK, 2)
16 Ops.ADD dtypes.weakint [5, 15]
17 Ops.RANGE dtypes.weakint [7] (AxisType.WEAK, 1)
18 Ops.ADD dtypes.weakint [3, 17]
19 Ops.CONST dtypes.weakint [] 8
20 Ops.MUL dtypes.weakint [18, 19]
21 Ops.ADD dtypes.weakint [16, 20]
22 Ops.CONST dtypes.weakint [] 2
23 Ops.RANGE dtypes.weakint [22] (AxisType.WEAK, 0)
24 Ops.CONST dtypes.weakint [] 64
25 Ops.MUL dtypes.weakint [23, 24]
26 Ops.ADD dtypes.weakint [21, 25]
27 Ops.INDEX dtypes.f32 [14, 26]
28 Ops.CONST dtypes.weakint [] 54
29 Ops.PARAM dtypes.f32 [28] ParamArg(slot=2, dtype=dtypes.f32)
30 Ops.MUL dtypes.weakint [17, 7]
31 Ops.ADD dtypes.weakint [30, 15]
32 Ops.CONST dtypes.weakint [] 9
33 Ops.MUL dtypes.weakint [23, 32]
34 Ops.ADD dtypes.weakint [31, 33]
35 Ops.CONST dtypes.weakint [] 18
36 Ops.MUL dtypes.weakint [8, 35]
37 Ops.ADD dtypes.weakint [34, 36]
38 Ops.INDEX dtypes.f32 [29, 37]
39 Ops.MUL dtypes.f32 [27, 38]
40 Ops.REDUCE dtypes.f32 [39, 23, 17, 15] (Ops.ADD, 0)
41 Ops.STORE dtypes.void [12, 40]
42 Ops.END dtypes.void [41, 8, 3, 5]
43 Ops.SINK dtypes.void [42] KernelInfo()
44 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
45 Ops.EXTERN dtypes.f32 [13] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
46 Ops.EXTERN dtypes.f32 [28] ParamArg(slot=2, dtype=dtypes.f32, device="CPU")
47 Ops.CALL dtypes.void [43, 44, 45, 46] CallInfo()
48 Ops.LINEAR dtypes.void [47]

