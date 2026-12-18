# tolk D163 golden=77a2de4fd66aae6399eace28a23e7bfc
0 Ops.CONST dtypes.weakint [] 1600
1 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
2 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
3 Ops.CONST dtypes.weakint [] 4
4 Ops.RANGE dtypes.weakint [3] (AxisType.WEAK, 1)
5 Ops.CONST dtypes.weakint [] 400
6 Ops.MUL dtypes.weakint [4, 5]
7 Ops.RANGE dtypes.weakint [5] (AxisType.WEAK, 2)
8 Ops.ADD dtypes.weakint [6, 7]
9 Ops.INDEX dtypes.f32 [2, 8]
10 Ops.RANGE dtypes.weakint [5] (AxisType.WEAK, 0)
11 Ops.ADD dtypes.weakint [10, 7]
12 Ops.CONST dtypes.weakint [] 399
13 Ops.CMPLT dtypes.bool [11, 12]
14 Ops.CONST dtypes.weakfloat [] 0.0
15 Ops.PARAM dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32)
16 Ops.CONST dtypes.bool [] False
17 Ops.CMPEQ dtypes.bool [13, 16]
18 Ops.ADD dtypes.weakint [11, 6]
19 Ops.CONST dtypes.weakint [] -399
20 Ops.ADD dtypes.weakint [18, 19]
21 Ops.CONST dtypes.bool [] Invalid
22 Ops.WHERE dtypes.weakint [17, 20, 21]
23 Ops.INDEX dtypes.f32 [15, 22]
24 Ops.WHERE dtypes.f32 [13, 14, 23]
25 Ops.REDUCE dtypes.f32 [24, 10] (Ops.ADD, 0)
26 Ops.STORE dtypes.void [9, 25]
27 Ops.END dtypes.void [26, 4, 7]
28 Ops.SINK dtypes.void [27] KernelInfo()
29 Ops.ALLOC dtypes.f32 [0] ParamArg(slot=231, dtype=dtypes.f32, device="CPU")
30 Ops.RANGE dtypes.weakint [3] (AxisType.WEAK, 0)
31 Ops.MUL dtypes.weakint [30, 5]
32 Ops.RANGE dtypes.weakint [5] (AxisType.WEAK, 1)
33 Ops.ADD dtypes.weakint [31, 32]
34 Ops.INDEX dtypes.f32 [2, 33]
35 Ops.INDEX dtypes.f32 [15, 33]
36 Ops.CONST dtypes.weakfloat [] 2.0
37 Ops.MUL dtypes.f32 [35, 36]
38 Ops.STORE dtypes.void [34, 37]
39 Ops.END dtypes.void [38, 30, 32]
40 Ops.SINK dtypes.void [39] KernelInfo()
41 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
42 Ops.CALL dtypes.void [40, 29, 41] CallInfo()
43 Ops.AFTER dtypes.f32 [29, 42]
44 Ops.CALL dtypes.void [28, 1, 43] CallInfo()
45 Ops.AFTER dtypes.f32 [1, 44]
46 Ops.SINK dtypes.void [45]

