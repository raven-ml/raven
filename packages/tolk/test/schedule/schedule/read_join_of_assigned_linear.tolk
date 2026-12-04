# tolk D202 D183 golden=a71bbcdf33f25a248dab4190240ec200
0 Ops.CONST dtypes.weakint [] 4
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.RANGE dtypes.weakint [0] (AxisType.WEAK, 0)
3 Ops.INDEX dtypes.f32 [1, 2]
4 Ops.CONST dtypes.weakfloat [] 2.0
5 Ops.MUL dtypes.f32 [3, 4]
6 Ops.STORE dtypes.void [3, 5]
7 Ops.END dtypes.void [6, 2]
8 Ops.SINK dtypes.void [7] KernelInfo()
9 Ops.BUFFER dtypes.f32 [0] ParamArg(slot=13, dtype=dtypes.f32, device="CPU")
10 Ops.CALL dtypes.void [8, 9] CallInfo()
11 Ops.CONST dtypes.weakint [] 1
12 Ops.PARAM dtypes.f32 [11] ParamArg(slot=0, dtype=dtypes.f32)
13 Ops.CONST dtypes.weakint [] 0
14 Ops.INDEX dtypes.f32 [12, 13]
15 Ops.PARAM dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32)
16 Ops.INDEX dtypes.f32 [15, 2]
17 Ops.REDUCE dtypes.f32 [16, 2] (Ops.ADD, 0)
18 Ops.STORE dtypes.void [14, 17]
19 Ops.SINK dtypes.void [18] KernelInfo()
20 Ops.CONST dtypes.weakint [] 512
21 Ops.BUFFER dtypes.i8 [20] ParamArg(slot=4, dtype=dtypes.i8, device="CPU")
22 Ops.SHRINK dtypes.i8 [21, 13, 0]
23 Ops.BITCAST dtypes.f32 [22] dtypes.f32
24 Ops.BUFFER dtypes.f32 [0] ParamArg(slot=5, dtype=dtypes.f32, device="CPU")
25 Ops.CALL dtypes.void [19, 23, 24] CallInfo()
26 Ops.PARAM dtypes.f32 [11] ParamArg(slot=1, dtype=dtypes.f32)
27 Ops.INDEX dtypes.f32 [26, 13]
28 Ops.CONST dtypes.weakfloat [] 0.5
29 Ops.MUL dtypes.f32 [27, 28]
30 Ops.STORE dtypes.void [3, 29]
31 Ops.END dtypes.void [30, 2]
32 Ops.SINK dtypes.void [31] KernelInfo()
33 Ops.CONST dtypes.weakint [] 256
34 Ops.CONST dtypes.weakint [] 16
35 Ops.SHRINK dtypes.i8 [21, 33, 34]
36 Ops.BITCAST dtypes.f32 [35] dtypes.f32
37 Ops.CALL dtypes.void [32, 36, 23] CallInfo()
38 Ops.CALL dtypes.void [19, 23, 36] CallInfo()
39 Ops.ADD dtypes.f32 [3, 16]
40 Ops.STORE dtypes.void [3, 39]
41 Ops.END dtypes.void [40, 2]
42 Ops.SINK dtypes.void [41] KernelInfo()
43 Ops.BUFFER dtypes.f32 [0] ParamArg(slot=3, dtype=dtypes.f32, device="CPU")
44 Ops.CALL dtypes.void [42, 43, 36] CallInfo()
45 Ops.MUL dtypes.f32 [16, 4]
46 Ops.STORE dtypes.void [3, 45]
47 Ops.END dtypes.void [46, 2]
48 Ops.SINK dtypes.void [47] KernelInfo()
49 Ops.BUFFER dtypes.f32 [0] ParamArg(slot=6, dtype=dtypes.f32, device="CPU")
50 Ops.CALL dtypes.void [48, 49, 43] CallInfo()
51 Ops.LINEAR dtypes.void [10, 25, 37, 38, 37, 38, 37, 44, 50]

