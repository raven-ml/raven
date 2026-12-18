# tolk D160 D183 golden=4e83433655d83eeb2ac5408ad4e78d1c
0 Ops.CONST dtypes.weakint [] 2
1 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
2 Ops.RANGE dtypes.weakint [0] (AxisType.WEAK, 0)
3 Ops.INDEX dtypes.f32 [1, 2]
4 Ops.CONST dtypes.weakint [] 4
5 Ops.PARAM dtypes.f32 [4] ParamArg(slot=1, dtype=dtypes.f32)
6 Ops.INDEX dtypes.f32 [5, 2]
7 Ops.STORE dtypes.void [3, 6]
8 Ops.END dtypes.void [7, 2]
9 Ops.SINK dtypes.void [8] KernelInfo()
10 Ops.CONST dtypes.weakint [] 512
11 Ops.BUFFER dtypes.i8 [10] ParamArg(slot=134, dtype=dtypes.i8, device="CPU")
12 Ops.CONST dtypes.weakint [] 0
13 Ops.CONST dtypes.weakint [] 8
14 Ops.SHRINK dtypes.i8 [11, 12, 13]
15 Ops.BITCAST dtypes.f32 [14] dtypes.f32
16 Ops.BUFFER dtypes.f32 [4] ParamArg(slot=1, dtype=dtypes.f32, device="CPU")
17 Ops.CALL dtypes.void [9, 15, 16] CallInfo()
18 Ops.PARAM dtypes.f32 [4] ParamArg(slot=0, dtype=dtypes.f32)
19 Ops.RANGE dtypes.weakint [4] (AxisType.WEAK, 0)
20 Ops.INDEX dtypes.f32 [18, 19]
21 Ops.CONST dtypes.weakfloat [] 2.0
22 Ops.MUL dtypes.f32 [20, 21]
23 Ops.CONST dtypes.weakfloat [] 7.0
24 Ops.ADD dtypes.f32 [22, 23]
25 Ops.STORE dtypes.void [20, 24]
26 Ops.END dtypes.void [25, 19]
27 Ops.SINK dtypes.void [26] KernelInfo()
28 Ops.CALL dtypes.void [27, 16] CallInfo()
29 Ops.PARAM dtypes.f32 [0] ParamArg(slot=1, dtype=dtypes.f32)
30 Ops.STORE dtypes.void [1, 29]
31 Ops.BUFFER dtypes.i8 [10] ParamArg(slot=135, dtype=dtypes.i8, device="CPU:1")
32 Ops.SHRINK dtypes.i8 [31, 12, 13]
33 Ops.BITCAST dtypes.f32 [32] dtypes.f32
34 Ops.CALL dtypes.void [30, 33, 15] CallInfo()
35 Ops.INDEX dtypes.f32 [5, 19]
36 Ops.CONST dtypes.weakfloat [] 3.0
37 Ops.MUL dtypes.f32 [35, 36]
38 Ops.STORE dtypes.void [20, 37]
39 Ops.END dtypes.void [38, 19]
40 Ops.SINK dtypes.void [39] KernelInfo()
41 Ops.CONST dtypes.weakint [] 16
42 Ops.SHRINK dtypes.i8 [11, 12, 41]
43 Ops.BITCAST dtypes.f32 [42] dtypes.f32
44 Ops.CALL dtypes.void [40, 43, 16] CallInfo()
45 Ops.CONST dtypes.weakint [] 256
46 Ops.SHRINK dtypes.i8 [11, 45, 13]
47 Ops.BITCAST dtypes.f32 [46] dtypes.f32
48 Ops.CALL dtypes.void [9, 47, 43] CallInfo()
49 Ops.SHRINK dtypes.i8 [31, 45, 13]
50 Ops.BITCAST dtypes.f32 [49] dtypes.f32
51 Ops.CALL dtypes.void [30, 50, 47] CallInfo()
52 Ops.INDEX dtypes.f32 [29, 2]
53 Ops.PARAM dtypes.f32 [0] ParamArg(slot=2, dtype=dtypes.f32)
54 Ops.INDEX dtypes.f32 [53, 2]
55 Ops.ADD dtypes.f32 [52, 54]
56 Ops.STORE dtypes.void [3, 55]
57 Ops.END dtypes.void [56, 2]
58 Ops.SINK dtypes.void [57] KernelInfo()
59 Ops.BUFFER dtypes.f32 [0] ParamArg(slot=2, dtype=dtypes.f32, device="CPU:1")
60 Ops.CALL dtypes.void [58, 59, 33, 50] CallInfo()
61 Ops.LINEAR dtypes.void [17, 28, 34, 44, 48, 51, 60]

