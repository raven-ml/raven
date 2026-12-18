# tolk D137 golden=a9d748532d12eb7de705b266f3ef1473
0 Ops.CONST dtypes.weakint [] 2
1 Ops.EXTERN dtypes.i32 [0] ParamArg(slot=0, dtype=dtypes.i32, device="CPU")
2 Ops.PARAM dtypes.i32 [0] ParamArg(slot=0, dtype=dtypes.i32)
3 Ops.RANGE dtypes.weakint [0] (AxisType.WEAK, 1)
4 Ops.INDEX dtypes.i32 [2, 3]
5 Ops.PARAM dtypes.i32 [0] ParamArg(slot=1, dtype=dtypes.i32)
6 Ops.INDEX dtypes.i32 [5, 3]
7 Ops.CONST dtypes.weakint [] 8
8 Ops.RANGE dtypes.weakint [7] (AxisType.WEAK, 0)
9 Ops.CAST dtypes.i32 [8] dtypes.i32
10 Ops.CMPEQ dtypes.bool [6, 9]
11 Ops.PARAM dtypes.i32 [7] ParamArg(slot=2, dtype=dtypes.i32)
12 Ops.INDEX dtypes.i32 [11, 8]
13 Ops.CONST dtypes.weakint [] 0
14 Ops.WHERE dtypes.i32 [10, 12, 13]
15 Ops.REDUCE dtypes.i32 [14, 8] (Ops.ADD, 0)
16 Ops.MUL dtypes.i32 [6, 0]
17 Ops.CONST dtypes.weakint [] 1
18 Ops.ADD dtypes.i32 [16, 17]
19 Ops.CMPEQ dtypes.bool [18, 9]
20 Ops.WHERE dtypes.i32 [19, 12, 13]
21 Ops.REDUCE dtypes.i32 [20, 8] (Ops.ADD, 0)
22 Ops.ADD dtypes.i32 [15, 21]
23 Ops.STORE dtypes.void [4, 22]
24 Ops.END dtypes.void [23, 3]
25 Ops.SINK dtypes.void [24] KernelInfo()
26 Ops.ALLOC dtypes.i32 [0] ParamArg(slot=3, dtype=dtypes.i32, device="CPU")
27 Ops.RANGE dtypes.weakint [0] (AxisType.WEAK, 0)
28 Ops.INDEX dtypes.i32 [2, 27]
29 Ops.INDEX dtypes.i32 [5, 27]
30 Ops.STORE dtypes.void [28, 29]
31 Ops.END dtypes.void [30, 27]
32 Ops.SINK dtypes.void [31] KernelInfo()
33 Ops.EXTERN dtypes.i32 [0] ParamArg(slot=1, dtype=dtypes.i32, device="PYTHON")
34 Ops.CALL dtypes.void [32, 26, 33] CallInfo()
35 Ops.AFTER dtypes.i32 [26, 34]
36 Ops.ALLOC dtypes.i32 [7] ParamArg(slot=4, dtype=dtypes.i32, device="CPU")
37 Ops.PARAM dtypes.i32 [7] ParamArg(slot=0, dtype=dtypes.i32)
38 Ops.INDEX dtypes.i32 [37, 8]
39 Ops.PARAM dtypes.i32 [7] ParamArg(slot=1, dtype=dtypes.i32)
40 Ops.INDEX dtypes.i32 [39, 8]
41 Ops.STORE dtypes.void [38, 40]
42 Ops.END dtypes.void [41, 8]
43 Ops.SINK dtypes.void [42] KernelInfo()
44 Ops.EXTERN dtypes.i32 [7] ParamArg(slot=2, dtype=dtypes.i32, device="PYTHON")
45 Ops.CALL dtypes.void [43, 36, 44] CallInfo()
46 Ops.AFTER dtypes.i32 [36, 45]
47 Ops.CALL dtypes.void [25, 1, 35, 46] CallInfo()
48 Ops.AFTER dtypes.i32 [1, 47]
49 Ops.SINK dtypes.void [48]

