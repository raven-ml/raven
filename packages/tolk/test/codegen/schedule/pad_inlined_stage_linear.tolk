# tolk D525 golden=6b0ab155880768b483b0ff67b4f4c68e
0 Ops.CONST dtypes.weakint [] 6
1 Ops.PARAM dtypes.i32 [0] ParamArg(slot=0, dtype=dtypes.i32)
2 Ops.CONST dtypes.weakint [] 2
3 Ops.RANGE dtypes.weakint [2] (AxisType.WEAK, 0)
4 Ops.CONST dtypes.weakint [] 3
5 Ops.MUL dtypes.weakint [3, 4]
6 Ops.RANGE dtypes.weakint [4] (AxisType.WEAK, 1)
7 Ops.ADD dtypes.weakint [5, 6]
8 Ops.INDEX dtypes.i32 [1, 7]
9 Ops.CONST dtypes.weakint [] 1
10 Ops.CMPLT dtypes.bool [6, 9]
11 Ops.CONST dtypes.bool [] False
12 Ops.CAST dtypes.i32 [6] dtypes.i32
13 Ops.PARAM dtypes.i32 [2] ParamArg(slot=1, dtype=dtypes.i32)
14 Ops.CMPEQ dtypes.bool [10, 11]
15 Ops.CONST dtypes.weakint [] -1
16 Ops.ADD dtypes.weakint [6, 15]
17 Ops.CONST dtypes.bool [] Invalid
18 Ops.WHERE dtypes.weakint [14, 16, 17]
19 Ops.INDEX dtypes.i32 [13, 18]
20 Ops.ADD dtypes.i32 [12, 19]
21 Ops.ADD dtypes.i32 [20, 15]
22 Ops.CONST dtypes.weakint [] 7
23 Ops.CMPEQ dtypes.bool [21, 22]
24 Ops.WHERE dtypes.bool [10, 11, 23]
25 Ops.OR dtypes.bool [10, 24]
26 Ops.CONST dtypes.weakint [] 0
27 Ops.WHERE dtypes.weakint [25, 26, 9]
28 Ops.CAST dtypes.i32 [27] dtypes.i32
29 Ops.STORE dtypes.void [8, 28]
30 Ops.END dtypes.void [29, 3, 6]
31 Ops.SINK dtypes.void [30] KernelInfo()
32 Ops.EXTERN dtypes.i32 [0] ParamArg(slot=0, dtype=dtypes.i32, device="CPU")
33 Ops.EXTERN dtypes.i32 [2] ParamArg(slot=1, dtype=dtypes.i32, device="CPU")
34 Ops.CALL dtypes.void [31, 32, 33] CallInfo()
35 Ops.LINEAR dtypes.void [34]

