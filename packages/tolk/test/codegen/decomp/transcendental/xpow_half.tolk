# tolk D757 golden=dad069e7e55313b5002825a49187aa0a
0 Ops.STACK dtypes.void []
1 Ops.PARAM dtypes.f16 [0] ParamArg(slot=1, dtype=dtypes.f16)
2 Ops.CONST dtypes.weakfloat [] 0.0
3 Ops.CMPEQ dtypes.bool [1, 2]
4 Ops.CONST dtypes.weakfloat [] 1.0
5 Ops.CAST dtypes.f16 [4] dtypes.f16
6 Ops.PARAM dtypes.f16 [0] ParamArg(slot=0, dtype=dtypes.f16)
7 Ops.CMPLT dtypes.bool [6, 2]
8 Ops.TRUNC dtypes.f16 [1]
9 Ops.CMPEQ dtypes.bool [1, 8]
10 Ops.CONST dtypes.weakfloat [] 0.5
11 Ops.MUL dtypes.f16 [1, 10]
12 Ops.TRUNC dtypes.f16 [11]
13 Ops.CMPEQ dtypes.bool [11, 12]
14 Ops.CONST dtypes.weakfloat [] -1.0
15 Ops.MUL dtypes.f16 [6, 14]
16 Ops.WHERE dtypes.f16 [7, 15, 6]
17 Ops.LOG2 dtypes.f16 [16]
18 Ops.MUL dtypes.f16 [17, 1]
19 Ops.EXP2 dtypes.f16 [18]
20 Ops.MUL dtypes.f16 [19, 14]
21 Ops.WHERE dtypes.f16 [13, 19, 20]
22 Ops.CONST dtypes.weakfloat [] -inf
23 Ops.CMPEQ dtypes.bool [6, 22]
24 Ops.CONST dtypes.bool [] False
25 Ops.CMPEQ dtypes.bool [23, 24]
26 Ops.CONST dtypes.weakfloat [] nan
27 Ops.CAST dtypes.f16 [26] dtypes.f16
28 Ops.WHERE dtypes.f16 [25, 27, 19]
29 Ops.WHERE dtypes.f16 [9, 21, 28]
30 Ops.WHERE dtypes.f16 [7, 29, 19]
31 Ops.WHERE dtypes.f16 [3, 5, 30]
32 Ops.SINK dtypes.void [31]

