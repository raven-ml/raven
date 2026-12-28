# tolk D757 golden=cdd29095ba2fb642b5d9a3e138433dd0
0 Ops.STACK dtypes.void []
1 Ops.PARAM dtypes.bf16 [0] ParamArg(slot=0, dtype=dtypes.bf16)
2 Ops.EXP2 dtypes.bf16 [1]
3 Ops.LOG2 dtypes.bf16 [1]
4 Ops.SIN dtypes.bf16 [1]
5 Ops.CONST dtypes.weakfloat [] 0.5
6 Ops.CAST dtypes.bf16 [5] dtypes.bf16
7 Ops.CONST dtypes.weakfloat [] 0.0
8 Ops.CMPEQ dtypes.bool [6, 7]
9 Ops.CONST dtypes.weakfloat [] 1.0
10 Ops.CAST dtypes.bf16 [9] dtypes.bf16
11 Ops.CMPLT dtypes.bool [1, 7]
12 Ops.TRUNC dtypes.bf16 [6]
13 Ops.CMPEQ dtypes.bool [6, 12]
14 Ops.MUL dtypes.bf16 [6, 5]
15 Ops.TRUNC dtypes.bf16 [14]
16 Ops.CMPEQ dtypes.bool [14, 15]
17 Ops.CONST dtypes.weakfloat [] -1.0
18 Ops.MUL dtypes.bf16 [1, 17]
19 Ops.WHERE dtypes.bf16 [11, 18, 1]
20 Ops.LOG2 dtypes.bf16 [19]
21 Ops.MUL dtypes.bf16 [20, 6]
22 Ops.EXP2 dtypes.bf16 [21]
23 Ops.MUL dtypes.bf16 [22, 17]
24 Ops.WHERE dtypes.bf16 [16, 22, 23]
25 Ops.CONST dtypes.weakfloat [] -inf
26 Ops.CMPEQ dtypes.bool [1, 25]
27 Ops.CONST dtypes.bool [] False
28 Ops.CMPEQ dtypes.bool [26, 27]
29 Ops.CONST dtypes.weakfloat [] nan
30 Ops.CAST dtypes.bf16 [29] dtypes.bf16
31 Ops.WHERE dtypes.bf16 [28, 30, 22]
32 Ops.WHERE dtypes.bf16 [13, 24, 31]
33 Ops.WHERE dtypes.bf16 [11, 32, 22]
34 Ops.WHERE dtypes.bf16 [8, 10, 33]
35 Ops.SINK dtypes.void [2, 3, 4, 34]

