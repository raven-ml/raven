# tolk D749 golden=95a3b400d78968b7313f95112fca5b5b
0 Ops.CONST dtypes.weakint [] 4
1 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32, device="CPU")
2 Ops.PARAM dtypes.f32 [0] ParamArg(slot=0, dtype=dtypes.f32)
3 Ops.STACK dtypes.void []
4 Ops.PARAM dtypes.weakint [3] ParamArg(slot=1, dtype=dtypes.weakint, vmin_vmax=(0, 4), addrspace=AddrSpace.ALU)
5 Ops.CONST dtypes.weakint [] 2
6 Ops.ADD dtypes.weakint [4, 5]
7 Ops.CONST dtypes.weakint [] 1
8 Ops.ADD dtypes.weakint [4, 7]
9 Ops.PARAM dtypes.weakint [3] ParamArg(slot=2, dtype=dtypes.weakint, vmin_vmax=(0, 4), addrspace=AddrSpace.ALU)
10 Ops.RANGE dtypes.weakint [9] (AxisType.WEAK, 0)
11 Ops.ADD dtypes.weakint [10, 5]
12 Ops.MUL dtypes.weakint [8, 11]
13 Ops.ADD dtypes.weakint [4, 12]
14 Ops.ADD dtypes.weakint [13, 7]
15 Ops.MOD dtypes.weakint [14, 6]
16 Ops.MUL dtypes.weakint [6, 15]
17 Ops.DIV dtypes.weakint [14, 6]
18 Ops.ADD dtypes.weakint [16, 17]
19 Ops.CMPLT dtypes.bool [18, 8]
20 Ops.CONST dtypes.bool [] False
21 Ops.CMPEQ dtypes.bool [19, 20]
22 Ops.MUL dtypes.weakint [8, 6]
23 Ops.ADD dtypes.weakint [4, 22]
24 Ops.ADD dtypes.weakint [23, 7]
25 Ops.CMPLT dtypes.bool [18, 24]
26 Ops.AND dtypes.bool [21, 25]
27 Ops.CMPEQ dtypes.bool [26, 20]
28 Ops.CONST dtypes.weakint [] -1
29 Ops.MUL dtypes.weakint [4, 28]
30 Ops.ADD dtypes.weakint [18, 29]
31 Ops.ADD dtypes.weakint [30, 28]
32 Ops.MOD dtypes.weakint [31, 8]
33 Ops.CMPLT dtypes.bool [32, 7]
34 Ops.CMPEQ dtypes.bool [33, 20]
35 Ops.OR dtypes.bool [34, 26]
36 Ops.AND dtypes.bool [26, 35]
37 Ops.OR dtypes.bool [27, 36]
38 Ops.DIV dtypes.weakint [31, 8]
39 Ops.CONST dtypes.weakint [] 0
40 Ops.CMPLT dtypes.bool [38, 39]
41 Ops.CMPEQ dtypes.bool [40, 20]
42 Ops.CMPLT dtypes.bool [38, 4]
43 Ops.AND dtypes.bool [41, 42]
44 Ops.AND dtypes.bool [33, 43]
45 Ops.AND dtypes.bool [26, 44]
46 Ops.AND dtypes.bool [37, 45]
47 Ops.AND dtypes.bool [26, 43]
48 Ops.AND dtypes.bool [46, 47]
49 Ops.CONST dtypes.bool [] Invalid
50 Ops.WHERE dtypes.weakint [48, 38, 49]
51 Ops.INDEX dtypes.f32 [2, 50]
52 Ops.PARAM dtypes.f32 [0] ParamArg(slot=3, dtype=dtypes.f32)
53 Ops.INDEX dtypes.f32 [52, 10]
54 Ops.STORE dtypes.void [51, 53]
55 Ops.END dtypes.void [54, 10]
56 Ops.SINK dtypes.void [55] KernelInfo()
57 Ops.EXTERN dtypes.weakint [3] ParamArg(slot=1, dtype=dtypes.weakint, vmin_vmax=(0, 4), addrspace=AddrSpace.ALU)
58 Ops.EXTERN dtypes.f32 [0] ParamArg(slot=2, dtype=dtypes.f32, device="CPU")
59 Ops.CALL dtypes.void [56, 1, 57, 57, 58] CallInfo()
60 Ops.AFTER dtypes.f32 [1, 59]
61 Ops.SINK dtypes.void [60]

