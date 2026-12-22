# tolk D571 D656 golden=2b92e9af1de598bed7e8ad068e363352
0 Ops.STACK dtypes.void []
1 Ops.PARAM dtypes.u32 [0] ParamArg(slot=-1, dtype=dtypes.u32, vmin_vmax=(0, 1000), name="u", addrspace=AddrSpace.ALU)
2 Ops.CONST dtypes.weakint [] 8
3 Ops.TRUNCDIV dtypes.u32 [1, 2]
4 Ops.CONST dtypes.weakint [] 1
5 Ops.TRUNCDIV dtypes.u32 [1, 4]
6 Ops.PARAM dtypes.i32 [0] ParamArg(slot=-1, dtype=dtypes.i32, vmin_vmax=(0, 1000), name="p", addrspace=AddrSpace.ALU)
7 Ops.TRUNCDIV dtypes.i32 [6, 2]
8 Ops.PARAM dtypes.i32 [0] ParamArg(slot=-1, dtype=dtypes.i32, vmin_vmax=(-1000, 1000), name="m", addrspace=AddrSpace.ALU)
9 Ops.TRUNCDIV dtypes.i32 [8, 2]
10 Ops.TRUNCDIV dtypes.i32 [8, 4]
11 Ops.CONST dtypes.weakint [] 7
12 Ops.TRUNCDIV dtypes.i32 [6, 11]
13 Ops.TRUNCMOD dtypes.i32 [6, 11]
14 Ops.TRUNCDIV dtypes.i32 [8, 11]
15 Ops.TRUNCMOD dtypes.i32 [8, 11]
16 Ops.PARAM dtypes.i32 [0] ParamArg(slot=-1, dtype=dtypes.i32, vmin_vmax=(1, 9), name="d", addrspace=AddrSpace.ALU)
17 Ops.TRUNCMOD dtypes.i32 [6, 16]
18 Ops.CONST dtypes.weakint [] -3
19 Ops.TRUNCDIV dtypes.i32 [6, 18]
20 Ops.CONST dtypes.weakint [] 0
21 Ops.TRUNCMOD dtypes.i32 [6, 20]
22 Ops.PARAM dtypes.u64 [0] ParamArg(slot=-1, dtype=dtypes.u64, vmin_vmax=(0, 18446744073709551615), name="w", addrspace=AddrSpace.ALU)
23 Ops.CONST dtypes.weakint [] 3
24 Ops.TRUNCMOD dtypes.u64 [22, 23]
25 Ops.PARAM dtypes.u32 [0] ParamArg(slot=-1, dtype=dtypes.u32, vmin_vmax=(0, 4294967295), name="x", addrspace=AddrSpace.ALU)
26 Ops.TRUNCDIV dtypes.u32 [25, 11]
27 Ops.TRUNCMOD dtypes.u32 [25, 11]
28 Ops.PARAM dtypes.weakint [0] ParamArg(slot=-1, dtype=dtypes.weakint, vmin_vmax=(0, 100), name="k", addrspace=AddrSpace.ALU)
29 Ops.TRUNCDIV dtypes.weakint [28, 2]
30 Ops.CONST dtypes.weakint [] 4
31 Ops.TRUNCMOD dtypes.i32 [8, 30]
32 Ops.PARAM dtypes.i64 [0] ParamArg(slot=-1, dtype=dtypes.i64, vmin_vmax=(0, 100), name="l", addrspace=AddrSpace.ALU)
33 Ops.CONST dtypes.weakint [] 9223372036854775807
34 Ops.TRUNCDIV dtypes.i64 [32, 33]
35 Ops.SINK dtypes.void [3, 5, 7, 9, 10, 12, 13, 14, 15, 17, 19, 21, 24, 26, 27, 29, 31, 34]
36 Ops.SHR dtypes.u32 [1, 23]
37 Ops.MUL dtypes.u32 [1, 4]
38 Ops.SHR dtypes.u32 [37, 20]
39 Ops.SHR dtypes.i32 [6, 23]
40 Ops.CMPLT dtypes.bool [8, 20]
41 Ops.CONST dtypes.weakint [] -1
42 Ops.MUL dtypes.weakint [4, 41]
43 Ops.ADD dtypes.weakint [2, 42]
44 Ops.CAST dtypes.i32 [43] dtypes.i32
45 Ops.CAST dtypes.i32 [20] dtypes.i32
46 Ops.WHERE dtypes.i32 [40, 44, 45]
47 Ops.ADD dtypes.i32 [8, 46]
48 Ops.SHR dtypes.i32 [47, 23]
49 Ops.CONST dtypes.weakint [] 31
50 Ops.SHR dtypes.i32 [8, 49]
51 Ops.XOR dtypes.i32 [8, 50]
52 Ops.MUL dtypes.i32 [50, 41]
53 Ops.ADD dtypes.i32 [51, 52]
54 Ops.CAST dtypes.u32 [53] dtypes.u32
55 Ops.MUL dtypes.u32 [54, 4]
56 Ops.SHR dtypes.u32 [55, 20]
57 Ops.CAST dtypes.i32 [56] dtypes.i32
58 Ops.XOR dtypes.i32 [57, 50]
59 Ops.ADD dtypes.i32 [58, 52]
60 Ops.CONST dtypes.weakint [] 1171
61 Ops.MUL dtypes.i32 [6, 60]
62 Ops.CONST dtypes.weakint [] 13
63 Ops.SHR dtypes.i32 [61, 62]
64 Ops.MUL dtypes.i32 [11, 63]
65 Ops.MUL dtypes.i32 [64, 41]
66 Ops.ADD dtypes.i32 [6, 65]
67 Ops.MUL dtypes.i32 [8, 60]
68 Ops.SHR dtypes.i32 [67, 62]
69 Ops.ADD dtypes.i32 [68, 52]
70 Ops.MUL dtypes.i32 [11, 69]
71 Ops.MUL dtypes.i32 [70, 41]
72 Ops.ADD dtypes.i32 [8, 71]
73 Ops.CONST dtypes.weakint [] 683
74 Ops.MUL dtypes.i32 [6, 73]
75 Ops.CONST dtypes.weakint [] 11
76 Ops.SHR dtypes.i32 [74, 75]
77 Ops.MUL dtypes.i32 [76, 41]
78 Ops.CONST dtypes.weakint [] 2
79 Ops.SHR dtypes.u32 [55, 78]
80 Ops.CAST dtypes.i32 [79] dtypes.i32
81 Ops.XOR dtypes.i32 [80, 50]
82 Ops.ADD dtypes.i32 [81, 52]
83 Ops.MUL dtypes.i32 [30, 82]
84 Ops.MUL dtypes.i32 [83, 41]
85 Ops.ADD dtypes.i32 [8, 84]
86 Ops.CAST dtypes.i64 [20] dtypes.i64
87 Ops.SINK dtypes.void [36, 38, 39, 48, 59, 63, 66, 69, 72, 17, 77, 21, 24, 26, 27, 29, 85, 86]
88 Ops.SINK dtypes.void [35, 87]

