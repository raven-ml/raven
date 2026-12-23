# tolk D738 golden=8f61cb6bdc4a2affad05235342086c87
case	src	render	simplified
variable	0	a	a
bound_variable	1	a	a
param	2	p0	p0
named_param	3	w	w
empty_name_param	4	p4	p4
buffer	5	b3	b3
local_buffer	6	b5	b5
named_buffer	7	smem	smem
alloc	8	a2	a2
named_alloc	9	scratch	scratch
after	10	b0	b0
extern	11	e2	e2
extern_variable	12	e3	e3
special	13	gidx0	gidx0
range	14	r0	r0
range_of_parts	15	r1_2	r1_2
range_negative	16	rm1	rm1
range_typed	17	r3	r3
loop	18	loop3	loop3
loop_of_parts	19	loop5_6	loop5_6
int	20	3	3
negative_int	21	-3	-3
big_int	22	1180591620717411303424	1180591620717411303424
float	23	1.5	1.5
whole_float	24	3.0	3.0
negative_zero	25	-0.0	-0.0
tenth	26	0.1	0.1
large_float	27	1e+16	1e+16
small_float	28	1e-05	1e-05
inf	29	inf	inf
negative_inf	30	-inf	-inf
nan	31	nan	nan
true	32	True	True
false	33	False	False
invalid	34	Invalid	Invalid
typed_int	35	3	3
typed_half	36	1.5	1.5
typed_bool_to_int	37	1	1
forced_cast_of_float	38	3.7	3
forced_cast_of_bool	39	True	1
forced_cast_to_bool	40	0	False
cast_of_typed_constant	41	(i64)(3)	3
cast_to_int	42	(i32)(a)	(i32)(a)
cast_to_long	43	(i64)(a)	(i64)(a)
cast_to_uchar	44	(u8)(a)	(u8)(a)
cast_to_bool	45	(bool)(a)	True
cast_to_half	46	(f16)(x)	(f16)(x)
cast_to_bfloat16	47	(bf16)(x)	(bf16)(x)
cast_to_fp8	48	(fp8e4m3)(x)	(fp8e4m3)(x)
cast_to_weakint	49	(weakint)(x)	(weakint)(x)
cast_of_sum	50	(i32)((a+b))	(i32)((b+a))
neg	51	(-a)	(-a)
neg_of_negative	52	(--3)	3
neg_of_sum	53	(-(a+b))	(-(b+a))
reciprocal	54	(1/x)	(1/x)
max	55	max(a, b)	max(b, a)
max_of_sums	56	max((a+b), (b+c))	max((b+c), (b+a))
mulacc	57	(a*b+c)	(a*b+c)
mulacc_of_sums	58	((a+b)*b+(b+c))	((b+a)*b+(b+c))
where	59	(a if g else b)	(a if g else b)
where_of_comparison	60	((a+c) if (a<b) else b)	((c+a) if (a<b) else b)
cdiv	61	truncdiv(a, b)	truncdiv(a, b)
cmod	62	truncmod(a, b)	truncmod(a, b)
add	63	(a+b)	(b+a)
sub	64	(a-b)	(a-b)
mul	65	(a*b)	(b*a)
floordiv	66	(a//b)	(a//b)
floormod	67	(a%b)	(a%b)
shl	68	(a<<b)	(a<<b)
shr	69	(a>>b)	(a>>b)
and	70	(a&b)	(b&a)
or	71	(a|b)	(b|a)
xor	72	(a^b)	(b^a)
cmplt	73	(a<b)	(a<b)
cmpne	74	(a!=b)	(a!=b)
add_of_negative	75	(a+-3)	(a+-3)
sub_of_negative	76	(a--3)	(a--3)
add_left	77	(a+b+c)	(c+(b+a))
add_right	78	(a+(b+c))	(a+(b+c))
sub_left	79	(a-b-c)	(a-b-c)
sub_right	80	(a-(b-c))	(a-(b-c))
sub_of_add	81	(a-(b+c))	(a-(b+c))
add_of_sub	82	(a-b+c)	(c+(a-b))
mul_of_floordiv	83	(a//b*c)	(c*(a//b))
floordiv_of_mul	84	(a//(b*c))	(a//(b*c))
floormod_left	85	(a%b%c)	(a%b%c)
shl_of_shr	86	(a>>b<<c)	(a>>b<<c)
shr_right	87	(a>>(b<<c))	(a>>(b<<c))
add_of_mul_left	88	(a*b+c)	(c+b*a)
add_of_mul_right	89	(a+b*c)	(a+b*c)
mul_of_add_left	90	((a+b)*c)	(c*(b+a))
mul_of_add_right	91	(a*(b+c))	(a*(b+c))
shl_of_add	92	(a+b<<b-c)	(b+a<<b-c)
add_of_shl	93	((a<<b)+c)	(c+(a<<b))
and_of_shift	94	(a>>b&b<<c)	(b<<c&a>>b)
shift_of_and	95	((a&b)>>c)	((b&a)>>c)
xor_of_and	96	(a&b^b&c)	(b&c^b&a)
and_of_xor	97	((a^b)&c)	(c&(b^a))
or_of_xor	98	(a^b|b^c)	(b^c|b^a)
xor_of_or	99	(a^(b|c))	(a^(b|c))
or_of_everything	100	(a*b+c<<a&b^c|a)	(a|c^b&c+b*a<<a)
cmplt_of_add	101	((a+b)<c)	((b+a)<c)
cmpne_of_mul	102	(a!=(b*c))	(a!=(b*c))
and_of_comparisons	103	((a<b)&(b!=c))	((a<b)&(b!=c))
add_of_comparison	104	((a<b)+c)	(c+(a<b))
comparison_of_comparison	105	((a<b)!=g)	((a<b)!=g)
mul_of_max	106	(max(a, b)*c)	(c*max(b, a))
mul_of_where	107	((a if g else b)*c)	(c*(a if g else b))
add_of_cast	108	((i32)(a)+(i32)(b))	((i32)(a)+(i32)(b))
float_arithmetic	109	(x*2.5+(1/y))	(x*2.5+(1/y))
reshape	110	p0.reshape((4,8))	p0.reshape((4,8))
reshape_flat	111	p0.reshape((4,8)).reshape((32,))	p0
reshape_to_scalar	112	p3.reshape(())	p3.reshape(())
expand	113	p4.reshape((4,1)).reshape((4,)).expand((8,)).permute((1, 0))	p4.expand((8,)).permute((1, 0))
permute	114	p0.reshape((4,8)).permute((1, 0))	p0.reshape((4,8)).permute((1, 0))
permute_three	115	p5.reshape((2,3,4)).permute((2, 0, 1))	p5.reshape((2,3,4)).permute((2, 0, 1))
permute_one	116	p1	p1
flip	117	p0.reshape((4,8)).permute((1, 0)).reshape((8,1,4)).pad(((0, 8),(0, 7),(0, 4))).reshape((56,4)).pad(((7, 64),(0, 4))).reshape((8,8,4)).permute((1, 0, 2)).reshape((64,4)).shrink(((7, 56),(0, 4))).reshape((8,7,4)).shrink(((0, 8),(0, 1),(0, 4))).reshape((8,4)).permute((1, 0))	p0.reshape((4,8)).permute((1, 0)).reshape((8,1,4)).pad(((0, 8),(0, 7),(0, 4))).reshape((56,4)).pad(((7, 64),(0, 4))).reshape((8,8,4)).permute((1, 0, 2)).reshape((64,4)).shrink(((7, 56),(0, 4))).reshape((8,7,4)).shrink(((0, 8),(0, 1),(0, 4))).reshape((8,4)).permute((1, 0))
flip_all	118	p0.reshape((4,8)).reshape((4,1,8)).pad(((0, 4),(0, 3),(0, 8))).reshape((12,8)).pad(((3, 16),(0, 8))).reshape((4,4,8)).permute((1, 0, 2)).reshape((16,8)).shrink(((3, 12),(0, 8))).reshape((4,3,8)).shrink(((0, 4),(0, 1),(0, 8))).reshape((4,8)).permute((1, 0)).reshape((8,1,4)).pad(((0, 8),(0, 7),(0, 4))).reshape((56,4)).pad(((7, 64),(0, 4))).reshape((8,8,4)).permute((1, 0, 2)).reshape((64,4)).shrink(((7, 56),(0, 4))).reshape((8,7,4)).shrink(((0, 8),(0, 1),(0, 4))).reshape((8,4)).permute((1, 0))	p0.reshape((4,1,8)).pad(((0, 4),(0, 3),(0, 8))).reshape((12,8)).pad(((3, 16),(0, 8))).reshape((4,4,8)).permute((1, 0, 2)).reshape((16,8)).shrink(((3, 12),(0, 8))).reshape((4,3,8)).shrink(((0, 4),(0, 1),(0, 8))).reshape((4,8)).permute((1, 0)).reshape((8,1,4)).pad(((0, 8),(0, 7),(0, 4))).reshape((56,4)).pad(((7, 64),(0, 4))).reshape((8,8,4)).permute((1, 0, 2)).reshape((64,4)).shrink(((7, 56),(0, 4))).reshape((8,7,4)).shrink(((0, 8),(0, 1),(0, 4))).reshape((8,4)).permute((1, 0))
pad	119	p0.reshape((4,8)).pad(((0, 6),(1, 12)))	p0.reshape((4,8)).pad(((0, 6),(1, 12)))
pad_one	120	p1.pad(((1, 34),))	p1.pad(((1, 34),))
shrink	121	p0.reshape((4,8)).shrink(((0, 2),(1, 2)))	p0.reshape((4,8)).shrink(((0, 2),(1, 2)))
shrink_one	122	p1.shrink(((2, 28),))	p1.shrink(((2, 28),))
movements_chained	123	p0.reshape((4,8)).permute((1, 0)).reshape((32,)).shrink(((0, 16),))	p0.reshape((4,8)).permute((1, 0)).reshape((32,)).shrink(((0, 16),))
index	124	[r0]	[r0]
index_of_sum	125	[r0*8+r1]	[r0*8+r1]
index_twice	126	[r0][r1]	[r0][r1]
index_of_where	127	[a if g else b]	[a if g else b]
index_of_cast	128	[(i32)(a)]	[(i32)(a)]
index_of_neg	129	[-a]	[-a]
index_of_max	130	[max(a, b)]	[max(b, a)]
index_of_comparison	131	[a<b]	[a<b]
index_of_stack	132	[{a,b}]	[{a,b}]
stage	133	[r0][r1+1]	[r0][r1+1]
load	134	p1[r0]	p1[r0]
load_of_sum	135	p1[r0+r1]	p1[r0+r1]
load_of_movement	136	p0.reshape((4,8))[r0][r1]	p0.reshape((4,8))[r0][r1]
load_after	137	b0[r1]	b0[r1]
gated_load	138	(p1[r0] if (r0<a) else 0.0)	(p1[r0] if (r0<a) else 0.0)
add_of_loads	139	(p1[r0]+p0.reshape((4,8))[r0][r1])	(p1[r0]+p0.reshape((4,8))[r0][r1])
stack	140	{a,b}	{a,b}
stack_empty	141	{}	{}
stack_same	142	{0,0,0}	{0,0,0}
stack_different	143	{0,1,2}	{0,1,2}
stack_of_sums	144	{(a+b),(b*c)}	{(b+a),(b*c)}
shared	145	((a+b)*(a+b))	((b+a)*(b+a))
