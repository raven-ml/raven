# tolk D80 golden=2dcfaa71566b0c12a3214025ba25c7a5
program	call	var_vals	bufs	args	ops	lds	mem
add	0	-	%1 %2 %3	%1 %2 %3	16	192	192
sum	0	-	%1 %2	%1 %2	28	144	144
two_outputs	0	-	%1 %2	%1 %2	16	128	128
two_outputs	1	-	%1 %2	%1 %2	16	128	128
assign	0	-	%1	%1	16	128	128
custom_kernel	0	-	%1 %2	%1 %2	16	128	128
custom_kernel	1	-	%1 %2	%1 %2	16	128	128
custom_kernel	2	-	%1 %2	%1 %2	16	128	128
custom_kernel_scalar	0	n=5	%1 %3	%1 5 %3	4	32	32
custom_kernel_scalar	1	n=5	%1 %2	%1 %2	4	32	32
precompiled_scalar	0	v=3	%1 %2	%1 %2 3 0 3	3	24	24
copy	0	-	%1 %2	-	0	64	64
copy	1	-	%1 %2	%1 %2	16	128	128
copy_view	0	-	%1 %2	-	0	128	128
copy_view	1	-	%1 %2	%1 %2 0 2	32	256	256
copy_big	0	-	%1 %2	-	0	1048576	1048576
copy_big	1	-	%1 %2	%1 %2 0 16384	1048576	2097152	2097152
copy_variable	0	v=3	%1 %3	%1 3 %3 0 5	10	80	80
copy_variable	1	v=3	%1 %2	-	0	40	40
copy_variable	2	v=3	%1 %3	%1 %3 0 3	3	24	24
variable_shrink	0	v=3	%1 %3	%1 %3 0 3	3	24	24
variable_two	0	v=4 w=7	%1 %3	%1 %3 0 4	4	32	32
variable_two	1	v=4 w=7	%1 %3	%1 %3 0 7	7	56	56
