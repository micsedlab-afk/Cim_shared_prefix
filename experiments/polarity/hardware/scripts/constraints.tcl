create_clock -period $period -name core [get_ports clk]
set_clock_uncertainty -setup 50 [get_clocks core]
set_clock_uncertainty -hold 15 [get_clocks core]
set inp [all_inputs -no_clocks]
set_input_delay -max 150 -clock core $inp
set_input_delay -min 70 -clock core $inp
set_output_delay -max 150 -clock core [all_outputs]
set_output_delay -min -40 -clock core [all_outputs]
set_input_transition 20 $inp
set_load 2 [all_outputs]
