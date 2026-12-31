set top $::env(TOP)
set dir build/$top
set out results/$top
file mkdir $out
file mkdir $dir
read_lef pdk/asap7_tech_1x_201209.lef
read_lef pdk/asap7sc7p5t_28_R_1x_220121a.lef
foreach n {INVBUF SIMPLE SEQ AO OA} {read_liberty pdk/SS_${n}.lib}
read_verilog netlists/$top.v
link_design $top
report_units
create_clock -period 1350 -name core [get_ports clk]
set_clock_uncertainty -setup 50 [get_clocks core]
set_clock_uncertainty -hold 15 [get_clocks core]
set inp [all_inputs -no_clocks]
set_input_delay -max 150 -clock core $inp
set_input_delay -min 70 -clock core $inp
set_output_delay -max 150 -clock core [all_outputs]
set_output_delay -min -40 -clock core [all_outputs]
set_input_transition 20 $inp
set_load 2 [all_outputs]
initialize_floorplan -die_area {0 0 40 40} -core_area {2 2 38 38} -site asap7sc7p5t
source pdk/make_tracks.tcl
source pdk/setRC.tcl
set_routing_layers -signal M2-M7 -clock M4-M7
set_global_routing_layer_adjustment M2-M7 0.25
source pdk/global_connect.tcl
tapcell -distance 25 -tapcell_master TAPCELL_ASAP7_75t_R -endcap_master TAPCELL_ASAP7_75t_R
global_connect
source pdk/grid_strategy-M1-M2-M5-M6.tcl
pdngen
global_placement -skip_io -density 0.54
place_pins -hor_layers M4 -ver_layers M5
global_placement -density 0.54
estimate_parasitics -placement
repair_design
detailed_placement
check_placement -verbose
clock_tree_synthesis -buf_list {BUFx4_ASAP7_75t_R BUFx8_ASAP7_75t_R} -root_buf BUFx8_ASAP7_75t_R -sink_clustering_enable
set_propagated_clock [all_clocks]
detailed_placement
estimate_parasitics -placement
if {$top eq "polarity"} {repair_timing -setup -hold -hold_margin 5 -max_buffer_percent 90} else {repair_timing -setup -hold -hold_margin 35}
detailed_placement
check_placement -verbose
global_connect
write_db $dir/cts.odb
global_route -congestion_iterations 35 -guide_file $dir/route.guide
estimate_parasitics -global_routing
report_worst_slack -max
report_worst_slack -min
write_db $dir/gr.odb
detailed_route -output_drc $out/drc.rpt -output_maze $dir/maze.log -droute_end_iter 32 -verbose 1
write_db $dir/dr.odb
write_def $dir/routed.def
write_verilog $dir/post.v
puts "ROUTED [design_is_routed]"
extract_parasitics -ext_model_file pdk/rcx_patterns.rules
write_spef $dir/post.spef
read_spef $dir/post.spef
report_design_area_metrics
report_design_area
check_setup -verbose
report_checks -path_delay max -fields {capacitance slew fanout input_pin net} -digits 4 -group_path_count 3 > $out/setup.rpt
report_checks -path_delay min -fields {capacitance slew fanout input_pin net} -digits 4 -group_path_count 3 > $out/hold.rpt
report_check_types -max_slew -max_capacitance -violators > $out/electrical.rpt
report_clock_min_period
report_worst_slack -max -digits 4
report_worst_slack -min -digits 4
report_tns -digits 4
