set top $::env(TOP)
set corner $::env(CORNER)
set period $::env(PERIOD)
set dir build/$top
set out results/$top/${corner}_${period}
set pre [expr {$corner eq "TT" ? "" : "${corner}_"}]
read_lef pdk/asap7_tech_1x_201209.lef
read_lef pdk/asap7sc7p5t_28_R_1x_220121a.lef
foreach n {INVBUF SIMPLE SEQ AO OA} {read_liberty pdk/${pre}$n.lib}
read_verilog $dir/post.v
link_design $top
source scripts/constraints.tcl
set_propagated_clock [all_clocks]
read_spef $dir/post.spef
report_units
check_setup -verbose
report_parasitic_annotation -report_unannotated > $out.annotation
foreach mode {max min} {
 report_checks -path_delay $mode -fields {capacitance slew fanout input_pin net} -format full_clock_expanded -digits 4 -group_path_count 3 > $out.$mode
 report_worst_slack -$mode -digits 4
 report_tns -$mode -digits 4
}
report_check_types -max_slew -max_capacitance -violators -digits 4 > $out.electrical
report_clock_min_period
