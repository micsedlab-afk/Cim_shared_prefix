// Exact signed result. The supplied denominator is the existing aligned tile sum.
// Keys share a single nonnegative weight sum across all value columns.
module corrected(
 input clk,rst,valid,first,last,accept,output ready,
 input [47:0] value,input [29:0] weight,input [2:0] sc,
 output ov,output [29:0] total,input [21:0] denominator);
 wire [29:0] u;
 offsetdot core(clk,rst,valid,first,last,accept,ready,
                 value^48'h808080808080,weight,sc,ov,u);
 assign total={u[29:7]-{1'b0,denominator},u[6:0]};
endmodule
