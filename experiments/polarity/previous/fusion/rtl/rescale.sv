// Inputs are signed bytes in [-30,30]. Coefficients unsigned, 4 integer bits.
// q includes the converter step / sqrt(128). Output signed with 9 fraction bits.
module rescale #(parameter B=16)(
 input clk,en,input [15:0] z,input [2*B-1:0] qs,ks,
 output reg signed [15:0] logit,output reg clip);
 localparam D=2*B+8, S=2*(B-4)-9;
 reg [2*B-1:0] g0,g1;
 reg signed [7:0] a,b;
 reg signed [D-1:0] y0,y1;
 reg signed [D:0] accum;
 wire signed [D:0] quant=accum >>> S;
 always @(posedge clk) if(en) begin
   g0<=qs[B-1:0]*ks[B-1:0];g1<=qs[2*B-1:B]*ks[2*B-1:B];
   a<=z[7:0];b<=z[15:8];
   y0<=a*$signed({1'b0,g0});y1<=b*$signed({1'b0,g1});
   accum<=$signed({y0[D-1],y0})+$signed({y1[D-1],y1})+((D+1)'(1)<<<(S-1));
   clip<=quant>32767||quant< -32768;
   logit<=quant>32767?16'sh7fff:quant< -32768?16'sh8000:quant[15:0];
 end
endmodule
