// Fixed V8, five-bit mantissas and shared binary exponent, 1024 useful terms.
// Stage 1 registers three paired sums. Stage 2 shifts and accumulates.
module direct(
 input clk,rst,valid,first,last,accept,output ready,
 input [47:0] value,input [29:0] weight,input [2:0] sc,
 output reg ov,output reg signed [29:0] total);
 wire signed [13:0] prod [0:5];
 for(genvar j=0;j<6;j=j+1) begin: lanes
  assign prod[j]=$signed(value[8*j+:8])*$signed({1'b0,weight[5*j+:5]});
 end
 reg signed [13:0] a,b,c;
 reg [2:0] e;
 reg f0,l0,v0;
 wire signed [15:0] sub=16'(a)+16'(b)+16'(c);
 wire signed [22:0] wide={{7{sub[15]}},sub};
 wire signed [22:0] term=wide <<< e;
 wire signed [29:0] ext={{7{term[22]}},term};
 assign ready=!rst&&(!ov||accept);
 always @(posedge clk) begin
  if(rst) begin v0<=0;ov<=0;total<=0;end
  else if(ready) begin
   v0<=valid;
   if(valid) begin
    a<=prod[0]+prod[1]; b<=prod[2]+prod[3]; c<=prod[4]+prod[5];
    f0<=first;l0<=last;e<=sc;
   end
   ov<=v0&&l0;
   if(v0) total<=f0?ext:total+ext;
  end
 end
endmodule
