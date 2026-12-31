// Same register cut as direct. Correction below bit 7 is always zero.
module paired(
 input clk,rst,valid,first,last,accept,output ready,
 input [47:0] value,input [29:0] weight,input [2:0] sc,
 output reg ov,output [29:0] total,input [21:0] denominator);
 wire [47:0] u=value^48'h808080808080;
 wire [13:0] p[0:5];
 for(genvar j=0;j<6;j=j+1)begin: lanes
   assign p[j]=u[8*j+:8]*weight[5*j+:5];
 end
 reg [13:0] a,b,c;
 reg [2:0] e;
 reg f0,l0,v0;
 reg [29:0] sum;
 wire [15:0] dot=16'(a)+16'(b)+16'(c);
 wire [29:0] ext={14'd0,dot} << e;
 assign total={sum[29:7]-{1'b0,denominator},sum[6:0]};
 assign ready=!rst&&(!ov||accept);
 always @(posedge clk)begin
   if(rst)begin v0<=0;ov<=0;sum<=0;end
   else if(ready)begin
    v0<=valid;
    if(valid)begin
     a<=p[0]+p[1];b<=p[2]+p[3];c<=p[4]+p[5];
     f0<=first;l0<=last;e<=sc;
    end
    ov<=v0&&l0;
    if(v0) sum<=f0?ext:sum+ext;
   end
 end
endmodule
