// Signed control with the same pipeline cut.
module signeddot(
 input clk,rst,valid,first,last,accept,output ready,
 input [47:0] value,input [29:0] weight,input [2:0] sc,
 output reg ov,output reg [29:0] total);
 wire signed [15:0] p[0:5];
 for(genvar j=0;j<6;j=j+1)begin: lanes
   assign p[j]=$signed(value[8*j+:8])*$signed({1'b0,weight[5*j+:5]});
 end
 reg [15:0] dot;
 reg [2:0] e;
 reg f0,l0,v0;
 wire [29:0] ext={{14{dot[15]}},dot} << e;
 assign ready=!rst&&(!ov||accept);
 always @(posedge clk)begin
   if(rst)begin v0<=0;ov<=0;total<=0;end
   else if(ready)begin
    v0<=valid;
    if(valid)begin
     dot<=p[0]+p[1]+p[2]+p[3]+p[4]+p[5];
     f0<=first;l0<=last;e<=sc;
    end
    ov<=v0&&l0;
    if(v0) total<=f0?ext:total+ext;
   end
 end
endmodule
