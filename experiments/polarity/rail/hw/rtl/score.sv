// Four unsigned ADCs, in order ++, +-, -+, -- from the low nibble up.
// All payload registers freeze on !step. Only valid state is reset.
module frontend #(parameter integer FIX=1) (
 input clk,rst,step,valid,input [15:0] codes,q,k,input [2:0] boost,shift,
 output ov,output reg signed [15:0] logit,output reg clip);
 wire [4:0] x[0:3];
 for(genvar j=0;j<4;j++)begin:recode
  wire [3:0] c=codes[4*j+:4];
  assign x[j]=(FIX!=0 && (&c)) ? 5'd15+{2'b0,boost} : {1'b0,c};
 end
 reg [5:0] pos,neg;
 reg signed [6:0] z1,z2;
 reg [15:0] ll,lh,hl,hh;
 reg [16:0] mid;
 reg [31:0] gbase,g;
 reg signed [23:0] lo,hi;
 reg signed [39:0] raw,scaled;
 reg [2:0] s0,s1,s2,s3,s4;
 reg [6:0] v;
 wire signed [25:0] outval=scaled[39:14];
 // The low bit in outval is the rounding bit. Ties go toward positive infinity.
 wire signed [25:0] rounded=(outval >>> 1)+$signed({25'd0,outval[0]});
 always @(posedge clk)begin
  if (rst) v<=0;else if(step) v<={v[5:0],valid};
  if(step)begin
   pos<={1'b0,x[0]}+{1'b0,x[3]};neg<={1'b0,x[1]}+{1'b0,x[2]};
   ll<=q[7:0]*k[7:0];lh<=q[7:0]*k[15:8];hl<=q[15:8]*k[7:0];hh<=q[15:8]*k[15:8];s0<=shift;
   mid<={1'b0,lh}+{1'b0,hl};gbase<={hh,ll};z1<=$signed({1'b0,pos})-$signed({1'b0,neg});s1<=s0;
   g<=gbase+{7'b0,mid,8'b0};z2<=z1;s2<=s1;
   lo<=z2*$signed({1'b0,g[15:0]});hi<=z2*$signed({1'b0,g[31:16]});s3<=s2;
   raw<=$signed({{16{lo[23]}},lo})+$signed({hi,16'd0});s4<=s3;
   scaled<=raw >>> s4;
   clip<=rounded<=-32768 || rounded>32767;
   logit<=rounded < -32768 ? 16'h8000 : rounded>32767 ? 16'h7fff : rounded[15:0];
  end
 end
 assign ov=v[6];
endmodule
module railcode(input clk,rst,step,valid,input [15:0] codes,q,k,input [2:0] boost,shift,output ov,clip,output [15:0] logit);
 frontend #(.FIX(1)) impl(clk,rst,step,valid,codes,q,k,boost,shift,ov,logit,clip);
endmodule
module linearcode(input clk,rst,step,valid,input [15:0] codes,q,k,input [2:0] shift,output ov,clip,output [15:0] logit);
 frontend #(.FIX(0)) impl(clk,rst,step,valid,codes,q,k,3'd0,shift,ov,logit,clip);
endmodule
module both(input clk,rst,step,valid,input [15:0] codes,q,k,input [2:0] boost,shift,output ov,clip,ov0,clip0,output [15:0] logit,logit0);
 railcode a(clk,rst,step,valid,codes,q,k,boost,shift,ov,clip,logit);
 linearcode b(clk,rst,step,valid,codes,q,k,shift,ov0,clip0,logit0);
endmodule
