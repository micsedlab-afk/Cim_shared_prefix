module boundary(
  input clk, rst, valid, input [63:0] signs, mask, output [63:0] encoded,
  input [15:0] codes, q, k, input [2:0] shift, output ov, clip, output [15:0] logit
);
  polarity enc(clk,signs,mask,encoded);
  linearcode dec(clk,rst,1'b1,valid,codes,q,k,shift,ov,clip,logit);
endmodule
