module check(
 input clk,rst,valid,first,last,accept,
 input [47:0] value,input [29:0] weight,input [2:0] sc,
 input [21:0] denominator,output [3:0] ready,ov,
 output [29:0] a,b,c,f);
 direct d(clk,rst,valid,first,last,accept,ready[0],value,weight,sc,ov[0],a);
 signeddot s(clk,rst,valid,first,last,accept,ready[1],value,weight,sc,ov[1],b);
 corrected u(clk,rst,valid,first,last,accept,ready[2],value,weight,sc,ov[2],c,denominator);
 paired t(clk,rst,valid,first,last,accept,ready[3],value,weight,sc,ov[3],f,denominator);
endmodule
