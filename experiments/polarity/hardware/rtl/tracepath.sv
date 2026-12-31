// Scalar lane, external V memory returns the group at pen. D delay matches two accumulation stages.
module tracepath(input clk,rst,valid,first,last,accept,input [95:0] exp6,input [47:0] value,
 output ready,load,done,output [29:0] signed_sum,output [21:0] den,output mismatch);
 wire [29:0] m;
 wire [2:0] sc;
 wire [21:0] dn;
 wire ac,pen,pf,pl;
 reg [21:0] d1,d2;
 split5 enc(clk,rst,valid,first,last,ac,exp6,ready,pen,pf,pl,m,sc,dn);
 corrected calc(clk,rst,pen,pf,pl,accept,ac,value,m,sc,done,signed_sum,d2);
 always @(posedge clk)if(ac)begin d1<=dn;d2<=d1;end
 wire [29:0] a,b,c;
 wire [2:0] r,v;
 direct orig(clk,rst,pen,pf,pl,accept,r[0],value,m,sc,v[0],a);
 signeddot singlecut(clk,rst,pen,pf,pl,accept,r[1],value,m,sc,v[1],b);
 paired paircut(clk,rst,pen,pf,pl,accept,r[2],value,m,sc,v[2],c,d2);
 assign mismatch=r!={3{ac}}||v!={3{done}}||(done&&(signed_sum!=a||a!=b||b!=c));
 assign den=d2;
 assign load=pen&&ac;
endmodule
