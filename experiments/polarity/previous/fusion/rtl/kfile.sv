// Two independent 11-row coefficient files, one loading while the other is read.
module kfile(input clk,wr,ws,rs,input [3:0] w,r,input [191:0] din,output [191:0] dout);
 reg [191:0] ping[0:10],pong[0:10];
 always @(posedge clk) if(wr)begin
  if(ws)pong[w]<=din;else ping[w]<=din;
 end
 assign dout=rs?pong[r]:ping[r];
endmodule
