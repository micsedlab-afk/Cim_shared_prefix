module kfile(input clk,rst,advance,final_query,wr,ws,input [3:0] w,input [191:0] din,output [191:0] dout);
 reg [191:0] ping[0:10],pong[0:10];
 reg [21:0] sel;
 always @(posedge clk)begin
  if(wr)begin
   if(ws)pong[w]<=din;else ping[w]<=din;
  end
  if(rst)sel<=22'd1;
  else if(advance)begin
   sel[10:1]<=sel[9:0];sel[21:12]<=sel[20:11];
   sel[0]<=final_query?sel[21]:sel[10];
   sel[11]<=final_query?sel[10]:sel[21];
  end
 end
 wire [191:0] a[0:11];
 assign a[0]=0;
 for(genvar j=0;j<11;j=j+1)begin: bitrow
  assign a[j+1]=a[j]|(ping[j]&{192{sel[j]}})|(pong[j]&{192{sel[j+11]}});
 end
 assign dout=a[11];
endmodule
