// Fixed-point front end, units of 1/63488. One common stall for all stages.
// Stage 1 parallel comparisons. Stage 2 round 6 mantissas and sum.
// Stage 3 aligns payload with the running integer denominator.
module split5(
 input clk,rst,valid,first,last,accept,input [95:0] exp6,
 output ready,output reg ov,ofirst,olast,output reg [29:0] weights,
 output reg [2:0] sc,output reg [21:0] denom);
 wire [6:0] hit;
 for(genvar b=0;b<7;b=b+1) begin: threshold
  wire [5:0] over;
  for(genvar k=0;k<6;k=k+1) begin: lane
   assign over[k]=exp6[k*16+:16]>(16'd496<<b);
  end
  assign hit[b]=|over;
 end
 // Thermometer to binary.
 wire [2:0] shift={hit[3],(hit[1]&&!hit[3])|hit[5],
  (hit[0]&&!hit[1])|(hit[2]&&!hit[3])|(hit[4]&&!hit[5])|hit[6]};
 reg [95:0] x;
 reg [2:0] e,ee;
 reg v1,f1,l1,v2,f2,l2;
 wire [29:0] m;
 for(genvar k=0;k<6;k=k+1) begin: quant
  wire [5:0] down=6'(x[16*k+:16]>>(3+int'(e)));
  assign m[5*k+:5]=down[5:1]+{4'b0,down[0]};
 end
 wire [7:0] count={3'b0,m[4:0]}+{3'b0,m[9:5]}+{3'b0,m[14:10]}+
                  {3'b0,m[19:15]}+{3'b0,m[24:20]}+{3'b0,m[29:25]};
 reg [7:0] s;
 reg [29:0] mm;
 assign ready=!rst&&(!ov||accept);
 always @(posedge clk) begin
  if(rst) begin v1<=0;v2<=0;ov<=0;denom<=0;end
  else if(ready) begin
   v1<=valid;
   if(valid)begin f1<=first;l1<=last;x<=exp6;e<=shift;end
   v2<=v1;
   if(v1)begin f2<=f1;l2<=l1;ee<=e;mm<=m;s<=count;end
   ov<=v2;
   if(v2)begin
    ofirst<=f2;olast<=l2;sc<=ee;weights<=mm;
    denom<=(f2?22'b0:denom)+({14'b0,s}<<ee);
   end
  end
 end
endmodule
