
// Independent one-entry phase buffers and elastic output. Tag mismatch
// stops progress until reset. Tags must be unique for outstanding pairs.
module reduce #(parameter LANES=4, GUARD=0)(
 input clk,rst, input av,bv, output ar,br,
 input [15:0] atag,btag, input [LANES*16-1:0] a,b,
 output reg valid, input ready, output reg [15:0] tag,
 output reg [LANES*16-1:0] z, output fault);
 reg [LANES*16-1:0] aa,bb;
 reg [15:0] ta,tb;
 reg ha,hb;
 wire [LANES*16-1:0] result;
 for(genvar i=0;i<LANES;i=i+1) begin: lane
  wire [15:0] ai=aa[i*16+:16];
  wire [15:0] bi=bb[i*16+:16];
  wire [15:0] zz;
  code_pair core(ai,bi,zz);
  if(GUARD!=0) begin: selective
   // Signed 8-bit sum. Both reconstructed halves are in [-30,+30].
   wire signed [7:0] sum=$signed(zz[7:0])+$signed(zz[15:8]);
   wire hit=(&ai[3:0])||(&ai[11:8])||(&bi[7:4])||(&bi[15:12]);
   assign result[i*16+:16]={hit&&(sum>=8'sd14),zz[14:0]};
  end else begin: direct assign result[i*16+:16]=zz; end
 end
 assign fault=ha&&hb&&(ta!=tb);
 wire advance=!valid||ready;
 wire join_now=ha&&hb&&!fault&&advance;
 assign ar=!rst&&(!ha||join_now);
 assign br=!rst&&(!hb||join_now);
 always @(posedge clk) begin
   if(rst) begin ha<=0; hb<=0; valid<=0; end
   else begin
    if(ar) begin ha<=av; if(av) begin aa<=a; ta<=atag; end end
    if(br) begin hb<=bv; if(bv) begin bb<=b; tb<=btag; end end
    if(advance) begin
     valid<=join_now;
     if(join_now) begin z<=result; tag<=ta; end
    end
   end
 end
endmodule
