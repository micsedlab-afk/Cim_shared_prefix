// One write row = 96 consecutive keys of one query, padded to 1056.
// Outputs 16 queries x six keys, final output has only four useful keys.
// External synchronous 512x64 banks hold read outputs while ren=0.
module early(
 input [31:0] qcoef,input [191:0] kcoef,input kv,output kr,
 output [7:0] kstep,output [3:0] iq,iwave,output sample,clip,
 output reg [255:0] maxima, 
 input clk,rst,av,bv,take, input [15:0] atag,btag,
 input [1535:0] a,b, input [1535:0] rd,
 output ar,br,fault,wen,ren,ov,output [8:0] wa,
 output [215:0] ra,output [1535:0] wd,result,
 output reg [7:0] row,output [5:0] keep);
 reg [3:0] wq,part;
 reg warm,valid,iswarm;
 reg [7:0] t;
 reg ws,rs;
 reg [1:0] full;
 reg [15:0] expected;
 wire [15:0] tag;
 wire v,mis;
 wire [1535:0] z,raw;
 reg [3:0] sv;
 reg [3:0] qi,pi,wave;
 reg [7:0] load;
 reg ks,cs;
 reg [1:0] valid_k;
 wire bad=v&&(tag!=expected);
 wire move=!sv[3]||!full[ws];
 wire ready=!rst&&move&&valid_k[cs]&&!bad;
 reduce #(.LANES(96)) u(clk,rst,av,bv,ar,br,atag,btag,a,b,v,ready,tag,raw,mis);
 assign fault=mis||bad;
 assign wen=!rst&&sv[3]&&!full[ws];
 assign wa={ws,wq,part};
 assign sample=ready&&v;
 assign iq=qi;assign iwave=wave;assign kr=!rst&&!valid_k[ks];assign kstep=load;
 always @(posedge clk)begin
  if(rst)begin
   ks<=0;cs<=0;sv<=0;qi<=0;pi<=0;wave<=0;load<=0;valid_k<=0;expected<=0;
  end else begin
   if(kr&&kv)begin
    if(load==170)begin load<=0;valid_k[ks]<=1;ks<=!ks;end
    else load<=load+1;
   end
   if(move)sv<={sv[2:0],sample};
   if(sample)begin
    expected<=expected+1'b1;
    if(pi==10)begin
     pi<=0;qi<=qi+1'b1;
     if(qi==15)begin valid_k[cs]<=0;cs<=!cs;wave<=wave+1'b1;end
    end else pi<=pi+1'b1;
   end
  end
 end
 wire [95:0] over;
 assign clip=wen&&(|over);
 for(genvar b0=0;b0<16;b0=b0+1)begin: cols
  wire [191:0] local_k;
  kfile store(clk,rst,sample,qi==15,kr&&kv&&load[3:0]==4'(b0),ks,load[7:4],kcoef,local_k);
  for(genvar k=0;k<6;k=k+1)begin: rsc
   localparam N=6*b0+k;
   rescale #(.B(16)) sc(clk,move,raw[16*N+:16],qcoef,local_k[k*32+:32],z[16*N+:16],over[N]);
  end
 end
 reg signed [15:0] peaks[0:31];
 wire signed [15:0] top;
 maxrow rowmax(clk,z,part==10,top);
 // Four arithmetic stages run every cycle, with matched valid and write metadata.
 reg [3:0] valid_peak,zero_part,last_in_slot;
 reg [4:0] id[0:3];
 reg [1:0] committed;
 always @(posedge clk)begin
  if(rst)begin valid_peak<=0;committed<=0;end
  else begin
   valid_peak<={valid_peak[2:0],wen};
   zero_part<={zero_part[2:0],part==0};
   last_in_slot<={last_in_slot[2:0],part==10&&wq==15};
   id[0]<={ws,wq};
   for(integer z0=1;z0<4;z0=z0+1)id[z0]<=id[z0-1];
   if(valid_peak[3]&&last_in_slot[3])committed[id[3][4]]<=1;
   if(ren&&!warm&&t==170)committed[rs]<=0;
  end
 end
 always @(posedge clk)begin
  if(valid_peak[3]&&(zero_part[3]||top>peaks[id[3]]))peaks[id[3]]<=top;
  if(ren)for(integer l=0;l<16;l=l+1)maxima[l*16+:16]<=peaks[{rs,4'(l)}];
 end
 // Offset by 3*(q%8) for all queries. Upper group adds one word.
 wire [1535:0] alignz=wq[3]?{z[1471:0],z[1535:1472]}:z;


 assign ov=valid&&!iswarm;
 wire advance=!ov||take;
 assign ren=!rst&&full[rs]&&committed[rs]&&advance;
 assign keep=(row==170)?6'h0f:6'h3f;
 wire [6:0] j=t[7:1];
 wire [6:0] jp=j+{6'b0,t[0]};
 reg [2:0] rot,rotp;
 for(genvar k=0;k<8;k=k+1) begin: group
  wire [2:0] src=k[2:0]-wq[2:0];
  assign wd[192*k+:192]=alignz[{1'b0,src,7'b0}+{2'b0,src,6'b0}+:192];
  wire [2:0] qp=k[2:0]-jp[2:0];
  wire [2:0] q=k[2:0]-j[2:0];
  // Warm uses lane 1 for B word 0. Unused read lanes stay in the read slot.
  assign ra[27*k+:9]={rs,t[0],qp,j[6:3]};
  assign ra[27*k+9+:9]={rs,(warm||t[0]),qp,jp[6:3]};
  assign ra[27*k+18+:9]={rs,!t[0],q,j[6:3]};
  wire [2:0] i=k[2:0]+rot;
  wire [2:0] ip=k[2:0]+rotp;
  wire [10:0] basep={1'b0,ip,7'b0}+{2'b0,ip,6'b0};
  wire [10:0] basei={1'b0,i,7'b0}+{2'b0,i,6'b0};
  wire [63:0] x=rd[basep+:64];
  wire [63:0] y=rd[basep+11'd64+:64];
  wire [63:0] zz=rd[basei+11'd128+:64];
  reg [31:0] ac;
  reg [63:0] bc;
  always @(posedge clk) if(!rst&&advance&&valid) begin
   if(iswarm||row[0]) bc<=y;
   else begin ac<=y[63:32];bc[31:0]<=zz[63:32];end
  end
  assign result[96*k+:96]=row[0]?{zz,ac}:{y[31:0],x};
  assign result[96*(k+8)+:96]=row[0]?{x,bc[31:0]}:{zz[31:0],bc};
 end
 always @(posedge clk) begin
  if(rst) begin
   full<=0;ws<=0;rs<=0;wq<=0;part<=0;
   warm<=1;valid<=0;iswarm<=0;t<=0;row<=0;rot<=0;rotp<=0;
  end else begin
   if(wen) begin
    if(part==10) begin
     part<=0;wq<=wq+1'b1;
     if(wq==15) begin full[ws]<=1;ws<=!ws;end
    end else part<=part+1'b1;
   end
   if(advance) valid<=ren;
   if(ren) begin
    rot<=j[2:0];rotp<=jp[2:0];row<=t;iswarm<=warm;
    if(warm) warm<=0;
    else if(t==170) begin full[rs]<=0;rs<=!rs;warm<=1;t<=0;end
    else t<=t+1'b1;
   end
  end
 end
endmodule
