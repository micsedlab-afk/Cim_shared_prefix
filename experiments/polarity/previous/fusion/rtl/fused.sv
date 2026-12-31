module fused(
 input clk,rst,av,bv,accept,input [15:0] atag,btag,
 input [1535:0] a,b,rd,input [31:0] qcoef,input [191:0] kcoef,input kv,input [47:0] val,
 output ar,br,fault,wen,ren,output [8:0] wa,
 output [215:0] ra,output [1535:0] wd,output [7:0] row,
 output kr,output [7:0] kstep,output [3:0] iq,iwave,output sample,clip,
 output [1535:0] logits,output consume,
 output load_v,output [11:0] vaddr,output done,output [479:0] totals,output [351:0] denominators,
 output [1535:0] exps,output exp_fire,output sync_error);
 wire [255:0] maxima;
 wire [5:0] keep;
 wire ov,ac;
 wire rv=ov;
 wire [7:0] pos=row;
 assign consume=ov&&ac;
 early front(qcoef,kcoef,kv,kr,kstep,iq,iwave,sample,clip,maxima,clk,rst,av,bv,ac,atag,btag,a,b,rd,ar,br,fault,wen,ren,ov,wa,ra,wd,logits,row,keep);
 reg [3:0] ev,ef,el;
 wire [15:0] enc_ready,p_ready,valid_out,pen,pf,pl;
 assign ac=!ev[3]||enc_ready[0];
 assign exp_fire=ev[3]&&enc_ready[0];
 always @(posedge clk) begin
  if(rst)begin ev<=0;ef<=0;el<=0;end
  else if(ac)begin ev<={ev[2:0],rv};ef<={ef[2:0],pos==0};el<={el[2:0],pos==170};end
 end
 for(genvar q=0;q<16;q=q+1)begin: query
  for(genvar k=0;k<6;k=k+1)begin: lane
   localparam N=q*6+k;
   exp32 ex(clk,ac,(pos!=170||k<4),maxima[q*16+:16],logits[16*N+:16],exps[16*N+:16]);
  end
  wire [29:0] m;
  wire [2:0] e;
  wire [21:0] dn;
  reg [21:0] d1,d2;
  split5 w(clk,rst,ev[3],ef[3],el[3],p_ready[q],exps[96*q+:96],enc_ready[q],pen[q],pf[q],pl[q],m,e,dn);
  direct calc(clk,rst,pen[q],pf[q],pl[q],accept,p_ready[q],val,m,e,valid_out[q],totals[30*q+:30]);
  always @(posedge clk)if(p_ready[q])begin d1<=dn;d2<=d1;end
  assign denominators[22*q+:22]=d2;
 end
 reg [1:0] vv;
 reg [11:0] vc;
 assign load_v=enc_ready[0]&&vv[1];
 assign vaddr=vc;
 always @(posedge clk)begin
  if(rst)begin vv<=0;vc<=0;end
  else if(enc_ready[0])begin
   vv<={vv[0],ev[3]};
   if(vv[1])vc<=vc==2735?12'b0:vc+1'b1;
  end
 end
 assign done=valid_out[0];
 assign sync_error=(|(valid_out^{16{valid_out[0]}}))||(|(p_ready^{16{p_ready[0]}}))||
       (|(enc_ready^{16{enc_ready[0]}}))||(|(pen^{16{pen[0]}}))||(ov&&keep!=(row==170?6'h0f:6'h3f));
endmodule
