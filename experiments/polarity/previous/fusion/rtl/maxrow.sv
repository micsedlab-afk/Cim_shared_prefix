module maxrow(input [1535:0] data,input tail,output signed [15:0] top);
 wire signed [15:0] tree[1:255];
 for(genvar i=0;i<96;i=i+1)begin: val
  assign tree[128+i]=(tail&&i>=64)?16'sh8000:$signed(data[i*16+:16]);
 end
 for(genvar i=96;i<128;i=i+1)begin: pad
  assign tree[128+i]=16'sh8000;
 end
 for(genvar i=1;i<128;i=i+1)begin: cmp
  assign tree[i]=tree[2*i]>=tree[2*i+1]?tree[2*i]:tree[2*i+1];
 end
 assign top=tree[1];
endmodule
