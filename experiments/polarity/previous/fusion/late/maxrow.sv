module maxrow(input clk,input [1535:0] data,input tail,output signed [15:0] top);
 reg [2:0] late;
 always @(posedge clk)late<={late[1:0],tail};
 wire signed [15:0] tree[1:255];
 for(genvar i=0;i<96;i=i+1)begin: val
  assign tree[128+i]=$signed(data[i*16+:16]);
 end
 for(genvar i=96;i<128;i=i+1)begin: pad
  assign tree[128+i]=16'sh8000;
 end
 for(genvar i=1;i<128;i=i+1)begin: cmp
  wire signed [15:0] larger = tree[2*i]>=tree[2*i+1]?tree[2*i]:tree[2*i+1];
  if((i>=32&&i<64)||(i>=8&&i<16)||(i>=2&&i<4)||i==1)begin: cut
    reg signed [15:0] r;
    if(i==1)begin: finish
      always @(posedge clk)r<=late[2]?tree[2]:larger;
    end else begin: register
      always @(posedge clk)r<=larger;
    end
    assign tree[i]=r;
  end else begin: wireonly
    assign tree[i]=larger;
  end
 end
 assign top=tree[1];
endmodule
