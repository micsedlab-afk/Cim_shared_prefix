// Phase A contains (q+ k+, q+ k-), phase B (q- k+, q- k-).
// In each byte the low nibble uses k+, the high nibble k-.
// One pair of bytes per key, low d64 group first. Common affine ADC per group.
module code_pair(input [15:0] a,b, output [15:0] z);
  for(genvar h=0;h<2;h=h+1) begin: half
    wire [4:0] pos={1'b0,a[h*8+:4]} + {1'b0,b[h*8+4+:4]};
    wire [4:0] neg={1'b0,a[h*8+4+:4]} + {1'b0,b[h*8+:4]};
    wire [5:0] delta={1'b0,pos}-{1'b0,neg};
    assign z[h*8+:8]={{2{delta[5]}},delta};
  end
endmodule
