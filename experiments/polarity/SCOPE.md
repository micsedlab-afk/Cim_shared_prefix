# Divergence from the SRAM-CIM shared-prefix study

The converter-polarity and value-reduction work in this directory diverged from the original SRAM-CIM shared-prefix research. The change concerns the research question, experiment and evidence. This branch records a separate component study.

## Original question

*Where Is the Sweet Spot for SRAM-CIM in Shared-Prefix LLM Attention?* asked how to spend a fixed amount of additional on-chip area to serve requests that share a KV prefix. It compared a modeled A100/HBM baseline, high-density and dual-port SRAM storage, and SRAM-CIM for prefix keys across batch size, prefix length and area. Its primary outcome was modeled latency at equal additional area.

## Question investigated here

A resident key encoding must serve multiple queries. This work retains that constraint and studies what happens inside one four-path receiver. It asks which query–key products inevitably exceed the ADC range, how far one static sign mask per layer and KV head reduces clipping, and how the remaining errors affect attention and next-token predictions. The principal experiment fixes the prefix at 2,048 tokens. Separate digital layouts characterize the sign encoder, score reconstruction and value reduction. The analog response comes from a published SRAM macro.

## Implications for the original study

This work supplies a representation, an offline range test and block-level implementation data. Transferring those results to the original area–latency comparison requires an integrated macro interface, area for buffers and configuration, programming and movement costs, a batch and prefix reuse schedule, and a matched optimized GPU baseline. The original break-even region remains a separate research question. The latency estimates of the original manuscript and the clipping results here have different denominators.

[Revised manuscript](manuscript/paper.pdf) · [Experimental protocol](joint/protocol.md) · [Verification](manuscript/README.md)
