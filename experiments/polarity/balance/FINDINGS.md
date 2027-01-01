# Which attention scores must clip under channel sign changes?

The original question concerned area for SRAM storage versus compute. A matched digital comparison showed that the accuracy benefit of protecting initial and recent keys persists with digital Q4/K4. We now hold placement, precision, integer products and full scale fixed, and isolate the effect of signed representation before four unsigned conversions. The following counts are numerical results under the digitized nominal response of Sinangil et al. (IEEE JSSC, 2021, Fig. 16a, DOI 10.1109/JSSC.2020.3031290). Converter organization and programmable full scales are model inputs.

## Per-score decision

Let a,b be two signed integer vectors and s a shared sign word. The product at each coordinate is invariant under (a,b) → (s a,s b). A sign change can exchange only ++ with -- or +- with -+. A channel contributes |a_i| times the three magnitude bits of |b_i| to the three plane counts. Within each product sign, let T be the sum of those vectors. Each attainable subset sum t and its complement T−t are exactly the two branch counts obtained by some sign word. Every subset can be selected independently within each parity.

Write u(t) = f(t0) + 2 f(t1) + 4 f(t2), with the monotone nominal response f and threshold 15.5 F / 15 at full scale F. A clipped score has at least one branch above code 15 before clamping. The largest branch response in each parity is u(T). A safe mask exists exactly when both parities admit a subset with u(t) and u(T−t) strictly below threshold. The solver preserves the joint contribution across bit planes. See scripts/envelope.cc and scripts/check_envelope.py.

The independent score minimum is a lower bound for a static shared mask. It can be strict. With four entries of magnitude seven on both sides and F=96, the like pair needs a 2+2 split. Two dots with a=b, the first all positive and the second with the first sign negative, have six successful assignments each and no common one. See scripts/witness.py.

## A deployable sign assignment

For a single dot let x be the sum of s_i a_i |b_i| and y the sum of s_i |a_i| b_i. The like and unlike path differences in linear product units are (x+y)/2 and (x−y)/2. Their squared sum R = (x²+y²)/2 controls the entire sign-dependent part of the sum of four squared partials. For matrices A and B of calibration queries and active keys, sum R over all pairs with the matrix

    G = ((AᵀA) ⊙ (|B|ᵀ|B|) + (|A|ᵀ|A|) ⊙ (BᵀB)) / 2

Sum G over windows. Minimize sᵀGs using 32 starts, including identity. A flip at i changes the objective by −4 s_i times the sum over j≠i of G_ij s_j. This uses one word per active layer and KV head. It optimizes a quadratic surrogate. No global optimum or simultaneous attainment of all individually feasible splits is assumed.

## Observations

| Initial books | Qwen2.5-0.5B | SmolLM2-135M |
|---|---:|---:|
| Classified scores | 18,350,080 | 7,372,800 |
| Forced events | 407,145 | 254,578 |
| Identity clips | 1,429,801 | 779,737 |
| Balanced clips | 1,092,923 | 640,378 |
| Repaired / induced | 520,639 / 183,761 | 278,318 / 138,959 |
| Mean probability on clipped keys | 0.834% → 0.739% | 1.791% → 2.197% |

The average newly clipped key carried 1.82 and 4.16 times the reference attention weight of a repaired key. The break-even ratios of repaired to induced counts were 2.83 and 2.00. This explains the opposite sign of the probability change. Probability on these keys is a diagnostic. Softmax, value geometry and output projection determine the resulting error.

A follow-up on eight additional shared titles again reduced clipping and score MSE on every book for both models. Unconditional balancing changed KL from dense from 0.01784 to 0.01822 and from 0.00711 to 0.00855. Requiring simultaneous improvements on calibration in clip count, probability mass and local output MSE admitted 10/41 and 11/77 masks. The resulting KL was 0.01612 and 0.00703. Only five and four books improved against identity. Neither model established a reliable NLL improvement.

As a diagnostic, removing just the upper code limit on forced events reduced mean local output MSE on every initial book under both identity and balance. The intervention uses unattainable extra codes. It motivates studying range allocation on residual errors. It gives no hardware performance or decoder guarantee.
