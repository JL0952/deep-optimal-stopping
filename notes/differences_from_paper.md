# Differences from the paper

Notes for Section 3 of the report. Paper: Becker, Cheridito and Jentzen (2019),
Section 4.1 (pages 14-16) and Table 1. Our numbers come from
`results/table1_reproduction.csv` (run on 2026-11-12).

## 1. What we kept the same

| Setting | Paper | Ours |
|---|---|---|
| Model | Black-Scholes, r = 5%, delta = 10%, sigma = 20%, rho = 0, K = 100, T = 3, N = 9 | same |
| Network input | Y_n = (X_n, g(n, X_n)), dimension d + 1 | same |
| Hidden nodes | d + 40 per hidden layer | same |
| Tricks | Xavier initialization, batch normalization, Adam | same |
| Training | 3,000 + d steps, batch of 8,192 fresh paths per step | same |
| Lower bound | K_L = 4,096,000 new paths | same |
| Upper bound | K_U = 1,024 outer paths, J = 16,384 continuation paths | same |
| Precision | float32 | float32 for simulation and networks |

So the simulation budget is the paper's, not a reduced one.

## 2. What we had to choose ourselves (not specified in the paper)

1. **Number of hidden layers.** Page 14 says "I = 2 and q1 = q2 = d + 40".
   By eq. (8), depth I = 2 has only one hidden layer (q1), so q2 does not
   exist. We read it as two hidden layers of d + 40 nodes each
   (2,017 trainable affine parameters for d = 2).
2. **Learning rate.** Not given. We use Adam with a piecewise constant rate:
   0.05 for the first third of the steps, 0.005 for the second third,
   0.0005 for the last third. Not tuned.
3. **Where batch normalization goes.** Not given. We normalize the input and
   the output of each hidden affine layer (before ReLU). Hard decisions use
   the running averages stored during training (PyTorch eval mode).
4. **Date-0 decision (Remark 6).** We compare g(0, x0) with the average payoff
   of continuing on 100,000 separate pilot paths. Like the paper (footnote 17),
   it is never optimal to stop at date 0 in our rows.
5. **Continuation paths.** The paper reuses the same K_U x J Brownian
   increments for every starting date n. We simulate new continuation paths
   for each date. Both are allowed (footnote 12: continuation paths for
   different n need not be independent).
6. **Accumulation in double precision.** Continuation values C_n and the
   martingale M are averaged and summed in float64 to avoid rounding error.
7. **Seeds.** Training seed 0; lower bound paths seed 1,000,000,007; upper
   bound paths seed 2,000,000,011. Each row was trained once (one seed).

## 3. Hardware and time

| | Paper | Ours |
|---|---|---|
| Hardware | NVIDIA GTX 1080 GPU | Apple M5, CPU only |
| Software | not stated | Python 3.12, PyTorch 2.15 |

Seconds per row (ranges over s0 = 90, 100, 110):

| d | Ours: training | Ours: L | Ours: U | Paper: t_L (training + L) | Paper: t_U |
|---|---|---|---|---|---|
| 2 | 286-296 | 5.5-5.8 | 115-120 | 28.4-28.7 | 25.3-25.4 |
| 3 | 323-390 | 6.1-8.2 | 106-131 | 27.6-28.9 | 26.3-26.4 |
| 5 | 336-530 | 5.6-9.3 | 116-176 | 27.6-28.1 | 28.3-28.4 |

- Training + L is about 10 (d = 2) to 19 (d = 5) times slower than the paper, U about 4-6 times.
  The reason is hardware (CPU versus GPU), not the method.
- Our times are noisy because the laptop was also used for other work
  (for example d = 5, s0 = 110 trained in 336 s, the other d = 5 rows in
  about 525 s).
- The Apple GPU (MPS) was not used for the table. In step 13 it trained a
  d = 5 network with d + 40 nodes in about 2 minutes, against about 9 minutes
  on the CPU for the table.

## 4. How close the results are

| d | s0 | L - paper L | U - paper U | point - paper point | CI contains literature value |
|---|---|---|---|---|---|
| 2 | 90 | -0.036 | -0.006 | -0.021 | yes |
| 2 | 100 | -0.010 | -0.005 | -0.008 | yes |
| 2 | 110 | -0.012 | -0.003 | -0.007 | yes |
| 3 | 90 | -0.043 | -0.006 | -0.025 | yes |
| 3 | 100 | -0.096 | +0.003 | -0.046 | yes |
| 3 | 110 | -0.021 | -0.016 | -0.019 | yes |
| 5 | 90 | -0.112 | +0.012 | -0.050 | yes (contains the whole interval) |
| 5 | 100 | -0.062 | +0.021 | -0.021 | yes (contains the whole interval) |
| 5 | 110 | -0.067 | +0.025 | -0.022 | yes (contains the whole interval) |

- All point estimates are within 0.05 of the paper; every confidence
  interval contains the literature value.
- **U is close to the paper (within 0.025). L is lower in every row**, by
  0.01-0.04 for d = 2 and up to 0.11 for d = 5.
- So our gap U - L is 0.003-0.12, against at most 0.017 in the paper, and our
  confidence intervals are wider.
- Interpretation: our trained stopping rule is somewhat worse than the
  paper's, more so in higher dimension. The bounds are still valid, only
  less tight. For d = 5 even U is slightly higher than the paper, because
  M is built from the same weaker rule.
- Most likely cause: the untuned learning rate (point 2.2); a start of 0.05
  is 50 times Adam's default.
- Checked in step 13 (`results/sensitivity.csv`, d = 5, s0 = 100, Apple GPU):
  with d + 40 nodes, three seeds give L = 26.092-26.100 (spread 0.008), all
  about 0.06 below the paper's 26.156. So the gap is systematic, not bad luck
  with one seed. With d + 100 nodes two of three seeds drop to about 25.97,
  so larger networks are less stable with our learning rate.
- Possible follow-up (optional, at the end): retrain d = 3, s0 = 100 with
  0.01 / 0.001 / 0.0001.

## 5. What we did not reproduce

- Only d = 2, 3, 5 of Table 1 (the paper goes up to d = 500).
- Not the asymmetric max-call, the callable barrier convertible or the
  fractional Brownian motion examples (Sections 4.1-4.3).
