# Deep Optimal Stopping in PyTorch

This is a reproduction of *Deep Optimal Stopping* by Becker, Cheridito and Jentzen (JMLR, 2019), done as a course project in the Master of Quantitative Finance program at the University of Waterloo.

A Bermudan option can be exercised on a fixed set of dates, so pricing it comes down to deciding when to stop. With one asset this can be done on a tree. With several assets the state space grows too fast for that. The paper trains one small neural network per exercise date that answers a single question, stop now or keep holding. The trained rule gives a lower bound on the price, a dual method gives an upper bound, and the true price sits between the two.

The project reproduces the Bermudan max-call rows of the paper's Table 1 for 2, 3 and 5 assets with the same simulation budget as the paper, then adds a few checks the paper doesn't do.

## Results

The setup follows the paper. Each asset follows Black-Scholes with r = 5%, dividend yield 10%, volatility 20% and zero correlation. The strike is 100, maturity is 3 years and there are 9 exercise dates.

<table>
<tr><th>d</th><th>s0</th><th>Lower bound</th><th>Upper bound</th><th>Estimate</th><th>95% CI</th><th>Paper estimate</th></tr>
<tr><td>2</td><td>90</td><td>8.036</td><td>8.069</td><td>8.053</td><td>[8.024, 8.084]</td><td>8.074</td></tr>
<tr><td>2</td><td>100</td><td>13.885</td><td>13.898</td><td>13.891</td><td>[13.870, 13.907]</td><td>13.899</td></tr>
<tr><td>2</td><td>110</td><td>21.341</td><td>21.343</td><td>21.342</td><td>[21.324, 21.352]</td><td>21.349</td></tr>
<tr><td>3</td><td>90</td><td>11.247</td><td>11.277</td><td>11.262</td><td>[11.233, 11.293]</td><td>11.287</td></tr>
<tr><td>3</td><td>100</td><td>18.594</td><td>18.694</td><td>18.644</td><td>[18.577, 18.722]</td><td>18.690</td></tr>
<tr><td>3</td><td>110</td><td>27.543</td><td>27.565</td><td>27.554</td><td>[27.524, 27.581]</td><td>27.573</td></tr>
<tr><td>5</td><td>90</td><td>16.536</td><td>16.652</td><td>16.594</td><td>[16.520, 16.683]</td><td>16.644</td></tr>
<tr><td>5</td><td>100</td><td>26.094</td><td>26.183</td><td>26.138</td><td>[26.075, 26.211]</td><td>26.159</td></tr>
<tr><td>5</td><td>110</td><td>36.699</td><td>36.802</td><td>36.750</td><td>[36.677, 36.833]</td><td>36.772</td></tr>
</table>

All nine estimates land within 0.05 of the paper, and every confidence interval contains the reference price from the literature.

The match isn't perfect though. The upper bounds are close to the paper's, but the lower bounds come out a bit lower in every row, and the gap grows with the number of assets. So the trained stopping rule here is slightly worse than the paper's. The bounds are still valid, just less tight. The most likely cause is the learning rate. The paper doesn't give one, so the schedule used here was picked by hand and never tuned.

Full output is in [results/table1_reproduction.csv](results/table1_reproduction.csv).

## What the trained rule looks like

![Exercise region for two assets](results/exercise_region.png)

The plot asks the trained networks for two assets whether to stop at different prices. Early on (n = 1) the answer is always keep holding. Later, the rule exercises when one asset is well above the other and keeps holding when the two prices are close. That makes sense for a max-call. When the prices are close either one could still pull ahead, so waiting is worth more.

## Extra checks

**Is the gap just bad luck with one seed?** For 5 assets and s0 = 100, the networks were retrained with three seeds and three network sizes. With the paper's network size, all three seeds give a lower bound between 26.092 and 26.100, each about 0.06 below the paper. So the gap is systematic and not seed noise. The largest network was actually the least stable, with two of three seeds dropping to about 25.97. Results are in [results/sensitivity.csv](results/sensitivity.csv) and [results/sensitivity.png](results/sensitivity.png).

**Can a rule trained at one starting price be reused at another?** The networks only see today's prices and payoff, not where the path started, so in principle yes. In practice a rule trained at a lower s0 loses value when used at a higher one, by up to 0.35 for two assets. Going the other way usually works fine. In a few cases a rule trained at a different s0 even beat the one trained for that s0, another sign that the rules are a little undertrained. Results are in [results/robustness_s0.csv](results/robustness_s0.csv).

**What if the volatility is wrong?** The rule trained at 20% volatility was applied to paths where the true volatility was 10% or 30%. Compared with a rule retrained at the true volatility, it lost about 1.36 at 10% (around 28% of the price) and about 1.29 at 30% (around 5%). Results are in [results/robustness_sigma.csv](results/robustness_sigma.csv).

## Choices not specified in the paper

The model, network inputs, number of training steps and simulation sizes are the same as the paper. A few settings aren't specified there and had to be chosen, including the number of hidden layers, the learning rate schedule and where batch normalization goes. All of them are listed in [notes/differences_from_paper.md](notes/differences_from_paper.md), along with run times and a row by row comparison.

The Table 1 runs used the CPU of an Apple M5 laptop. Training took about 5 to 9 minutes per row, roughly 10 to 19 times slower than the paper's GPU. That difference comes from the hardware, not the method. The sensitivity runs used the Apple GPU.

## Running it

Python 3.12 is required. From the project folder, set up the environment.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Then run the parts you want.

```bash
python code/run_table.py
python code/plot_region.py
python code/sensitivity.py
```

The first reproduces Table 1, the second draws the exercise region plot and the third runs the seed and network size experiment. The robustness checks are in `code/robustness.py`, and the usage note at the top of that file shows how to run each part.

Trained networks are saved in `results/models/` and reused on later runs. Rows already in a results file are skipped, so an interrupted run can simply be started again. Each file in `code/` also runs a few sanity checks when run directly.

## Code structure

<table>
<tr><th>File</th><th>What it does</th></tr>
<tr><td><code>simulate.py</code></td><td>Simulates price paths for several assets under Black-Scholes</td></tr>
<tr><td><code>payoff.py</code></td><td>The discounted max-call payoff, with checks against closed-form prices</td></tr>
<tr><td><code>network.py</code></td><td>The small network that makes one stop or continue decision</td></tr>
<tr><td><code>train.py</code></td><td>Trains one network per exercise date, working backward from maturity</td></tr>
<tr><td><code>lower_bound.py</code></td><td>Lower bound from running the trained rule on fresh paths</td></tr>
<tr><td><code>upper_bound.py</code></td><td>Upper bound from the dual method with nested simulation, plus the confidence interval</td></tr>
<tr><td><code>run_table.py</code></td><td>Runs every Table 1 case and saves the results</td></tr>
<tr><td><code>plot_region.py</code></td><td>Draws the exercise region for two assets</td></tr>
<tr><td><code>sensitivity.py</code></td><td>Seed and network size experiment</td></tr>
<tr><td><code>robustness.py</code></td><td>Reusing rules across starting prices and under the wrong volatility</td></tr>
</table>

## Reference

Becker, S., Cheridito, P. and Jentzen, A. (2019). Deep Optimal Stopping. *Journal of Machine Learning Research*, 20(74), 1 to 25.
