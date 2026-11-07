"""
network.py -- Neural network F^theta for one stopping decision.

Implements equation (8) on pages 5-6 of Becker, Cheridito and Jentzen (2019):
    F^theta = psi o a_I o phi o a_{I-1} o ... o phi o a_1
with affine maps a_i, ReLU activations phi and the logistic function psi,
so F^theta(y) is a number in (0, 1).

Settings from Section 4.1 (page 14) and Section 2.3 (page 9):
  * input  y = (x, g(n, x)) in R^{d+1}: the d prices plus the current payoff
  * hidden layers with q1 = q2 = d + 40 nodes each
  * Xavier initialization, batch normalization, Adam (Adam is set in train.py)

Note: page 14 says "I = 2 and q1 = q2 = d + 40". With the definition in (8),
I = 2 would mean a single hidden layer, but q2 only exists if there are two.
We follow q1 = q2 = d + 40, i.e. two hidden layers; n_hidden is a parameter
so the other reading can be tested. Where batch normalization is applied is
not specified; we normalize the input and every hidden pre-activation.

Soft vs hard decision (page 6, equation 9):
  * F^theta(y) in (0, 1) is used during training (it is differentiable)
  * f^theta(y) = 1{F^theta(y) >= 1/2} in {0, 1} is the actual stop decision
"""

import torch
from torch import nn


class StoppingNet(nn.Module):
    """F^theta: R^{d+1} -> (0, 1) for one exercise date n."""

    def __init__(self, d, hidden=None, n_hidden=2):
        super().__init__()
        if hidden is None:
            hidden = d + 40
        in_dim = d + 1

        layers = [nn.BatchNorm1d(in_dim)]
        for _ in range(n_hidden):
            layers += [nn.Linear(in_dim, hidden),
                       nn.BatchNorm1d(hidden),
                       nn.ReLU()]
            in_dim = hidden
        layers += [nn.Linear(in_dim, 1)]
        self.body = nn.Sequential(*layers)

        # Xavier initialization of all weights, zero biases
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, y):
        """Soft decision F^theta(y), shape (batch,), values in (0, 1)."""
        return torch.sigmoid(self.body(y)).squeeze(-1)

    @torch.no_grad()
    def decide(self, y):
        """Hard decision f^theta(y) = 1{F >= 1/2}, shape (batch,), values 0/1."""
        was_training = self.training
        self.eval()  # use stored batch-norm statistics, not the batch's own
        f = (self.forward(y) >= 0.5).to(y.dtype)
        self.train(was_training)
        return f


def make_features(x, g):
    """
    Network input y = (x, g(n, x)).

    x : tensor (batch, d) of prices at date n
    g : tensor (batch,)   of discounted payoffs at date n
    Returns tensor (batch, d + 1).
    """
    return torch.cat([x, g.unsqueeze(-1)], dim=-1)


def count_affine_params(net):
    """Number of entries of the matrices A_i and vectors b_i (page 6)."""
    return sum(m.weight.numel() + m.bias.numel()
               for m in net.modules() if isinstance(m, nn.Linear))


# ---------------------------------------------------------------------------
# Self-checks: run `python code/network.py`
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from simulate import simulate_paths
    from payoff import max_call_payoff

    torch.manual_seed(0)
    d, K, r = 2, 100.0, 0.05
    net = StoppingNet(d)

    # Realistic inputs: prices at date n = 4 (t = 4/3 years) of 8,192 paths
    paths = simulate_paths(8192, d=d, s0=100.0, r=r, delta=0.10,
                           sigma=0.20, T=3.0, N=9, seed=0)
    x = paths[:, 4, :]
    g = max_call_payoff(x, 4 * 3.0 / 9, K, r)
    y = make_features(x, g)

    # Check 1: shapes
    F = net(y)
    print(f"Check 1  input {tuple(y.shape)} -> output {tuple(F.shape)}"
          f"   expected (8192, 3) -> (8192,)")

    # Check 2: soft outputs lie strictly in (0, 1)
    print(f"Check 2  F min = {F.min():.4f}, max = {F.max():.4f}"
          f"   all in (0, 1): {bool(((F > 0) & (F < 1)).all())}")

    # Check 3: hard decisions are 0/1 and equal 1{F >= 0.5}
    f = net.decide(y)
    net.eval()
    same = torch.equal(f, (net(y) >= 0.5).to(y.dtype))
    net.train()
    print(f"Check 3  hard values {sorted(set(f.tolist()))}"
          f"   equal to 1{{F >= 0.5}}: {same}")

    # Check 4: number of parameters matches the formula on page 6
    # q = (q1 + q2 + 1) biases + ((d+1) q1 + q1 q2 + q2) weights
    q1 = q2 = d + 40
    formula = (q1 + q2 + 1) + ((d + 1) * q1 + q1 * q2 + q2)
    print(f"Check 4  affine parameters = {count_affine_params(net)}"
          f"   formula = {formula}")

    # Check 5: the network can learn a simple rule, which shows that
    # gradients flow through every layer. Target: stop iff payoff > 10.
    target = (g > 10.0).float()
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    for step in range(300):
        loss = nn.functional.binary_cross_entropy(net(y), target)
        opt.zero_grad()
        loss.backward()
        opt.step()
    acc = (net.decide(y) == target).float().mean().item()
    print(f"Check 5  learned 'stop iff payoff > 10': accuracy = {acc:.3f}"
          f"   expected above 0.95")
