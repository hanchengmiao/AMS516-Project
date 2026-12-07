"""AMS 516, Topic 14. Robust portfolio choice under drift uncertainty.

Hancheng Miao and Daniel Cui

Run as a script with --self-test or --mode quick/full, or paste into one
Jupyter code cell. The PINN trains on the PDE and terminal condition.
"""
import argparse
import csv
import json
import math
import platform
import sys
from dataclasses import asdict, dataclass, replace
from pathlib import Path

NOTEBOOK_MODE = "full"  # Change to "quick" for a shorter notebook run.
DEFAULT_SEED = 516
NOTEBOOK_CELL = __name__ == "__main__" and (
    "__file__" not in globals()
    or Path(sys.argv[0]).stem in {"ipykernel_launcher", "colab_kernel_launcher"}
)

if NOTEBOOK_CELL:
    from importlib import invalidate_caches
    from importlib.util import find_spec
    import subprocess

    # Install missing packages into the active kernel's environment.
    for name, requirement in (("numpy", "numpy>=1.23"), ("matplotlib", "matplotlib>=3.7"),
                              ("torch", "torch>=2.1")):
        if find_spec(name) is None:
            command = [sys.executable, "-m", "pip", "install", requirement]
            if (name == "torch" and sys.platform in ("linux", "win32")
                    and platform.machine().lower() in ("x86_64", "amd64")):
                command.extend(["--index-url", "https://download.pytorch.org/whl/cpu"])
            subprocess.check_call(command)
    invalidate_caches()

import matplotlib
if not NOTEBOOK_CELL:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn


@dataclass(frozen=True)
class Market:
    """Annualized market parameters. Radius is an absolute drift deviation."""
    case: str
    mu: float
    r: float
    sigma: float
    radius: float
    gamma: float
    T: float = 1.0
    x0: float = 100.0

    @property
    def b(self):
        # An interval containing the bank rate leaves no robust risk premium.
        return math.copysign(max(abs(self.mu - self.r) - self.radius, 0.0),
                             self.mu - self.r)

    @property
    def k(self):
        return self.gamma if self.case == "A" else self.gamma - 1

    @property
    def unit(self):
        return "wealth units" if self.case == "A" else "fraction of wealth"


A = Market("A", 0.10, 0.03, 0.20, 0.02, 1.0)
B = Market("B", 0.10, 0.02, 0.25, 0.08, 3.0)
# All radii have analytical benchmarks. Only TRAINED cases get a separate PINN.
RADII = (0, .02, .04, .06, .07, .075, .079, .08, .081, .09, .10)
TRAINED = (A, replace(B, radius=0.0), replace(B, radius=.04),
           replace(B, radius=.079), B)
TRAIN_BOX = (60.0, 140.0)
DENOM_FLOOR = 1e-12
WIDTH = 32


@dataclass(frozen=True)
class Settings:
    adam_steps: int
    batch: int
    polish_points: int
    lbfgs_steps: int
    head_steps: int
    paths: int
    steps: int
    time_nodes: int
    wealth_nodes: int
    mc_interp_nodes: int
    repeats: int


MODES = {
    "quick": Settings(40, 64, 160, 25, 1, 6000, 20, 11, 17, 81, 1),
    "full": Settings(220, 128, 640, 120, 4, 120000, 64, 31, 49, 321, 3),
}


def analytical(m, t, x):
    """Return optimal worst-case CE and the stock amount, both in wealth units."""
    t, x = np.broadcast_arrays(t, x)
    tau = m.T - t
    if m.case == "A":
        # Exponential utility fixes a stock amount at each time.
        ce = x * np.exp(m.r * tau) + tau * m.b**2 / (2 * m.gamma * m.sigma**2)
        amount = np.exp(-m.r * tau) * m.b / (m.gamma * m.sigma**2)
    else:
        # Power utility fixes a fraction, so the stock amount scales with wealth.
        ce = x * np.exp((m.r + m.b**2 / (2 * m.gamma * m.sigma**2)) * tau)
        amount = x * m.b / (m.gamma * m.sigma**2)
    return ce, amount


def allocation(m, amount, x):
    """The reported unit is amount in A and fraction in B."""
    return amount if m.case == "A" else amount / x


def fixed_policy_ce(design, market_drift, *, exposure=None):
    """CE at a given drift. Exposure is in terminal dollars for A and fractions for B."""
    premium = market_drift - design.r
    if exposure is None:
        exposure = design.b / (design.gamma * design.sigma**2)
    gain = exposure * premium - 0.5 * design.gamma * design.sigma**2 * exposure**2
    if design.case == "A":
        return design.x0 * math.exp(design.r * design.T) + design.T * gain
    return design.x0 * math.exp((design.r + gain) * design.T)


def fixed_policy_moments(design, market_drift):
    """Exact mean and standard deviation under a fixed analytical policy."""
    exposure = design.b / (design.gamma * design.sigma**2)
    premium = market_drift - design.r
    if design.case == "A":
        # Terminal-dollar exposure is constant, so terminal wealth is normal.
        mean = design.x0 * math.exp(design.r * design.T) + exposure * premium * design.T
        return mean, abs(exposure) * design.sigma * math.sqrt(design.T)
    # A constant fraction produces lognormal terminal wealth.
    mean = design.x0 * math.exp((design.r + exposure * premium) * design.T)
    variance_log = (exposure * design.sigma)**2 * design.T
    return mean, mean * math.sqrt(math.expm1(variance_log))


def write_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


class ValueNet(nn.Module):
    """Hard terminal condition and an unconstrained time/wealth correction."""
    def __init__(self, market):
        super().__init__()
        self.m = market
        self.scale = 1.0 if market.case == "A" else 0.1
        self.net = nn.Sequential(nn.Linear(2, WIDTH), nn.Tanh(),
                                 nn.Linear(WIDTH, WIDTH), nn.Tanh(), nn.Linear(WIDTH, 1))
        with torch.no_grad():
            self.net[-1].weight.mul_(0.1)
            self.net[-1].bias.zero_()

    def forward(self, t, x):
        m = self.m
        tau = m.T - t
        # The gradient tape starts at physical t and x, before normalization.
        features = torch.cat([2 * t / m.T - 1,
                              2 * (x - TRAIN_BOX[0]) / (TRAIN_BOX[1] - TRAIN_BOX[0]) - 1], dim=1)
        base = (x * torch.exp(m.r * tau) if m.case == "A"
                else torch.log(x / m.x0) + m.r * tau)
        # At maturity the correction vanishes, giving CE = x exactly.
        return base + tau * self.scale * self.net(features)


def differential(q, t, x, training=False):
    qt, qx = torch.autograd.grad(q.sum(), (t, x), create_graph=True)
    qxx = torch.autograd.grad(qx.sum(), x, create_graph=training, allow_unused=True)[0]
    if qxx is None:  # A function affine in wealth has exactly zero curvature.
        qxx = torch.zeros_like(x)
    return qt, qx, qxx


def hjbi(m, x, qt, qx, qxx, protect=False):
    """Return the transformed HJBI residual, stock amount and raw curvature denominator."""
    denom = m.k * qx.square() - qxx
    bank = qt + m.r * x * qx
    if m.b == 0:
        return bank, torch.zeros_like(qx), denom
    divisor = denom.clamp_min(DENOM_FLOOR) if protect else denom
    ratio = qx / divisor
    return (bank + 0.5 * (m.b / m.sigma)**2 * qx * ratio,
            (m.b / m.sigma**2) * ratio, denom)


def physical_inputs(points, m):
    t = (m.T * points[:, :1]).detach().requires_grad_()
    x = (TRAIN_BOX[0] + (TRAIN_BOX[1] - TRAIN_BOX[0]) * points[:, 1:]).detach().requires_grad_()
    return t, x


def polish_head(model, residual_vector, steps, log_iteration):
    """Gauss-Newton fit of 33 readout coefficients to collocation residuals.

    Centered finite differences are in weight space only. Time and wealth
    derivatives inside every residual evaluation still use autograd.
    """
    head = model.net[-1]
    coef = torch.cat([head.weight.flatten(), head.bias]).detach().numpy().copy()

    def set_head(values):
        with torch.no_grad():
            head.weight.copy_(torch.from_numpy(values[:-1]).reshape_as(head.weight))
            head.bias.copy_(torch.from_numpy(values[-1:]))

    errors = residual_vector()
    eps = 1e-4
    accepted = 0
    for step in range(1, steps + 1):
        jac = np.empty((len(errors), len(coef)))
        for j in range(len(coef)):
            shift = np.zeros_like(coef)
            shift[j] = eps
            set_head(coef + shift)
            plus = residual_vector()
            set_head(coef - shift)
            jac[:, j] = (plus - residual_vector()) / (2 * eps)
        move = np.linalg.lstsq(jac, -errors, rcond=1e-8)[0]
        old_norm = np.linalg.norm(errors)
        for step_size in (1.0, .5, .25, .125):
            trial = coef + step_size * move
            set_head(trial)
            candidate = residual_vector()
            if np.linalg.norm(candidate) < old_norm:
                coef, errors = trial, candidate
                accepted += 1
                log_iteration(step)
                break
        else:
            set_head(coef)
            break
    return accepted


def train(m, seed, settings, history):
    """Fit the PDE on Sobol points and record unscaled residuals for comparison."""
    torch.manual_seed(seed)
    model = ValueNet(m).double()
    sobol = torch.quasirandom.SobolEngine(2, scramble=True, seed=seed + 10000)
    counts = {"collocation_evaluations": 0, "train_floor_hits": 0,
              "train_qx_nonpositive": 0, "train_denom_nonpositive": 0}

    def residual_at(points, gradients):
        t, x = physical_inputs(points, m)
        qt, qx, qxx = differential(model(t, x), t, x, training=gradients)
        residual, _, denom = hjbi(m, x, qt, qx, qxx, protect=True)
        counts["collocation_evaluations"] += len(x)
        counts["train_qx_nonpositive"] += int((qx <= 0).sum().item())
        counts["train_denom_nonpositive"] += int((denom <= 0).sum().item())
        if m.b != 0:
            counts["train_floor_hits"] += int((denom < DENOM_FLOOR).sum().item())
        return residual

    def loss_on(points, stage, call, log, gradients=True):
        residual = residual_at(points, gradients)
        loss = (residual / model.scale).square().mean()
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite training loss in case {m.case}, seed {seed}.")
        if log:
            history.append(dict(case=m.case, radius=m.radius, seed=seed, phase=stage,
                                evaluation=call, scaled_loss=loss.item(),
                                physical_residual_rms=residual.detach().square().mean().sqrt().item()))
        return loss

    adam = torch.optim.Adam(model.parameters(), lr=0.003)
    for i in range(1, settings.adam_steps + 1):
        adam.zero_grad()
        loss_on(sobol.draw(settings.batch, dtype=torch.float64), "Adam", i,
                i == 1 or i % 20 == 0 or i == settings.adam_steps).backward()
        adam.step()

    # Keep points fixed during line searches and the final output-layer fit.
    fixed = sobol.draw(settings.polish_points, dtype=torch.float64)
    solver = torch.optim.LBFGS(model.parameters(), lr=1, max_iter=settings.lbfgs_steps,
                               tolerance_grad=1e-12, tolerance_change=1e-16,
                               history_size=35, line_search_fn="strong_wolfe")
    calls = 0

    def closure():
        nonlocal calls
        calls += 1
        solver.zero_grad()
        loss = loss_on(fixed, "LBFGS", calls, calls == 1 or calls % 10 == 0)
        loss.backward()
        return loss

    solver.step(closure)
    loss_on(fixed, "after_LBFGS", calls, True, gradients=False)
    accepted = polish_head(model, lambda: residual_at(fixed, False).detach().numpy().ravel(),
                           settings.head_steps,
                           lambda i: loss_on(fixed, "head_fit", i, True, gradients=False))
    loss_on(fixed, "final", accepted, True, gradients=False)
    return model.eval(), dict(case=m.case, radius=m.radius, seed=seed, **counts,
                              lbfgs_closure_calls=calls, accepted_head_steps=accepted)


def evaluate(model, times, wealth):
    """Recover CE and stock holdings using the raw derivatives of the fitted network."""
    m = model.m
    times, wealth = np.broadcast_arrays(times, wealth)
    t = torch.tensor(times.copy(), dtype=torch.float64).reshape(-1, 1).requires_grad_()
    x = torch.tensor(wealth.copy(), dtype=torch.float64).reshape(-1, 1).requires_grad_()
    q = model(t, x)
    qt, qx, qxx = differential(q, t, x)
    residual, amount, denom = hjbi(m, x, qt, qx, qxx, protect=False)
    ce = q if m.case == "A" else m.x0 * q.exp()
    values = (ce, amount, qx, denom, residual)
    return tuple(v.detach().numpy().reshape(times.shape) for v in values)


def audit(model, seed, settings, region, rows):
    """Compare the fitted model with the analytical solution on an independent grid."""
    m = model.m
    times = np.linspace(0, m.T, settings.time_nodes)
    if region == "training_box":
        wealth = np.linspace(*TRAIN_BOX, settings.wealth_nodes)
    else:
        # Disjoint wealth bands on both sides. The outer audit is never optimized.
        n = (settings.wealth_nodes + 1) // 2
        wealth = np.r_[np.linspace(40, 59.5, n), np.linspace(140.5, 180, n)]
    t, x = np.meshgrid(times, wealth, indexing="ij")
    ce, amount, qx, denom, residual = evaluate(model, t, x)
    ref_ce, ref_amount = analytical(m, t, x)
    pos, ref_pos = allocation(m, amount, x), allocation(m, ref_amount, x)
    valid = (qx > 0) & (denom > 0)
    finite = np.isfinite(np.stack([ce, amount, qx, denom, residual])).all(axis=0)
    floor = (denom < DENOM_FLOOR) & (m.b != 0)
    for vals in zip(*(v.ravel() for v in (t, x, ref_ce, ce, ref_pos, pos, residual, qx, denom))):
        rows.append(dict(zip(("case", "radius", "seed", "region", "time", "wealth",
                              "analytical_ce", "pinn_ce", "analytical_allocation",
                              "pinn_allocation", "pinn_residual", "pinn_qx", "pinn_denom"),
                             (m.case, m.radius, seed, region, *vals))))
    abs_ce, abs_pos = abs(ce - ref_ce), abs(pos - ref_pos)
    return dict(case=m.case, radius=m.radius, seed=seed, region=region, unit=m.unit,
                points=x.size, ce_mae=abs_ce.mean(), ce_max=abs_ce.max(),
                allocation_mae=abs_pos.mean(), allocation_max=abs_pos.max(),
                residual_rms=np.sqrt(np.mean(residual**2)), residual_max=abs(residual).max(),
                qx_min=qx.min(), denom_min=denom.min(), qx_positive=int((qx > 0).sum()),
                denom_positive=int((denom > 0).sum()), valid_points=int((finite & valid).sum()),
                valid_rate=(finite & valid).mean(), nonfinite_points=int((~finite).sum()),
                would_floor_points=int(floor.sum()))


def search_checks():
    """Brute force the two endpoint Hamiltonians using V_x = 1 at the test state."""
    rows = []
    for name, m in [("long", A), ("flat", B), ("short", replace(A, mu=-0.04))]:
        t, x = .37, m.x0
        tol = math.exp(-m.r * (m.T - t)) / m.gamma if m.case == "A" else x / m.gamma
        amounts = np.linspace(-6, 6, 120001)
        def h(drift):
            return amounts * (drift - m.r) - .5 * m.sigma**2 * amounts**2 / tol
        low, high = h(m.mu - m.radius), h(m.mu + m.radius)
        # For each holding, score its worse drift endpoint before maximizing.
        best = np.argmax(np.minimum(low, high))
        _, target = analytical(m, t, x)
        result = amounts[best]
        np.testing.assert_allclose(result, target, rtol=0, atol=.000051)
        if name == "long":
            assert low[best] < high[best]
        if name == "short":
            assert high[best] < low[best]
        rows.append(dict(branch=name, case=m.case, mu=m.mu, radius=m.radius, time=t, wealth=x,
                         analytical_amount=float(target), grid_amount=result, grid_step=.0001,
                         lower_endpoint_h=low[best], upper_endpoint_h=high[best]))
    return rows


def self_test():
    checks = search_checks()
    benchmarks = [(replace(A, radius=0), 1.698280), (A, 1.213057),
                  (replace(B, radius=0), .4266666667), (B, 0.0),
                  (replace(B, radius=.079), .0053333333), (replace(B, radius=.09), 0.)]
    for m, expected in benchmarks:
        _, amt = analytical(m, 0, m.x0)
        np.testing.assert_allclose(allocation(m, amt, m.x0), expected, atol=5.1e-7, rtol=0)
        np.testing.assert_allclose((amt / m.x0) * m.x0, amt)
    wealth_pair = np.array([80., 120.])
    _, a_amount = analytical(A, .4, wealth_pair)
    _, b_amount = analytical(replace(B, radius=.04), .4, wealth_pair)
    np.testing.assert_allclose(a_amount[0], a_amount[1], rtol=1e-14)
    np.testing.assert_allclose(b_amount / wealth_pair, .04 / (B.gamma * B.sigma**2))
    np.testing.assert_allclose(b_amount[1] / b_amount[0], wealth_pair[1] / wealth_pair[0])
    assert replace(B, radius=.081).b == 0 and replace(B, radius=.079).b > 0
    np.testing.assert_allclose([fixed_policy_ce(replace(B, radius=0), B.mu-B.radius),
                                fixed_policy_ce(B, B.mu-B.radius)],
                               [100.293764, 102.020134], atol=5.1e-7, rtol=0)
    for design in (replace(B, radius=0), B):
        mean, sd = fixed_policy_moments(design, B.r)
        np.testing.assert_allclose(mean, B.x0 * math.exp(B.r * B.T), atol=1e-12)
        np.testing.assert_allclose(sd, 10.913175 if design.radius == 0 else 0.0, atol=5.1e-7, rtol=0)
    for m in (*TRAINED, replace(A, mu=-.04), replace(B, mu=-.08, radius=.01)):
        t = torch.tensor([[.13], [.57], [.91]], dtype=torch.float64, requires_grad=True)
        x = torch.tensor([[65.], [101.], [138.]], dtype=torch.float64, requires_grad=True)
        tau = m.T-t
        if m.case == "A":
            q = x * (m.r * tau).exp() + tau * m.b**2 / (2*m.gamma*m.sigma**2)
        else:
            q = torch.log(x/m.x0) + (m.r + m.b**2/(2*m.gamma*m.sigma**2))*tau
        qt, qx, qxx = differential(q, t, x, training=True)
        res, amt, denom = hjbi(m, x, qt, qx, qxx)
        np.testing.assert_allclose(res.detach().numpy(), 0, atol=2e-14)
        target = analytical(m, t.detach().numpy(), x.detach().numpy())[1]
        np.testing.assert_allclose(amt.detach().numpy(), target, atol=2e-12)
        assert (qx > 0).all() and (denom > 0).all()
        ce, _ = analytical(m, m.T, x.detach().numpy())
        np.testing.assert_allclose(ce, x.detach().numpy(), atol=2e-14)
        # Reconstruct the ORIGINAL (untransformed) value and endpoint HJBI.
        v = -torch.exp(-m.gamma*q) if m.case == "A" else (m.x0*q.exp())**(1-m.gamma)/(1-m.gamma)
        vt, vx, vxx = differential(v, t, x)
        worst = torch.minimum((m.mu-m.r-m.radius)*amt, (m.mu-m.r+m.radius)*amt)
        orig = vt + (m.r*x + worst)*vx + .5*m.sigma**2*amt.square()*vxx
        np.testing.assert_allclose((orig/vx).detach().numpy(), 0, atol=1e-12)
        net = ValueNet(m).double()
        net_ce = evaluate(net, np.full(3, m.T), np.array([60., 100., 140.]))[0]
        np.testing.assert_allclose(net_ce, [60., 100., 140.], rtol=0, atol=4e-14)
        zero = np.zeros(3)
        if m.case == "A":
            y = np.full(3, m.x0 * math.exp(m.r*m.T))
            y = forward_step(y, zero, .17, m.sigma, .15, np.array([-1., .4, 1.7]))
            bank = y
        else:
            bank = np.full(3, m.x0)
            for _ in range(4):
                bank = positive_step(bank, zero, m.r, .17, m.sigma,
                                     m.T/4, np.array([-.6, .0, 1.]))
        np.testing.assert_allclose(bank, m.x0*math.exp(m.r*m.T), rtol=2e-15)
    for row in checks:
        print(f"Endpoint search: {row['branch']:5s}  analytical {row['analytical_amount']:+.6f}"
              f"  grid {row['grid_amount']:+.6f}")
    print("Self-test passed: terminal data, original and transformed PDEs, allocations,"
          " units, bank account, stress CE, threshold and three endpoint searches.")


def forward_step(forward_wealth, exposure, premium, sigma, dt, z):
    """Freeze the terminal-dollar exposure over the step."""
    return forward_wealth + exposure * (premium * dt + sigma * math.sqrt(dt) * z)


def positive_step(wealth, fraction, rate, premium, sigma, dt, z):
    """Exact update for a fraction held constant over the step."""
    return wealth * np.exp((rate + fraction*premium - .5*(fraction*sigma)**2)*dt
                           + fraction*sigma*math.sqrt(dt)*z)


def sample_ce(m, terminal):
    """CE and its pathwise influence for a paired delta-method standard error."""
    if np.ptp(terminal) == 0:
        return float(terminal[0]), np.zeros_like(terminal)
    if m.case == "A":
        log_weights = -m.gamma * (terminal - m.x0)
    else:
        if np.any(terminal <= 0):
            raise ValueError("CRRA utility requires positive terminal wealth.")
        log_weights = (1 - m.gamma) * np.log(terminal / m.x0)
    # Shift log weights before exponentiating to keep the utility average stable.
    largest = log_weights.max()
    weights = np.exp(log_weights - largest)
    log_mean = largest + math.log(weights.mean())
    relative = weights / weights.mean() - 1
    if m.case == "A":
        return m.x0 - log_mean / m.gamma, -relative / m.gamma
    ce = m.x0 * math.exp(log_mean / (1 - m.gamma))
    return ce, ce * relative / (1 - m.gamma)


POLICIES = ("nonrobust_analytical", "robust_analytical", "robust_pinn")


def checked_policy(model, t, x):
    _, amount, qx, denom, _ = evaluate(model, t, x)
    if not (np.isfinite(amount).all() and (qx > 0).all() and (denom > DENOM_FLOOR).all()):
        raise ArithmeticError("Invalid raw feedback on a simulation lookup or fallback grid.")
    return allocation(model.m, amount, x)


def simulate(m, model, seed, s, *, stress_histogram=None):
    """Score two economic rules (three implementations) on the same shocks."""
    rng = np.random.default_rng(seed)
    dt = m.T / s.steps
    # The lower endpoint is the shared stress scenario for these nonnegative holdings.
    scenarios = {"nominal": m.mu, "stress": m.mu - m.radius}
    nonrobust = replace(m, radius=0)
    start = m.x0 * math.exp(m.r*m.T) if m.case == "A" else m.x0
    states = {(sc, p): np.full(s.paths, start) for sc in scenarios for p in POLICIES}
    mesh = np.linspace(*TRAIN_BOX, s.mc_interp_nodes)
    midpoints = (mesh[:-1] + mesh[1:]) / 2
    misses = 0
    midpoint_error = 0.0
    for step in range(s.steps):
        t = step * dt
        grow = math.exp(m.r * (m.T-t))
        z = rng.standard_normal(s.paths)  # shared by all implementations and both markets
        lookup = checked_policy(model, t, mesh)
        midpoint_error = max(midpoint_error,
                             abs(np.interp(midpoints, mesh, lookup) -
                                 checked_policy(model, t, midpoints)).max())
        for (scenario, policy), state in states.items():
            x = state/grow if m.case == "A" else state
            if policy == "robust_pinn":
                # Interpolate inside the mesh and evaluate the network directly outside it.
                control = np.interp(x, mesh, lookup)
                outside = (x < mesh[0]) | (x > mesh[-1])
                if outside.any():
                    misses += int(outside.sum())
                    control[outside] = checked_policy(model, t, x[outside])
            else:
                design = nonrobust if policy == "nonrobust_analytical" else m
                # Both analytical controls are independent of current wealth in reported units.
                _, amt0 = analytical(design, t, design.x0)
                control = float(allocation(design, amt0, design.x0))
            premium = scenarios[scenario] - m.r
            if m.case == "A":
                states[scenario, policy] = forward_step(state, grow*control, premium, m.sigma, dt, z)
            else:
                states[scenario, policy] = positive_step(state, control, m.r, premium, m.sigma, dt, z)
    summary, paired = [], []
    for scenario, drift in scenarios.items():
        estimates = {}
        for p in POLICIES:
            terminal = states[scenario, p]
            ce, influence = sample_ce(m, terminal)
            exact = None if p == "robust_pinn" else fixed_policy_ce(
                nonrobust if p == "nonrobust_analytical" else m, drift)
            mean = terminal.mean()
            sd = float(terminal.std(ddof=1)) if np.ptp(terminal) else 0.0
            se = influence.std(ddof=1) / math.sqrt(s.paths)
            estimates[p] = (ce, influence, exact)
            summary.append(dict(case=m.case, scenario=scenario, actual_drift=drift, policy=p,
                                paths=s.paths, steps=s.steps, monte_carlo_seed=seed,
                                monte_carlo_mean_wealth=mean, monte_carlo_sd_wealth=sd,
                                analytical_ce=exact, monte_carlo_ce=ce, monte_carlo_ce_se=se,
                                monte_carlo_ce_ci_low=ce-1.96*se, monte_carlo_ce_ci_high=ce+1.96*se))
        for better, reference in [(POLICIES[1], POLICIES[0]), (POLICIES[2], POLICIES[0]),
                                  (POLICIES[2], POLICIES[1])]:
            ce, infl, exact = estimates[better]
            base_ce, base_infl, base_exact = estimates[reference]
            gap = ce - base_ce
            # Pathwise subtraction retains the covariance between the two CE estimates.
            paired_se = (infl-base_infl).std(ddof=1)/math.sqrt(s.paths)
            paired.append(dict(case=m.case, scenario=scenario, policy=better, reference=reference,
                               analytical_ce_difference=(None if exact is None else exact-base_exact),
                               monte_carlo_ce_difference=gap, paired_se=paired_se,
                               paired_ci_low=gap-1.96*paired_se, paired_ci_high=gap+1.96*paired_se))
    if m.case == "B" and stress_histogram is not None:
        wealth = states["stress", "nonrobust_analytical"]
        width = 2.0
        left = width * math.floor(wealth.min() / width)
        right = max(left + width, width * math.ceil(wealth.max() / width))
        counts, edges = np.histogram(wealth, bins=np.arange(left, right + width, width))
        stress_histogram.extend(dict(left=lo, right=hi, paths=int(n), share=n/len(wealth))
                                for lo, hi, n in zip(edges[:-1], edges[1:], counts))
    interpolation = dict(case=m.case, nodes=len(mesh), times=s.steps, outside_lookups=misses,
                         midpoint_max_abs_error=midpoint_error, allocation_unit=m.unit)
    return summary, paired, interpolation


def pinn_precision_rows(out, seed):
    """Pair the original float64 values before rounding them for display."""
    rows = []

    def record(case, radius, check, metric, unit, formula, pinn, *, time="", wealth="", scenario=""):
        formula, pinn = float(formula), float(pinn)
        rows.append(dict(case=case, radius=radius, seed=seed, check=check, metric=metric,
                         unit=unit, time=time, wealth=wealth, scenario=scenario,
                         robust_formula=format(formula, ".17g"), robust_pinn=format(pinn, ".17g"),
                         pinn_minus_formula=format(pinn-formula, ".17g")))

    for r in read_rows(out/"case_a_policy.csv"):
        record("A", A.radius, "policy_at_x0", "stock_amount", A.unit, r["robust_analytical"],
               r["robust_pinn"], time=r["time"], wealth=r["wealth"])
    sweep = read_rows(out/"case_b_radius.csv")
    by_radius = {r["radius"]: r for r in sweep if r["method"] == "analytical"}
    for r in sweep:
        if r["method"] == "pinn":
            record("B", r["radius"], "policy_at_x0", "stock_fraction", B.unit,
                   by_radius[r["radius"]]["fraction"], r["fraction"], time=r["time"], wealth=r["wealth"])

    # One independently evaluated state per design: the largest absolute holding error.
    worst = {}
    with (out/"grid_values.csv").open(newline="", encoding="utf-8") as stream:
        for r in csv.DictReader(stream):
            if r["region"] != "training_box" or int(r["seed"]) != seed:
                continue
            key = (r["case"], r["radius"])
            error = abs(float(r["pinn_allocation"]) - float(r["analytical_allocation"]))
            if key not in worst or error > worst[key][0]:
                worst[key] = (error, r)
    for (case, radius), (_, r) in worst.items():
        market, metric = (A, "stock_amount") if case == "A" else (B, "stock_fraction")
        record(case, radius, "max_grid_holding_error", metric, market.unit,
               r["analytical_allocation"], r["pinn_allocation"], time=r["time"], wealth=r["wealth"])

    outcomes = {(r["case"], r["scenario"], r["policy"]): r for r in read_rows(out/"scenario_performance.csv")}
    for (case, scenario, policy), model in outcomes.items():
        if policy == "robust_pinn":
            formula = outcomes[case, scenario, "robust_analytical"]
            for key in ("monte_carlo_ce", "monte_carlo_mean_wealth", "monte_carlo_sd_wealth"):
                record(case, A.radius if case == "A" else B.radius, "terminal_summary", key,
                       "wealth units", formula[key], model[key], scenario=scenario)
    return rows


def presentation_data(out):
    """Assemble numeric exhibits from the run's parameters and unrounded results."""
    out = Path(out)
    config = json.loads((out / "run_config.json").read_text(encoding="utf-8"))
    markets = {m["case"]: Market(**m) for m in config["markets"]}
    outcomes = read_rows(out / "scenario_performance.csv")
    benchmark = {(r["case"], r["design"]): r for r in read_rows(out / "analytical_benchmarks.csv")}
    initial = []
    for case, market in markets.items():
        base = float(benchmark[case, "nonrobust_analytical"]["analytical_initial_amount"])
        robust = float(benchmark[case, "robust_analytical"]["analytical_initial_amount"])
        cut = base - robust
        initial.append(dict(case=case, nonrobust=base, robust=robust, cut_amount=cut,
                            cut_wealth_pp=100 * cut / market.x0, cut_stock_pct=100 * cut / base))

    common = []
    radii = {0.0, markets["A"].radius, markets["B"].radius}
    for row in read_rows(out / "case_ab_uncertainty.csv"):
        radius = float(row["radius"])
        if radius in radii:
            market = markets[row["case"]]
            common.append(dict(case=market.case, radius=radius, amount=float(row["robust_initial_amount"]),
                               assigned=radius == market.radius, threshold=abs(market.mu - market.r)))

    stats = []
    b_stress, b_matrix, gaps = [], [], []
    fixed = {}
    for row in outcomes:
        case, scenario = row["case"], row["scenario"]
        market = markets[case]
        policy, method = row["policy"].split("_")
        design = replace(market, radius=0.0) if policy == "nonrobust" else market
        drift = float(row["actual_drift"])
        values = [("MC", statistic, float(row[f"monte_carlo_{field}"]))
                  for statistic, field in (("mean", "mean_wealth"), ("sd", "sd_wealth"), ("ce", "ce"))]
        if method == "analytical":
            mean, sd = fixed_policy_moments(design, drift)
            ce = float(row["analytical_ce"])
            values.extend((("exact", "mean", mean), ("exact", "sd", sd), ("exact", "ce", ce)))
            fixed[case, scenario, policy] = dict(mean=mean, sd=sd, ce=ce, evaluation_drift=drift)
        for basis, statistic, value in values:
            stats.append(dict(case=case, design_radius=design.radius, policy=policy,
                              evaluation_drift=drift, scenario=scenario, method=method,
                              statistic=statistic, unit="year-end wealth units", exact_or_MC=basis,
                              value=value))

    for policy in ("nonrobust", "robust"):
        fraction = float(benchmark["B", policy + "_analytical"]["analytical_initial_fraction"])
        stressed = fixed["B", "stress", policy]
        b_stress.append(dict(policy=policy, fraction=fraction, **stressed))
        b_matrix.append(dict(policy=policy, fraction=fraction,
                             nominal_ce=fixed["B", "nominal", policy]["ce"], stress_ce=stressed["ce"]))

    for row in read_rows(out / "paired_ce.csv"):
        if (row["policy"], row["reference"]) == ("robust_analytical", "nonrobust_analytical"):
            case, scenario = row["case"], row["scenario"]
            gaps.append(dict(case=case, scenario=scenario, drift=fixed[case, scenario, "robust"]["evaluation_drift"],
                             gap=float(row["analytical_ce_difference"]),
                             mc_gap=float(row["monte_carlo_ce_difference"]),
                             ci_low=float(row["paired_ci_low"]), ci_high=float(row["paired_ci_high"])))

    solver = []
    checks = {("A", markets["A"].radius), ("B", .079), ("B", markets["B"].radius)}
    for row in read_rows(out / "pinn_precision.csv"):
        if row["check"] == "policy_at_x0" and float(row["time"]) == 0:
            case, radius = row["case"], float(row["radius"])
            if (case, radius) in checks:
                solver.append(dict(case=case, radius=radius, time=float(row["time"]), wealth=float(row["wealth"]),
                                   unit=row["unit"], formula=float(row["robust_formula"]),
                                   pinn=float(row["robust_pinn"]), delta=float(row["pinn_minus_formula"])))
    a_curve = [{k: float(row[k]) for k in ("time", "wealth", *POLICIES)}
               for row in read_rows(out / "case_a_policy.csv")]
    b_curve = [dict(radius=float(row["radius"]), method=row["method"],
                    fraction=float(row["fraction"]), ce=float(row["ce"]))
               for row in read_rows(out / "case_b_radius.csv")]
    return dict(markets=config["markets"], initial=initial, common=common, b_stress=b_stress,
                b_matrix=b_matrix, gaps=gaps, solver=solver, a_curve=a_curve, b_curve=b_curve,
                scenario_statistics=stats)


def plot_stress_distribution(bins, policies):
    """Show the risky terminal-wealth distribution and the certain bank balance."""
    stock, bank = policies
    left = np.array([float(row["left"]) for row in bins])
    width = np.array([float(row["right"]) for row in bins]) - left
    shares = [100 * float(row["share"]) for row in bins]
    paths = sum(int(row["paths"]) for row in bins)
    fig, ax = plt.subplots(figsize=(9.8, 4.3), layout="constrained")
    ax.bar(left, shares, width=width, align="edge", color="#526c7a",
           edgecolor="white", linewidth=.45,
           label=f"{stock['fraction']:.2%} stock · {paths:,} simulated paths")
    ax.axvline(bank["mean"], color="#006b64", lw=2.5, ls="--",
               label=f"All bank · every path ends at {bank['mean']:.4f}")
    ax.set(title=f"B at a {stock['evaluation_drift']:.0%} stock drift",
           xlabel="Year-end wealth (initial wealth = 100)",
           ylabel=f"Paths per {width[0]:g}-unit bin (%)", ylim=(0, max(shares) * 1.24))
    ax.grid(axis="y")
    ax.legend(loc="upper right", frameon=False, fontsize=10.5)
    return fig


def b_drift_scores(market):
    """Value the same two stock fractions at each evaluation drift."""
    nominal = replace(market, radius=0.0)
    return [dict(stock_drift=float(drift),
                 nonrobust_fraction=nominal.b / (market.gamma * market.sigma**2),
                 robust_fraction=market.b / (market.gamma * market.sigma**2),
                 nonrobust_ce=fixed_policy_ce(nominal, drift),
                 robust_ce=fixed_policy_ce(market, drift))
            for drift in np.linspace(market.mu - market.radius, market.mu, 81)]


def plot_drift_scores(rows):
    drift = [100 * row["stock_drift"] for row in rows]
    fig, ax = plt.subplots(figsize=(9.8, 4.3), layout="constrained")
    for rule, label, color, style in (("nonrobust", "Non-robust", "#20383f", "-"),
                                       ("robust", "Robust", "#006b64", "--")):
        scores = [row[rule + "_ce"] for row in rows]
        ax.plot(drift, scores, style, color=color, lw=2.5,
                label=f"{label} · fixed {rows[0][rule + '_fraction']:.2%} in stock")
        ax.scatter([drift[0], drift[-1]], [scores[0], scores[-1]], color=color, s=26)
    tie = min(rows, key=lambda row: abs(row["nonrobust_ce"] - row["robust_ce"]))
    if math.isclose(tie["nonrobust_ce"], tie["robust_ce"], rel_tol=1e-12):
        x, y = 100 * tie["stock_drift"], tie["robust_ce"]
        ax.scatter([x], [y], s=60, color="white", edgecolor="#006b64", linewidth=2, zorder=4)
        ax.annotate(f"Equal value at {x:g}% drift", (x, y), xytext=(8, -28),
                    textcoords="offset points", color="#006b64", fontsize=11)
    ax.set(title="B changes evaluation market with both rules fixed",
           xlabel="Average annual stock return used to score the rules (%)",
           ylabel="Exact year-end certainty equivalent", xticks=drift[::20])
    ax.grid(axis="y")
    ax.legend(loc="upper left", frameon=False, fontsize=11)
    return fig


def plot_paired_gains(rows):
    """Give each case its own labeled axis so the small A intervals stay visible."""
    fig, panels = plt.subplots(1, 2, figsize=(11.8, 4.3), layout="constrained")
    fig.suptitle("How precisely does simulation measure the gain from robustness?",
                 fontsize=15, fontweight="bold")
    for case, subtitle, ax in zip(("A", "B"), ("benchmark", "stress test"), panels):
        selected = [row for row in rows if row["case"] == case]
        extent = max(abs(row[key]) for row in selected for key in ("ci_low", "ci_high"))
        ax.axvline(0, ls="--", color="#697c82", lw=1)
        for row in selected:
            y = 1 if row["scenario"] == "nominal" else 0
            lo, estimate, hi = row["ci_low"], row["mc_gap"], row["ci_high"]
            ax.errorbar(estimate, y, xerr=[[estimate - lo], [hi - estimate]],
                        fmt="o", capsize=6, color="#006b64", lw=2.4)
            ax.annotate(f"[{lo:+.4f}, {hi:+.4f}]", (estimate, y),
                        xytext=(0, 12), textcoords="offset points", ha="center", fontsize=10)
        ax.set(title=f"{case} · {subtitle}", yticks=[0, 1], yticklabels=["Stress", "Nominal"],
               xlabel="Robust CE minus non-robust CE (wealth units)",
               xlim=(-1.65 * extent, 1.65 * extent), ylim=(-.65, 1.65))
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x")
    fig.supxlabel("Dot = paired simulation estimate. Whisker = 95% interval. Each panel uses its own scale.",
                  fontsize=11)
    return fig


def plot_csvs(out, report=None):
    """Export the policy checks and economic comparisons from this run."""
    out = Path(out)
    if report is None:
        report = presentation_data(out)
    markets = {m["case"]: Market(**m) for m in report["markets"]}
    dark, muted, teal = "#20383f", "#685e56", "#087366"

    def save(fig, name):
        fig.savefig(out / (name + ".png"), dpi=200)
        fig.savefig(out / (name + ".pdf"))
        plt.close(fig)

    style = {"font.family": "DejaVu Sans", "font.size": 13, "axes.titlesize": 16,
             "axes.titlelocation": "left", "axes.titlepad": 10, "axes.titleweight": "bold",
             "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
             "axes.edgecolor": "#87969a", "grid.color": "#dce2e3",
             "savefig.facecolor": "white", "pdf.fonttype": 42}
    with plt.rc_context(style):
        rows = report["a_curve"]
        times = [r["time"] for r in rows]
        fig, ax = plt.subplots(figsize=(9.8, 3.9))
        fig.subplots_adjust(left=.10, right=.96, top=.86, bottom=.29)
        ax.grid(axis="y")
        for col, label, color, line in [
                ("nonrobust_analytical", "Non-robust formula", muted, "--"),
                ("robust_analytical", "Robust formula", dark, "-")]:
            vals = [r[col] for r in rows]
            ax.plot(times, vals, line, lw=2.7, color=color, label=label)
            ax.annotate(f"{vals[0]:.4f}", (times[0], vals[0]), xytext=(8, 8),
                        textcoords="offset points", color=color, fontsize=12)
        ax.plot(times[::5], [r["robust_pinn"] for r in rows[::5]], linestyle="none",
                marker="o", markersize=6.5, mfc="white", mec=teal, mew=1.7, label="Robust PINN")
        ax.set(title=f"A at wealth {rows[0]['wealth']:g}",
               xlabel="Time from today (years)", ylabel="Stock amount (wealth units)",
               xlim=(-.025, markets["A"].T + .025), ylim=(1.08, 1.89),
               xticks=[0, .25, .5, .75, 1], yticks=[1.2, 1.4, 1.6, 1.8])
        fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
        save(fig, "case_a_policy")

        analytical = [r for r in report["b_curve"] if r["method"] == "analytical"]
        fitted = [r for r in report["b_curve"] if r["method"] == "pinn"]
        exit_pp = 100 * abs(markets["B"].mu - markets["B"].r)
        fig, (whole, zoom) = plt.subplots(1, 2, figsize=(10.8, 4.6),
                                          gridspec_kw={"width_ratios": [1.15, 1]})
        fig.subplots_adjust(left=.09, right=.96, top=.86, bottom=.27, wspace=.38)
        for panel in (whole, zoom):
            panel.grid(axis="y")
            panel.plot([100*r["radius"] for r in analytical], [100*r["fraction"] for r in analytical],
                       color=dark, lw=2.4, label=f"Formula ({len(analytical)} radii)")
            panel.plot([100*r["radius"] for r in fitted], [100*r["fraction"] for r in fitted],
                       linestyle="none", marker="o", color=teal, ms=8, mfc="white", mew=1.8,
                       label=f"PINN ({len(fitted)} trained radii)")
            panel.axvline(exit_pp, color=muted, ls=":", lw=1.4)
            panel.set(xlabel="Drift radius (percentage points)", ylabel="Stock (% of wealth)")
        whole.set(title="Entire range", xlim=(-.38, 10.35), ylim=(-3, 49),
                  xticks=[0, 2, 4, 6, 8, 10], yticks=[0, 10, 20, 30, 40])
        zoom.set(title=f"Detail near {exit_pp:g} percentage points", xlim=(exit_pp-.14, exit_pp+.13),
                 ylim=(-.075, .85), xticks=[exit_pp-.1, exit_pp, exit_pp+.1], yticks=[0, .25, .50, .75])
        for row in fitted:
            radius, share = 100*row["radius"], 100*row["fraction"]
            panel = zoom if radius >= exit_pp-.14 else whole
            label = f"{share:.4f}%" if share else "0%"
            panel.annotate(label, (radius, share), xytext=(7, 8),
                           textcoords="offset points", color=teal, fontsize=12)
        fig.legend(*whole.get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False)
        save(fig, "case_b_radius")

        drift_scores = b_drift_scores(markets["B"])
        write_rows(out / "case_b_fixed_rules_by_drift.csv", drift_scores)
        save(plot_stress_distribution(read_rows(out / "case_b_stress_histogram.csv"),
                                      report["b_stress"]), "case_b_stress_distribution")
        save(plot_drift_scores(drift_scores), "case_b_fixed_rules_by_drift")
        save(plot_paired_gains(report["gaps"]), "paired_ce_intervals")


def run(mode, seed, out):
    s = MODES[mode]
    out.mkdir(exist_ok=True, parents=True)
    benchmarks = []
    for m in (A, B):
        for label, design in [("nonrobust_analytical", replace(m, radius=0)), ("robust_analytical", m)]:
            ce, amt = analytical(design, 0, m.x0)
            benchmarks.append(dict(case=m.case, design=label, design_radius=design.radius,
                                   effective_premium=design.b, analytical_initial_amount=float(amt),
                                   analytical_initial_fraction=float(amt/m.x0),
                                   analytical_worst_case_ce=float(ce)))
    write_rows(out/"analytical_benchmarks.csv", benchmarks)

    sensitivity = []
    for m in (A, B):
        _, baseline = analytical(replace(m, radius=0), 0, m.x0)
        for radius in RADII:
            _, amount = analytical(replace(m, radius=radius), 0, m.x0)
            sensitivity.append(dict(case=m.case, radius=radius, nonrobust_initial_amount=float(baseline),
                                    robust_initial_amount=float(amount), stock_fraction=float(amount/m.x0),
                                    fraction_of_nonrobust_holding=float(amount/baseline)))
    write_rows(out/"case_ab_uncertainty.csv", sensitivity)
    write_rows(out/"optimizer_search.csv", search_checks())
    history, training, metrics, grid = [], [], [], []
    primary = {}
    for m in TRAINED:
        # Repeat the main nonzero policies, including the near-threshold allocation.
        count = s.repeats if m == A or (m.case=="B" and m.radius in (.04,.079)) else 1
        for n in range(count):
            fit_seed = seed+n
            model, details = train(m, fit_seed, s, history)
            training.append(details)
            if n == 0:
                primary[m] = model
            for region in ("training_box", "outside_box"):
                record = audit(model, fit_seed, s, region, grid)
                metrics.append(record)
                if record["nonfinite_points"] or record["valid_rate"] < 1 or record["would_floor_points"]:
                    raise ArithmeticError(f"Invalid raw evaluation: {record}")
            main = metrics[-2]
            print(f"Case {m.case}; radius={m.radius:.3f}; seed={fit_seed}; "
                  f"grid max CE error={main['ce_max']:.3g}; "
                  f"max allocation error={main['allocation_max']:.3g} ({m.unit})", flush=True)
    write_rows(out/"training_history.csv", history)
    write_rows(out/"training_counts.csv", training)
    write_rows(out/"grid_diagnostics.csv", metrics)
    write_rows(out/"grid_values.csv", grid)

    t = np.linspace(0, A.T, 51)
    _, non = analytical(replace(A,radius=0), t, A.x0)
    _, rob = analytical(A, t, A.x0)
    pin = evaluate(primary[A], t, A.x0)[1]
    write_rows(out/"case_a_policy.csv",
               [dict(time=i, wealth=A.x0, nonrobust_analytical=j, robust_analytical=k,
                     robust_pinn=l, pinn_seed=seed) for i,j,k,l in zip(t,non,rob,pin)])
    sweep = []
    for radius in RADII:
        m = replace(B, radius=radius)
        ce, amt = analytical(m, 0, m.x0)
        sweep.append(dict(radius=radius, method="analytical", seed="", fraction=float(amt/m.x0),
                          ce=float(ce), time=0, wealth=m.x0))
        if m in primary:
            c, a, *_ = evaluate(primary[m], 0, m.x0)
            sweep.append(dict(radius=radius, method="pinn", seed=seed, fraction=float(a/m.x0),
                              ce=float(c), time=0, wealth=m.x0))
    write_rows(out/"case_b_radius.csv", sweep)

    # Include the exact maximizer in each grid of candidate stock fractions.
    curves = []
    for radius in (0.0, .04, B.radius):
        design = replace(B, radius=radius)
        drift = design.mu - radius
        _, best_amount = analytical(design, 0, design.x0)
        for fraction in np.unique(np.r_[np.linspace(0, .60, 61), best_amount/design.x0]):
            curves.append(dict(actual_drift=drift, fraction=float(fraction),
                               ce=fixed_policy_ce(design, drift, exposure=fraction)))
    write_rows(out/"case_b_ce_by_fraction.csv", curves)

    simulations, pairs, lookups, histogram = [], [], [], []
    mc_seed = seed + 2026000
    for m in (A, B):
        summary, paired, interpolation = simulate(m, primary[m], mc_seed, s, stress_histogram=histogram)
        simulations.extend(summary)
        pairs.extend(paired)
        lookups.append(interpolation)
    write_rows(out/"scenario_performance.csv", simulations)
    write_rows(out/"paired_ce.csv", pairs)
    write_rows(out/"lookup_checks.csv", lookups)
    write_rows(out/"case_b_stress_histogram.csv", histogram)
    write_rows(out/"pinn_precision.csv", pinn_precision_rows(out, seed))
    config = dict(mode=mode, primary_seed=seed, mc_seed=mc_seed, torch_version=str(torch.__version__),
                  numpy_version=np.__version__, matplotlib_version=matplotlib.__version__,
                  python_version=sys.version.split()[0], platform=platform.platform(),
                  dtype="float64", device="cpu", torch_threads=torch.get_num_threads(),
                  settings=asdict(s), train_box=TRAIN_BOX, width=WIDTH, hidden_layers=2,
                  learning_rate=.003, head_fd_epsilon=1e-4, head_svd_rcond=1e-8,
                  sobol_seed_offset=10000, denom_floor=DENOM_FLOOR, sweep_radii=RADII,
                  outside_audit_bands=[[40,59.5],[140.5,180]], mc_inference="paired influence-function delta method",
                  markets=[asdict(m) for m in (A,B)], independence="IID paths; common shocks across policies and scenarios")
    (out/"run_config.json").write_text(json.dumps(config, indent=2)+"\n", encoding="utf-8")
    report = presentation_data(out)
    write_rows(out / "report_data.csv", report["scenario_statistics"])
    (out / "presentation_data.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    plot_csvs(out, report)
    destination = out if NOTEBOOK_CELL else out.resolve()
    print(f"Completed {mode}. CSVs, figures and run configuration: {destination}")


def show_notebook_results(out):
    """Show the economic comparisons first, with numerical detail in the CSVs."""
    from html import escape
    from IPython.display import HTML, Image, Markdown, display

    d = json.loads((out / "presentation_data.json").read_text(encoding="utf-8"))
    markets = {m["case"]: Market(**m) for m in d["markets"]}
    a, b = markets["A"], markets["B"]

    def table(title, heads, body, explanation):
        display(Markdown("### " + title))
        columns = "".join(f"<th scope='col'>{escape(h)}</th>" for h in heads)
        lines = []
        for row in body:
            first, *values = row
            cells = "".join(f"<td>{escape(v)}</td>" for v in values)
            lines.append(f"<tr><th scope='row'>{escape(first)}</th>{cells}</tr>")
        display(HTML("<div style='overflow-x:auto'><table style='font-variant-numeric:tabular-nums'>"
                     f"<thead><tr>{columns}</tr></thead><tbody>{''.join(lines)}</tbody></table></div>"))
        display(Markdown(explanation))

    def figure(title, name, explanation):
        display(Markdown("### " + title))
        display(Image(filename=str(out / (name + ".png")), width=880))
        display(Markdown(explanation))

    common = {(r["case"], r["radius"]): r for r in d["common"]}
    radii = sorted({r["radius"] for r in d["common"]})
    comparison = []
    for market in (a, b):
        row = ["A · mild benchmark" if market.case == "A" else "B · severe stress test"]
        for radius in radii:
            entry = common[market.case, radius]
            amount = f"{entry['amount']:.4f}"
            row.append(amount + (" (assigned)" if entry["assigned"] else ""))
        row.append(f"{100*abs(market.mu-market.r):g} pp")
        comparison.append(row)
    start = d["initial"][0]
    table("How much of the initial 100 goes into stock?",
          ["Case"] + [f"Radius {100*r:g} pp" for r in radii] + ["Exit threshold"],
          comparison,
          f"Read across a row to change only the radius. The marked cells are the assigned cases. "
          f"In A, moving {start['cut_amount']:.4f} to the bank cuts the stock share by "
          f"{start['cut_wealth_pp']:.4f} percentage points of total wealth, or "
          f"{start['cut_stock_pct']:.2f}% of A’s original stock position. "
          "Across rows the bank rate, volatility and investor preferences also change.")

    figure("Does the neural solver reproduce the benchmark A decision?", "case_a_policy",
           "The physics-informed neural network (PINN) is trained on the control equation. "
           "Its circles show every fifth evaluated time at the same wealth as the formula. "
           "The two lines are the rules for ignoring and allowing drift uncertainty.")
    below = next(r for r in d["solver"] if r["case"] == "B" and r["radius"] < b.radius)
    figure("How close can B get to the exit and still hold stock?", "case_b_radius",
           f"At {100*below['radius']:g} points the worst expected stock return is "
           f"{b.mu-below['radius']:.1%}, just above the bank’s {b.r:.0%}. "
           f"The PINN recovers a {100*below['pinn']:.4f}% stock holding. At {100*b.radius:g} "
           "points the model sets the holding to zero. The right panel enlarges the marked threshold region.")

    def policy_name(row):
        return ("Non-robust" if row["policy"] == "nonrobust" else "Robust") + f" · {row['fraction']:.2%} stock"

    stressed = d["b_stress"]
    display(Markdown("### How much sure year-end wealth would B accept for the risky investment?\n"
                     "The **certainty equivalent (CE)** is the guaranteed sum B values as highly as the investment."))
    table("Same theoretical average, different risks in stressed B",
          ["Fixed B rule", "Theoretical mean", "Theoretical SD", "Exact CE"],
          [[policy_name(r), f"{r['mean']:.4f}", f"{r['sd']:.4f}", f"{r['ce']:.4f}"] for r in stressed],
          f"Each row uses the same {stressed[0]['evaluation_drift']:.0%} stock drift. SD measures the spread of outcomes. "
          f"B values the sure bank outcome {stressed[1]['ce']-stressed[0]['ce']:.4f} wealth units more, "
          "although the two averages agree. Apply B’s utility to each wealth outcome, average the scores, "
          "then find the sure sum with that score: $U(\\mathrm{CE})=E[U(X_T)]$.")
    figure("Where do the simulated year-end balances land?", "case_b_stress_distribution",
           "Each bar groups terminal balances from the fixed stock rule. The vertical line marks "
           "the balance earned on every all-bank path. Both rules have the same theoretical mean.")

    table("What changes when we score the same B rule in two markets?",
          ["Fixed B rule", f"Nominal drift {b.mu:.0%} · exact CE", f"Stress drift {b.mu-b.radius:.0%} · exact CE"],
          [[policy_name(r), f"{r['nominal_ce']:.4f}", f"{r['stress_ce']:.4f}"] for r in d["b_matrix"]],
          "Read across to change the evaluation market while holding the stock rule fixed. "
          "Read down to compare two rules in one market. With zero exposure the bank outcome is certain.")
    figure("At what stock drift do the two fixed B rules have equal value?", "case_b_fixed_rules_by_drift",
           "The horizontal axis changes the evaluation drift. Both stock fractions stay fixed. "
           "Between the two assigned markets, the exact curves meet at a 6% stock drift.")

    by_market = {(r["case"], r["scenario"]): r["gap"] for r in d["gaps"]}
    table("What does robustness cost or protect?",
          ["Case", "Nominal market", "Stressed market"],
          [[case, f"{by_market[case,'nominal']:+.4f}", f"{by_market[case,'stress']:+.4f}"] for case in markets],
          "Each signed number is exact robust CE minus exact non-robust CE in the same market, in year-end "
          "wealth units. A positive difference favors the robust rule. Each case uses its own utility.")
    figure("Can the paired simulation distinguish the gains from zero?", "paired_ce_intervals",
           "Read each interval against zero within its own panel. The intervals measure sampling "
           "uncertainty in the CE difference. Their signs show which rule scores higher in each market.")

    checks = []
    for row in d["solver"]:
        fraction = row["case"] == "B"
        scale = 100 if fraction else 1
        checks.append([f"{row['case']} · {100*row['radius']:g} pp",
                       "% of wealth" if fraction else "wealth units",
                       f"{scale*row['formula']:.4f}", f"{scale*row['pinn']:.4f}"])
    table("Which stock choices did the PINN reproduce at the same state?",
          ["Case and radius", "Holding unit", "Robust formula", "Robust PINN"],
          checks,
          f"All three rows use time 0 and wealth {a.x0:g}. The positive holdings test recovery from value "
          "derivatives. The zero branch follows from the model. The transformed correction is constant in "
          "these benchmarks, which helps explain the high precision. "
          "The full 12 evaluations are in `scenario_performance.csv`, full-precision checks in "
          "`pinn_precision.csv` and paired simulation intervals in `paired_ce.csv`.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="run independent analytical and numerical checks")
    parser.add_argument("--mode", choices=MODES, default="quick")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--output", type=Path,
                        help="output directory (default: results for full, results_quick for quick)")
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(args.seed)
    if args.self_test:
        self_test()
    else:
        run(args.mode, args.seed, args.output or Path("results" if args.mode=="full" else "results_quick"))


if __name__ == "__main__":
    if NOTEBOOK_CELL:
        output_dir = Path("ams516_results") / NOTEBOOK_MODE
        main(["--self-test"])
        main(["--mode", NOTEBOOK_MODE, "--output", str(output_dir)])
        show_notebook_results(output_dir)
    else:
        main()
