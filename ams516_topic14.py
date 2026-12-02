"""AMS 516, Topic 14. Robust portfolio choice under drift uncertainty.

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
    """Evaluate three policies on common shocks in the nominal and stressed markets."""
    rng = np.random.default_rng(seed)
    dt = m.T / s.steps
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
        z = rng.standard_normal(s.paths)  # shared by all three strategies and both markets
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


def plot_csvs(out):
    """Draw the figures from exported values and save printable vector copies."""
    from matplotlib.ticker import MaxNLocator

    ink, teal, rust, blue = "#243941", "#087568", "#9b4c25", "#315f87"
    gray = "#626d73"
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 13, "axes.titlesize": 15,
        "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 10,
        "axes.labelsize": 13, "xtick.labelsize": 12, "ytick.labelsize": 12,
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#9aa7a9",
        "axes.labelcolor": ink, "text.color": ink, "xtick.color": ink, "ytick.color": ink,
        "grid.color": "#dbe2e2", "grid.linewidth": .8, "axes.axisbelow": True,
        "savefig.facecolor": "white", "pdf.fonttype": 42,
    })

    def save(fig, name):
        fig.savefig(out / (name + ".png"), dpi=220)
        fig.savefig(out / (name + ".pdf"))
        plt.close(fig)

    def bottom_legend(fig, handles, labels):
        fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.5, .005),
                   ncol=len(labels), frameon=False, fontsize=12.5, handlelength=2.2)

    a = read_rows(out / "case_a_policy.csv")
    t = np.array([float(r["time"]) for r in a])
    exact = np.array([float(r["robust_analytical"]) for r in a])
    pinn = np.array([float(r["robust_pinn"]) for r in a])
    nonrob = np.array([float(r["nonrobust_analytical"]) for r in a])
    fig, (ax, err) = plt.subplots(2, 1, sharex=True, figsize=(10.4, 5.05),
                                  gridspec_kw={"height_ratios": [1.55, 1]})
    fig.subplots_adjust(left=.135, right=.967, top=.91, bottom=.23, hspace=.46)
    for panel in (ax, err):
        panel.grid(axis="y")
    ax.set_title("Stock held at wealth 100")
    base, = ax.plot(t, nonrob, "--", color=rust, lw=2.2, label="Non-robust formula")
    ref, = ax.plot(t, exact, color=ink, lw=4, label="Robust formula")
    net, = ax.plot(t, pinn, "--o", markevery=5, ms=5.6, mfc="white", mec=teal, mew=1.4,
                   color=teal, lw=1.7, label="Robust PINN")
    ax.set(ylabel="Stock amount", xlim=(-.02, 1.02), ylim=(1.12, 1.87), yticks=[1.2, 1.4, 1.6, 1.8])
    for y, color in ((nonrob[0], rust), (exact[0], ink)):
        ax.annotate(f"{y:.4f}", (t[0], y), xytext=(5, 7), textcoords="offset points", color=color, fontsize=12)
    d = pinn - exact
    peak = np.abs(d).max()
    exponent = math.floor(math.log10(peak)) if peak else 0
    scale = 10.0**exponent
    err.set_title("PINN minus robust formula at each time")
    err.axhline(0, color=gray, lw=1)
    err.vlines(t, 0, d/scale, color=teal, lw=1)
    err.scatter(t, d/scale, s=20, color=teal, zorder=3)
    err.set(xlabel="Time from today (years)", xticks=[0, .25, .50, .75, 1],
            ylabel=rf"$10^{{{exponent}}}$ wealth units" if peak else "Wealth units")
    if not peak:
        err.set(ylim=(-1, 1), yticks=[0])
    else:
        err.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
    bottom_legend(fig, [base, ref, net], [line.get_label() for line in (base, ref, net)])
    save(fig, "case_a_policy")

    sweep = read_rows(out / "case_b_radius.csv")
    analytical = [r for r in sweep if r["method"] == "analytical"]
    fitted = [r for r in sweep if r["method"] == "pinn"]
    fig, (whole, zoom) = plt.subplots(1, 2, figsize=(10.4, 4.55), gridspec_kw={"width_ratios": [1.25, 1]})
    fig.subplots_adjust(left=.09, right=.973, top=.88, bottom=.27, wspace=.29)
    for panel in (whole, zoom):
        panel.grid(axis="y")
        formula_line, = panel.plot([100*float(r["radius"]) for r in analytical],
                                   [100*float(r["fraction"]) for r in analytical], color=ink, lw=2.3)
        points, = panel.plot([100*float(r["radius"]) for r in fitted],
                             [100*float(r["fraction"]) for r in fitted], linestyle="none", marker="o",
                             color=teal, ms=8, mfc="white", mew=2, zorder=4)
        panel.axvline(100*abs(B.mu-B.r), color=gray, ls=":", lw=1.4)
        panel.set_xlabel("Drift uncertainty (percentage points)")
    whole.set(title="Full range", ylabel="Stocks (% of wealth)", xlim=(-.35, 10.35), ylim=(-2.6, 48),
              xticks=[0,2,4,6,8,10], yticks=[0,10,20,30,40])
    zoom.set(title="Near the 8-point threshold", xlim=(7.86,8.13), ylim=(-.07,.84),
             xticks=[7.9,8,8.1], yticks=[0,.25,.50,.75])
    for r in fitted:
        radius, share = 100*float(r["radius"]), 100*float(r["fraction"])
        panel = zoom if radius >= 7.86 else whole
        fmt = ".4f" if panel is zoom else ".2f"
        panel.annotate((format(share,fmt) if share else "0") + "%", (radius,share),
                       xytext=(8, 8), textcoords="offset points", fontsize=12, color=teal)
    bottom_legend(fig, [formula_line, points], [f"Formula ({len(analytical)} radii)", f"PINN ({len(fitted)} separate fits)"])
    save(fig, "case_b_radius")

    benchmarks = {(r["case"], r["design"]):float(r["analytical_initial_amount"])
                  for r in read_rows(out / "analytical_benchmarks.csv")}
    colors = {"A":teal, "B":"#565487"}
    case_titles = {"A":"A · benchmark", "B":"B · severe"}
    fig, (values, bars) = plt.subplots(1, 2, figsize=(10.4, 3.55),
                                       gridspec_kw={"width_ratios":[1.18,1]})
    fig.subplots_adjust(left=.035, right=.955, top=.84, bottom=.25, wspace=.12)
    values.axis("off")
    values.set(xlim=(0,1), ylim=(-.55,1.62))
    for x, title in ((.01,"Case"),(.56,"Non-robust"),(.96,"Robust")):
        values.text(x,1.43,title,ha="left" if x<.1 else "right",fontsize=13,color=gray)
    bars.set_title("Original stock holding removed")
    bars.set(ylim=(-.55,1.62), xlim=(0,100), yticks=[], xticks=[0,25,50,75,100],
             xlabel="Reduction from each case’s non-robust holding (%)")
    bars.grid(axis="x")
    bars.spines["left"].set_visible(False)
    for case, y in (("A",1),("B",0)):
        non = benchmarks[case, "nonrobust_analytical"]
        robust = benchmarks[case, "robust_analytical"]
        cut = 100 * (non-robust) / non
        col = colors[case]
        values.text(.01,y,case_titles[case],va="center",fontsize=15,fontweight="bold",color=col)
        for x, amount in ((.56,non),(.96,robust)):
            values.text(x,y,f"{amount:.4f}" if amount else "0",ha="right",va="center",fontsize=16)
        bars.barh(y, 100, height=.32, color="#eef1f1")
        bars.barh(y, cut, height=.32, color=col)
        bars.text(cut-2.4 if cut>85 else cut+2, y, "100%" if math.isclose(cut,100) else f"{cut:.2f}%",
                  ha="right" if cut>85 else "left",va="center",fontweight="bold",
                  color="white" if cut>85 else col,fontsize=13.5)
    values.set_title("Stock amount out of 100",x=.01)
    save(fig,"case_ab_initial_positions")

    pairs = {(r["case"],r["scenario"]):r for r in read_rows(out / "paired_ce.csv")
             if (r["policy"],r["reference"]) == ("robust_analytical","nonrobust_analytical")}
    order = [("A","nominal"),("A","stress"),("B","nominal"),("B","stress")]
    fig, (chart, numbers) = plt.subplots(1,2,sharey=True,figsize=(10.4,3.85),
                                         gridspec_kw={"width_ratios":[4.1,1]})
    fig.subplots_adjust(left=.24,right=.97,top=.85,bottom=.24,wspace=.025)
    chart.set_title("Same money scale for both cases")
    numbers.set_title("CE change",loc="center")
    chart.grid(axis="x")
    chart.axvline(0,color=gray,lw=1.4)
    numbers.axis("off")
    nums = [float(pairs[key]["analytical_ce_difference"]) for key in order]
    bound = math.ceil(max(map(abs, nums))*1.05*2)/2 or 1.
    chart.set(xlim=(-bound, bound), xticks=np.linspace(-bound,bound,5),
              xlabel="Robust CE minus non-robust CE (wealth units)")
    chart.set_yticks([3,2,1,0], labels=["A benchmark · nominal", "A benchmark · stress",
                                         "B severe · nominal", "B severe · stress"])
    chart.set_ylim(-.5,3.5)
    for panel in (chart,numbers):
        panel.axhline(1.5,color="#d0d8d8",lw=1)
    numbers.set_xlim(0,1)
    for (case,market), y, gain in zip(order,[3,2,1,0],nums):
        col = colors[case]
        chart.hlines(y, 0, gain, color=col, lw=4)
        chart.plot(gain,y,marker="o" if case=="A" else "s",color=col,ms=8)
        numbers.text(.52,y,f"{gain:+.4f}",ha="center",va="center",color=col,fontsize=15,fontweight="bold")
    save(fig,"scenario_ce_gaps")

    path = out / "case_ab_uncertainty.csv"
    if path.is_file():
        rows = read_rows(path)
        fig, ax = plt.subplots(figsize=(10.4,4.65))
        fig.subplots_adjust(left=.135,right=.96,top=.92,bottom=.28)
        ax.grid(axis="y")
        handles = []
        labels = []
        for market, style, marker in ((A,"-","o"),(B,"--","s")):
            design = [r for r in rows if r["case"] == market.case]
            x = [100*float(r["radius"]) for r in design]
            y = [100*float(r["fraction_of_nonrobust_holding"]) for r in design]
            line, = ax.plot(x,y,style,color=colors[market.case],lw=2.8)
            handles.append(line)
            labels.append(case_titles[market.case])
            given = next(r for r in design if float(r["radius"]) == market.radius)
            radius = 100*market.radius
            retained = 100*float(given["fraction_of_nonrobust_holding"])
            ax.plot(radius,retained,marker=marker,color=colors[market.case],mec="white",mew=1.3,ms=10,zorder=4)
            offset = (8,14) if market.case=="A" else (8,16)
            value = f"{retained:.2f}%" if retained else "0%"
            label = f"{market.case} ({radius:g} pp) · {value} kept"
            ax.annotate(label,(radius,retained),xytext=offset,textcoords="offset points",fontsize=13,
                        ha="left",color=colors[market.case])
        ax.set(xlim=(-.25,10.35),ylim=(-7,107),xticks=[0,2,4,6,7,8,10],yticks=[0,25,50,75,100],
               xlabel="Allowed error in annual stock drift (percentage points)",
               ylabel="Original stock holding\nstill invested (%)")
        bottom_legend(fig,handles,labels)
        save(fig,"case_ab_uncertainty")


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
    plot_csvs(out)
    destination = out if NOTEBOOK_CELL else out.resolve()
    print(f"Completed {mode}. CSVs, figures and run configuration: {destination}")


def report_tables(out):
    """Build the economic results and the numerical audit from the full-precision CSVs."""
    config = json.loads((out/"run_config.json").read_text(encoding="utf-8"))
    markets = [Market(**m) for m in config["markets"]]
    data = read_rows(out/"scenario_performance.csv")
    grouped = {(r["case"],r["scenario"],r["policy"]):r for r in data}
    pairs = {(r["case"],r["scenario"]):r for r in read_rows(out/"paired_ce.csv")
             if (r["policy"],r["reference"]) == ("robust_analytical","nonrobust_analytical")}
    precision_file = out/"pinn_precision.csv"
    precision = (read_rows(precision_file) if precision_file.exists()
                 else pinn_precision_rows(out,config["primary_seed"]))
    design, matrix, detail, gains, risk, accuracy, ce_check = [], [], [], [], [], [], []
    rules = {"nonrobust_analytical":"Non-robust formula", "robust_analytical":"Robust formula",
             "robust_pinn":"Robust PINN"}
    for m in markets:
        group = "A benchmark" if m.case=="A" else "B severe"
        preference = "Exponential" if m.case=="A" else "CRRA"
        design.append([group,f"{preference}, γ = {m.gamma:g}",
                       f"{m.mu-m.radius:.0%} to {m.mu+m.radius:.0%}",f"{m.r:.0%}",f"{m.sigma:.0%}"])
        for scenario in ("nominal","stress"):
            rows = [grouped[m.case,scenario,p] for p in rules]
            market = f'{scenario.title()} ({float(rows[0]["actual_drift"]):.0%})'
            matrix.append([group,market,*(f'{float(r["monte_carlo_ce"]):.4f}' for r in rows)])
            g = pairs[m.case,scenario]
            gains.append([group,market,f'{float(g["analytical_ce_difference"]):+.6f}',
                          f'{float(g["monte_carlo_ce_difference"]):+.6f}',
                          f'[{float(g["paired_ci_low"]):+.6f}, {float(g["paired_ci_high"]):+.6f}]'])
            for r in rows:
                mean, sd, ce = [f'{float(r[key]):.4f}' for key in
                                ("monte_carlo_mean_wealth","monte_carlo_sd_wealth","monte_carlo_ce")]
                exact = f'{float(r["analytical_ce"]):.4f}' if r["analytical_ce"] else "—"
                detail.append([group,market,rules[r["policy"]],mean,sd,ce,exact])
                if scenario=="stress" and r["policy"]!="robust_pinn":
                    risk.append([group,rules[r["policy"]],mean,sd,ce])
    audited = [r for r in precision if r["check"]=="max_grid_holding_error"]
    initial = next(r for r in precision if r["check"]=="policy_at_x0"
                   and r["case"]=="A" and float(r["time"])==0)
    for r in [initial,*audited]:
        radius = 100*float(r["radius"])
        name = f'{r["case"]} · {radius:g} pp' + (" (initial)" if r is initial else "")
        delta = float(r["pinn_minus_formula"])
        accuracy.append([name,f'{float(r["time"]):.4g}, {float(r["wealth"]):.5g}',
                         r["robust_formula"],r["robust_pinn"],f"{delta:+.5e}" if delta else "0"])
    for r in precision:
        if r["metric"]=="monte_carlo_ce":
            ce_check.append([r["case"],r["scenario"].title(),r["robust_formula"],r["robust_pinn"],r["pinn_minus_formula"]])
    return {
        "design": (["Case","Utility","Stock drift range","Bank rate","Stock volatility"],design),
        "matrix": (["Case","Market (stock drift)","Non-robust formula","Robust formula","Robust PINN"],matrix),
        "detail": (["Case","Market","Rule","Mean wealth","SD","Simulated CE","Exact CE"],detail),
        "risk": (["Case","Rule","Mean wealth","Wealth SD","Simulated CE"],risk),
        "gains": (["Case","Market","Exact gain","Simulated gain","Paired 95% interval"],gains),
        "accuracy": (["Case and radius","Time, wealth","Robust formula","Robust PINN","PINN − formula"],accuracy),
        "ce_check": (["Case","Market","Robust formula CE","Robust PINN CE","PINN − formula"],ce_check),
    }


def show_notebook_results(out):
    from html import escape
    from IPython.display import HTML, Image, Markdown, display

    tables = report_tables(out)

    def figure(title, name, caption):
        display(Markdown("### " + title))
        display(Image(filename=str(out/(name+".png")),width=920))
        display(Markdown(caption))

    def table(title, key):
        headers, rows = tables[key]
        head = "".join(f"<th scope='col'>{escape(h)}</th>" for h in headers)
        body = "".join("<tr>" + "".join(f"<td>{escape(v)}</td>" for v in row) + "</tr>" for row in rows)
        display(Markdown("### "+title))
        display(HTML("<div style='overflow-x:auto'><table style='font-size:14px; font-variant-numeric:tabular-nums'>"
                     f"<thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"))

    table("Table 1 · A is the benchmark and B is the severe case", "design")
    figure("Figure 1 · How much stock does each case give up?", "case_ab_initial_positions",
           "Amounts use the same initial wealth of 100. Each percentage reduction is measured against that case’s own non-robust position.")
    figure("Figure 2 · Score each preselected rule in two markets", "scenario_ce_gaps",
           "The figure shows exact CE differences. A positive value favors the robust rule. "
           "Each rule is fixed before either market is evaluated.")
    table("Table 2 · Terminal wealth and certainty equivalent (CE), all 12 outcomes", "detail")
    figure("Figure 3 · Change the uncertainty and recalculate the initial decision", "case_ab_uncertainty",
           "For each case, 100% means its stock holding at zero drift uncertainty. Only the radius changes within a curve. "
           "The filled markers identify the two assigned cases.")
    table("Table 3 · What changes in the stressed market?", "risk")
    table("Table 4 · Robust minus non-robust CE, with sampling uncertainty", "gains")
    display(Markdown("## Solver checks"))
    figure("Appendix A · Can the PINN recover the benchmark policy over time?", "case_a_policy",
           "At wealth 100 the top panel connects all 51 PINN evaluations. Each lower-panel mark is the signed error at one time.")
    figure("Appendix B · Does the PINN track the exit from stocks?", "case_b_radius",
           "Stock weight is measured as a percentage of total wealth. The four open circles mark the separately fitted radii.")
    table("Table 5 · Matched policy estimates at full precision", "accuracy")
    display(Markdown("A uses wealth units. B uses a fraction of wealth from 0 to 1. After the initial row, each row "
                     "is the state with the largest absolute holding error on that model’s independent evaluation grid."))
    table("Table 6 · Simulated CE at full stored precision", "ce_check")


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
