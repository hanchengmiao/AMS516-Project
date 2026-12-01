"""AMS 516, Topic 14. Robust portfolio choice under drift uncertainty.

Run with --self-test, --mode quick, or --mode full. Only the PDE and the
terminal condition enter training. All financial figures use exported CSVs.
"""
import argparse
import csv
import json
import math
import platform
import sys
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn


@dataclass(frozen=True)
class Market:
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
        ce = x * np.exp(m.r * tau) + tau * m.b**2 / (2 * m.gamma * m.sigma**2)
        amount = np.exp(-m.r * tau) * m.b / (m.gamma * m.sigma**2)
    else:
        ce = x * np.exp((m.r + m.b**2 / (2 * m.gamma * m.sigma**2)) * tau)
        amount = x * m.b / (m.gamma * m.sigma**2)
    return ce, amount


def allocation(m, amount, x):
    """The reported unit is amount in A and fraction in B."""
    return amount if m.case == "A" else amount / x


def fixed_policy_ce(design, market_drift):
    """Evaluate an analytical feedback under a specified actual stock drift."""
    premium = market_drift - design.r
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
        return base + tau * self.scale * self.net(features)


def differential(q, t, x, training=False):
    qt, qx = torch.autograd.grad(q.sum(), (t, x), create_graph=True)
    qxx = torch.autograd.grad(qx.sum(), x, create_graph=training, allow_unused=True)[0]
    if qxx is None:  # A function affine in wealth has exactly zero curvature.
        qxx = torch.zeros_like(x)
    return qt, qx, qxx


def hjbi(m, x, qt, qx, qxx, protect=False):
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


def simulate(m, model, seed, s):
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
            paired_se = (infl-base_infl).std(ddof=1)/math.sqrt(s.paths)
            paired.append(dict(case=m.case, scenario=scenario, policy=better, reference=reference,
                               analytical_ce_difference=(None if exact is None else exact-base_exact),
                               monte_carlo_ce_difference=gap, paired_se=paired_se,
                               paired_ci_low=gap-1.96*paired_se, paired_ci_high=gap+1.96*paired_se))
    interpolation = dict(case=m.case, nodes=len(mesh), times=s.steps, outside_lookups=misses,
                         midpoint_max_abs_error=midpoint_error, allocation_unit=m.unit)
    return summary, paired, interpolation


def plot_csvs(out):
    """All plotted points are reread from exported numerical results."""
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.labelcolor": "#252525", "text.color": "#202020",
                         "axes.edgecolor": "#666666", "savefig.facecolor": "white"})
    def axes(xlabel, ylabel):
        fig, ax = plt.subplots(figsize=(7.2, 3.75), layout="constrained")
        ax.grid(axis="y", color=".87", linewidth=.7)
        ax.set_axisbelow(True)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        return fig, ax

    def save(fig, name):
        fig.savefig(out/name, dpi=220)
        plt.close(fig)

    a = read_rows(out/"case_a_policy.csv")
    fig, ax = axes("Time (years)", "Stock amount (wealth units)")
    t = [float(i["time"]) for i in a]
    for col, label, style, color in [
        ("nonrobust_analytical", "Non-robust analytical", "--", ".45"),
        ("robust_analytical", "Robust analytical", "-", ".1")]:
        ax.plot(t, [float(i[col]) for i in a], style, color=color, lw=2, label=label)
    ax.plot(t[::5], [float(i["robust_pinn"]) for i in a[::5]], "o", mfc="white",
            mec=".05", ms=5.5, label="Robust PINN")
    ax.set(xlim=(-.025,1.025), ylim=(1.12,1.87), yticks=[1.2,1.4,1.6,1.8])
    ax.legend(loc="center left", frameon=False, ncol=1)
    save(fig,"case_a_policy.png")

    sweep = read_rows(out/"case_b_radius.csv")
    fig, ax = axes("Drift uncertainty radius (percentage points)", "Stock allocation (% of wealth)")
    for method in ("analytical", "pinn"):
        vals = [v for v in sweep if v["method"] == method]
        x = [100*float(v["radius"]) for v in vals]
        y = [100*float(v["fraction"]) for v in vals]
        if method == "analytical":
            ax.plot(x, y, color=".1", lw=2, label="Analytical")
        else:
            ax.plot(x, y, "o", mfc="white", mec=".05", ms=6, label="Trained PINN")
    ax.axvline(100*abs(B.mu-B.r), color=".45", ls=":", label="Exit threshold")
    ax.set(xlim=(-.3,10.3), ylim=(-2.4,46), xticks=[0,2,4,6,8,10], yticks=[0,10,20,30,40])
    ax.legend(frameon=True, framealpha=1, edgecolor="none", facecolor="white", loc="upper right")
    # Show the small positive policy separately from the threshold marker.
    zoom = ax.inset_axes([.11, .14, .32, .26])
    for method in ("analytical", "pinn"):
        vals = [v for v in sweep if v["method"] == method]
        x = [100*float(v["radius"]) for v in vals]
        y = [100*float(v["fraction"]) for v in vals]
        zoom.plot(x, y, "-" if method == "analytical" else "o", color=".15",
                  lw=1.2, ms=4.5, mfc="white")
    zoom.axvline(100*abs(B.mu-B.r), color=".5", ls=":", lw=1)
    zoom.set(xlim=(7.85, 8.15), ylim=(-.12,.86), xticks=[7.9,8.0,8.1], yticks=[0,.5])
    zoom.set_title("Near the threshold", fontsize=9)
    zoom.tick_params(labelsize=8, pad=1, length=2)
    save(fig,"case_b_radius.png")

    pairs = [r for r in read_rows(out/"paired_ce.csv") if r["policy"]=="robust_analytical"]
    fig, axes_ = plt.subplots(1, 2, figsize=(8.2, 3.2), layout="constrained")
    for ax, m in zip(axes_, (A, B)):
        vals = [r for r in pairs if r["case"]==m.case]
        mc = np.array([float(v["monte_carlo_ce_difference"]) for v in vals])
        exact = np.array([float(v["analytical_ce_difference"]) for v in vals])
        err = np.array([float(v["paired_se"])*1.96 for v in vals])
        ax.axhline(0, color=".6", lw=.8)
        ax.errorbar(np.arange(2)-.06, mc, yerr=err, fmt="o", color=".2", mfc="white",
                    capsize=4, label="Paired MC, 95% CI")
        ax.plot(np.arange(2)+.06, exact, "x", color=".05", ms=7, label="Analytical")
        ax.set(xticks=[0,1], xticklabels=["Nominal","Stress"], xlim=(-.45,1.45),
               title=f"Case {m.case}")
        ax.grid(axis="y", color=".9")
    axes_[0].set_ylabel("Robust − non-robust CE\n(wealth units)")
    fig.legend(*axes_[0].get_legend_handles_labels(), loc="outside lower center", ncol=2, frameon=False)
    save(fig,"scenario_ce_gaps.png")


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

    simulations, pairs, lookups = [], [], []
    mc_seed = seed + 2026000
    for m in (A, B):
        summary, paired, interpolation = simulate(m, primary[m], mc_seed, s)
        simulations.extend(summary)
        pairs.extend(paired)
        lookups.append(interpolation)
    write_rows(out/"scenario_performance.csv", simulations)
    write_rows(out/"paired_ce.csv", pairs)
    write_rows(out/"lookup_checks.csv", lookups)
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
    print(f"Completed {mode}. CSVs, figures and run configuration: {out.resolve()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="run independent analytical and numerical checks")
    parser.add_argument("--mode", choices=MODES, default="quick")
    parser.add_argument("--seed", type=int, default=516)
    parser.add_argument("--output", type=Path,
                        help="output directory (default: results for full, results_quick for quick)")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(args.seed)
    if args.self_test:
        self_test()
    else:
        run(args.mode, args.seed, args.output or Path("results" if args.mode=="full" else "results_quick"))


if __name__ == "__main__":
    main()
