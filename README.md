# Robust Portfolio Choice under Drift Uncertainty

**Analytical benchmarks and a PINN solver · Stony Brook University · AMS 516 · Topic 14**

How much of an initial 100 should an investor put in stock when its expected return is uncertain? **Benchmark A** cuts the initial stock amount from **1.6983 to 1.2131**, a 28.57% reduction in its stock holding. **Severe case B** cuts its stock share from **42.67% to 0%**. B’s lowest plausible stock drift equals its bank rate. Each chosen rule is then evaluated in both a nominal market and a stressed market. A physics-informed neural network (PINN) provides an independent numerical check of the robust formula.

[Editable PowerPoint with speaker notes](slides/AMS516_Topic14_Slides.pptx) · [Slides as PDF](slides/AMS516_Topic14_Slides.pdf) · [Figures and full-precision tables](slides/AMS516_Results_Appendix.pdf)

## Run in one Jupyter cell

Open the **single Python file** on GitHub, click **Raw**, and copy its entire contents. Paste everything into one empty Python code cell in Jupyter and press **Shift+Enter**. The cell runs the self-test, trains the networks and simulates 120,000 paths with 64 time steps. It displays five figures and six tables and writes the data and figures to `ams516_results/full/`. It creates that folder in the current working directory. [Single Python file](ams516_topic14.py)

The downloadable notebook already contains that exact cell and its full-run output. You can open it to inspect the results or rerun the cell. Both entry points run on CPU and generate all inputs internally. The cell installs any missing NumPy, Matplotlib and PyTorch packages into the active kernel, which requires internet access for the installation. To use the smaller simulation, change `NOTEBOOK_MODE = "full"` to `"quick"` near the top of the cell. [Executed one-cell notebook](AMS516_Topic14.ipynb) · [Full-run files](results/)

## Run as a Python script

The tested interpreter is Python 3.12. In Windows PowerShell, open the repository folder in VS Code and create an environment.

~~~powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
~~~

Select `.venv` with **Python: Select Interpreter** in VS Code. On Linux or macOS use `python3.12 -m venv .venv` and `source .venv/bin/activate`. For the tested CPU build on Windows or Linux, install the CPU wheel first with `python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.7.1`. Then, from the repository root, run the following commands.

~~~shell
python -m pip install -r requirements.txt
python ams516_topic14.py --self-test
python ams516_topic14.py --mode quick
python ams516_topic14.py --mode full
~~~

If you have the repository on disk, you can also run the script from Jupyter using a kernel in the same environment.

~~~python
%run ./ams516_topic14.py --self-test
%run ./ams516_topic14.py --mode quick
%run ./ams516_topic14.py --mode full
~~~

For the script entry point, quick mode writes `results_quick/` and full mode writes `results/`. Use `--output another_directory` to select the output folder or `--seed` to set the primary seed. The published run used Python 3.12.14, PyTorch 2.7.1+cpu, NumPy 2.3.5 and Matplotlib 3.10.8. A fresh Jupyter kernel reproduced the full results from one pasted cell in an empty directory. A separate command-line full run produced identical raw CSVs and PNGs. Last floating-point digits can depend on the platform. [Run configuration](results/run_config.json)

## Assignment and experiment design

| Course source | Verified material |
|---|---|
| `problem_finance.pdf`, PDF p. 16, printed p. 14 | Haipeng Xing, *AMS 516. Project Description*, Topic 14 “Robust portfolio optimization.” Equations (24)–(26), the two parameter sets, worst-case drift and analytical benchmarks for a PINN. |
| `2026_AMS516_note.pdf`, PDF pp. 4–5 | Controlled dynamics, the value function, the short-step Bellman argument and HJB equation. |
| `2pinn.pdf`, PDF pp. 21–24 | Network approximation, collocation, automatic differentiation, the PDE residual and squared-residual loss. This is the supplied PINN lecture file. |
| `516_homework2.pdf`, PDF pp. 6–8 | A separate log-utility portfolio example uses an analytical fraction, simulated wealth and a comparison with a learned policy. This project uses that evaluation pattern with the Topic 14 utilities and parameters. |

The project description supplies the model and cases below. Its Topic 14 text mentions analytical checks for PINN implementations. No separate deadline, repository requirement or slide count was found in that PDF. The 11-radius sweep, multi-seed study, paired confidence intervals, single-source packaging, presentation and GitHub delivery are additions requested for this project. Course PDFs are excluded from the repository.

| Input | A · mild ambiguity (benchmark) | B · severe ambiguity (stress test) |
|---|---:|---:|
| Stock drift $\mu$ | 0.10 | 0.10 |
| Bank rate $r$ | 0.03 | 0.02 |
| Volatility $\sigma$ | 0.20 | 0.25 |
| Drift radius $\bar\theta$ | 0.02 | 0.08 |
| Utility | $-e^{-\gamma x}$ | $x^{1-\gamma}/(1-\gamma)$, $x>0$ |
| Risk aversion $\gamma$ | 1 | 3 |
| $T,\ X_0$ | 1 year, 100 | 1 year, 100 |

## Model and analytical solution

The investor selects a dynamic stock amount $\pi_t$. The stock fraction is $\alpha_t=\pi_t/X_t$. Brownian shocks model price risk. An adverse market chooses a progressively varying $\theta_t\in[-\bar\theta,\bar\theta]$, which changes the expected stock return while volatility stays fixed. Equation (24) in the assignment omits bank interest, while HJB (26) includes $rxV_x$. We follow (26) and simulate undiscounted wealth.

$$
dX_t=[rX_t+\pi_t(\mu+\theta_t-r)]dt+\sigma\pi_t\,dW_t,\qquad
V(t,x)=\sup_\pi\inf_\theta\mathbb E_{t,x}[U(X_T)],\quad V(T,x)=U(x).
$$

Let $a=\mu-r$. Because $V_x>0$, the minimizing drift deviation is $-\bar\theta$ for a long stock position and $+\bar\theta$ for a short. Every drift gives the same result for a zero stock position. After minimization the remaining Hamiltonian is

$$
H(\pi)=(a\pi-\bar\theta|\pi|)V_x+\tfrac12\sigma^2\pi^2V_{xx}.
$$

Concavity ($V_{xx}<0$) makes the maximizer unique. The positive half-line has linear coefficient $a-\bar\theta$ and the negative half-line has coefficient $a+\bar\theta$. Their first-order candidates have the correct signs only when $a>\bar\theta$ or $a<-\bar\theta$, respectively. If $|a|\leq\bar\theta$, the left derivative at zero is nonnegative and the right derivative is nonpositive. Hence

$$
b=\operatorname{sgn}(a)\max(|a|-\bar\theta,0),\qquad
\pi^*=\frac{b}{\sigma^2}\frac{V_x}{-V_{xx}},\qquad
V_t+rxV_x+\frac{b^2}{2\sigma^2}\frac{V_x^2}{-V_{xx}}=0 .
$$

For $C=U^{-1}(V)$ and $\tau=T-t$ the two closed forms follow separately.

- **A · exponential utility.** Write $C=xe^{r\tau}+g(\tau)$ and $V=-e^{-\gamma C}$. Then $V_x/(-V_{xx})=e^{-r\tau}/\gamma$. Substituting into the PDE gives $g'=b^2/(2\gamma\sigma^2)$ with $g(0)=0$. Therefore $C=xe^{r\tau}+\tau b^2/(2\gamma\sigma^2)$ and $\pi^*(t)=e^{-r\tau}b/(\gamma\sigma^2)$.
- **B · CRRA utility.** Write $C=x\exp(g(\tau))$ and $V=C^{1-\gamma}/(1-\gamma)$. The risk tolerance is $x/\gamma$. Substitution gives $g'=r+b^2/(2\gamma\sigma^2)$ with $g(0)=0$. Therefore $C=x\exp[(r+b^2/(2\gamma\sigma^2))\tau]$ and $\alpha^*=b/(\gamma\sigma^2)$.

The self-test substitutes both solutions into the transformed PDE and the original endpoint HJBI, checks terminal data, amount/fraction conversion, zero-exposure compounding and threshold behavior, and exhaustively searches a grid of 120,001 stock amounts. At $t=0.37$, the long and synthetic short optima are approximately $\pm1.226597$ and the numerical grid selects $\pm1.226600$. The flat optimizer is exactly zero. [Endpoint search](results/optimizer_search.csv)

## How the PINN is trained and checked

For A set $Q=C$, $k=\gamma$. For B set $Q=\log(C/X_0)$, $k=\gamma-1$. In both cases $V$ is a negative constant times $e^{-kQ}$. Thus $V_x=(-kV)Q_x$ and $-V_{xx}=(-kV)D$ for $D=kQ_x^2-Q_{xx}$. Division of the reduced equation by $-kV$ gives the common residual and feedback.

$$
R=Q_t+rxQ_x+\frac{b^2}{2\sigma^2}\frac{Q_x^2}{D},
\qquad \pi=\frac{b}{\sigma^2}\frac{Q_x}{D}.
$$

Two dense tanh layers of width 32 accept normalized time and wealth. PyTorch computes $Q_t,Q_x,Q_{xx}$ from physical inputs before normalization, so the chain rule supplies actual wealth units. The trial function is $Q_{\rm bank}+(T-t)sN_w(t,x)$ with $Q_{\rm bank}=xe^{r\tau}$ in A and $Q_{\rm bank}=\log(x/X_0)+r\tau$ in B. Fixed scales are $s=1$ and $s=0.1$, respectively. The terminal condition holds at every wealth level. No artificial spatial boundary is imposed.

The only training objective is the mean of $(R/s)^2$. Full mode uses 220 fresh batches of 128 scrambled Sobol points, followed by L-BFGS on 640 fixed points for up to 120 iterations. A final Gauss–Newton least-squares fit adjusts the 33 output coefficients on the same residuals with the hidden layers fixed. It uses centered weight perturbations of $10^{-4}$, an SVD relative cutoff of $10^{-8}$, backtracking and up to four accepted updates. This stage addresses residual variation that remained after L-BFGS. At B’s 7.9-point radius the primary collocation RMS residual fell from 1.163e-05 to 2.389e-18. The network receives no analytical CE increment, reference policy or supervised labels. [Training history](results/training_history.csv)

The training box is $t\in[0,1]$, $x\in[60,140]$. For every fit we evaluate an independent 31 × 49 in-box grid and two exterior bands $[40,59.5]$ and $[140.5,180]$, with 31 times and 25 wealth points per band. A training floor of $10^{-12}$ guards $D$ for nonzero $b$. Evaluation reports the raw $Q_x$, $D$, nonfinite counts and the number of points that would need the floor. When $b=0$, the risky term and the policy are set to zero before division. Both signs are still checked.

## Experiment 1 · Analytical and learned feedback

Case A’s initial non-robust and robust amounts are 1.698280 and 1.213057. Case B’s non-robust fraction is 42.6667%, and its assigned robust fraction is 0%. The table uses primary seed 516, the full independent training-box grid and absolute errors. B policy errors are raw fractions on a 0–1 scale. Residuals use the unscaled $Q$ representation of each case.

[Initial holdings and percentage of the original stock position removed](results/case_ab_initial_positions.png) · [Matched formula and PINN values at full precision](results/pinn_precision.csv)

| Case | Radius (pp) | Policy unit | Max absolute CE error | Max absolute policy error | RMS residual | Valid derivatives |
|---|---|---|---|---|---|---|
| A | 2 | wealth units | 2.842e-14 | 4.441e-16 | 2.891e-16 | 100% |
| B | 0 | fraction of wealth | 5.684e-14 | 2.220e-16 | 4.217e-18 | 100% |
| B | 4 | fraction of wealth | 5.684e-14 | 8.327e-17 | 2.888e-18 | 100% |
| B | 7.9 | fraction of wealth | 5.684e-14 | 1.735e-18 | 2.680e-18 | 100% |
| B | 8 | fraction of wealth | 5.684e-14 | 0 | 2.135e-18 | 100% |

All 33,759 independent evaluations across 11 fits, including 17,050 extrapolation points, passed both shape checks. Training floor hits, evaluation points that would trigger the floor, and nonfinite evaluation counts were all zero. On the exterior grid the smallest $Q_x$ was 5.556e-03, the smallest $D$ was 9.259e-05 and the largest absolute CE error was 8.527e-14. [Pointwise values and derivatives](results/grid_values.csv) · [Grid summaries](results/grid_diagnostics.csv) · [Training guard counts](results/training_counts.csv)

Across seeds 516, 517 and 518, A’s maximum in-box policy error was 4.441e-16 wealth units in every run. In B the corresponding fraction errors ranged from 8.327e-17 to 1.110e-16 at 4 points and from 1.735e-18 to 2.602e-18 at 7.9 points. These errors approach floating-point roundoff. For these constant-coefficient problems the residual correction happens to be constant after the known bank term is removed. The output layer can represent it exactly. Accuracy on the finite grid does not establish global accuracy for other wealth levels, utilities or stochastic coefficients. [A stock amount over time](results/case_a_policy.png) · [Underlying A curve](results/case_a_policy.csv)

## Experiment 2 · B’s exit threshold and a comparison with benchmark A

Only $\bar\theta$ changes. The analytical sweep uses 0, 2, 4, 6, 7, 7.5, 7.9, 8, 8.1, 9 and 10 percentage points. The trained radii are exactly 0, 4, 7.9 and 8 points. At 4 points the robust PINN fraction is **21.3333%**. At 7.9 points it is **0.5333%**, with CE **102.020406**. The analytical and learned shares are both zero at the threshold.

The boundary is $|\mu-r|=8$ percentage points. At the threshold the worst drift for a long position equals the bank rate. A short position is hurt by the upper drift endpoint. At 8.1, 9 and 10 points, the analytical policy stays flat. The model determines the boundary and the exact zero branch. The PINN independently checks the value and the magnitude of the allocations below the threshold. [Radius sweep and trained points](results/case_b_radius.csv) · [Chart with threshold detail](results/case_b_radius.png)

An additional comparison evaluates the analytical rule in **both A and B at the same eleven radii**. Each curve varies only its own radius and chooses a new holding at every point. The vertical axis is the share of that case’s original stock position kept. At a common radius of two percentage points, A keeps 71.43% of its original 1.6983, while B keeps 75% of its original 42.6667 and invests 32 out of 100. A reaches its bank rate at seven points and B at eight. Because the bank rate, volatility and utility also differ between the assigned cases, this within-case sweep isolates the effect of changing the radius. [Cross-case sensitivity chart](results/case_ab_uncertainty.png) · [All 22 holdings and units](results/case_ab_uncertainty.csv)

## Experiment 3 · Nominal and stressed markets

Non-robust analytical, robust analytical and robust PINN strategies see identical shocks on each of 120,000 independent paths, in both scenarios. There are 64 time steps and Monte Carlo seed 2026516. Nominal drift is $\mu$. The nonnegative exposures in the assigned cases face a stress drift $m=\mu-\bar\theta$, giving 8% in A and 2% in B. A short would face the opposite endpoint.

In A, propagate $Y_t=e^{r(T-t)}X_t$ and freeze terminal-dollar exposure $h_t=e^{r(T-t)}\pi_t$ over a step. The increment is $h_t[(m-r)\Delta t+\sigma\Delta W]$. This propagates the bank account exactly and is exact at grid times for the closed-form strategies, whose $h$ is constant. In B, propagate $X$ with the exponential of $[r+\alpha(m-r)-\frac12\alpha^2\sigma^2]\Delta t+\alpha\sigma\Delta W$. This keeps wealth positive and is exact for the analytical constant fractions.

The robust PINN uses its recovered policy at the simulated state. To avoid costly per-path Hessians, each time step linearly interpolates direct neural evaluations on 321 wealth nodes, with direct evaluation for any out-of-range state. No lookup fell outside the grid. The midpoint cross-check is in the lookup file. [Interpolation checks](results/lookup_checks.csv)

For an analytical strategy designed with $b_d$, write $h=b_d/(\gamma\sigma^2)$ in A and $\alpha=b_d/(\gamma\sigma^2)$ in B. Its scenario-specific CE is

$$
C_A=X_0 e^{rT}+T[h(m-r)-\tfrac12\gamma\sigma^2h^2],\qquad
C_B=X_0\exp\{T[r+\alpha(m-r)-\tfrac12\gamma\sigma^2\alpha^2]\}.
$$

“Exact” in the table means this policy-specific formula. The learned strategy has a simulation estimate only. Read **across** a row to compare rules in one market. Read **down** a rule’s column within a case to see what happens when only the evaluation market changes. For example, B’s fixed 42.67% rule has exact CE 103.776220 in the nominal market and 100.293764 under stress. The zero-stock rule has exact CE 102.020134 in both.

| Case | Market | Exact CE, non-robust | Exact CE, robust | MC CE, non-robust | MC CE, robust | MC CE, robust PINN |
|---|---|---|---|---|---|---|
| A | nominal | 103.106703 | 103.101703 | 103.108274 | 103.102773 | 103.102773 |
| A | stress | 103.071703 | 103.076703 | 103.073274 | 103.077773 | 103.077773 |
| B | nominal | 103.776220 | 102.020134 | 103.822735 | 102.020134 | 102.020134 |
| B | stress | 100.293764 | 102.020134 | 100.338718 | 102.020134 | 102.020134 |

The paired 95% intervals use the difference in CE influence functions on the same paths. For A the influence is $-(w/\bar w-1)/\gamma$ with $w=\exp(-\gamma X_T)$. For B it is $\widehat C(w/\bar w-1)/(1-\gamma)$ with $w=X_T^{1-\gamma}$. The estimator uses shifted logarithms for stability. The paired standard error is the sample standard deviation of the pathwise influence difference divided by $\sqrt n$.

| Case | Market | Exact robust − non-robust CE | Paired MC difference | Paired 95% interval |
|---|---|---|---|---|
| A | nominal | -0.005000 | -0.005501 | [-0.006117, -0.004886] |
| A | stress | 0.005000 | 0.004499 | [0.003883, 0.005114] |
| B | nominal | -1.756086 | -1.802601 | [-1.865843, -1.739360] |
| B | stress | 1.726370 | 1.681416 | [1.620297, 1.742535] |

The A stress interval excludes zero and covers the analytical gain of 0.005 wealth units. Robustness reduces expected utility in the nominal market in both cases. In B’s stressed market the robust policy earns a certain 102.020134 and the non-robust analytical CE is 100.293764. [All means, standard deviations, CE estimates and standard errors](results/scenario_performance.csv) · [Paired comparisons](results/paired_ce.csv) · [CE gap chart](results/scenario_ce_gaps.png)

## Files

- `ams516_topic14.py` contains the benchmarks, checks, training, evaluation, simulation and plotting. Every plotted series is reread from the exported CSV.
- `AMS516_Topic14.ipynb` contains the complete Python source in a single code cell with its executed figures and tables.
- The [English slides](slides/AMS516_Topic14_Slides.pptx) contain 15 main slides followed by seven backup slides on the derivation, PINN accuracy, all twelve outcomes, sampling uncertainty and sources. All 22 slides have English speaker notes. Equations and tables are editable. The five experimental figures are embedded from the full run. The [seven-page results appendix](slides/AMS516_Results_Appendix.pdf) contains the data tables with extra digits for numerical comparison.
- `results/` contains 15 CSV tables, five charts in both PNG and vector PDF, and one run configuration.
- `results/analytical_benchmarks.csv` gives initial amounts, fractions and each design’s own worst-case CE. `results/scenario_performance.csv` instead compares strategies under common specified drifts.
- `results/run_config.json` records the formal settings, packages, device and seeds. `training_counts.csv` records each fitted network. `grid_values.csv` allows independent recomputation of all grid error summaries.
