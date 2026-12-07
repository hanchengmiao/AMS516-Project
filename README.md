# Robust Portfolio Choice under Drift Uncertainty

**Hancheng Miao and Daniel Cui · Stony Brook University · AMS 516 · Topic 14**

With 100 to invest for one year, how much should go into a stock when its estimated average return of 10% could be wrong? The investor can put the rest in an interest-bearing bank account. **A is the course benchmark** for checking the numerical solver. **B is the stress test** for what happens when the stock’s advantage over the bank disappears.

[Read the slides (PDF)](slides/AMS516_Topic14_Slides.pdf) · [Download the editable PowerPoint](slides/AMS516_Topic14_Slides.pptx) · [Inspect the results appendix (PDF)](slides/AMS516_Results_Appendix.pdf) · [Open the executed notebook](AMS516_Topic14.ipynb) · [Copy the single Python file](ams516_topic14.py)

Slides 1–5 introduce the decision, cases A and B, their evaluation markets, and the three implementations. Slides 6–10 derive the stock holdings, define certainty-equivalent wealth and explain the numerical methods. **Slide 11 maps the twelve evaluations. Results begin on slide 12, and slide 14 fills the same map with all twelve simulated scores.** Slide 22 closes with the two allocation decisions and their trade-off. [All twelve data rows](results/scenario_performance.csv)

## How much goes into stock?

Each entry is **money in stock out of the same initial 100**. Read across a row to change the allowed error in the expected stock return while keeping the investor, bank rate and volatility fixed. Read down a column to compare the two investors at the same error radius. A percentage point (pp) measures a difference between rates.

| Stock amount out of 100 | 0 pp | 2 pp | 8 pp | Exit radius |
| --- | ---: | ---: | ---: | ---: |
| A · benchmark | 1.6983 | **1.2131** | 0 | 7 pp |
| B · stress test | 42.6667 | 32.0000 | **0** | 8 pp |

The bold entries are the assigned robust cases. At zero radius, both investors trust the 10% estimate. A moves **0.4852** from stock to the bank. Dividing by the initial wealth of 100 gives a **0.4852 pp** drop in stock weight. Dividing by A’s original stock holding of 1.6983 gives a **28.57%** reduction. At the same 2 pp radius B still invests 32. At 8 pp both invest zero. The two cases also differ in utility, bank rate and volatility, so the effect of changing the radius is measured within each row. [All eleven radii for each case](results/case_ab_uncertainty.csv)

## Why would B give up a stock that earns as much as the bank?

Imagine giving up the risky strategy in exchange for one guaranteed payment at year-end. What payment would make this investor indifferent? That amount is the **certainty equivalent (CE)**. Score each possible ending wealth with the investor’s utility, average the scores, and convert that average back to one sure amount. In symbols, $U(\mathrm{CE})=\mathbb{E}[U(X_T)]$.

In B’s stressed market the stock and the bank both have a 2% annual expected growth rate. Both rules have the **same theoretical mean ending wealth**. Stock prices still fluctuate, so the two rules differ in risk. These are analytical values for fixed strategies.

| B policy at 2% stock drift | Theoretical mean | Theoretical standard deviation | Exact CE |
| --- | ---: | ---: | ---: |
| Keep 42.67% in stock | 102.0201 | 10.9132 | 100.2938 |
| Hold everything in the bank | 102.0201 | 0.0000 | 102.0201 |

The stock-holding investor values the risky outcome like a sure **100.2938**. All-bank wealth is a sure **102.0201**. Their difference of **1.7264** measures the improvement in CE. On slide 13, each bar counts the share of stock-rule paths finishing in a two-unit wealth interval. Every bank path ends at the dashed vertical line. The adjacent table gives the exact values. [Terminal-wealth distribution](results/case_b_stress_distribution.png) · [Histogram counts](results/case_b_stress_histogram.csv) · [Results appendix](slides/AMS516_Results_Appendix.pdf)

## What changes when we change the market after choosing a rule?

The 8 pp radius in B determines which drift estimates its robust rule must allow. The 2% drift is the assumed average stock return in one evaluation market. Keep each rule fixed across the columns. Compare down a column to score both rules for the same investor under the same market conditions.

| B policy fixed for both markets | Nominal drift of 10% · exact CE | Stressed drift of 2% · exact CE |
| --- | ---: | ---: |
| Keep 42.67% in stock | 103.7762 | 100.2938 |
| Hold everything in the bank | 102.0201 | 102.0201 |

Slide 15 keeps these two fractions fixed and scores them over the range between the assigned stress and nominal markets. At a **6% stock drift**, the two exact CEs coincide. Below that drift the bank ranks higher, and above it the 42.67% stock rule ranks higher. The intermediate drifts come from the analytical formula. [Fixed-rule CE curves](results/case_b_fixed_rules_by_drift.png) · [All 81 scoring drifts](results/case_b_fixed_rules_by_drift.csv)

Below, positive values favor the robust rule. These four differences are computed from exact CE values in the **same market**, in units of year-end wealth. The nominal result measures the opportunity cost if the original estimate proves correct.

| Robust CE minus non-robust CE | Nominal market | Stressed market |
| --- | ---: | ---: |
| A · benchmark | -0.0050 | +0.0050 |
| B · stress test | -1.7561 | +1.7264 |

Monte Carlo evaluates the non-robust formula, robust formula and robust PINN on shared random shocks. The robust formula and the robust PINN implement the same economic strategy. On slide 17 each dot is a paired Monte Carlo estimate of the CE difference, and the whisker shows a 95% interval for sampling error. Compare each interval with zero within its own panel. A uses a magnified axis so its much smaller effects are visible. [All twelve simulated outcomes](results/scenario_performance.csv) · [Interval plot](results/paired_ce_intervals.png) · [Paired differences and intervals](results/paired_ce.csv)

## Which results does the network check?

A physics-informed neural network (PINN) learns a value function from the control equation. At a given time and wealth, its derivatives give the stock holding. Each fit is compared against its own case’s formula at the same radius, time and wealth. A checks the amount held over time. B checks the stock fraction when the investor is close to leaving the stock entirely.

In B, a radius of 7.9 pp puts the lowest stock drift at 2.1%, just above the 2% bank rate. The network recovers **0.5333% of wealth in stock**. At the assigned 8 pp radius the lowest drift equals the bank rate. A long position takes price risk without a worst-case premium, and a short can face an 18% drift. The mathematical control formula sets the holding to zero. The 7.9 pp result checks a genuinely positive learned holding close to that threshold. [A amount over time](results/case_a_policy.png) · [B fraction and threshold detail](results/case_b_radius.png) · [Matched full-precision values](results/pinn_precision.csv)

## Run in one Jupyter cell

Open the Python file, click **Raw**, copy the whole file into one empty Python code cell, and press **Shift+Enter**. The cell runs the self-test, trains the networks, simulates wealth and shows the classroom results inline. It writes its exports to `ams516_results/full/` under the notebook’s current working directory. The supplied notebook contains the same code in a single executable cell and includes the saved full-run results. [Single Python file](ams516_topic14.py) · [Executed notebook](AMS516_Topic14.ipynb)

The experiment runs on CPU and generates its inputs. The first execution installs any missing NumPy, Matplotlib and PyTorch packages in the active kernel, which requires internet access. For a smaller run, set `NOTEBOOK_MODE = "quick"` near the top of the cell. A standalone script can also be run with `%run ./ams516_topic14.py --mode full` if the file is in the working directory.

### Run from a terminal or VS Code

The tested interpreter is Python 3.12. From the repository folder, create and activate a virtual environment. In Windows PowerShell, use these commands.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

On macOS or Linux, use `python3.12 -m venv .venv` followed by `source .venv/bin/activate`. Select the environment as the interpreter in VS Code. On Windows or Linux, the tested CPU build of PyTorch can be installed first with `python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.7.1`. Run the self-test before the quick and full experiments.

```shell
python -m pip install -r requirements.txt
python ams516_topic14.py --self-test
python ams516_topic14.py --mode quick
python ams516_topic14.py --mode full
```

For the script, the default quick and full output directories are `results_quick/` and `results/`. Use `--output` to select another directory. The full run used 120,000 paths, 64 time steps and a fixed primary seed of 516. The two cases share shocks across policies and markets. The configuration records the seeds, package versions and numerical settings. Last floating-point digits can vary by platform. [Full-run configuration](results/run_config.json)

## How to trace a number

| File | What to look for |
|---|---|
| [Presentation data](results/presentation_data.json) | The initial holdings, common-radius comparison, B’s theoretical moments, fixed-rule market comparison, solver checks and source curves used for the presentation. |
| [Statistics in long format](results/report_data.csv) | Case, strategy design radius, policy, evaluation drift, method, statistic, units and exact or simulated status. |
| [Design benchmarks](results/analytical_benchmarks.csv) | Each design’s own optimal value in its own worst case. Use the common-market evaluation files for a market-by-market comparison. |
| [Simulation results](results/scenario_performance.csv) | Terminal means, standard deviations, CE estimates, and exact CE where available for an analytical policy. |
| [Grid diagnostics](results/grid_diagnostics.csv) | Errors, residuals, derivative signs and extrapolation checks for each fitted model. |

## Course model and numerical details

| Course source | Verified material |
|---|---|
| `problem_finance.pdf`, PDF p. 16, printed p. 14 | Haipeng Xing, *AMS 516. Project Description*, Topic 14 “Robust portfolio optimization.” Equations (24)–(26), the two parameter sets, worst-case drift and analytical benchmarks for a PINN. |
| `2026_AMS516_note.pdf`, PDF pp. 4–5 | Controlled dynamics, the value function, the short-step Bellman argument and HJB equation. |
| `2pinn.pdf`, PDF pp. 21–24 | Network approximation, collocation, automatic differentiation, the PDE residual and squared-residual loss. This is the supplied PINN lecture file. |
| `516_homework2.pdf`, PDF pp. 6–8 | A separate log-utility portfolio example uses an analytical fraction, simulated wealth and a comparison with a learned policy. This project uses that evaluation pattern with the Topic 14 utilities and parameters. |

The course supplies the model and both parameter sets. The common-radius table, additional trained radii, repeated seeds and paired simulation intervals are project extensions.

| Input | A · mild ambiguity (benchmark) | B · severe ambiguity (stress test) |
|---|---:|---:|
| Stock drift $\mu$ | 0.10 | 0.10 |
| Bank rate $r$ | 0.03 | 0.02 |
| Volatility $\sigma$ | 0.20 | 0.25 |
| Drift radius $\bar\theta$ | 0.02 | 0.08 |
| Utility | $-e^{-\gamma x}$ | $x^{1-\gamma}/(1-\gamma)$, $x>0$ |
| Risk aversion $\gamma$ | 1 | 3 |
| $T,\ X_0$ | 1 year, 100 | 1 year, 100 |

The symbol δ in the presentation denotes the assignment’s drift radius. The chosen drift deviation θ can vary over time inside that radius. Volatility σ sets the magnitude of random price fluctuations at any given drift. The two risk-aversion parameters belong to different utility functions.

<details>
<summary>Wealth model, worst drift and analytical stock rules</summary>

The investor selects a dynamic stock amount $\pi_t$. The stock fraction is $\alpha_t=\pi_t/X_t$. Brownian shocks model price risk. An adverse market chooses a progressively varying $\theta_t\in[-\bar\theta,\bar\theta]$, which changes the expected stock return while volatility stays fixed. Equation (24) in the assignment omits bank interest, while HJB (26) includes $rxV_x$. We follow (26) and simulate undiscounted wealth.

$$
dX_t=[rX_t+\pi_t(\mu+\theta_t-r)]dt+\sigma\pi_t\,dW_t,\qquad
V(t,x)=\sup_\pi\inf_\theta\mathbb E_{t,x}[U(X_T)],\quad V(T,x)=U(x).
$$

An all-bank portfolio ends at $X_0 e^{rT}$. For each candidate portfolio rule, evaluate its expected utility at the least favorable allowed drift. Then choose the rule with the highest of these scores. Individual stock paths can still lose money.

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

</details>

<details>
<summary>PINN training, independent checks and limits</summary>

For A set $Q=C$, $k=\gamma$. For B set $Q=\log(C/X_0)$, $k=\gamma-1$. In both cases $V$ is a negative constant times $e^{-kQ}$. Thus $V_x=(-kV)Q_x$ and $-V_{xx}=(-kV)D$ for $D=kQ_x^2-Q_{xx}$. Division of the reduced equation by $-kV$ gives the common residual and feedback.

$$
R=Q_t+rxQ_x+\frac{b^2}{2\sigma^2}\frac{Q_x^2}{D},
\qquad \pi=\frac{b}{\sigma^2}\frac{Q_x}{D}.
$$

Two dense tanh layers of width 32 accept normalized time and wealth. PyTorch computes $Q_t,Q_x,Q_{xx}$ from physical inputs before normalization, so the chain rule supplies actual wealth units. The trial function is $Q_{\rm bank}+(T-t)sN_w(t,x)$ with $Q_{\rm bank}=xe^{r\tau}$ in A and $Q_{\rm bank}=\log(x/X_0)+r\tau$ in B. Fixed scales are $s=1$ and $s=0.1$, respectively. The terminal condition holds at every wealth level. No artificial spatial boundary is imposed.

The only training objective is the mean of $(R/s)^2$. Full mode uses 220 fresh batches of 128 scrambled Sobol points, followed by L-BFGS on 640 fixed points for up to 120 iterations. A final Gauss–Newton least-squares fit adjusts the 33 output coefficients on the same residuals with the hidden layers fixed. It uses centered weight perturbations of $10^{-4}$, an SVD relative cutoff of $10^{-8}$, backtracking and up to four accepted updates. This stage addresses residual variation that remained after L-BFGS. At B’s 7.9-point radius the primary collocation RMS residual fell from 1.163e-05 to 2.389e-18. The network receives no analytical CE increment, reference policy or supervised labels. [Training history](results/training_history.csv)

The training box is $t\in[0,1]$, $x\in[60,140]$. For every fit we evaluate an independent 31 × 49 in-box grid and two exterior bands $[40,59.5]$ and $[140.5,180]$, with 31 times and 25 wealth points per band. A training floor of $10^{-12}$ guards $D$ for nonzero $b$. Evaluation reports the raw $Q_x$, $D$, nonfinite counts and the number of points that would need the floor. When $b=0$, the risky term and the policy are set to zero before division. Both signs are still checked.

All 33,759 independent evaluations across 11 fits, including 17,050 extrapolation points, passed both shape checks. Training floor hits, evaluation points that would trigger the floor, and nonfinite evaluation counts were all zero. On the exterior grid the smallest $Q_x$ was 5.556e-03, the smallest $D$ was 9.259e-05 and the largest absolute CE error was 8.527e-14. [Pointwise values and derivatives](results/grid_values.csv) · [Grid summaries](results/grid_diagnostics.csv) · [Training guard counts](results/training_counts.csv)

Across seeds 516, 517 and 518, A’s maximum in-box policy error was 4.441e-16 wealth units in every run. In B the corresponding fraction errors ranged from 8.327e-17 to 1.110e-16 at 4 points and from 1.735e-18 to 2.602e-18 at 7.9 points. These errors approach floating-point roundoff. For these constant-coefficient problems the residual correction happens to be constant after the known bank term is removed. The output layer can represent it exactly. Accuracy on the finite grid does not establish global accuracy for other wealth levels, utilities or stochastic coefficients. [A stock amount over time](results/case_a_policy.png) · [Underlying A curve](results/case_a_policy.csv)

</details>

<details>
<summary>Simulation, fixed-policy CE and paired confidence intervals</summary>

Non-robust analytical, robust analytical and robust PINN strategies see identical shocks on each of 120,000 independent paths, in both scenarios. There are 64 time steps and Monte Carlo seed 2026516. Nominal drift is $\mu$. The nonnegative exposures in the assigned cases face a stress drift $m=\mu-\bar\theta$, giving 8% in A and 2% in B. A short would face the opposite endpoint.

In A, propagate $Y_t=e^{r(T-t)}X_t$ and freeze terminal-dollar exposure $h_t=e^{r(T-t)}\pi_t$ over a step. The increment is $h_t[(m-r)\Delta t+\sigma\Delta W]$. This propagates the bank account exactly and is exact at grid times for the closed-form strategies, whose $h$ is constant. In B, propagate $X$ with the exponential of $[r+\alpha(m-r)-\frac12\alpha^2\sigma^2]\Delta t+\alpha\sigma\Delta W$. This keeps wealth positive and is exact for the analytical constant fractions.

The robust PINN uses its recovered policy at the simulated state. To avoid costly per-path Hessians, each time step linearly interpolates direct neural evaluations on 321 wealth nodes, with direct evaluation for any out-of-range state. No lookup fell outside the grid. The midpoint cross-check is in the lookup file. [Interpolation checks](results/lookup_checks.csv)

For an analytical strategy designed with $b_d$, write $h=b_d/(\gamma\sigma^2)$ in A and $\alpha=b_d/(\gamma\sigma^2)$ in B. Its scenario-specific CE is

$$
C_A=X_0 e^{rT}+T[h(m-r)-\tfrac12\gamma\sigma^2h^2],\qquad
C_B=X_0\exp\{T[r+\alpha(m-r)-\tfrac12\gamma\sigma^2\alpha^2]\}.
$$

The paired 95% intervals use the difference in CE influence functions on the same paths. For A the influence is $-(w/\bar w-1)/\gamma$ with $w=\exp(-\gamma X_T)$. For B it is $\widehat C(w/\bar w-1)/(1-\gamma)$ with $w=X_T^{1-\gamma}$. The estimator uses shifted logarithms for stability. The paired standard error is the sample standard deviation of the pathwise influence difference divided by $\sqrt n$.

</details>
