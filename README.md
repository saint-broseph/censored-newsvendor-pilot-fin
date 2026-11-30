# How much is an AI forecast worth when sales are censored?

A small pilot study, built with AI coding assistance, of the robust newsvendor problem when stockouts hide demand and a coarse AI forecast is available.

When a store sells out, its sales stop at the shelf count, so the demand above it is never recorded. If that happens often, sales alone can't tell you how much to order (Hssaine & Sinclair, 2024), and the safe "worst-case" order hedges against very high demand. Chen, Simchi-Levi & Xiong (2026) show that predictions from a pretrained model can narrow down what the missing data could look like. This pilot asks how much a 1–5 forecast score, seen even on sold-out days, helps on a toy version of the problem.

**Main result** (best order 40; sales seen only below 34; costs 4 per unit short, 1 per unit left over):

| Policy | Order | Actual excess cost | Guaranteed worst case |
| --- | --- | --- | --- |
| Treat sales as demand | 30 | 28.6% | none |
| Robust, no forecast | 53.5 | 28.0% | 97% |
| Robust, with forecast | 41.4 | 0.26% | 7.8% |
| Same, estimated from 1,000 simulated periods (median of 100 runs) | 40.8 | 0.61% | held in all runs |

Excess cost is how much more an order costs than the best order, as a share of the best expected cost.

![Censoring hides demand above 34](figures/fig1_setup.png)

## What it does

1. Simulates sales censored by stockouts, plus a bucketed noisy forecast.
2. Writes the worst-case (minimax-regret) order as one linear program. LP duality replaces the inner worst case with its dual (`src/pilot/robust.py`).
3. Checks the LP two ways. Without a forecast, it matches the Hssaine–Sinclair closed form to about 1e-14. With a forecast, it matches a brute-force solver.
4. Estimates everything from data: Kaplan–Meier for the visible demand, maximum likelihood for the forecast's error pattern.

Three experiments: value against forecast noise, against how heavy the censoring is, and with everything estimated from data. The 4-page write-up is [`note/note.pdf`](note/note.pdf).

![Value of the forecast as its noise grows](figures/fig2_value_vs_noise.png)

## Run it

```bash
pip install -r requirements.txt
pytest                                   # 25 tests, about 20 s
python experiments/run_all.py            # all experiments, about 1 minute; writes results/*.json
python experiments/make_figures.py       # writes figures/*.pdf and *.png
cd note && latexmk -pdf note.tex         # optional: rebuild the note
```

## Layout

```
src/pilot/
  newsvendor.py   costs, best order, regret, Hssaine-Sinclair closed form
  demand.py       demand distribution
  signal.py       the bucketed forecast and fitting its error pattern
  data.py         simulated sales history, Kaplan-Meier, naive policy
  ambiguity.py    the set of demand distributions that fit the data
  robust.py       the worst-case LP, and a brute-force check
experiments/      config.py (all parameters), run_all.py, make_figures.py
tests/            25 tests
results/          numbers behind every figure (JSON)
figures/          PDF and PNG
note/             note.tex and note.pdf
```

## What this pilot does not do

- The slack that allows for sampling error is a rule of thumb with no formal guarantee. Chen et al. give a proper inference method, which is not implemented here.
- The forecast is assumed to be unbiased for high demand. A forecaster trained on censored sales could under-predict it, and the data could not reveal this. Testing that is the most important next step.
- Past orders are assumed not to depend on the forecast.
- Everything is synthetic: one product, one period at a time.

## References

- H. Chen, D. Simchi-Levi, R. Xiong. *Partial identification under missing data using weak shadow variables from pretrained models.* [arXiv:2602.16061](https://arxiv.org/abs/2602.16061), 2026.
- C. Hssaine, S. R. Sinclair. *The data-driven censored newsvendor problem.* [arXiv:2412.01763](https://arxiv.org/abs/2412.01763), 2024.
- D. Bertsimas, J. N. Tsitsiklis. *Introduction to Linear Optimization.* Athena Scientific, 1997.
- E. L. Kaplan, P. Meier. *Nonparametric estimation from incomplete observations.* JASA 53(282), 1958.
