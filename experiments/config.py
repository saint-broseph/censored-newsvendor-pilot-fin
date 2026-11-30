"""One place for every parameter used in the experiments."""
import numpy as np

from pilot import BucketSignal, critical_quantile, expected_cost, truncated_negbin

M = 80                       # largest possible demand
MEAN, DISPERSION = 30, 6     # negative binomial demand: mean 30, sd about 13
B, H = 4.0, 1.0              # underage and overage cost per unit: critical ratio 0.8
RHO = B / (B + H)
LAM = 34                     # observable boundary: the largest past order
ORDER_GAP = (8, 4, 0)        # past orders are lam-8, lam-4 and lam, used equally often

CUTS = [20, 30, 40, 50]      # the forecast is a 1-5 score: <20, 20-29, 30-39, 40-49, 50+
SIGMA = 4.0                  # forecast noise (demand units)
N_EFF = 1000                 # infinite-data experiments allow for the sampling error of 1,000 periods

P_TRUE = truncated_negbin(MEAN, DISPERSION, M)
Q_STAR = critical_quantile(P_TRUE, RHO)
C_STAR = expected_cost(Q_STAR, P_TRUE, B, H)   # optimal expected cost: the scale for "% excess cost"
SD = float(np.sqrt(P_TRUE @ np.arange(M + 1) ** 2 - (P_TRUE @ np.arange(M + 1)) ** 2))


def order_levels(lam: int = LAM):
    return [lam - g for g in ORDER_GAP]


def signal(sigma: float = SIGMA) -> BucketSignal:
    return BucketSignal(CUTS, sigma=sigma)


def delta_allowance(lam: int = LAM, n: int = N_EFF) -> float:
    """The same l1 allowance used on simulated data: m * sqrt(L / n_stockouts),
    with the expected number of stockouts at the largest order in n periods."""
    m = float(P_TRUE[lam:].sum())
    n_stockouts = n / len(ORDER_GAP) * m
    return m * float(np.sqrt((len(CUTS) + 1) / n_stockouts))
