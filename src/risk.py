
import pandas as pd
import numpy as np
import os
import sys
sys.path.append(os.path.abspath(".."))
import matplotlib.pyplot as plt
from src.returns import prices_wide, log_returns, bank_index
from src.build_dataset import build_dataset
import seaborn as sns 
from scipy.stats import norm,t


def var_historical(returns: pd.Series, alpha: float = 0.99) -> float:
    """Historical VaR as a positive loss: minus the (1 - alpha) quantile of returns."""    
    return -returns.quantile(1-alpha)


def es_historical(returns: pd.Series, alpha: float = 0.99) -> float:
    """ Historical ES as a positive loss: average loss on days at least as bad as VaR."""    
    var = var_historical(returns,alpha)
    returns_ = returns[returns <= -var]
    return -returns_.mean()


def var_normal(returns: pd.Series, alpha: float = 0.99) -> float:
    """Normal VaR as a positive loss: z_alpha * std - mean, with mean and std estimated from the data."""    
    mean_ = returns.mean()
    std_ = returns.std()
    z = norm.ppf(alpha)
    return (z * std_) - mean_


def es_normal(returns: pd.Series, alpha: float = 0.99) -> float:
    """Normal ES as a positive loss: std * pdf(z_alpha) / (1 - alpha) - mean, with mean and std estimated from the data."""
    mean_ = returns.mean()
    std_ = returns.std()
    z = norm.ppf(alpha)
    fi = norm.pdf(z)
    return (std_ * fi) /(1-alpha) - mean_


def var_es_monte_carlo(returns: pd.Series, alpha: float = 0.99,
                       n_sims: int = 100_000, dist:str = "normal",
                       seed: int = 42) -> tuple[float,float]:
    """ VaR and ES as positive losses from n_sims returns simulated from a normal or Student t distribution fitted to the data. """
    
    if dist not in ["normal","t"]:
        raise ValueError("Dist must by normal or t.")
        
    if dist == "normal":
        mean_ = returns.mean()
        std_ = returns.std()
        rng = np.random.default_rng(seed)
        sample = pd.Series(rng.normal(loc=mean_, scale=std_, size=n_sims))
        var = var_historical(sample,alpha)
        es = es_historical(sample,alpha)
        
        
    elif dist =="t":
        rng = np.random.default_rng(seed)
        returns = returns.dropna()
        est_df,est_loc,est_scale = t.fit(returns)
        sample = pd.Series(t.rvs(df = est_df, loc = est_loc, scale = est_scale, size = n_sims, random_state = seed))
        var = var_historical(sample, alpha)
        es = es_historical(sample, alpha)
        
    return var,es


def risk_table(
    returns: pd.DataFrame,
    alphas: tuple[float, ...] = (0.95, 0.99),
    n_sims: int = 100_000,
    seed: int = 42,
) -> pd.DataFrame:
    """VaR and ES as positive losses for each column, confidence level and method, in long format."""
    rows = []
    for ticker in sorted(returns.columns):
        r = returns[ticker].dropna()
        for alpha in alphas:
            mc_n = var_es_monte_carlo(r, alpha, n_sims=n_sims, dist="normal", seed=seed)
            mc_t = var_es_monte_carlo(r, alpha, n_sims=n_sims, dist="t", seed=seed)
            rows += [
                {"ticker": ticker, "alpha": alpha, "method": "historical",
                 "var": var_historical(r, alpha), "es": es_historical(r, alpha)},
                {"ticker": ticker, "alpha": alpha, "method": "normal",
                 "var": var_normal(r, alpha), "es": es_normal(r, alpha)},
                {"ticker": ticker, "alpha": alpha, "method": "mc_normal",
                 "var": mc_n[0], "es": mc_n[1]},
                {"ticker": ticker, "alpha": alpha, "method": "mc_t",
                 "var": mc_t[0], "es": mc_t[1]},
            ]
    return pd.DataFrame(rows, columns=["ticker", "alpha", "method", "var", "es"])


def correlation_matrix(returns: pd.DataFrame) -> pd.DataFrame:
    """Pearson correlation of columns, computed on days where every column has a value."""
    return returns.corr()


def _check_weights(returns: pd.DataFrame, weights: pd.Series) -> None:
    """Raise ValueError if weight names do not match the columns or weights do not sum to 1."""
    if set(weights.index) != set(returns.columns):
        raise ValueError("Weight names must match the return columns.")
    if abs(weights.sum() - 1) > 1e-8:
        raise ValueError("Weights must sum to 1.")


def portfolio_var_normal(returns: pd.DataFrame, weights: pd.Series, alpha: float = 0.99) -> float:
    """Normal VaR of a portfolio as a positive loss, from its daily weighted returns."""
    _check_weights(returns, weights)
    full = returns.dropna()
    portfolio = (full * weights).sum(axis=1)
    return var_normal(portfolio, alpha)
