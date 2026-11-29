
import numpy as np
import pandas as pd
import pytest
sys.path.append(os.path.abspath(".."))
from src.risk import (
    es_historical, es_normal, risk_table, var_es_monte_carlo, var_historical, var_normal,
)

sys.path.append(os.path.abspath(".."))


def test_var_historical():
    """ Testing var historical function. """
    
    values = pd.Series(np.linspace(-0.99, 0.0, 100))
    assert np.isclose(var_historical(values), 0.9801, atol=1e-12)


def test_es_historical():
    """ Testing es historical function. """
    
    values = pd.Series(np.linspace(-0.99, 0.0, 100))
    assert np.isclose(es_historical(values), 0.99, atol=1e-12)


def test_var_normal():
    """Normal VaR of N(0, 0.02) at 99% is about 2.326 * 0.02 = 0.0465."""
    
    rng = np.random.default_rng(0)
    values = pd.Series(rng.normal(loc=0.0, scale=0.02, size=200_000))

    assert var_normal(values) == pytest.approx(0.0465, abs=0.001)


def test_es_greater_or_equal_var():
    """ Testing if es is greater or equal var. """
    
    values =  pd.Series(np.linspace(-0.99, 0.0, 100))
    
    assert es_historical(values) >= var_historical(values)


def normal_returns(seed: int = 0, size: int = 200_000) -> pd.Series:
    """Large sample from N(0, 0.02) shared by several tests."""
    rng = np.random.default_rng(seed)
    return pd.Series(rng.normal(loc=0.0, scale=0.02, size=size))


def test_es_greater_or_equal_var_all_methods():
    """ES is at least as large as VaR for every method."""
    values = normal_returns()

    assert es_historical(values) >= var_historical(values)
    assert es_normal(values) >= var_normal(values)
    for dist in ["normal", "t"]:
        var, es = var_es_monte_carlo(values, dist=dist, n_sims=50_000)
        assert es >= var


def test_monte_carlo_matches_normal_formula():
    """Monte Carlo VaR from a normal distribution is close to the normal formula."""
    values = normal_returns()

    var_mc, _ = var_es_monte_carlo(values, dist="normal")

    assert var_mc == pytest.approx(var_normal(values), rel=0.02)


def test_monte_carlo_reproducible():
    """The same seed gives identical results."""
    values = normal_returns(size=5_000)

    first = var_es_monte_carlo(values, dist="t", n_sims=10_000, seed=1)
    second = var_es_monte_carlo(values, dist="t", n_sims=10_000, seed=1)

    assert first == second


def test_monte_carlo_wrong_distribution():
    """An unknown distribution name raises ValueError."""
    values = normal_returns(size=1_000)

    with pytest.raises(ValueError):
        var_es_monte_carlo(values, dist="cauchy")


def test_risk_table_shape():
    """3 banks x 2 levels x 4 methods give 24 rows and the expected columns."""
    rng = np.random.default_rng(0)
    returns = pd.DataFrame(rng.normal(0, 0.02, size=(1_000, 3)), columns=["A", "B", "C"])

    result = risk_table(returns, alphas=(0.95, 0.99), n_sims=10_000)

    assert result.shape == (24, 5)
    assert list(result.columns) == ["ticker", "alpha", "method", "var", "es"]

def two_columns(seed: int = 0, days: int = 500) -> pd.DataFrame:
    """Two independent columns of N(0, 0.02) returns named A and B."""
    rng = np.random.default_rng(seed)
    return pd.DataFrame(rng.normal(0, 0.02, size=(days, 2)), columns=["A", "B"])


def test_correlation_matrix_diagonal_and_symmetry():
    """Correlation matrix has ones on the diagonal and equals its transpose."""
    rng = np.random.default_rng(0)
    returns = pd.DataFrame(rng.normal(0, 0.02, size=(500, 3)), columns=["A", "B", "C"])

    corr = correlation_matrix(returns)

    assert np.allclose(np.diag(corr), 1.0)
    assert np.allclose(corr, corr.T)


def test_portfolio_single_asset():
    """Weight 1 on one column gives the normal VaR of that column."""
    returns = two_columns()
    weights = pd.Series({"A": 1.0, "B": 0.0})

    assert portfolio_var_normal(returns, weights) == pytest.approx(var_normal(returns["A"]))


def test_portfolio_perfect_correlation():
    """Two identical columns with weights 0.5 give the normal VaR of one column."""
    a = two_columns()["A"]
    returns = pd.DataFrame({"A": a, "B": a})
    weights = pd.Series({"A": 0.5, "B": 0.5})

    assert portfolio_var_normal(returns, weights) == pytest.approx(var_normal(a))


def test_portfolio_weights_must_sum_to_one():
    """Weights that do not sum to 1 raise ValueError."""
    returns = two_columns()
    weights = pd.Series({"A": 0.5, "B": 0.4})

    with pytest.raises(ValueError):
        portfolio_var_normal(returns, weights)


def test_portfolio_weight_names_must_match():
    """A weight for a column that is not in the data raises ValueError."""
    returns = two_columns()
    weights = pd.Series({"A": 0.5, "C": 0.5})

    with pytest.raises(ValueError):
        portfolio_var_normal(returns, weights)
