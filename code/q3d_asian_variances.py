def AsianControlVariateMC(S0, K, r, q, sigma, T=0.5, T0=0.25, num_obs=90, num_paths=10_000, seed=SEED):
    """Arithmetic and geometric Asian call on the same paths, with second moments.

    Returns a vector of 5 numbers:
    [geometric_price, arithmetic_price, geometric_variance, arithmetic_variance, covariance]
    where the variances and the covariance are those of the discounted payoffs across paths.
    """
    Z = DrawNormals(num_paths, num_obs, seed)
    arithmetic_average, geometric_average = SimulateAsianAverages(S0, r, q, sigma, T, T0, Z)
    discount_factor = np.exp(-r * T)
    arithmetic_payoffs = discount_factor * np.maximum(arithmetic_average - K, 0.0)
    geometric_payoffs = discount_factor * np.maximum(geometric_average - K, 0.0)

    covariance_matrix = np.cov(arithmetic_payoffs, geometric_payoffs)    # 2 x 2, sample (ddof = 1)
    return np.array([geometric_payoffs.mean(), arithmetic_payoffs.mean(),
                     covariance_matrix[1, 1], covariance_matrix[0, 0], covariance_matrix[0, 1]])
