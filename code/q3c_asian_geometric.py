def AsianArithmeticGeometricMC(S0, K, r, q, sigma, T=0.5, T0=0.25, num_obs=90, num_paths=10_000, seed=SEED):
    """Monte-Carlo prices of the arithmetic AND the geometric average Asian call,
    computed on the same paths. Returns (arithmetic_price, geometric_price)."""
    Z = DrawNormals(num_paths, num_obs, seed)
    arithmetic_average, geometric_average = SimulateAsianAverages(S0, r, q, sigma, T, T0, Z)
    discount_factor = np.exp(-r * T)
    arithmetic_price = discount_factor * np.maximum(arithmetic_average - K, 0.0).mean()
    geometric_price = discount_factor * np.maximum(geometric_average - K, 0.0).mean()
    return arithmetic_price, geometric_price
