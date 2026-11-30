def DrawNormals(num_paths, num_obs, seed=SEED):
    """Standard normal draws, one row per path. Column 0 drives the stock from today to the
    start of averaging, columns 1..num_obs drive the daily steps inside the averaging period."""
    return np.random.default_rng(seed).standard_normal((num_paths, num_obs + 1))

def SimulateAsianAverages(S0, r, q, sigma, T, T0, Z):
    """Arithmetic and geometric average of the daily fixings on every path.

    S0, r, q, sigma : spot, risk-free rate, dividend yield, volatility
    T, T0           : option expiry and start of the averaging period (years)
    Z               : normal draws of shape (num_paths, num_obs + 1), see DrawNormals
    """
    num_obs = Z.shape[1] - 1
    dt = (T - T0) / num_obs
    drift = r - q - 0.5 * sigma**2

    # log-return from today to T0 (one exact step; equal to zero if T0 = 0)
    log_return_to_start = drift * T0 + sigma * np.sqrt(T0) * Z[:, :1]
    # daily log-returns inside the averaging period
    daily_log_returns = drift * dt + sigma * np.sqrt(dt) * Z[:, 1:]

    # log-prices at the fixing dates T0 + dt, ..., T (one row per path)
    log_fixings = np.log(S0) + log_return_to_start + np.cumsum(daily_log_returns, axis=1)

    arithmetic_average = np.exp(log_fixings).mean(axis=1)
    geometric_average = np.exp(log_fixings.mean(axis=1))     # exp of the average log-price
    return arithmetic_average, geometric_average

def AsianArithmeticMC(S0, K, r, q, sigma, T=0.5, T0=0.25, num_obs=90, num_paths=10_000, seed=SEED):
    """Monte-Carlo price of an arithmetic average Asian call. Returns (price, standard error)."""
    Z = DrawNormals(num_paths, num_obs, seed)
    arithmetic_average, _ = SimulateAsianAverages(S0, r, q, sigma, T, T0, Z)
    discounted_payoffs = np.exp(-r * T) * np.maximum(arithmetic_average - K, 0.0)
    price = discounted_payoffs.mean()
    standard_error = discounted_payoffs.std(ddof=1) / np.sqrt(num_paths)
    return price, standard_error
