def DeltaHedge(S, K, r, mu, sigma, T, N, rng=None, sigma_real=None):
    """Simulate the delta hedge of one European put along one stock price path.

    Parameters
    ----------
    S     : spot price of the stock on the trade date
    K     : option strike
    r     : risk-free rate (continuously compounded), used for pricing and for the cash account
    mu    : real-world drift of the stock (does not have to be equal to r)
    sigma : volatility used by the HEDGER in the Black-Scholes price, delta and gamma
    T     : years to expiry
    N     : hedging frequency per year (12 = monthly, 52 = weekly, 252 = daily)
    rng   : NumPy random generator (optional, a fresh one is created if not given)
    sigma_real : true volatility (sigma_Real) of the simulated stock; if None it equals sigma,
                 i.e. the hedger uses the correct volatility

    Returns
    -------
    (terminal_price, option_payoff, realised_variance, replicating_error, average_gamma)
    """
    if rng is None:
        rng = np.random.default_rng()
    if sigma_real is None:
        sigma_real = sigma                   # hedge with the true volatility (the case in Q1)

    dividend_yield = 0.0
    num_steps = int(round(N * T))            # number of hedging intervals until expiry
    dt = T / num_steps                       # length of one hedging interval in years

    # ---- 1. Simulate the stock on the hedge dates under the REAL-WORLD drift mu and volatility sigma_real ----
    z = rng.standard_normal(num_steps)
    log_returns = (mu - 0.5 * sigma_real**2) * dt + sigma_real * np.sqrt(dt) * z
    stock_path = S * np.exp(np.concatenate(([0.0], np.cumsum(log_returns))))   # S(t_0),...,S(t_n)

    # ---- 2. Black-Scholes delta and gamma on every hedge date t_0,...,t_{n-1} ----
    # One vectorised FinancePy call per Greek. There is no hedge at expiry itself.
    time_to_expiry = T - dt * np.arange(num_steps)
    hedge_spots = stock_path[:-1]
    deltas = bs_delta(hedge_spots, time_to_expiry, K, r, dividend_yield, sigma, PUT)
    gammas = bs_gamma(hedge_spots, time_to_expiry, K, r, dividend_yield, sigma, PUT)

    # ---- 3. Trade date: receive the premium, buy delta shares, the rest is cash ----
    option_premium = bs_value(S, T, K, r, dividend_yield, sigma, PUT)
    shares_held = deltas[0]                              # negative for a put: short stock
    cash_account = option_premium - shares_held * S      # premium plus short-sale proceeds

    # ---- 4. Rebalance on every later hedge date (self-financing) ----
    interest_factor = np.exp(r * dt)
    for i in range(1, num_steps):
        cash_account *= interest_factor                              # cash earns interest
        cash_account -= (deltas[i] - shares_held) * stock_path[i]    # pay for the extra shares
        shares_held = deltas[i]

    # ---- 5. Expiry: last interest accrual, liquidate, compare with the payoff ----
    cash_account *= interest_factor
    terminal_price = stock_path[-1]
    portfolio_value = shares_held * terminal_price + cash_account
    option_payoff = max(K - terminal_price, 0.0)
    replicating_error = portfolio_value - option_payoff

    realised_variance = np.sum(log_returns**2) / T       # annualised
    average_gamma = gammas.mean()

    return terminal_price, option_payoff, realised_variance, replicating_error, average_gamma
