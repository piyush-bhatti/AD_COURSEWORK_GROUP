def IntegratedVariance(t, sigmas, T):
    """Total variance accumulated from 0 to t, i.e. the integral of sigma(u)^2 du.

    `sigmas` lists the piecewise-constant volatilities on equal sub-periods of [0, T],
    e.g. [0.04, 0.28] means 4% in the first half of the life and 28% in the second half.
    Works for a single time or an array of times.
    """
    sigmas = np.asarray(sigmas, dtype=float)
    period_length = T / len(sigmas)
    period_starts = period_length * np.arange(len(sigmas))
    # time spent in each sub-period up to t (between 0 and the full period length)
    time_in_period = np.clip(np.subtract.outer(np.asarray(t, dtype=float), period_starts),
                             0.0, period_length)
    return time_in_period @ sigmas**2

def RemainingVolatility(t, sigmas, T):
    """Root-mean-square volatility between t and expiry T. This is the Black-Scholes input at time t."""
    remaining_variance = IntegratedVariance(T, sigmas, T) - IntegratedVariance(t, sigmas, T)
    return np.sqrt(remaining_variance / (T - np.asarray(t, dtype=float)))

def DeltaHedgeTV(S, K, r, mu, sigmas, T, N, rng=None, hedge_vol=None):
    """Delta hedge of one European put along one path when volatility changes over time.

    Same inputs and outputs as DeltaHedge, except:
    sigmas    : list of piecewise-constant volatilities on equal sub-periods of [0, T],
                e.g. [0.04, 0.28] = 4% in the first half and 28% in the second half
    hedge_vol : None  -> price and hedge with the correct remaining RMS volatility (default)
                float -> price and hedge with this constant volatility (a deliberately naive hedger)
    """
    if rng is None:
        rng = np.random.default_rng()

    dividend_yield = 0.0
    num_steps = int(round(N * T))
    dt = T / num_steps
    hedge_times = dt * np.arange(num_steps + 1)                    # t_0 = 0, ..., t_n = T

    # ---- 1. Stock path: each interval uses the variance that falls inside that interval ----
    cumulative_variance = IntegratedVariance(hedge_times, sigmas, T)
    step_variance = np.diff(cumulative_variance)                   # sigma(t)^2 * dt for each interval
    z = rng.standard_normal(num_steps)
    log_returns = mu * dt - 0.5 * step_variance + np.sqrt(step_variance) * z
    stock_path = S * np.exp(np.concatenate(([0.0], np.cumsum(log_returns))))

    # ---- 2. Volatility used by the hedger on each hedge date ----
    time_to_expiry = T - hedge_times[:-1]
    if hedge_vol is None:
        # correct choice: RMS volatility over the REMAINING life, it changes as time passes
        pricing_vols = np.sqrt((cumulative_variance[-1] - cumulative_variance[:-1]) / time_to_expiry)
    else:
        pricing_vols = np.full(num_steps, float(hedge_vol))

    hedge_spots = stock_path[:-1]
    deltas = bs_delta(hedge_spots, time_to_expiry, K, r, dividend_yield, pricing_vols, PUT)
    gammas = bs_gamma(hedge_spots, time_to_expiry, K, r, dividend_yield, pricing_vols, PUT)

    # ---- 3. Trade date: the premium is the fair value, based on the full-life RMS volatility ----
    fair_initial_vol = np.sqrt(cumulative_variance[-1] / T)
    option_premium = bs_value(S, T, K, r, dividend_yield, fair_initial_vol, PUT)
    shares_held = deltas[0]
    cash_account = option_premium - shares_held * S

    # ---- 4. Self-financing rebalancing, exactly as in DeltaHedge ----
    interest_factor = np.exp(r * dt)
    for i in range(1, num_steps):
        cash_account *= interest_factor
        cash_account -= (deltas[i] - shares_held) * stock_path[i]
        shares_held = deltas[i]

    # ---- 5. Expiry ----
    cash_account *= interest_factor
    terminal_price = stock_path[-1]
    portfolio_value = shares_held * terminal_price + cash_account
    option_payoff = max(K - terminal_price, 0.0)
    replicating_error = portfolio_value - option_payoff

    realised_variance = np.sum(log_returns**2) / T
    average_gamma = gammas.mean()

    return terminal_price, option_payoff, realised_variance, replicating_error, average_gamma
