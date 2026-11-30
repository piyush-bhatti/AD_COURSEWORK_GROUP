def HedgingSimulation(S, K, r, mu, sigma, T, N, num_paths=NUM_PATHS, seed=SEED,
                      hedge_function=DeltaHedge, **hedge_kwargs):
    """Run `hedge_function` over `num_paths` independent paths.

    Returns a DataFrame with one row per path and the columns
    terminal_price, payoff, realised_variance, hedging_error, average_gamma, realised_vol.
    """
    rng = np.random.default_rng(seed)
    results = [hedge_function(S, K, r, mu, sigma, T, N, rng, **hedge_kwargs)
               for _ in range(num_paths)]
    columns = ["terminal_price", "payoff", "realised_variance", "hedging_error", "average_gamma"]
    paths = pd.DataFrame(results, columns=columns)
    paths["realised_vol"] = np.sqrt(paths["realised_variance"])
    return paths
