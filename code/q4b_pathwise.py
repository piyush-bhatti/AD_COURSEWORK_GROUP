def AsianDeltaPathwise(S0, K, r, q, sigma, T, T0, Z):
    """Pathwise Monte-Carlo delta of the arithmetic Asian call. Returns (delta, standard error)."""
    arithmetic_average, _ = SimulateAsianAverages(S0, r, q, sigma, T, T0, Z)
    in_the_money = arithmetic_average > K
    path_deltas = np.exp(-r * T) * in_the_money * arithmetic_average / S0     # one delta per path
    return path_deltas.mean(), path_deltas.std(ddof=1) / np.sqrt(len(path_deltas))
