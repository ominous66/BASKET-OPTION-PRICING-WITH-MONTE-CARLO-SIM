import numpy as np
from scipy.stats import norm
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import brentq
import matplotlib.pyplot as plt

# Black-Scholes formulas for call price and Greeks
def bs_call_price(S, K, T, r, sigma):
    if T == 0:
        return max(S - K, 0)
    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    call = S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    return call

def bs_call_greeks(S, K, T, r, sigma):
    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    delta = norm.cdf(d1)
    gamma = norm.pdf(d1) / (S * sigma * np.sqrt(T))
    vega = S * norm.pdf(d1) * np.sqrt(T)
    theta = - (S * norm.pdf(d1) * sigma) / (2 * np.sqrt(T)) - r * K * np.exp(-r * T) * norm.cdf(d2)
    rho = K * T * np.exp(-r * T) * norm.cdf(d2)
    return delta, gamma, vega, theta, rho

# Implied volatility using Brent's method
def implied_vol(target_price, S, K, T, r):
    def objective(sigma):
        return bs_call_price(S, K, T, r, sigma) - target_price
    try:
        return brentq(objective, 1e-6, 5.0)
    except:
        return 0.2  # fallback vol

# Calibrate volatility surface with interpolation using RegularGridInterpolator
def calibrate_local_vol_surface(option_data, strikes, maturities, S0, r):
    strikes = sorted(list(set(strikes)))
    maturities = sorted(list(set(maturities)))
    vol_matrix = np.zeros((len(strikes), len(maturities)))
    for i, K in enumerate(strikes):
        for j, T in enumerate(maturities):
            price = option_data.get((K, T), None)
            if price is not None:
                vol_matrix[i, j] = implied_vol(price, S0, K, T, r)
            else:
                vol_matrix[i, j] = 0.2
    interp_func = RegularGridInterpolator((strikes, maturities), vol_matrix, method='linear', bounds_error=False, fill_value=None)
    return interp_func, strikes, maturities, vol_matrix

# Generate correlated Brownian motions
def generate_correlated_brownian_motion(corr_matrix, n_paths, n_steps):
    L = np.linalg.cholesky(corr_matrix)
    Z = np.random.normal(size=(n_paths, n_steps, 3))
    correlated_Z = Z @ L.T
    return correlated_Z

# Simulate basket paths
def simulate_basket_paths(S0_list, vol_funcs, weights, corr_matrix, r, T, steps, n_paths):
    dt = T / steps
    n_assets = len(S0_list)
    S_paths = np.zeros((n_paths, steps + 1))
    S_assets = np.zeros((n_paths, steps + 1, n_assets))
    S_assets[:, 0, :] = S0_list
    brownian = generate_correlated_brownian_motion(corr_matrix, n_paths, steps)

    for t in range(1, steps + 1):
        t_curr = t * dt
        for i in range(n_assets):
            S_prev = S_assets[:, t - 1, i]
            sigma = vol_funcs[i](np.column_stack((S_prev, np.full_like(S_prev, T))))
            dW = brownian[:, t - 1, i]
            S_assets[:, t, i] = S_prev * np.exp((r - 0.5 * sigma ** 2) * dt + sigma * np.sqrt(dt) * dW)
        S_paths[:, t] = np.sum(S_assets[:, t, :] * weights, axis=1)

    return S_paths

# Monte Carlo pricing and Delta estimation

def monte_carlo_price_delta(S_paths, K, r, T):
    payoffs = np.maximum(S_paths[:, -1] - K, 0)
    price = np.exp(-r * T) * np.mean(payoffs)
    # Delta estimate using bump-and-revalue
    bump = 1e-2
    bumped_paths = S_paths * (1 + bump)
    bumped_payoffs = np.maximum(bumped_paths[:, -1] - K, 0)
    bumped_price = np.exp(-r * T) * np.mean(bumped_payoffs)
    delta = (bumped_price - price) / (bump * np.mean(S_paths[:, -1]))
    return price, delta

# Plot volatility surface
def plot_vol_surface(strikes, maturities, vol_matrix, title):
    X, Y = np.meshgrid(maturities, strikes)
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    ax.plot_surface(X, Y, vol_matrix, cmap='viridis')
    ax.set_xlabel('Maturity')
    ax.set_ylabel('Strike')
    ax.set_zlabel('Volatility')
    ax.set_title(title)
    plt.show()

# Main
if __name__ == "__main__":
    r = 0.05
    S0_list = [100, 100, 100]
    weights = np.array([1/3, 1/3, 1/3])
    strikes = [50, 75, 100, 125, 150]
    maturities = [1.0, 2.0, 5.0]
    T = 2.0
    K = 100
    steps = 1000
    n_paths = 50000

    dtc_options = {(50, 1.0): 52.44, (50, 2.0): 54.77, (50, 5.0): 61.23,
                   (75, 1.0): 28.97, (75, 2.0): 33.04, (75, 5.0): 43.47,
                   (100, 1.0): 10.45, (100, 2.0): 16.13, (100, 5.0): 29.14,
                   (125, 1.0): 2.32, (125, 2.0): 6.54, (125, 5.0): 18.82,
                   (150, 1.0): 0.36, (150, 2.0): 2.34, (150, 5.0): 11.89}

    dfc_options = {(50, 1.0): 52.45, (50, 2.0): 54.9, (50, 5.0): 61.87,
                   (75, 1.0): 29.11, (75, 2.0): 33.34, (75, 5.0): 43.99,
                   (100, 1.0): 10.45, (100, 2.0): 16.13, (100, 5.0): 29.14,
                   (125, 1.0): 2.8, (125, 2.0): 7.39, (125, 5.0): 20.15,
                   (150, 1.0): 1.26, (150, 2.0): 4.94, (150, 5.0): 17.46}

    dec_options = {(50, 1.0): 52.44, (50, 2.0): 54.8, (50, 5.0): 61.42,
                   (75, 1.0): 29.08, (75, 2.0): 33.28, (75, 5.0): 43.88,
                   (100, 1.0): 10.45, (100, 2.0): 16.13, (100, 5.0): 29.14,
                   (125, 1.0): 1.96, (125, 2.0): 5.87, (125, 5.0): 17.74,
                   (150, 1.0): 0.16, (150, 2.0): 1.49, (150, 5.0): 9.7}

    correlation_matrix = np.array([[1.0, 0.75, 0.5],
                                   [0.75, 1.0, 0.25],
                                   [0.5, 0.25, 1.0]])

    vol_funcs = []
    for option_data, name in zip([dtc_options, dfc_options, dec_options], ["DTC", "DFC", "DEC"]):
        vol_func, s, m, vm = calibrate_local_vol_surface(option_data, strikes, maturities, 100, r)
        vol_funcs.append(vol_func)
        plot_vol_surface(strikes, maturities, vm, f"Volatility Surface - {name}")

    S_paths = simulate_basket_paths(S0_list, vol_funcs, weights, correlation_matrix, r, T, steps, n_paths)
    price_mc, delta_mc = monte_carlo_price_delta(S_paths, K, r, T)

    print(f"\nMonte Carlo Basket Call Option Price (K={K}, T={T}): {price_mc:.4f}")
    print(f"Monte Carlo Delta Estimate: {delta_mc:.4f}")

    S_basket = np.mean(S0_list)
    sigma_eff = np.mean([implied_vol(dtc_options[(K, T)], 100, K, T, r),
                         implied_vol(dfc_options[(K, T)], 100, K, T, r),
                         implied_vol(dec_options[(K, T)], 100, K, T, r)])

    bs_price = bs_call_price(S_basket, K, T, r, sigma_eff)
    delta, gamma, vega, theta, rho = bs_call_greeks(S_basket, K, T, r, sigma_eff)

    print(f"\nBlack-Scholes Basket Call Option Price: {bs_price:.4f}")
    print(f"Delta: {delta:.4f}, Gamma: {gamma:.4f}, Vega: {vega:.4f}, Theta: {theta:.4f}, Rho: {rho:.4f}")

    plt.figure(figsize=(10, 5))
    for i in range(20):
        plt.plot(S_paths[i], lw=0.8, alpha=0.6)
    plt.title("Monte Carlo Simulated Basket Price Paths")
    plt.xlabel("Time Steps")
    plt.ylabel("Basket Price")
    plt.grid(True)
    plt.show()
