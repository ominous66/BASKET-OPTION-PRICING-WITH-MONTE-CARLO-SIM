# Basket-Option-Pricing-with-Monte-Carlo-Sim-

## Project Overview

This project implements a robust simulation framework for pricing **European basket call options** using a **Monte Carlo method** enhanced by:

* **Correlated Brownian motion** to realistically model joint asset dynamics
* **Piecewise-constant local volatility surfaces**, calibrated from actual market call option prices
* **Benchmarking with the Black-Scholes model**, providing analytical Greeks and pricing comparisons

The model is designed to capture the essential features of multi-asset derivative pricing in realistic market settings, particularly useful in equity volatility trading and risk management scenarios.

---

## Key Features

* **Market-Calibrated Local Volatility Surfaces**
  Volatility surfaces were constructed from 45 observed European call prices across three synthetic assets and interpolated in strike-maturity space using `RegularGridInterpolator`.

* **Correlated Multi-Asset Simulation**
  Simulates 50,000 paths of three correlated assets over a time horizon using Cholesky decomposition on the historical correlation matrix.

* **Basket Construction and Pricing**
  The basket is equally weighted, with each asset contributing one-third. The terminal basket value is used to compute call option payoffs.

* **Greek Computation**
  Computes all five primary Greeks (delta, gamma, vega, theta, rho) via:

  * **Black-Scholes formula** using an effective average volatility
  * **Monte Carlo estimation** for pricing and delta using finite differences

* **Visualization Tools**

  * Plots local volatility surfaces for each asset
  * Plots simulated price paths of the basket

---

## Data Used

* Spot price for each asset: \$100
* Risk-free rate: 5%
* Volatility calibration inputs: 15 option prices per asset (strike × maturity grid of 5 × 3)

| Stock     | Number of Strikes | Maturities (Years) | Options Calibrated |
| --------- | ----------------- | ------------------ | ------------------ |
| DTC       | 5                 | 1, 2, 5            | 15                 |
| DFC       | 5                 | 1, 2, 5            | 15                 |
| DEC       | 5                 | 1, 2, 5            | 15                 |
| **Total** | -                 | -                  | **45**             |

* Correlation matrix used:

```
         DTC    DFC    DEC
DTC     1.00   0.75   0.50
DFC     0.75   1.00   0.25
DEC     0.50   0.25   1.00
```

---

## Quantitative Results

| Metric                                | Value    |
| ------------------------------------- | -------- |
| Monte Carlo Basket Call Price (T=2.0) | 14.5695  |
| Monte Carlo Delta Estimate            | 0.6485   |
| Black-Scholes Basket Call Price       | 16.1300  |
| Black-Scholes Delta                   | 0.6897   |
| Black-Scholes Gamma                   | 0.0125   |
| Black-Scholes Vega                    | 49.9159  |
| Black-Scholes Theta                   | -5.1384  |
| Black-Scholes Rho                     | 105.6734 |

---

## Technical Stack

* **Programming Language**: Python 3.8+
* **Libraries Used**:

  * `numpy` – Numerical computation
  * `scipy.stats`, `scipy.interpolate`, `scipy.optimize` – Probability distributions, interpolation, and root finding
  * `matplotlib` – Visualization

---


## Methodology

1. **Volatility Surface Calibration**
   Each asset’s local volatility surface is calibrated by inverting Black-Scholes prices to get implied volatilities for each (strike, maturity) pair, followed by 2D interpolation across the strike–maturity grid.

2. **Correlated Asset Simulation**
   A multivariate Brownian motion is generated using the Cholesky decomposition of the empirical correlation matrix. Local volatilities drive the asset dynamics in the risk-neutral measure.

3. **Monte Carlo Basket Pricing**
   The basket value is computed at each step as a weighted sum of the asset prices. Option payoffs are determined at maturity, and results are discounted using the risk-free rate.

4. **Greeks Estimation**

   * Monte Carlo delta is computed using finite difference approximation of the payoff
   * Black-Scholes Greeks are derived analytically using an effective average volatility

---

## Visualization Examples

* **Volatility Surface**: 3D surface plots for each asset showing implied vol across strikes and maturities.
* **Monte Carlo Paths**: Plots of sample simulated basket price paths over time.

---
