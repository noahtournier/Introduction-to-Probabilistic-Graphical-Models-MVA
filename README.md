# Markov chain sampling for Dirichlet process mixture models

Python implementation of the eight algorithms of

> R. M. Neal (2000), *Markov Chain Sampling Methods for Dirichlet Process Mixture Models*,
> Journal of Computational and Graphical Statistics, 9(2), 249-265.

For the Introduction to Probabilistic Graphical Models and Deep Generative Models course at the MVA.
Each algorithm has its own notebook. They are all tested on the small example of Section 8 of the article, and compared with the exact posterior.

## Structure of the repository 

```
.
├── README.md
├── dpm/
    ├── utils.py # model of Section 8, sampling tools, exact values, plots
    └── samplers.py # algorithms 4 to 8 (alg4_step ... alg8_step)
├── notebooks/
    ├── Alg1_Gibbs_theta.ipynb
    ├── Alg2_Gibbs_c_phi.ipynb
    ├── Alg3_Gibbs_collapsed.ipynb
    ├── Alg4_No_gaps.ipynb
    ├── Alg5_Metropolis_Hastings_c_phi.ipynb
    ├── Alg6_Metropolis_Hastings_theta.ipynb
    ├── Alg7_Modified_MH_partial_Gibbs.ipynb
    └── Alg8_Auxiliary_Gibbs.ipynb
├── Comparison.ipynb
├── explanation.ipynb
└── poster/
```

## Algorithms

| Algorithm | Method | State | Conjugacy needed ? |
|---|---|---|---|
| 1 | Gibbs on theta | theta | yes |
| 2 | Gibbs on (c, phi) | c, phi | yes |
| 3 | Collapsed Gibbs on c | c | yes |
| 4 | "No gaps" (MacEachern and Müller) | c, phi | no (only for the phi update) |
| 5 | Metropolis-Hastings on (c, phi) | c, phi | no (only for the phi update) |
| 6 | Metropolis-Hastings on theta | theta | no |
| 7 | Modified Metropolis-Hastings and partial Gibbs | c, phi | no (only for the phi update) |
| 8 | Gibbs with auxiliary parameters (m auxiliary parameters) | c, phi | no (only for the phi update) |

Here `c_i` is the class of observation `i`, `phi_c` is the parameter of class `c`, and `theta_i = phi_{c_i}`.

## Notebooks

- `explanation.ipynb` : explanation of the beginning of the article, in words and equations.
- `AlgX` : one notebook per algorithm. Each one recalls the algorithm, shows its code, runs the chain (20000 iterations after a burn-in of 1000), and compares the result with the exact posterior (trace and distribution of `k`, predictive density, autocorrelation times).
- `Comparison.ipynb` : the experiment of Section 8. It computes the exact posterior and recreates Table 1 of the article (autocorrelation times and time per iteration).

## The example

Nine observations

```
y = (-1.48, -1.40, -1.16, -1.08, -1.02, 0.14, 0.51, 0.53, 0.78)
```

with the model `y_i | theta_i ~ N(theta_i, 0.1^2)`, `theta_i | G ~ G`, `G ~ DP(G0, alpha)`, `G0 = N(0, 1)` and `alpha = 1`.

For 9 observations there are 21147 possible partitions, so the posterior can be computed exactly by brute force. This exact posterior is used to check that every sampler is correct (exact values: E[k] = 4.47 and E[theta_1] = -1.40, where k is the number of clusters).

## How to run

```bash
pip install numpy matplotlib pandas
```
Then run the notebooks

## Reference

Neal, R. M. (2000). Markov chain sampling methods for Dirichlet process mixture models. *Journal of Computational and Graphical Statistics*, 9(2), 249-265.
