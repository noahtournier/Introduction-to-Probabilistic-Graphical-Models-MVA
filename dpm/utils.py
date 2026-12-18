# Shared helpers for the Neal (2000) notebooks : model of Section 8, sampling, exact values, plots.

import numpy as np
import random
import matplotlib.pyplot as plt
import time

y = np.array([-1.48, -1.40, -1.16, -1.08, -1.02, 0.14, 0.51, 0.53, 0.78])
n = len(y)
s2 = 0.1**2  
alpha = 1 
pk_exact = np.array([0.0, 0.000437, 0.063921, 0.492307, 0.358214, 0.077619, 0.007186, 0.000295, 0.000002])
Ek_exact = 4.4715
Etheta1_exact = -1.3986

def gaussian_pdf(x, mu, var):
    return np.exp(-0.5*(x-mu)**2/var)/np.sqrt(2*np.pi*var)

def F(y_i, theta):
    return gaussian_pdf(y_i, theta, s2)

def sample_G0():
    return np.random.normal(0, 1)

def post_params(y_c):
    # posterior of phi given the points y_c
    prec = 1 + len(y_c)/s2
    return np.sum(y_c)/s2/prec, 1/prec

def sample_H(y_c):
    mean, var = post_params(y_c)
    return np.random.normal(mean, np.sqrt(var))

def sample_discrete(x, p):
    s = [0]
    n = len(p)
    for i in range(n):
        s.append(s[-1] + p[i])

    u = random.random()

    for i in range(1, n + 1):
        if s[i-1] <= u < s[i]:
            return x[i-1]

    return x[-1]

def draw_index(w):
    # draws an index j with probability proportional to w[j]
    w = np.array(w, dtype=float)
    w = w/np.sum(w)
    return sample_discrete(list(range(len(w))), w)

def autocorr_time(x):
    x = np.asarray(x, dtype=float) - np.mean(x)
    T = len(x)
    f = np.fft.fft(x, 2*T)
    acf = np.fft.ifft(f*np.conj(f))[:T].real
    acf = acf/acf[0]

    tau_M = 1 + 2*np.cumsum(acf[1:])
    M = np.arange(1, T)
    ok = np.where(M >= 5*tau_M)[0]
    if len(ok) > 0:
        return tau_M[ok[0]]
    return tau_M[-1]

def predictive_density(grid, c):
    # density of y_{n+1} given the partition c, using (2.2) and the conjugacy
    dens = alpha/(n+alpha)*gaussian_pdf(grid, 0, 1+s2)
    for lab in np.unique(c):
        mean, var = post_params(y[c == lab])
        dens += np.sum(c == lab)/(n+alpha)*gaussian_pdf(grid, mean, var+s2)
    return dens

def plot_results(k_trace):
    fig, ax = plt.subplots(1, 2, figsize=(15, 4))

    ax[0].plot(k_trace[:300])
    ax[0].set_xlabel("Iteration")
    ax[0].set_ylabel("$k$")
    ax[0].set_title("Number of clusters (first 300 iterations)")
    ax[0].grid(alpha=0.6)

    ks = np.arange(1, n+1)
    freq = [np.mean(k_trace == k) for k in ks]
    width = 0.4
    ax[1].bar(ks - width/2, freq, width, label="Empirical")
    ax[1].bar(ks + width/2, pk_exact, width, label="Exact")
    ax[1].set_xlabel("$k$")
    ax[1].set_ylabel("Probability")
    ax[1].set_title("Posterior of $k$")
    ax[1].legend()

    plt.tight_layout()
    plt.show()

def print_summary(k_trace, theta1_trace, time_per_it):
    print("E[k] :", round(np.mean(k_trace), 3), "(exact :", Ek_exact, ")")
    print("E[theta_1] :", round(np.mean(theta1_trace), 3), "(exact :", Etheta1_exact, ")")
    print("autocorrelation time for k :", round(autocorr_time(k_trace), 1))
    print("autocorrelation time for theta_1 :", round(autocorr_time(theta1_trace), 1))
    print("time per iteration (ms) :", round(1000*time_per_it, 2))
