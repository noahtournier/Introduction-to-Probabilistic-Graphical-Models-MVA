# The 8 algorithms of Neal (2000). The state is c (classes) and phi (class parameters), or theta for 1 and 6.

from dpm.utils import *

## Algorithm 4 ##

def alg4_step(c, phi):
    for i in range(n):
        others = np.delete(c, i)
        k_minus = len(np.unique(others))

        if np.sum(others == c[i]) == 0: # c_i is alone in its class
            if random.random() < k_minus/(k_minus+1):
                continue # do nothing

            # relabel : the other c_j cover 0,...,k_minus-1 and c_i = k_minus (keeps its phi)
            old = c[i]
            phi_i = phi.pop(old)
            c[c > old] -= 1
            c[i] = k_minus
            phi.append(phi_i)
        else:
            phi.append(sample_G0()) # phi_{k_minus+1} drawn from G0

        others = np.delete(c, i)

        w = [np.sum(others == lab)/(n-1+alpha)*F(y[i], phi[lab]) for lab in range(k_minus)]
        w.append(alpha/(k_minus+1)/(n-1+alpha)*F(y[i], phi[k_minus]))

        idx = draw_index(w)
        if idx < k_minus:
            c[i] = idx
            phi.pop()  # the last phi is not used
        else:
            c[i] = k_minus

    # update of phi_c given the points of the class c
    for lab in range(len(phi)):
        phi[lab] = sample_H(y[c == lab])

    return c, phi

## Algorithm 5 ##

def alg5_step(c, phi, R=4):
    for i in range(n):
        others = np.delete(c, i)
        labels = list(np.unique(others))
        counts = [np.sum(others == lab) for lab in labels]

        for r in range(R):
            # candidate drawn from the conditional prior
            idx = draw_index(counts + [alpha])
            if idx < len(labels):
                cand = labels[idx]
                phi_cand = phi[cand]
            else:
                cand = 0
                while cand in phi:
                    cand += 1
                phi_cand = sample_G0()

            # acceptance
            if random.random()*F(y[i], phi[c[i]]) < F(y[i], phi_cand):
                if np.sum(others == c[i]) == 0: # the old class disappears
                    del phi[c[i]]
                c[i] = cand
                phi[cand] = phi_cand

    # update of phi_c given the points of the class c
    for lab in phi:
        phi[lab] = sample_H(y[c == lab])

    return c, phi

## Algorithm 6 ##

def alg6_step(theta, R=4):
    for i in range(n):
        others = np.delete(theta, i)

        for r in range(R):
            # candidate from the conditional prior : copy of another theta_j or draw from G0
            idx = draw_index([1]*(n-1) + [alpha])
            if idx < n-1:
                cand = others[idx]
            else:
                cand = sample_G0()

            if random.random()*F(y[i], theta[i]) < F(y[i], cand):
                theta[i] = cand

    return theta

## Algorithm 7 ##

def alg7_step(c, phi):
    # (1) modified Metropolis-Hastings
    for i in range(n):
        others = np.delete(c, i)
        labels = list(np.unique(others))

        if np.sum(others == c[i]) > 0: # c_i is not alone : propose a new class
            cand = 0
            while cand in phi:
                cand += 1
            phi_cand = sample_G0()

            if random.random()*(n-1)*F(y[i], phi[c[i]]) < alpha*F(y[i], phi_cand):
                c[i] = cand
                phi[cand] = phi_cand
        else: # c_i is alone : propose an existing class
            counts = [np.sum(others == lab) for lab in labels]
            cand = labels[draw_index(counts)]

            if random.random()*alpha*F(y[i], phi[c[i]]) < (n-1)*F(y[i], phi[cand]):
                del phi[c[i]]
                c[i] = cand

    # (2) partial Gibbs sampling, only for the observations that are not alone
    for i in range(n):
        others = np.delete(c, i)
        if np.sum(others == c[i]) == 0:
            continue

        labels = list(np.unique(others))
        w = [np.sum(others == lab)/(n-1)*F(y[i], phi[lab]) for lab in labels]
        c[i] = labels[draw_index(w)]

    # (3) update of phi_c given the points of the class c
    for lab in phi:
        phi[lab] = sample_H(y[c == lab])

    return c, phi

## Algorithm 8 ##

def alg8_step(c, phi, m=1):
    for i in range(n):
        others = np.delete(c, i)
        k_minus = len(np.unique(others))

        if np.sum(others == c[i]) == 0: # c_i is alone : its phi is the first auxiliary parameter
            old = c[i]
            phi_i = phi.pop(old)
            c[c > old] -= 1
            c[i] = k_minus
            phi.append(phi_i)
            n_aux = m - 1
        else:
            n_aux = m

        for a in range(n_aux):
            phi.append(sample_G0()) # auxiliary parameters drawn from G0

        others = np.delete(c, i)

        w = [np.sum(others == lab)/(n-1+alpha)*F(y[i], phi[lab]) for lab in range(k_minus)]
        w += [alpha/m/(n-1+alpha)*F(y[i], phi[lab]) for lab in range(k_minus, k_minus + m)]

        idx = draw_index(w)
        if idx < k_minus:
            c[i] = idx
            del phi[k_minus:] # all the auxiliary parameters are discarded
        else:
            c[i] = k_minus
            phi_new = phi[idx]
            del phi[k_minus:]
            phi.append(phi_new) # we only keep the chosen one

    # update of phi_c given the points of the class c
    for lab in range(len(phi)):
        phi[lab] = sample_H(y[c == lab])

    return c, phi
