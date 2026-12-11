import random
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from metrics_utils import set_seed, classification_metrics
from stage3_classical import train_logreg, predict_logreg

POP, GENS, K, PC, ELITE, BUDGET = 20, 30, 3, 0.8, 2, 600

#========================================================

def make_fitness(d):
    L, log = d["Xtr"].shape[1], {"n": 0, "best": -9, "trace": []}
    def fitness(mask):
        c = np.array(mask, bool)
        w, b = train_logreg(d["Xtr"][:, c], d["ytr"], lam=0.1)
        m = classification_metrics(d["yva"], predict_logreg(w, b, d["Xva"][:, c]))
        f = 0.70 * m["recall"] + 0.30 * m["f1"] - 0.05 * c.sum() / L
        log["n"] += 1; log["best"] = max(log["best"], f); log["trace"].append(log["best"])
        return f
    return fitness, log

# creates the fitness evaluator (0.70 recall + 0.30 F1 - feature penalty) and tracks evaluation history.

def fix(ind):
    if sum(ind) == 0:
        ind[random.randrange(len(ind))] = 1
    return ind

# helper to make sure an all-zero chromosome flips at least one bit to 1.

def tournament(pop, fit, k=K):
    idx = random.sample(range(len(pop)), k)
    return pop[max(idx, key=lambda i: fit[i])]

# tournament selection to pick k random chromosomes and return the fittest one.

#========================================================

def run_ga(fitness, L):
    pop = [fix([random.randint(0, 1) for _ in range(L)]) for _ in range(POP)]
    best_h, avg_h, best_ind, best_f = [], [], None, -9
    for g in range(GENS):
        fit = [fitness(c) for c in pop]
        best_h.append(max(fit)); avg_h.append(float(np.mean(fit)))
        if max(fit) > best_f:
            best_f, best_ind = max(fit), pop[int(np.argmax(fit))][:]
        order = np.argsort(fit)[::-1]
        new = [pop[i][:] for i in order[:ELITE]]
        while len(new) < POP:
            p1, p2 = tournament(pop, fit), tournament(pop, fit)
            if random.random() < PC:
                cut = random.randint(1, L - 1)
                c1, c2 = p1[:cut] + p2[cut:], p2[:cut] + p1[cut:]
            else:
                c1, c2 = p1[:], p2[:]
            for c in (c1, c2):
                for j in range(L):
                    if random.random() < 1 / L:
                        c[j] ^= 1
                new.append(fix(c))
        pop = new[:POP]
    return best_ind, best_f, best_h, avg_h

""" This function runs the genetic algorithm. In each generation it scores the population,
- keeps the top elites unchanged, and fills the rest using tournament selection,
- single-point crossover, and bit-flip mutation until all generations are done. """

def run_hc(fitness, L):
    best_ind, best_f, evals = None, -9, 0
    while evals < BUDGET:
        cur = fix([random.randint(0, 1) for _ in range(L)]); f = fitness(cur); evals += 1
        while evals < BUDGET:
            nbrs = [cur[:j] + [1 - cur[j]] + cur[j + 1:] for j in range(L)]
            nbrs = [n for n in nbrs if sum(n) > 0][:BUDGET - evals]
            fs = [fitness(n) for n in nbrs]; evals += len(fs)
            if not fs or max(fs) <= f:
                break
            cur, f = nbrs[int(np.argmax(fs))], max(fs)
        if f > best_f:
            best_f, best_ind = f, cur
    return best_ind, best_f

""" This function runs random-restart hill climbing under the same evaluation budget.
- It checks all 1-bit flip neighbors and restarts from a new random state whenever it hits a local optimum. """

def run_stage2(d, out_dir="."):
    set_seed(); L = d["Xtr"].shape[1]
    fit_ga, log_ga = make_fitness(d); fit_hc, log_hc = make_fitness(d)
    ga_ind, ga_f, best_h, avg_h = run_ga(fit_ga, L)
    hc_ind, hc_f = run_hc(fit_hc, L)
    hc_curve = [log_hc["trace"][min(20 * g + 19, len(log_hc["trace"]) - 1)] for g in range(GENS)]
    mask = np.array(ga_ind); names = [n for n, s in zip(d["names"], mask) if s]
    print(f"GA best fitness={ga_f:.4f} ({log_ga['n']} evals) | HC best fitness={hc_f:.4f} ({log_hc['n']} evals)")
    print(f"Features: {L} -> {int(mask.sum())} selected (HC selected {sum(hc_ind)})\nGA features: {names}")
    plt.figure(figsize=(6, 3.6)); g = range(1, GENS + 1)
    plt.plot(g, best_h, label="GA best"); plt.plot(g, avg_h, "--", label="GA average")
    plt.plot(g, hc_curve, label="Hill climbing best"); plt.xlabel("Generation (20 evaluations each)")
    plt.ylabel("Fitness (validation)"); plt.legend(); plt.grid(alpha=.3); plt.tight_layout()
    plt.savefig(f"{out_dir}/fig1_ga_vs_hc.png", dpi=300); plt.close()
    return mask, names, {"ga_f": ga_f, "hc_f": hc_f, "ga_evals": log_ga["n"], "hc_evals": log_hc["n"]}

""" In this function both GA and hill climbing are executed, the comparison plot is saved
- as fig1_ga_vs_hc.png, and the selected binary mask and feature names are returned. """