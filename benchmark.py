import math
import random
import statistics
import time
import matplotlib.pyplot as plt

from fortune import fortune_voronoi
from bowyer_watson import bowyer_watson_voronoi

def time_once(func, pts):
    t0 = time.perf_counter()
    func(pts)
    t1 = time.perf_counter()
    return (t1 - t0) * 1e9

def run_algorithm(name, func, theory, points_by_n):
    print(f"\n{name} now executing...\n")
    times = []
    
    for n, pts in points_by_n.items():
        trials = []
        for _ in range(5):
            trials.append(time_once(func, pts))
            
        mean_rt = statistics.mean(trials)
        times.append((n, mean_rt))
        
        formatted_trials = " ".join(f"{t}" for t in trials)
        print(f"diagram {n // 1000} with {n} points: {formatted_trials}")

    print("*" * 80)
    
    # calculate theoretical and hidden constants
    rows = []
    for n, sim_rt in times:
        th_rt = theory(n)
        c = sim_rt / th_rt
        rows.append({"n": n, "sim": sim_rt, "theory": th_rt, "c": c})
        
    cmax = max(r["c"] for r in rows)
    
    for r in rows:
        r["pred"] = cmax * r["theory"]
        r["pct"] = (r["pred"] - r["sim"]) / r["pred"] * 100.0
        
    # print the first table
    print(f"\n{name} table:\n")
    print("n, simulation rt, theoretical rt, hidden constant")
    for r in rows:
        print(f"{r['n']}, {r['sim']}, {r['theory']}, {r['c']}")
    print(f"cmax, {cmax}")
    
    # print the second table
    print(f"\n{name} table:\n")
    print("n, simulation rt, theoretical rt, % difference")
    for r in rows:
        print(f"{r['n']}, {r['sim']}, {r['pred']}, {r['pct']}")
        
    avg_pct = sum(r["pct"] for r in rows) / len(rows)
    print(f"average % difference, {avg_pct}")
    
    # plotting
    ns = [r["n"] for r in rows]
    sims = [r["sim"] for r in rows]
    preds = [r["pred"] for r in rows]
    
    plt.figure(figsize=(10, 6))
    plt.plot(ns, sims, marker='o', label='simulation rt')
    plt.plot(ns, preds, marker='o', label='theoretical rt')
    
    plt.title(f"{name} runtime comparison")
    plt.xlabel("number of points in the diagram")
    plt.ylabel("running time in nanoseconds")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plot_filename = f"{name.lower().replace(' ', '_')}_graph.png"
    plt.savefig(plot_filename)
    plt.show()

def main():
    # wait for user input
    start = int(input("enter starting number of points (increments of 1000): "))
    stop = start * 10
    sizes = list(range(start, stop + 1, 1000))
    
    points_by_n = {}
    rng = random.Random(42) 
    for n in sizes:
        points_by_n[n] = [(rng.random() * 1000.0, rng.random() * 1000.0) for _ in range(n)]

    run_algorithm(
        "fortune", 
        fortune_voronoi, 
        lambda n: n * math.log2(n), 
        points_by_n
    )

    run_algorithm(
        "bowyer-watson", 
        bowyer_watson_voronoi, 
        lambda n: float(n) ** 2, 
        points_by_n
    )

if __name__ == "__main__":
    main()