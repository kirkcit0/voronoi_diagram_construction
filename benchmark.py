import csv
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
    return (t1 - t0) * 1000.0  # convert to milliseconds

def run_algorithm(name, func, points_by_n):
    print(f"\n{name} now executing...\n")
    results = []
    
    for n, pts in points_by_n.items():
        trials = []
        for i in range(5):
            trials.append(time_once(func, pts))
            
        meantime = statistics.mean(trials)
        results.append((n, meantime))
        
        formatted_trials = " ".join(f"{t}" for t in trials)
        print(f"diagram {n // 1000} with {n} points: {formatted_trials}")

    print("*" * 80)
    return results

def calculate_theory(results, theory):
    rows = []
    for n, simtime in results:
        theotime = theory(n)
        c = simtime / theotime
        rows.append({"n": n, "sim": simtime, "theory": theotime, "c": c})
        
    cmax = max(r["c"] for r in rows)
    
    for r in rows:
        r["pred"] = cmax * r["theory"]
        r["pct"] = (r["pred"] - r["sim"]) / r["pred"] * 100.0
        
    return rows

def main():
    start = int(input("enter starting number of points (increments of 1000): "))
    stop = start * 10
    sizes = list(range(start, stop + 1, 1000))
    
    points_by_n = {}
    rng = random.Random(42) 
    for n in sizes:
        points_by_n[n] = [(rng.random() * 1000.0, rng.random() * 1000.0) for i in range(n)]

    # run fortune
    f_raw = run_algorithm("fortune", fortune_voronoi, points_by_n)
    f_rows = calculate_theory(f_raw, lambda n: n * math.log2(n))
    
    with open("fortune.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["n", "simulation rt (ms)", "theoretical rt", "hidden constant", "predicted rt (ms)", "% difference"])
        for r in f_rows:
            writer.writerow([r["n"], r["sim"], r["theory"], r["c"], r["pred"], r["pct"]])

    # run bowyer-watson
    b_raw = run_algorithm("bowyer-watson", bowyer_watson_voronoi, points_by_n)
    b_rows = calculate_theory(b_raw, lambda n: float(n) ** 2)
    
    with open("bowyer-watson.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["n", "simulation rt (ms)", "theoretical rt", "hidden constant", "predicted rt (ms)", "% difference"])
        for r in b_rows:
            writer.writerow([r["n"], r["sim"], r["theory"], r["c"], r["pred"], r["pct"]])

    # fortune graph
    plt.figure(figsize=(10, 6))
    plt.plot([r["n"] for r in f_rows], [r["sim"] for r in f_rows], marker='o', label='simulation rt')
    plt.plot([r["n"] for r in f_rows], [r["pred"] for r in f_rows], marker='o', label='theoretical rt')
    plt.title("fortune runtime comparison")
    plt.xlabel("number of points in the diagram")
    plt.ylabel("running time in milliseconds")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig("fortune_graph.png")

    # bowyer-watson graph
    plt.figure(figsize=(10, 6))
    plt.plot([r["n"] for r in b_rows], [r["sim"] for r in b_rows], marker='o', label='simulation rt')
    plt.plot([r["n"] for r in b_rows], [r["pred"] for r in b_rows], marker='o', label='theoretical rt')
    plt.title("bowyer-watson runtime comparison")
    plt.xlabel("number of points in the diagram")
    plt.ylabel("running time in milliseconds")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig("bowyer-watson_graph.png")

    # bofa graph
    plt.figure(figsize=(10, 6))
    plt.plot([r["n"] for r in f_rows], [r["sim"] for r in f_rows], marker='o', label='fortune')
    plt.plot([r["n"] for r in b_rows], [r["sim"] for r in b_rows], marker='o', label='bowyer-watson')
    plt.title("algorithm runtime comparison")
    plt.xlabel("number of points in the diagram")
    plt.ylabel("running time in milliseconds")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig("comparison_graph.png")

    plt.show()

if __name__ == "__main__":
    main()