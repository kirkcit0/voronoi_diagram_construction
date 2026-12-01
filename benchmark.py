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
        
    cmax = max(row["c"] for row in rows)
    
    for row in rows:
        row["pred"] = cmax * row["theory"]
        row["pct"] = (row["pred"] - row["sim"]) / row["pred"] * 100.0
        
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
    fortune_raw = run_algorithm("fortune", fortune_voronoi, points_by_n)
    fortune_rows = calculate_theory(fortune_raw, lambda n: n * math.log2(n))
    
    with open("fortune.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["n", "simulation rt (ms)", "theoretical rt", "hidden constant", "predicted rt (ms)", "% difference"])
        for row in fortune_rows:
            writer.writerow([row["n"], row["sim"], row["theory"], row["c"], row["pred"], row["pct"]])

    # run bowyer-watson
    bowat_raw = run_algorithm("bowyer-watson", bowyer_watson_voronoi, points_by_n)
    bowat_rows = calculate_theory(bowat_raw, lambda n: float(n) ** 2)
    
    with open("bowyer-watson.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["n", "simulation rt (ms)", "theoretical rt", "hidden constant", "predicted rt (ms)", "% difference"])
        for row in bowat_rows:
            writer.writerow([row["n"], row["sim"], row["theory"], row["c"], row["pred"], row["pct"]])

    # fortune's graph
    plt.figure(figsize=(10, 6))
    plt.plot([row["n"] for row in fortune_rows], [row["sim"] for row in fortune_rows], marker='o', label='simulation rt')
    plt.plot([row["n"] for row in fortune_rows], [row["pred"] for row in fortune_rows], marker='o', label='theoretical rt')
    plt.title("fortune runtime comparison")
    plt.xlabel("number of points in the diagram")
    plt.ylabel("running time in milliseconds")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig("fortune_graph.png")

    # bowyer-watson graph
    plt.figure(figsize=(10, 6))
    plt.plot([row["n"] for row in bowat_rows], [row["sim"] for row in bowat_rows], marker='o', label='simulation rt')
    plt.plot([row["n"] for row in bowat_rows], [row["pred"] for row in bowat_rows], marker='o', label='theoretical rt')
    plt.title("bowyer-watson runtime comparison")
    plt.xlabel("number of points in the diagram")
    plt.ylabel("running time in milliseconds")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig("bowyer-watson_graph.png")

    # bofa graph
    plt.figure(figsize=(10, 6))
    plt.plot([row["n"] for row in fortune_rows], [row["sim"] for row in fortune_rows], marker='o', label='fortune')
    plt.plot([row["n"] for row in bowat_rows], [row["sim"] for row in bowat_rows], marker='o', label='bowyer-watson')
    plt.title("algorithm runtime comparison")
    plt.xlabel("number of points in the diagram")
    plt.ylabel("running time in milliseconds")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig("comparison_graph.png")

    plt.show()

if __name__ == "__main__":
    main()