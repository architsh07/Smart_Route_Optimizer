import math
import matplotlib.pyplot as plt
import pandas as pd

def haversine(a, b):
    lat1, lon1 = a
    lat2, lon2 = b
    R = 6371
    φ1, φ2 = math.radians(lat1), math.radians(lat2)
    dφ = math.radians(lat2 - lat1)
    dλ = math.radians(lon2 - lon1)
    x = math.sin(dφ/2)**2 + math.cos(φ1)*math.cos(φ2)*math.sin(dλ/2)**2
    return 2 * R * math.asin(math.sqrt(x))

def compute_distance_matrix(coords):
    n = len(coords)
    dist = [[0.0]*n for _ in range(n)]
    for i in range(n):
        for j in range(i+1, n):
            d = haversine(coords[i], coords[j])
            dist[i][j] = d
            dist[j][i] = d
    return dist

def greedy_tsp(coords, dist_matrix):
    n = len(coords)
    if n == 0:
        return [], 0.0
    visited = [False]*n
    route = [0]
    visited[0] = True
    total = 0.0
    current = 0
    for _ in range(n-1):
        nxt = None
        bestd = float("inf")
        for j in range(n):
            if not visited[j] and dist_matrix[current][j] < bestd:
                bestd = dist_matrix[current][j]
                nxt = j
        route.append(nxt)
        visited[nxt] = True
        total += bestd
        current = nxt
    
    total += dist_matrix[current][route[0]]
    route.append(route[0])
    return route, total

def two_opt_full(route, dist_matrix):
    
    n = len(route)
    assert route[0] == route[-1]
    best = route[:]
    best_dist = route_distance(best, dist_matrix)
    improved = True

    while improved:
        improved = False
        
        for i in range(1, n - 2):  
            for j in range(i + 1, n - 1):  
                
                if j == i + 1:
                    continue
                new_route = best[:i] + best[i:j+1][::-1] + best[j+1:]
                new_dist = route_distance(new_route, dist_matrix)
                if new_dist < best_dist - 1e-12:  
                    best = new_route
                    best_dist = new_dist
                    improved = True
                    
                    break
            if improved:
                break
    return best, best_dist

def route_distance(route, dist_matrix):
    d = 0.0
    for i in range(len(route) - 1):
        d += dist_matrix[route[i]][route[i+1]]
    return d

def plot_route(coords, route, names):
    xs = [coords[i][1] for i in route]
    ys = [coords[i][0] for i in route]
    plt.figure(figsize=(10,10))
    plt.plot(xs, ys, "-o")
    for i in route:
        plt.text(coords[i][1], coords[i][0], names[i])
    plt.xlabel("Longitude")
    plt.ylabel("Latitude")
    plt.title("TSP Route")
    plt.grid(True)
    plt.show()

def main():
    
    data = pd.read_csv(r"C:\Users\Lenovo\Desktop\pbl\locations.csv")

    print("Cities available:")
    for i, c in enumerate(data["city"]):
        print(f"{i}: {c}")

    inp = input("Enter place names separated by commas ")
    sel = [int(x.strip()) for x in inp.split(",") if x.strip().isdigit()]
    sel = [x for x in sel if 0 <= x < len(data)]
    if not sel:
        print("No valid selection. Exiting.")
        return

    subset = data.iloc[sel].reset_index(drop=True)
    coords = list(zip(subset["latitude"], subset["longitude"]))
    names = list(subset["city"])

    print("You selected:", ", ".join(names))

    dist_mat = compute_distance_matrix(coords)
    greedy_route, greedy_dist = greedy_tsp(coords, dist_mat)
    print("Greedy route:", [names[i] for i in greedy_route])
    print("Greedy distance:", round(greedy_dist, 6))

    opt_route, opt_dist = two_opt_full(greedy_route, dist_mat)
    print("Optimized route (2‑Opt):", [names[i] for i in opt_route])
    print("Optimized distance:", round(opt_dist, 6))

    plot_route(coords, opt_route, names)

if __name__ == "__main__":
    main()
