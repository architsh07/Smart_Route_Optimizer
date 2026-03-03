# tsp_branch_and_bound.py
import math
import heapq
import pandas as pd
import time

def haversine(a, b):
    lat1, lon1 = a
    lat2, lon2 = b
    R = 6371.0
    φ1, φ2 = math.radians(lat1), math.radians(lat2)
    dφ = math.radians(lat2 - lat1)
    dλ = math.radians(lon2 - lon1)
    x = math.sin(dφ/2)**2 + math.cos(φ1)*math.cos(φ2)*math.sin(dλ/2)**2
    return 2.0 * R * math.asin(math.sqrt(x))

def compute_distance_matrix(coords):
    n = len(coords)
    dist = [[0.0]*n for _ in range(n)]
    for i in range(n):
        for j in range(i+1, n):
            d = haversine(coords[i], coords[j])
            dist[i][j] = d
            dist[j][i] = d
    return dist

def mst_cost_on_set(node_set, dist_matrix):
    """
    Compute MST cost for the set of indices in node_set using Prim's algorithm.
    node_set: iterable of indices
    dist_matrix: full distance matrix
    Returns 0.0 if node_set has <=1 nodes.
    """
    nodes = list(node_set)
    m = len(nodes)
    if m <= 1:
        return 0.0

    in_mst = {nodes[0]}
    remaining = set(nodes[1:])
    total = 0.0
    
    while remaining:
        best = None
        best_cost = float("inf")
        for u in in_mst:
            for v in list(remaining):
                c = dist_matrix[u][v]
                if c < best_cost:
                    best_cost = c
                    best = v
        total += best_cost
        in_mst.add(best)
        remaining.remove(best)
    return total

class BBNode:
    __slots__ = ("bound", "cost", "path", "last")
    def __init__(self, bound, cost, path, last):
        self.bound = bound
        self.cost = cost
        self.path = path  
        self.last = last  

    def __lt__(self, other):
               return self.bound < other.bound

def branch_and_bound_tsp(dist_matrix, start=0, time_limit=None):
    """
    dist_matrix: n x n symmetric matrix of distances
    start: index of starting city (default 0)
    time_limit: seconds (optional), stop and return best found within time_limit
    Returns (best_path, best_cost, stats)
    """
    n = len(dist_matrix)
    all_nodes = set(range(n))
    if n == 0:
        return [], 0.0, {}
    if n == 1:
        return [0,0], 0.0, {}

 
    unvisited = set(range(n)) - {start}
   
    def compute_bound(current_cost, last, unvisited_set):
        if not unvisited_set:
         
            return current_cost + dist_matrix[last][start]
        
        S = set(unvisited_set) | {start}
        mst = mst_cost_on_set(S, dist_matrix)
        
        min_connect = min(dist_matrix[last][s] for s in S)
        return current_cost + mst + min_connect

        initial_bound = compute_bound(0.0, start, unvisited)
    root = BBNode(bound=initial_bound, cost=0.0, path=[start], last=start)
    heap = [root]

    best_cost = float("inf")
    best_path = None

    start_time = time.time()
    nodes_popped = 0
    nodes_expanded = 0

    while heap:
        if time_limit is not None and (time.time() - start_time) > time_limit:
            break 

        node = heapq.heappop(heap)
        nodes_popped += 1

        
        if node.bound >= best_cost - 1e-12:
            continue

        last = node.last
        visited_set = set(node.path)
        unvisited_set = all_nodes - visited_set

        
        if not unvisited_set:
            total_cost = node.cost + dist_matrix[last][start]
            if total_cost < best_cost - 1e-12:
                best_cost = total_cost
                best_path = node.path + [start]
            continue

        
        nodes_expanded += 1
        for nxt in unvisited_set:
            new_cost = node.cost + dist_matrix[last][nxt]
           
            if new_cost >= best_cost - 1e-12:
                continue
            new_visited = set(node.path)
            new_visited.add(nxt)
            new_unvisited = all_nodes - new_visited

            new_bound = compute_bound(new_cost, nxt, new_unvisited)
            if new_bound >= best_cost - 1e-12:
                continue
            new_node = BBNode(bound=new_bound, cost=new_cost, path=node.path + [nxt], last=nxt)
            heapq.heappush(heap, new_node)

    elapsed = time.time() - start_time
    stats = {
        "nodes_popped": nodes_popped,
        "nodes_expanded": nodes_expanded,
        "elapsed_seconds": elapsed,
        "best_cost_found": best_cost if best_path is not None else None,
    }
    return best_path, best_cost, stats

# ---------- main UI ----------
def main():
    # Update path if needed
    csv_path = r"/mnt/data/locations.csv"  # change this if your CSV is elsewhere
    df = pd.read_csv(csv_path)

    print("Cities available:")
    for i, c in enumerate(df["city"]):
        print(f"{i}: {c}")

    inp = input("Enter place indices separated by commas (e.g. 0,1,3,4): ").strip()
    sel = [int(x.strip()) for x in inp.split(",") if x.strip().isdigit()]
    sel = [x for x in sel if 0 <= x < len(df)]
    if not sel:
        print("No valid selection. Exiting.")
        return

    subset = df.iloc[sel].reset_index(drop=True)
    coords = list(zip(subset["latitude"], subset["longitude"]))
    names = list(subset["city"])

    print("You selected:", ", ".join(names))
    n = len(coords)
    print(f"Number of nodes: {n}")

    dist_mat = compute_distance_matrix(coords)

    # If n large, warn user
    if n > 16:
        print("WARNING: exact Branch-and-Bound is exponential. For n > ~16 it may take very long or run out of memory.")
        resp = input("Proceed anyway? (y/N): ").strip().lower()
        if resp != "y":
            print("Cancelled.")
            return

    time_limit = None
    # optional: ask for time limit
    tl = input("Optional time limit in seconds (enter to skip): ").strip()
    if tl:
        try:
            time_limit = float(tl)
        except:
            time_limit = None

    print("Running Branch-and-Bound...")
    best_path, best_cost, stats = branch_and_bound_tsp(dist_mat, start=0, time_limit=time_limit)

    if best_path is None:
        print("No complete tour found within constraints. Best found info:", stats)
        return

    readable = [names[i] for i in best_path]
    print("Optimal route:", readable)
    print("Optimal distance (km):", round(best_cost, 6))
    print("Stats:", stats)

if __name__ == "__main__":
    main()
