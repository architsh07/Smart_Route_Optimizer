# app.py
import io
import math
import time
import heapq
from collections import defaultdict
from flask import Flask, request, jsonify, send_from_directory, render_template_string
import pandas as pd
import numpy as np

# optional: clustering
from sklearn.cluster import KMeans

app = Flask(__name__, static_folder='.', template_folder='.')

###############
# Utilities
###############
def haversine_coord(a, b):
    """Return distance in km between two (lat, lon) tuples."""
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
            d = haversine_coord(coords[i], coords[j])
            dist[i][j] = d
            dist[j][i] = d
    return dist

def route_distance(route, dist_matrix):
    d = 0.0
    for i in range(len(route)-1):
        d += dist_matrix[route[i]][route[i+1]]
    return d

###############
# Greedy + 2-opt
###############
def greedy_tsp(dist_matrix, start=0):
    n = len(dist_matrix)
    visited = [False]*n
    route = [start]
    visited[start] = True
    current = start
    total = 0.0
    for _ in range(n-1):
        nxt = None
        best = float('inf')
        for j in range(n):
            if not visited[j] and dist_matrix[current][j] < best:
                best = dist_matrix[current][j]
                nxt = j
        route.append(nxt)
        visited[nxt] = True
        total += best
        current = nxt
    route.append(start)
    total += dist_matrix[current][start]
    return route, total

def two_opt(route, dist_matrix):
    n = len(route)
    assert route[0] == route[-1]
    best = route[:]
    best_dist = route_distance(best, dist_matrix)
    improved = True
    while improved:
        improved = False
        # skip index 0 and last because they are the same (fixed start)
        for i in range(1, n - 2):
            for j in range(i+1, n - 1):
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

###############
# Branch & Bound (admissible bound: MST + connect)
###############
def mst_cost_on_set(node_set, dist_matrix):
    nodes = list(node_set)
    m = len(nodes)
    if m <= 1:
        return 0.0
    in_mst = {nodes[0]}
    remaining = set(nodes[1:])
    total = 0.0
    while remaining:
        best_cost = float('inf')
        best_v = None
        for u in in_mst:
            for v in list(remaining):
                c = dist_matrix[u][v]
                if c < best_cost:
                    best_cost = c
                    best_v = v
        total += best_cost
        in_mst.add(best_v)
        remaining.remove(best_v)
    return total

class BBNode:
    __slots__ = ("bound","cost","path","last")
    def __init__(self, bound, cost, path, last):
        self.bound = bound
        self.cost = cost
        self.path = path
        self.last = last
    def __lt__(self, other):
        return self.bound < other.bound

def branch_and_bound_tsp(dist_matrix, start=0, time_limit=None):
    n = len(dist_matrix)
    all_nodes = set(range(n))
    if n == 0:
        return [], 0.0, {}
    if n == 1:
        return [0,0], 0.0, {}
    def compute_bound(current_cost, last, unvisited_set):
        if not unvisited_set:
            return current_cost + dist_matrix[last][start]
        S = set(unvisited_set) | {start}
        mst = mst_cost_on_set(S, dist_matrix)
        min_connect = min(dist_matrix[last][s] for s in S)
        return current_cost + mst + min_connect
    unvisited = all_nodes - {start}
    initial_bound = compute_bound(0.0, start, unvisited)
    root = BBNode(bound=initial_bound, cost=0.0, path=[start], last=start)
    heap = [root]
    best_cost = float('inf')
    best_path = None
    start_time = time.time()
    nodes_popped = nodes_expanded = 0
    while heap:
        if time_limit and (time.time() - start_time) > time_limit:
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
            new_visited = set(node.path) | {nxt}
            new_unvisited = all_nodes - new_visited
            new_bound = compute_bound(new_cost, nxt, new_unvisited)
            if new_bound >= best_cost - 1e-12:
                continue
            heapq.heappush(heap, BBNode(bound=new_bound, cost=new_cost, path=node.path+[nxt], last=nxt))
    elapsed = time.time() - start_time
    stats = {"nodes_popped": nodes_popped, "nodes_expanded": nodes_expanded, "elapsed_seconds": elapsed, "best_cost_found": None if best_path is None else best_cost}
    return best_path, best_cost, stats

###############
# Held-Karp DP (exact) - works for n <= ~20
###############
def held_karp_tsp(dist_matrix):
    n = len(dist_matrix)
    if n == 0:
        return [], 0.0, {}
    # DP: dp[mask][j] = min cost to reach set mask and end at j
    # mask includes start (index 0) conventionally, but we will keep start fixed to 0
    # Use bitmask where bit i corresponds to node i.
    ALL = 1 << n
    INF = float('inf')
    dp = [ [INF]*n for _ in range(ALL) ]
    parent = [ [-1]*n for _ in range(ALL) ]
    dp[1<<0][0] = 0.0
    for mask in range(ALL):
        for u in range(n):
            if dp[mask][u] >= INF:
                continue
            for v in range(n):
                if (mask >> v) & 1:
                    continue
                nxt_mask = mask | (1<<v)
                new_cost = dp[mask][u] + dist_matrix[u][v]
                if new_cost < dp[nxt_mask][v]:
                    dp[nxt_mask][v] = new_cost
                    parent[nxt_mask][v] = u
    # close tour
    best_cost = INF
    best_end = -1
    final_mask = ALL - 1
    for j in range(n):
        if dp[final_mask][j] + dist_matrix[j][0] < best_cost:
            best_cost = dp[final_mask][j] + dist_matrix[j][0]
            best_end = j
    if best_end == -1:
        return None, None, {}
    # reconstruct path
    path = []
    mask = final_mask
    cur = best_end
    while cur != -1:
        path.append(cur)
        prev = parent[mask][cur]
        mask = mask & ~(1<<cur)
        cur = prev
    path = list(reversed(path))
    path.append(0)
    stats = {"time_complexity_note":"Held-Karp is O(n^2 * 2^n) - only practical for n up to ~20"}
    return path, best_cost, stats

###############
# VRP via clustering (k-means) + TSP per cluster
###############
def solve_vrp_kmeans(coords, names, n_vehicles=1, algo_for_each='greedy'):
    """
    coords: list of (lat,lon)
    names: list of names
    n_vehicles: number of clusters
    algo_for_each: 'greedy' or 'branch' or 'heldkarp'
    returns list of dicts: {vehicle_id, indices, route_indices, route_coords, distance, names}
    """
    n = len(coords)
    if n_vehicles <= 1 or n_vehicles >= n:
        # trivial: do single TSP
        dist_mat = compute_distance_matrix(coords)
        if algo_for_each == 'greedy':
            route, dist = greedy_tsp(dist_mat, start=0)
        elif algo_for_each == 'branch':
            route, dist, _ = branch_and_bound_tsp(dist_mat, start=0, time_limit=30)
        else:
            route, dist, _ = held_karp_tsp(dist_mat)
        return [{"vehicle_id":0, "indices": list(range(n)), "route_indices": route, "route_coords":[coords[i] for i in route], "distance": dist, "names": [names[i] for i in route]}]

    # cluster by coordinates in lat/lon space (works ok for local-scale)
    X = np.array(coords)
    kmeans = KMeans(n_clusters=n_vehicles, random_state=0).fit(X)
    labels = kmeans.labels_
    results = []
    for v in range(n_vehicles):
        cluster_indices = [i for i,lab in enumerate(labels) if lab==v]
        if not cluster_indices:
            continue
        subcoords = [coords[i] for i in cluster_indices]
        subnames = [names[i] for i in cluster_indices]
        # compute TSP per cluster (reindex internally)
        dist_sub = compute_distance_matrix(subcoords)
        if algo_for_each == 'greedy':
            route_sub, dist_sub_val = greedy_tsp(dist_sub, start=0)
            # map route_sub indices back to original indices
            route_global = [ cluster_indices[i] for i in route_sub ]
        elif algo_for_each == 'branch':
            route_sub, dist_sub_val, _stats = branch_and_bound_tsp(dist_sub, start=0, time_limit=15)
            route_global = [ cluster_indices[i] for i in route_sub ]
        else:
            route_sub, dist_sub_val, _stats = held_karp_tsp(dist_sub)
            route_global = [ cluster_indices[i] for i in route_sub ]
        results.append({
            "vehicle_id": v,
            "indices": cluster_indices,
            "route_indices": route_global,
            "route_coords": [coords[i] for i in route_global],
            "distance": dist_sub_val,
            "names": [names[i] for i in route_global]
        })
    return results

###############
# API / routes
###############
def parse_csv_file(file_storage):
    # expect CSV with columns: city OR name, latitude OR lat, longitude OR lon
    df = pd.read_csv(file_storage)
    # rename possible variants
    cols = {c.lower():c for c in df.columns}
    lat_col = None
    lon_col = None
    name_col = None
    for k,v in cols.items():
        if k in ('latitude','lat','lat_deg','y'):
            lat_col = v
        if k in ('longitude','lon','lng','long','x'):
            lon_col = v
        if k in ('city','name','address','location'):
            name_col = v
    if lat_col is None or lon_col is None:
        # try positional columns
        potential = list(df.columns)
        if len(potential) >= 3:
            name_col = name_col or potential[0]
            lat_col = lat_col or potential[1]
            lon_col = lon_col or potential[2]
        else:
            raise ValueError("CSV must contain latitude/longitude columns")
    if name_col is None:
        name_col = df.columns[0]
    subset = df[[name_col, lat_col, lon_col]].dropna().reset_index(drop=True)
    names = subset.iloc[:,0].astype(str).tolist()
    coords = list(zip(subset.iloc[:,1].astype(float).tolist(), subset.iloc[:,2].astype(float).tolist()))
    return names, coords

@app.route('/')
def index():
    # serve the HTML file (your existing frontend) if it's named index.html in the same folder
    try:
        return send_from_directory('.', 'index.html')
    except Exception:
        # fallback: simple message
        return "Place your frontend index.html in the same folder and open / in browser."

@app.route('/optimize', methods=['POST'])
def optimize_route():
    """
    Accepts multipart/form-data with:
      - file: CSV
      - algorithm: greedy_tsp | branch_and_bound_tsp | dynamic_programming_tsp | vrp_clustering
      - vehicles: integer (optional)
      - time_limit: float seconds (optional, used for branch and bound)
    Returns JSON with route(s) and stats.
    """
    start_time = time.time()
    if 'file' not in request.files:
        return jsonify({"error":"No file uploaded (field 'file')."}), 400
    f = request.files['file']
    if f.filename == '':
        return jsonify({"error":"Empty filename."}), 400
    try:
        names, coords = parse_csv_file(f)
    except Exception as e:
        return jsonify({"error":"CSV parse error: " + str(e)}), 400

    # parse form fields
    alg = request.form.get('algorithm', 'greedy_tsp')
    vehicles = int(request.form.get('vehicles') or 1)
    time_limit = request.form.get('time_limit')
    time_limit = float(time_limit) if time_limit else None

    n = len(coords)
    if n == 0:
        return jsonify({"error":"No valid rows in CSV."}), 400

    # build dist matrix
    dist_mat = compute_distance_matrix(coords)

    response = {"meta":{"n": n, "algorithm": alg, "vehicles": vehicles}}

    # choose algorithm
    if alg == 'greedy_tsp' or alg == 'greedy_tsp_2opt':
        route, dist = greedy_tsp(dist_mat, start=0)
        if alg == 'greedy_tsp_2opt':
            route, dist = two_opt(route, dist_mat)
        else:
            # apply 2-opt by default to improve
            route, dist = two_opt(route, dist_mat)
        route_coords = [ coords[i] for i in route ]
        stats = {"distance_km": round(dist,3), "stops": len(route)-1, "time_hours": dist/40.0, "fuel_l": round(dist*0.08,2)}
        response["routes"] = [{
            "route_indices": route,
            "route_coords": route_coords,
            "route_names": [names[i] for i in route],
            "distance_km": stats["distance_km"],
            "stops": stats["stops"],
        }]
        response["stats"] = stats

    elif alg == 'branch_and_bound_tsp':
        # warn large n
        if n > 16:
            # still allow but with time limit if not provided
            if time_limit is None:
                time_limit = 30.0
        route, dist, stats_bb = branch_and_bound_tsp(dist_mat, start=0, time_limit=time_limit)
        if route is None:
            return jsonify({"error":"No complete tour found within time limit", "partial_stats": stats_bb}), 500
        route_coords = [ coords[i] for i in route ]
        stats = {"distance_km": round(dist,3), "stops": len(route)-1, "elapsed_seconds": stats_bb.get("elapsed_seconds")}
        response["routes"] = [{
            "route_indices": route,
            "route_coords": route_coords,
            "route_names": [names[i] for i in route],
            "distance_km": stats["distance_km"],
            "stops": stats["stops"],
        }]
        response["stats"] = stats
        response["internal"] = stats_bb

    elif alg == 'dynamic_programming_tsp' or alg == 'held_karp_tsp':
        if n > 20:
            return jsonify({"error":"Held-Karp DP is exponential and recommended only for n <= ~20. n="+str(n)}), 400
        route, dist, stats_hk = held_karp_tsp(dist_mat)
        if route is None:
            return jsonify({"error":"Held-Karp failed to produce path"}), 500
        route_coords = [ coords[i] for i in route ]
        stats = {"distance_km": round(dist,3), "stops": len(route)-1}
        response["routes"] = [{
            "route_indices": route,
            "route_coords": route_coords,
            "route_names": [names[i] for i in route],
            "distance_km": stats["distance_km"],
            "stops": stats["stops"],
        }]
        response["stats"] = stats
        response["internal"] = stats_hk

    elif alg == 'vrp_clustering':
        results = solve_vrp_kmeans(coords, names, n_vehicles=vehicles, algo_for_each='greedy')
        # aggregate
        routes_out = []
        total_dist = 0.0
        for r in results:
            routes_out.append({
                "vehicle_id": r["vehicle_id"],
                "route_indices": r["route_indices"],
                "route_coords": r["route_coords"],
                "route_names": r["names"],
                "distance_km": round(r["distance"],3),
                "stops": len(r["route_indices"]) - 1 if r["route_indices"] else 0
            })
            total_dist += r["distance"] or 0.0
        response["routes"] = routes_out
        response["stats"] = {"total_distance_km": round(total_dist,3), "n_vehicles": len(routes_out)}
    else:
        return jsonify({"error":"Unknown algorithm requested: "+alg}), 400

    response["meta"]["elapsed_seconds"] = round(time.time()-start_time,3)
    return jsonify(response)

if __name__ == '__main__':
    # debug server - in production run via gunicorn / waitress / uwsgi
    app.run(host='0.0.0.0', port=5000, debug=True)
