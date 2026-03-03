# app.py

# 1. Import Flask and necessary libraries
from flask import Flask, request, jsonify
from flask_cors import CORS # Needed for local testing
import pandas as pd
import math

# --- TSP Solver Functions ---

def haversine(a, b):
    """Calculates the great-circle distance (in km) between two points on the globe."""
    lat1, lon1 = a
    lat2, lon2 = b
    R = 6371  # Radius of Earth in kilometers
    φ1, φ2 = math.radians(lat1), math.radians(lat2)
    dφ = math.radians(lat2 - lat1)
    dλ = math.radians(lon2 - lon1)
    
    # Haversine formula
    x = math.sin(dφ/2)**2 + math.cos(φ1)*math.cos(φ2)*math.sin(dλ/2)**2
    return 2 * R * math.asin(math.sqrt(x))

def compute_distance_matrix(coords):
    """Generates an N x N matrix where dist[i][j] is the distance between coords[i] and coords[j]."""
    n = len(coords)
    dist = [[0.0]*n for _ in range(n)]
    for i in range(n):
        for j in range(i+1, n):
            d = haversine(coords[i], coords[j])
            dist[i][j] = d
            dist[j][i] = d
    return dist

def route_distance(route, dist_matrix):
    """Calculates the total distance of a route."""
    d = 0.0
    for i in range(len(route) - 1):
        d += dist_matrix[route[i]][route[i+1]]
    return d

def greedy_tsp(coords, dist_matrix):
    """
    Implements the Nearest Neighbor algorithm to find an initial route.
    Assumes starting at the first point (index 0).
    """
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
        if nxt is None: # Should not happen if n > 0
            break
        route.append(nxt)
        visited[nxt] = True
        total += bestd
        current = nxt
    
    # Close the loop
    total += dist_matrix[current][route[0]]
    route.append(route[0])
    return route, total

def two_opt_full(route, dist_matrix):
    """
    Applies the 2-Opt heuristic repeatedly until no further improvement can be made.
    """
    n = len(route)
    assert route[0] == route[-1]
    
    # Copy the route without the closing point for easier manipulation
    current_route = route[:-1] 
    current_dist = route_distance(route, dist_matrix)
    best_route = current_route[:]
    best_dist = current_dist
    
    improved = True
    
    while improved:
        improved = False
        
        # We only iterate over the unique indices (not the closing point)
        for i in range(len(best_route) - 1): 
            for k in range(i + 1, len(best_route)):
                
                # Create a new candidate route by reversing the segment between i and k
                new_route_segment = best_route[i+1:k+1]
                new_route_segment.reverse()
                
                new_route = best_route[:i+1] + new_route_segment + best_route[k+1:]
                
                # Re-add the starting point to close the loop for distance calculation
                test_route = new_route + [new_route[0]]
                new_dist = route_distance(test_route, dist_matrix)
                
                if new_dist < best_dist - 1e-12:
                    best_route = new_route
                    best_dist = new_dist
                    improved = True
                    # Restart search after finding improvement (steepest descent approach)
                    break 
            if improved:
                break
                
    # Re-close the loop for the final return
    final_route = best_route + [best_route[0]]
    return final_route, best_dist

# --- Flask App Setup ---

app = Flask(__name__)
CORS(app) # Enable Cross-Origin Resource Sharing for the frontend

@app.route('/', methods=['GET'])
def index():
    """Simple status check for the root path."""
    return jsonify({"status": "running", "message": "TSP Optimization Server is active. Use /optimize with a POST request."})

@app.route('/optimize', methods=['POST'])
def optimize_route():
    """Step 1: Handles file upload and returns all parsed cities for selection."""
    if 'file' not in request.files:
        return jsonify({"error": "No file part in the request"}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "No selected file"}), 400
    
    try:
        # Use Pandas to read the uploaded CSV data
        data = pd.read_csv(file.stream)
        
        # Define required columns (case-sensitive access after renaming)
        required_cols_exact = ['city', 'latitude', 'longitude']
        
        # Create a mapping of found lowercase column names to their original names
        col_map = {col.lower(): col for col in data.columns}
        
        # Identify missing columns
        missing_cols = [col for col in required_cols_exact if col not in col_map]
        
        if missing_cols:
            error_message = (
                f"CSV is missing required columns: {', '.join(missing_cols)}. "
                f"Present columns (case-insensitive): {list(col_map.keys())}"
            )
            print(f"Server-side validation error: {error_message}")
            return jsonify({"error": error_message}), 400

        # Rename columns to the required lowercase format for consistent access
        data.columns = [col.lower() for col in data.columns]

        if data.empty:
            return jsonify({"error": "The uploaded CSV file is empty."}), 400


        # Prepare the list of all cities to send to the frontend for selection
        cities = []
        for index, row in data.iterrows():
            cities.append({
                "index": index, # Original index in the DataFrame
                "city": str(row["city"]), # Ensure city name is a string
                "latitude": float(row["latitude"]),
                "longitude": float(row["longitude"])
            })

        return jsonify({
            "status": "data_parsed",
            "cities": cities
        }), 200

    except Exception as e:
        # This catches general parsing errors (like bad file format or non-numeric data)
        print(f"Server-side file parsing error (uncaught): {e}") 
        return jsonify({"error": f"An unexpected error occurred during file processing. Details: {str(e)}"}), 500

@app.route('/calculate', methods=['POST'])
def calculate_route():
    """Step 2: Receives selected cities/coordinates and runs the TSP calculation."""
    try:
        # Expecting JSON payload with a list of selected cities
        data = request.get_json()
        selected_cities = data.get('selected_cities', [])

        if not selected_cities:
            return jsonify({"error": "No cities were selected for calculation."}), 400

        # Extract coordinates and names from the selected list
        coords = []
        names = []
        for city in selected_cities:
            # Coordinates must match the TSP functions' expectation: [lat, lon]
            coords.append((city["latitude"], city["longitude"]))
            names.append(city["city"])

        # 1. Run the Optimization Logic
        dist_mat = compute_distance_matrix(coords)
        
        # 2. Get the initial (Greedy) route
        greedy_route_indices, greedy_dist = greedy_tsp(coords, dist_mat)
        
        # 3. Optimize using 2-Opt
        opt_route_indices, opt_dist = two_opt_full(greedy_route_indices, dist_mat)

        # Convert index route back to coordinates for the map
        optimized_coords = [coords[i] for i in opt_route_indices]

        # 4. Return the result as JSON
        return jsonify({
            "status": "success",
            "optimized_route_coords": optimized_coords,
            "optimized_distance_km": round(opt_dist, 4),
            "initial_distance_km": round(greedy_dist, 4), # Return both distances
            "route_names": [names[i] for i in opt_route_indices]
        }), 200

    except Exception as e:
        print(f"Server-side calculation error: {e}") 
        return jsonify({"error": f"An error occurred during calculation: {str(e)}"}), 500

# Run the server
if __name__ == '__main__':
    # You can specify a port like 5000
    # IMPORTANT: Ensure this port matches the fetch URL in your JavaScript
    app.run(debug=True, port=5000)