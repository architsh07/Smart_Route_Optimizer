import os
import math
import pandas as pd
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from ortools.constraint_solver import routing_enums_pb2
from ortools.constraint_solver import pywrapcp

app = Flask(__name__)
CORS(app)

UPLOAD_FOLDER = 'uploads'
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# --- Helper: Haversine Distance Matrix ---
def haversine_matrix(locations):
    R = 6371  # Earth radius in km
    n = len(locations)
    matrix = [[0] * n for _ in range(n)]

    for i in range(n):
        for j in range(n):
            if i == j: continue
            try:
                lat1 = math.radians(float(locations[i]['lat']))
                lon1 = math.radians(float(locations[i]['lng']))
                lat2 = math.radians(float(locations[j]['lat']))
                lon2 = math.radians(float(locations[j]['lng']))
                
                dlat = lat2 - lat1
                dlon = lon2 - lon1
                a = math.sin(dlat/2)**2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon/2)**2
                c = 2 * math.atan2(math.sqrt(a), math.sqrt(1-a))
                
                # OR-Tools works with integers, so we multiply by 1000 to keep precision (meters)
                matrix[i][j] = int(R * c * 1000) 
            except (ValueError, TypeError):
                matrix[i][j] = 9999999 # Penalize bad data
    return matrix

# --- Helper: Solve VRP Logic ---
def solve_vrp_logic(locations, num_vehicles, depot_idx=0):
    if not locations or len(locations) < 2:
        return None, "Not enough locations"

    dist_matrix = haversine_matrix(locations)
    
    manager = pywrapcp.RoutingIndexManager(len(locations), num_vehicles, depot_idx)
    routing = pywrapcp.RoutingModel(manager)

    def distance_callback(from_index, to_index):
        from_node = manager.IndexToNode(from_index)
        to_node = manager.IndexToNode(to_index)
        return dist_matrix[from_node][to_node]

    transit_callback_index = routing.RegisterTransitCallback(distance_callback)
    routing.SetArcCostEvaluatorOfAllVehicles(transit_callback_index)

    # Add Distance Dimension (Max 3000km -> 3,000,000 meters)
    routing.AddDimension(transit_callback_index, 0, 3000000, True, "Distance")
    distance_dimension = routing.GetDimensionOrDie("Distance")
    distance_dimension.SetGlobalSpanCostCoefficient(100)

    search_parameters = pywrapcp.DefaultRoutingSearchParameters()
    search_parameters.first_solution_strategy = (
        routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC)

    solution = routing.SolveWithParameters(search_parameters)

    if solution:
        routes_output = []
        total_distance_meters = 0
        
        for vehicle_id in range(num_vehicles):
            index = routing.Start(vehicle_id)
            path_coords = []
            route_names = []
            route_dist = 0
            
            while not routing.IsEnd(index):
                node_index = manager.IndexToNode(index)
                path_coords.append([locations[node_index]['lat'], locations[node_index]['lng']])
                route_names.append(locations[node_index]['name'])
                
                previous_index = index
                index = solution.Value(routing.NextVar(index))
                route_dist += routing.GetArcCostForVehicle(previous_index, index, vehicle_id)
            
            # Return to depot
            node_index = manager.IndexToNode(index)
            path_coords.append([locations[node_index]['lat'], locations[node_index]['lng']])
            route_names.append(locations[node_index]['name'])
            
            if len(path_coords) > 2: 
                total_distance_meters += route_dist
                # Format specifically for your Index.html
                routes_output.append({
                    "vehicle_id": vehicle_id + 1,
                    "route_coords": path_coords,
                    "route_names": route_names,
                    "stops": len(path_coords) - 2 # -1 for depot, -1 for end point
                })
        
        stats = {
            "total_distance_km": round(total_distance_meters / 1000, 2),
            "total_stops": sum(r['stops'] for r in routes_output)
        }
        
        return {"routes": routes_output, "stats": stats}, None
    
    return None, "No solution found"


# --- Routes ---

@app.route('/')
def index():
    # This serves the HTML file located in the /templates folder
    # Make sure your HTML file is named 'index.html' and is in a 'templates' folder
    # Change it to this
    return render_template('tsp frontend.html')

@app.route('/optimize', methods=['POST'])
def optimize():
    """
    Unified endpoint to handle File Upload + solving in one go.
    """
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400

    # 1. Save File
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], 'temp_data.csv')
    file.save(filepath)

    # 2. Get parameters
    try:
        num_vehicles = int(request.form.get('vehicles', 1))
    except ValueError:
        num_vehicles = 1

    # 3. Read CSV and Auto-Detect Columns
    try:
        df = pd.read_csv(filepath)
        
        # Heuristics to find Lat/Lng/Name columns
        lat_col = next((c for c in df.columns if 'lat' in c.lower() or 'y' == c.lower()), None)
        lng_col = next((c for c in df.columns if 'lng' in c.lower() or 'lon' in c.lower() or 'x' == c.lower()), None)
        
        # --- MODIFICATION ---
        # Added 'city' to the search heuristic to match locations.csv
        name_col = next((c for c in df.columns if 'name' in c.lower() or 'id' in c.lower() or 'city' in c.lower()), None)

        if not lat_col or not lng_col:
            return jsonify({'error': 'Could not auto-detect "Latitude" or "Longitude" columns in CSV.'}), 400

        locations = []
        for i, row in df.iterrows():
            if pd.notna(row[lat_col]) and pd.notna(row[lng_col]):
                locations.append({
                    'name': str(row[name_col]) if name_col and pd.notna(row[name_col]) else f"Stop {i+1}",
                    'lat': float(row[lat_col]),
                    'lng': float(row[lng_col])
                })

        # 4. Solve
        # We assume the first location (index 0) is the depot
        result, err = solve_vrp_logic(locations, num_vehicles, depot_idx=0)
        if err:
            return jsonify({'error': err}), 400
            
        return jsonify(result)

    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5000)