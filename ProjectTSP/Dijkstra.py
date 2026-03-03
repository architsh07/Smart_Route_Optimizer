from flask import Flask, render_template, request
import folium

app = Flask(__name__)


graph = {
    'A': [('B', 4), ('C', 2)],
    'B': [('C', 5), ('D', 10)],
    'C': [('E', 3)],
    'D': [],
    'E': [('D', 4)]
}

coords = {
    'A': (28.6139, 77.2090), 
    'B': (28.7041, 77.1025),
    'C': (28.5355, 77.3910),
    'D': (28.4595, 77.0266),
    'E': (28.6692, 77.4538)
}

def dijkstra(graph, start, end):
    distance = {node: float('inf') for node in graph}
    distance[start] = 0
    visited = set()
    previous = {}

    while len(visited) < len(graph):
        min_node = None
        for node in graph:
            if node not in visited:
                if min_node is None or distance[node] < distance[min_node]:
                    min_node = node

        if min_node is None:
            break

        for neighbor, weight in graph[min_node]:
            new_dist = distance[min_node] + weight
            if new_dist < distance[neighbor]:
                distance[neighbor] = new_dist
                previous[neighbor] = min_node

        visited.add(min_node)

    path = []
    current = end
    while current in previous:
        path.insert(0, current)
        current = previous[current]
    path.insert(0, start)

    return path, distance[end]

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/route', methods=['POST'])
def route():
    start = request.form['start'].strip().upper()
    end = request.form['end'].strip().upper()

    if start not in graph or end not in graph:
        return "<h3> Invalid locations! Please enter valid node names.</h3>"

    path, total_distance = dijkstra(graph, start, end)

    route_coords = [coords[node] for node in path]
    m = folium.Map(location=coords[start], zoom_start=10)

    
    folium.PolyLine(route_coords, color='green', weight=5, tooltip=f"Distance: {total_distance} km").add_to(m)

    for node in path:
        folium.Marker(coords[node], tooltip=f"{node}").add_to(m)

    m.save('templates/generated_map.html')

    return render_template('route_map.html', start=start, end=end, distance=total_distance, path=path)

@app.route('/map')
def map_view():
    return render_template('generated_map.html')

@app.route('/schedule')
def schedule():
    return render_template('schedule.html')

if __name__ == '__main__':
    app.run(debug=True)
