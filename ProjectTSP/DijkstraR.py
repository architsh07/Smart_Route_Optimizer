nodes = input("Enter nodes separated by space: ").split()

graph = {}
for node in nodes:
    graph[node] = []

edges = int(input("Enter number of edges: "))

for i in range(edges):
    src , dst , wt = input("Enter edge (source dest weight): ").split()
    wt = int(wt)
    graph[src].append((dst, wt))


for node, neighbours in graph.items():
    print(node, "->", neighbours)

distance = {}
for node in graph:
    distance[node] = float('inf')
distance['A'] = 0

visited = set()
route = {}
for node in graph:
    route[node]=None


while len(visited) < len(graph):
    min_node = None
    for node in graph:
        if node not in visited:
            if min_node is None or distance[node] < distance[min_node]:
                min_node = node


    for neighbour, weight in graph[min_node]:
        new_distance = distance[min_node] + weight
        if new_distance < distance[neighbour]:
            distance[neighbour] = new_distance
            route[neighbour]= min_node

    visited.add(min_node)

    print("Visited:", visited)
    print("Current distances:", distance)
    print("Route:", route)
    print("---------------")


print("Shortest distances from source A:")
for node in distance:
    print(f"{node} : {distance[node]}")




