# Sebastian Sotomayor 
# COT 5405
# Programming Project
# Bowyer-Watson Algorithm / Voronoi diagram implementation
# Expected running time: O(n^2).

# Run python bowyer-watson.py, then pick n and the number of sets

# Sources: 
# Structure based on: https://every-algorithm.github.io/2024/02/12/bowyerwatson_algorithm.html

import random
import time

# Super triangle corners are treated as infinitely far away, in these
# directions (up, lower-left, lower-right).
FAR_CORNER_DIRECTIONS = [(0.0, 1.0), (-0.866, -0.5), (0.866, -0.5)]

# 2D Cross-Product
def cross(ax, ay, bx, by):
    return (ax * by) - (ay * bx)

# Return True if the point is on the same side of the line as the far direction.
def same_side(line_x, line_y, dir_x, dir_y, point_x, point_y, far_x, far_y):
    side_of_point = cross(dir_x, dir_y, point_x - line_x, point_y - line_y)
    side_of_far = cross(dir_x, dir_y, far_x, far_y)

    if (side_of_point != 0) and ((side_of_point > 0) == (side_of_far > 0)):
        return True
    else: 
        return False 

# Compute circumcenter of triangle abc
def circumcenter(a, b, c):
    d = 2 * (a[0]*(b[1]-c[1]) + b[0]*(c[1]-a[1]) + c[0]*(a[1]-b[1]))
    if d == 0:
        return None
    center_x = ((a[0]**2 + a[1]**2)*(b[1]-c[1]) + (b[0]**2 + b[1]**2)*(c[1]-a[1]) + (c[0]**2 + c[1]**2)*(a[1]-b[1])) / d
    center_y = ((a[0]**2 + a[1]**2)*(c[0]-b[0]) + (b[0]**2 + b[1]**2)*(a[0]-c[0]) + (c[0]**2 + c[1]**2)*(b[0]-a[0])) / d
    return (center_x, center_y)

# Squared distance from center to point.
def circumradius_sq(center, point):
    return (center[0]-point[0])**2 + (center[1]-point[1])**2


# Circumcenter and squared radius of a triangle, computed once and cached.
# Removed triangles stay in the cache; that only costs a little memory.
def get_circle(triangle, all_points, circles):
    if triangle not in circles:
        a, b, c = (all_points[corner] for corner in triangle)
        center = circumcenter(a, b, c)
        radius_sq = circumradius_sq(center, a) if center is not None else 0.0
        circles[triangle] = (center, radius_sq)
    return circles[triangle]


# Triangles with a far corner have a circle so large that, near our points,
# it is effectively a half-plane.
def point_in_far_circumcircle(triangle, point, all_points, n):
    real_corners = [corner for corner in triangle if corner < n]
    far_corners = [corner - n for corner in triangle if corner >= n]
    point_x, point_y = point

    if len(far_corners) == 1:
        # Line through the two real corners
        (ax, ay), (bx, by) = all_points[real_corners[0]], all_points[real_corners[1]]
        far_x, far_y = FAR_CORNER_DIRECTIONS[far_corners[0]]
        return same_side(ax, ay, bx - ax, by - ay, point_x, point_y, far_x, far_y)

    if len(far_corners) == 2:
        # Line through the real corner, parallel to the two far corners
        ax, ay = all_points[real_corners[0]]
        far1_x, far1_y = FAR_CORNER_DIRECTIONS[far_corners[0]]
        far2_x, far2_y = FAR_CORNER_DIRECTIONS[far_corners[1]]
        return same_side(ax, ay, far2_x - far1_x, far2_y - far1_y, point_x, point_y, far1_x, far1_y)

    # The super triangle contains everything
    return True


# Return True if the point is inside the circumcircle of the triangle.
def point_in_circumcircle(triangle, point, all_points, n, circles):
    if any(corner >= n for corner in triangle):
        return point_in_far_circumcircle(triangle, point, all_points, n)
    center, radius_sq = get_circle(triangle, all_points, circles)
    if center is None:
        return False
    return circumradius_sq(center, point) < radius_sq

# Return edges of triangle as tuples of point indices.
def triangle_edges(triangle):
    i, j, k = triangle
    return [(i, j), (j, k), (k, i)]

# Compute Delaunay triangulation for a set of 2D points.
def bowyer_watson(points):
    n = len(points)

    # Super triangle corners get indices n to n+2; their (0, 0) coordinates are unused placeholders.
    all_points = points + [(0.0, 0.0)] * 3
    super_indices = (n, n + 1, n + 2)

    # Triangulation starts with super triangle
    triangulation = [super_indices]
    circles = {}  # cache: triangle -> (circumcenter, radius squared)

    for point_index, point in enumerate(points):
        bad_triangles = []
        for triangle in triangulation:
            if point_in_circumcircle(triangle, point, all_points, n, circles):
                bad_triangles.append(triangle)

        # Find polygonal hole boundary
        edge_buffer = []
        for triangle in bad_triangles:
            for edge in triangle_edges(triangle):
                edge_buffer.append(edge)

        # Remove duplicate edges 
        unique_edges = set()
        for edge in edge_buffer:
            if (edge[1], edge[0]) in unique_edges:
                unique_edges.remove((edge[1], edge[0]))
            else:
                unique_edges.add(edge)

        # Remove bad triangles
        bad_set = set(bad_triangles)
        triangulation = [triangle for triangle in triangulation if triangle not in bad_set]

        # Re-triangulate hole with new point
        for edge in unique_edges:
            triangulation.append((edge[0], edge[1], point_index))

    # Remove triangles that use super triangle vertices
    final_triangles = []
    for triangle in triangulation:
        if any(corner in super_indices for corner in triangle):
            continue
        final_triangles.append(triangle)

    return all_points, final_triangles


class VoronoiResult:
    def __init__(self, points, vertices, edges, triangles):
        self.sites = points
        self.vertices = vertices    # (x, y) Voronoi corners
        self.edges = edges          # (point i, point j, vertex index, vertex index or None)
        self.triangles = triangles  # Delaunay triangles as (i, j, k) point indices


def bowyer_watson_voronoi(points):
    # Turn the Delaunay triangles into a Voronoi diagram
    points = [(float(x), float(y)) for x, y in points]
    all_points, triangles = bowyer_watson(points)

    # Each circumcenter is a Voronoi vertex
    vertices = [circumcenter(*(all_points[corner] for corner in triangle)) for triangle in triangles]

    # Record which triangles share each side
    triangles_using_side = {}
    for triangle_number, triangle in enumerate(triangles):
        for a, b in triangle_edges(triangle):
            key = (min(a, b), max(a, b))
            triangles_using_side.setdefault(key, []).append(triangle_number)

    edges = []
    for (a, b), users in triangles_using_side.items():
        if len(users) == 2:
            edges.append((a, b, users[0], users[1]))
        else:
            edges.append((a, b, users[0], None))  # Only one triangle, so the edge runs off to infinity
    return VoronoiResult(points, vertices, edges, triangles)


# Random points in a 1000 x 1000 square, seeded so fortune.py gets the same ones
def random_points(n, trial):
    generator = random.Random(n * 1000 + trial)
    return [(generator.random() * 1000.0, generator.random() * 1000.0) for _ in range(n)]


def run_experiment(start=1000, step=1000, number_of_sets=10, trials=5):
    # Time the algorithm on several sizes of n and print the results
    print("Bowyer-Watson Now Executing... (running times in milliseconds)\n")
    averages = []
    diagram_sizes = []

    for set_number in range(1, number_of_sets + 1):
        n = start + (set_number - 1) * step
        times = []
        for trial in range(1, trials + 1):
            points = random_points(n, trial)  # Not timed
            start_time = time.perf_counter()
            result = bowyer_watson_voronoi(points)  # Timed
            times.append((time.perf_counter() - start_time) * 1000.0)

        averages.append(sum(times) / len(times))
        diagram_sizes.append((n, len(result.vertices), len(result.edges)))
        print(f"Set {set_number:2d} with {n:6d} points: " + "  ".join(f"{t:.1f}" for t in times))

    print("*" * 72)
    print("Average running time for Bowyer-Watson (in milliseconds):")
    print("  ".join(f"{average:.1f}" for average in averages))

    print("\nSize of each Voronoi diagram (from the last trial):")
    for set_number, (n, vertex_count, edge_count) in enumerate(diagram_sizes, start=1):
        print(f"Set {set_number:2d} ({n} points): {vertex_count} vertices, {edge_count} edges")


if __name__ == "__main__":

    choice = 0
    while (choice < 1) or (choice > 4):
        print("1: n = 10\n2: n = 100\n3: n = 500\n4: n = 1000")
        try:
            choice = int(input("Choose 1-4: "))
        except ValueError:
            choice = 0

    n = 0
    if choice == 1:
        n = 10
    elif choice == 2:
        n = 100
    elif choice == 3:
        n = 500
    else:
        n = 1000

    sets = 0
    while sets < 1:
        try:
            sets = int(input("How many sets? "))
        except ValueError:
            sets = 0

    run_experiment(start=n, step=n, number_of_sets=sets)
