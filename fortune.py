####################################################################################################

# Kirk Lefevre
# COT 5405
# Programming Project
# Fortune's Algorithm / Voronoi diagram implementation
# Expected running time: O(n log n).

# Heavily inspired by Monogon's tutorial:
#     https://codeforces.com/blog/entry/85638
#     Blog by Monogon
#     [Tutorial] Voronoi Diagram and Delaunay Triangulation in O(n log n)
#     with Fortune's Algorithm
#     Author: Monogon

####################################################################################################

import heapq
import math

EPS = 1e-12
INF = 1e100
sweepx = 0.0  # where the sweep line is; read by arc_y


class VoronoiResult:
    def __init__(self, sites, vertices, edges):
        self.sites = sites
        self.vertices = vertices
        self.edges = edges  # list of (site_a, site_b, end_idx_0, end_idx_1)


# points are tuples, here are useful vector ops
def vadd(a, b):
    return (a[0] + b[0], a[1] + b[1])
def vsub(a, b):
    return (a[0] - b[0], a[1] - b[1])
def vmul(a, f):
    return (a[0] * f, a[1] * f)
def rot(a):
    return (-a[1], a[0])  # 90 ccw
def dot(a, b):
    return a[0] * b[0] + a[1] * b[1]
def cross(a, b):
    return a[0] * b[1] - a[1] * b[0]
def length(a):
    return math.hypot(a[0], a[1])


def collinear(a, b):
    return abs(cross(a, b)) < EPS


def lineline(a, b, c, d):
    # where lines ab and cd cross, assuming they aren't parallel
    return vadd(a, vmul(vsub(b, a), cross(vsub(c, a), vsub(d, c)) / cross(vsub(b, a), vsub(d, c))))


def circumcenter(a, b, c):
    m1 = vmul(vadd(a, b), 0.5)
    m2 = vmul(vadd(a, c), 0.5)
    return lineline(m1, vadd(m1, rot(vsub(m1, a))), m2, vadd(m2, rot(vsub(m2, a))))


# an arc is [p, q, i, id, edge, side]. p is its current focus, q is the next arc's focus,
# i is the original site index (-1 for s), and id is the vertex
# event we've queued for it so we can cancel it later. edge and side track which
# Voronoi edge is on its right boundary. lists instead of a class so it can change in place.
def make_arc(p, q, i, edge=None, side=0):
    return [p, q, i, 0, edge, side]


def arc_y(arc):
    # x where this arc meets the next one at the current sweep line.
    # q.y == INF means rightmost s, nothing to meet.
    p, q = arc[0], arc[1]
    if q[1] == INF:
        return INF
    if p[1] == INF:
        return -INF
        
    x = sweepx + EPS
    med = vmul(vadd(p, q), 0.5)
    d = rot(vsub(p, med))
    D = (x - p[0]) * (x - q[0])
    
    if abs(d[1]) < EPS:
        return med[1]  # fallback for vertical alignments
        
    return med[1] + ((med[0] - x) * d[0] + math.sqrt(max(0.0, D)) * length(d)) / d[1]


def lower_bound(line, y):
    # first arc whose arc_y is >= y, that's the one sitting above a new site
    lo, hi = 0, len(line)
    while lo < hi:
        mid = (lo + hi) // 2
        if arc_y(line[mid]) < y:
            lo = mid + 1
        else:
            hi = mid
    return lo


def upd(line, Q, valid, ti, idx):
    # refresh the vertex event for line[idx]
    it = line[idx]
    if it[2] == -1:
        return ti  # s, no real point behind it
    if it[3]:
        valid[it[3]] = False  # kill whatever we queued for it before
    if idx == 0:
        return ti  # no left neighbor, can't form a circle
    a = line[idx - 1]
    if collinear(vsub(it[1], it[0]), vsub(a[0], it[0])):
        return ti  # three points in a line, no circle!
    ti += 1
    it[3] = ti
    while len(valid) <= ti:
        valid.append(False)
    valid[ti] = True
    c = circumcenter(it[0], it[1], a[0])
    x = c[0] + length(vsub(c, it[0]))
    # only queue it if it's still ahead of the sweep and the arc really shrinks
    if x > sweepx - EPS and arc_y(a) + EPS > arc_y(it):
        heapq.heappush(Q, (x, ti, idx))
    return ti


def add(line, Q, valid, ti, edges, v, i):
    # point event, a new site showed up and splits the arc above it
    p = v[i][0]
    k = lower_bound(line, p[1])
    c = line[k]
    
    edge = [c[2], i, None, None]
    edges.append(edge)
    
    a = make_arc(c[0], p, c[2], c[4], c[5])
    b = make_arc(p, c[0], i, edge, 1)
    
    c[4], c[5] = edge, 0
    
    line[k:k + 1] = [a, b, c]
    ti = upd(line, Q, valid, ti, k)
    ti = upd(line, Q, valid, ti, k + 1)
    ti = upd(line, Q, valid, ti, k + 2)
    return ti


def remove(line, Q, valid, ti, edges, vertices, v, idx):
    # vertex event, the arc at idx shrinks to nothing and its neighbors meet
    if idx == 0 or idx + 1 >= len(line):
        return ti
    a = line[idx - 1]
    it = line[idx]
    b = line[idx + 1]
    
    vi = len(vertices)
    vertices.append((sweepx, arc_y(it)))
    
    if a[4]: a[4][2 + a[5]] = vi
    if it[4]: it[4][2 + it[5]] = vi
    
    edge = [a[2], b[2], vi, None]
    edges.append(edge)
    
    line.pop(idx)
    a[1] = b[0]
    
    a[4], a[5] = edge, 1
    ti = upd(line, Q, valid, ti, idx - 1)
    ti = upd(line, Q, valid, ti, idx)
    return ti


def fortune_voronoi(points, X=1e9):
    n = len(points)
    v = sorted([(tuple(map(float, p)), i) for i, p in enumerate(points)],
               key=lambda t: t[0])
    X *= 3
    # s on both ends so the first and last real arcs never need
    # special casing, same trick as the reference
    line = [make_arc((-X, -X), (-X, X), -1),
            make_arc((-X, X), (INF, INF), -1)]
    Q = []  # (x, event id, line index), event id is -1 for a point event
    for i in range(n):
        heapq.heappush(Q, (v[i][0][0], -1, i))
        
    edges = []
    vertices = []
    valid = [False]  # valid[id] says whether the vertex event with that id is still live
    ti = 0
    
    while Q:
        global sweepx
        x, eid, payload = heapq.heappop(Q)
        sweepx = x
        if eid == -1:
            ti = add(line, Q, valid, ti, edges, v, payload)
        elif valid[eid]:
            ti = remove(line, Q, valid, ti, edges, vertices, v, payload)
            
    out_edges = [(e[0], e[1], e[2], e[3]) for e in edges if e[0] != -1 and e[1] != -1]
    return VoronoiResult([p for p, _ in v], vertices, out_edges)