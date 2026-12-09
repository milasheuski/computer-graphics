import math
import random
from math3d import Mat4


def _seg_intersect(a, b, c, d):
    def ccw(p1, p2, p3):
        return (p3[1] - p1[1]) * (p2[0] - p1[0]) - (p2[1] - p1[1]) * (p3[0] - p1[0])

    d1 = ccw(a, b, c)
    d2 = ccw(a, b, d)
    d3 = ccw(c, d, a)
    d4 = ccw(c, d, b)
    if ((d1 > 1e-9 and d2 < -1e-9) or (d1 < -1e-9 and d2 > 1e-9)) and (
        (d3 > 1e-9 and d4 < -1e-9) or (d3 < -1e-9 and d4 > 1e-9)
    ):
        return True
    return False


def _point_in_triangle(p, a, b, c):
    v0x, v0y = c[0] - a[0], c[1] - a[1]
    v1x, v1y = b[0] - a[0], b[1] - a[1]
    v2x, v2y = p[0] - a[0], p[1] - a[1]
    dot00 = v0x * v0x + v0y * v0y
    dot01 = v0x * v1x + v0y * v1y
    dot02 = v0x * v2x + v0y * v2y
    dot11 = v1x * v1x + v1y * v1y
    dot12 = v1x * v2x + v1y * v2y
    denom = dot00 * dot11 - dot01 * dot01
    if abs(denom) < 1e-12:
        return False
    inv = 1.0 / denom
    u = (dot11 * dot02 - dot01 * dot12) * inv
    v = (dot00 * dot12 - dot01 * dot02) * inv
    return (u >= -1e-9) and (v >= -1e-9) and (u + v <= 1.0 + 1e-9)


def _triangulate_annulus(outer_pts, inner_pts):
    n_out = len(outer_pts)
    n_in = len(inner_pts)
    pts = list(outer_pts) + list(inner_pts)

    best_out = 0
    best_in = 0
    best_dist = 1e30
    for i in range(n_out):
        for j in range(n_in):
            a = outer_pts[i]
            b = inner_pts[j]
            ok = True
            for k in range(n_out):
                k2 = (k + 1) % n_out
                if k == i or k2 == i:
                    continue
                if _seg_intersect(a, b, outer_pts[k], outer_pts[k2]):
                    ok = False
                    break
            if not ok:
                continue
            for k in range(n_in):
                k2 = (k + 1) % n_in
                if k == j or k2 == j:
                    continue
                if _seg_intersect(a, b, inner_pts[k], inner_pts[k2]):
                    ok = False
                    break
            if ok:
                d = (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2
                if d < best_dist:
                    best_dist = d
                    best_out = i
                    best_in = j

    poly = []
    for step in range(n_out):
        poly.append((best_out + step) % n_out)
    poly.append(best_out)
    for step in range(n_in):
        idx = (best_in - step) % n_in
        poly.append(n_out + idx)
    poly.append(n_out + best_in)

    triangles = []
    guard = 0
    while len(poly) > 3 and guard < 5000:
        guard += 1
        ear_found = False
        m = len(poly)
        for idx in range(m):
            i_prev = poly[(idx - 1) % m]
            i_curr = poly[idx]
            i_next = poly[(idx + 1) % m]
            if i_prev == i_curr or i_curr == i_next or i_prev == i_next:
                continue
            a, b, c = pts[i_prev], pts[i_curr], pts[i_next]
            cross = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
            if cross <= 1e-9:
                continue
            contains_other = False
            for test_idx in poly:
                if test_idx in (i_prev, i_curr, i_next):
                    continue
                if _point_in_triangle(pts[test_idx], a, b, c):
                    contains_other = True
                    break
            if not contains_other:
                triangles.append((i_prev, i_curr, i_next))
                del poly[idx]
                ear_found = True
                break
        if not ear_found:
            break

    if len(poly) == 3:
        triangles.append((poly[0], poly[1], poly[2]))
    return triangles


def generate_part(seed, twist_layers=1):
    rng = random.Random(int(seed))
    n_teeth = rng.choice([5, 6, 7, 8])
    m_hole = rng.choice([3, 4, 5, 6])
    r_out = 100.0
    r_in = round(rng.uniform(55.0, 75.0), 2)
    r_hole = round(rng.uniform(0.32 * r_in, 0.52 * r_in), 2)
    max_shift = max(5.0, (r_in - r_hole) * 0.55)
    shift_angle = rng.uniform(0.0, 2.0 * math.pi)
    shift_r = rng.uniform(0.25 * max_shift, max_shift)
    dx = round(shift_r * math.cos(shift_angle), 2)
    dy = round(shift_r * math.sin(shift_angle), 2)
    height = round(rng.uniform(45.0, 80.0), 2)
    alpha_twist = round(rng.uniform(15.0, 45.0), 2)
    k_taper = round(rng.uniform(0.75, 0.95), 3)

    n_out = 2 * n_teeth
    outer_2d = []
    for i in range(n_out):
        ang = 2.0 * math.pi * i / n_out
        rad = r_out if (i % 2 == 0) else r_in
        outer_2d.append((rad * math.cos(ang), rad * math.sin(ang)))

    inner_2d = []
    for j in range(m_hole):
        ang = 2.0 * math.pi * j / m_hole
        inner_2d.append((dx + r_hole * math.cos(ang), dy + r_hole * math.sin(ang)))

    cap_tris = _triangulate_annulus(outer_2d, inner_2d)

    layers = max(1, int(twist_layers))
    ring_size = n_out + m_hole
    vertices = []
    for layer in range(layers + 1):
        t = layer / layers
        z = t * height
        scale = 1.0 + (k_taper - 1.0) * t
        ang = math.radians(alpha_twist * t)
        ca, sa = math.cos(ang), math.sin(ang)
        for x0, y0 in outer_2d + inner_2d:
            xs = x0 * scale
            ys = y0 * scale
            xr = xs * ca - ys * sa
            yr = xs * sa + ys * ca
            vertices.append([xr, yr, z, 1.0])

    triangles = []
    for a, b, c in cap_tris:
        triangles.append((a, c, b))

    back_offset = layers * ring_size
    for a, b, c in cap_tris:
        triangles.append((back_offset + a, back_offset + b, back_offset + c))

    for layer in range(layers):
        off0 = layer * ring_size
        off1 = (layer + 1) * ring_size
        for i in range(n_out):
            i_next = (i + 1) % n_out
            v00 = off0 + i
            v10 = off0 + i_next
            v01 = off1 + i
            v11 = off1 + i_next
            triangles.append((v00, v10, v11))
            triangles.append((v00, v11, v01))

        for j in range(m_hole):
            j_next = (j + 1) % m_hole
            v00 = off0 + n_out + j
            v10 = off0 + n_out + j_next
            v01 = off1 + n_out + j
            v11 = off1 + n_out + j_next
            triangles.append((v00, v11, v10))
            triangles.append((v00, v01, v11))

    edges_set = set()
    for a, b, c in triangles:
        edges_set.add((min(a, b), max(a, b)))
        edges_set.add((min(b, c), max(b, c)))
        edges_set.add((min(c, a), max(c, a)))
    edges = sorted(edges_set)

    params = {
        "Seed": int(seed),
        "Зубьев (N)": n_teeth,
        "Углов отверстия (M)": m_hole,
        "R_out / R_in": f"{r_out:.1f} / {r_in:.1f}",
        "R_hole": r_hole,
        "Смещение (Δx, Δy)": f"({dx:.1f}; {dy:.1f})",
        "Высота (H)": height,
        "Закрутка (α)": f"{alpha_twist:.1f}°",
        "Конусность (k)": k_taper,
    }

    return {
        "vertices": vertices,
        "triangles": triangles,
        "edges": edges,
        "params": params,
    }


def compute_diagnostics(transformed_verts, triangles, edges):
    v_count = len(transformed_verts)
    e_count = len(edges)
    f_count = len(triangles)
    euler = v_count - e_count + f_count

    cx, cy, cz = 0.0, 0.0, 0.0
    for v in transformed_verts:
        w = v[3] if abs(v[3]) > 1e-12 else 1.0
        cx += v[0] / w
        cy += v[1] / w
        cz += v[2] / w
    if v_count > 0:
        cx /= v_count
        cy /= v_count
        cz /= v_count

    total_area = 0.0
    for i0, i1, i2 in triangles:
        p0 = transformed_verts[i0]
        p1 = transformed_verts[i1]
        p2 = transformed_verts[i2]
        e1 = Mat4.sub3(p1, p0)
        e2 = Mat4.sub3(p2, p0)
        cr = Mat4.cross3(e1, e2)
        total_area += 0.5 * math.sqrt(Mat4.dot3(cr, cr))

    return {
        "V": v_count,
        "E": e_count,
        "F": f_count,
        "euler": euler,
        "center": (cx, cy, cz),
        "area": total_area,
    }
