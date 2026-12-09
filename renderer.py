import math
import numpy as np
from PIL import Image, ImageDraw
from math3d import Mat4


def _rasterize_triangle(color_buf, z_buf, p0, p1, p2, color):
    h, w, _ = color_buf.shape
    x0, y0, z0 = p0
    x1, y1, z1 = p1
    x2, y2, z2 = p2

    area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
    if abs(area) < 1e-5:
        return

    min_x = max(0, int(math.floor(min(x0, x1, x2))))
    max_x = min(w - 1, int(math.ceil(max(x0, x1, x2))))
    min_y = max(0, int(math.floor(min(y0, y1, y2))))
    max_y = min(h - 1, int(math.ceil(max(y0, y1, y2))))
    if min_x > max_x or min_y > max_y:
        return

    xs = np.arange(min_x, max_x + 1, dtype=np.float64) + 0.5
    ys = np.arange(min_y, max_y + 1, dtype=np.float64) + 0.5
    gx, gy = np.meshgrid(xs, ys)

    w0 = (x1 - gx) * (y2 - gy) - (y1 - gy) * (x2 - gx)
    w1 = (x2 - gx) * (y0 - gy) - (y2 - gy) * (x0 - gx)
    w2 = (x0 - gx) * (y1 - gy) - (y0 - gy) * (x1 - gx)

    if area > 0.0:
        mask = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
    else:
        mask = (w0 <= 1e-4) & (w1 <= 1e-4) & (w2 <= 1e-4)

    if not np.any(mask):
        return

    inv_area = 1.0 / area
    b0 = w0[mask] * inv_area
    b1 = w1[mask] * inv_area
    b2 = w2[mask] * inv_area
    z_vals = b0 * z0 + b1 * z1 + b2 * z2

    sub_z = z_buf[min_y:max_y + 1, min_x:max_x + 1]
    sub_c = color_buf[min_y:max_y + 1, min_x:max_x + 1]

    cur_z = sub_z[mask]
    depth_pass = z_vals < cur_z
    if not np.any(depth_pass):
        return

    my, mx = np.where(mask)
    py = my[depth_pass]
    px = mx[depth_pass]
    sub_z[py, px] = z_vals[depth_pass]
    sub_c[py, px] = color


def _draw_dashed_line(draw, p1, p2, fill, width=2, dash=7):
    x1, y1 = p1
    x2, y2 = p2
    dist = math.hypot(x2 - x1, y2 - y1)
    if dist < 1.0:
        return
    steps = max(1, int(dist / dash))
    for i in range(0, steps, 2):
        t0 = i / steps
        t1 = min(1.0, (i + 1) / steps)
        sx = x1 + (x2 - x1) * t0
        sy = y1 + (y2 - y1) * t0
        ex = x1 + (x2 - x1) * t1
        ey = y1 + (y2 - y1) * t1
        draw.line([(sx, sy), (ex, ey)], fill=fill, width=width)


def render_perspective(
    world_verts,
    triangles,
    edges,
    det_sign,
    eye,
    target,
    fov_deg,
    light_pos,
    p1_axis,
    p2_axis,
    show_wireframe=False,
    width=520,
    height=380,
):
    color_buf = np.full((height, width, 3), 247, dtype=np.uint8)
    z_buf = np.full((height, width), np.inf, dtype=np.float64)

    view_mat = Mat4.look_at(eye, target, (0.0, 1.0, 0.0))
    proj_mat = Mat4.perspective(fov_deg, width / float(height), 1.0, 2500.0)
    vp_mat = Mat4.multiply(proj_mat, view_mat)

    pts3 = [(v[0] / v[3], v[1] / v[3], v[2] / v[3]) for v in world_verts]

    screen_pts = []
    for p in pts3:
        clip = Mat4.transform_vec4(vp_mat, [p[0], p[1], p[2], 1.0])
        w = clip[3]
        if w <= 1e-5:
            screen_pts.append(None)
        else:
            ndc_x = clip[0] / w
            ndc_y = clip[1] / w
            ndc_z = clip[2] / w
            sx = (ndc_x + 1.0) * 0.5 * width
            sy = (1.0 - ndc_y) * 0.5 * height
            screen_pts.append((sx, sy, ndc_z))

    flip_winding = det_sign < 0.0
    base_rgb = np.array([62.0, 128.0, 196.0], dtype=np.float64)

    for i0, i1, i2 in triangles:
        if flip_winding:
            i1, i2 = i2, i1
        sp0 = screen_pts[i0]
        sp1 = screen_pts[i1]
        sp2 = screen_pts[i2]
        if sp0 is None or sp1 is None or sp2 is None:
            continue
        if sp0[2] < -1.0 or sp1[2] < -1.0 or sp2[2] < -1.0:
            continue

        a, b, c = pts3[i0], pts3[i1], pts3[i2]
        e1 = Mat4.sub3(b, a)
        e2 = Mat4.sub3(c, a)
        normal = Mat4.normalize3(Mat4.cross3(e1, e2))

        center = ((a[0] + b[0] + c[0]) / 3.0, (a[1] + b[1] + c[1]) / 3.0, (a[2] + b[2] + c[2]) / 3.0)
        to_cam = Mat4.sub3(eye, center)
        if Mat4.dot3(normal, to_cam) <= 0.0:
            continue

        to_light = Mat4.normalize3(Mat4.sub3(light_pos, center))
        diff = max(0.0, Mat4.dot3(normal, to_light))
        shade = 0.22 + 0.78 * diff
        tri_color = np.clip(base_rgb * shade, 0, 255).astype(np.uint8)
        _rasterize_triangle(color_buf, z_buf, sp0, sp1, sp2, tri_color)

    img = Image.fromarray(color_buf, mode="RGB")
    draw = ImageDraw.Draw(img)

    if show_wireframe:
        for u, v in edges:
            su, sv = screen_pts[u], screen_pts[v]
            if su is not None and sv is not None and -1.0 <= su[2] <= 1.0 and -1.0 <= sv[2] <= 1.0:
                draw.line([(su[0], su[1]), (sv[0], sv[1])], fill=(30, 45, 70), width=1)

    def project_pt(pt):
        clip = Mat4.transform_vec4(vp_mat, [pt[0], pt[1], pt[2], 1.0])
        if clip[3] <= 1e-5:
            return None
        return (
            (clip[0] / clip[3] + 1.0) * 0.5 * width,
            (1.0 - clip[1] / clip[3]) * 0.5 * height,
        )

    o_2d = project_pt((0.0, 0.0, 0.0))
    axes_spec = [
        ((130.0, 0.0, 0.0), (210, 45, 45), "X"),
        ((0.0, 130.0, 0.0), (40, 155, 65), "Y"),
        ((0.0, 0.0, 130.0), (35, 95, 210), "Z"),
    ]
    if o_2d is not None:
        for end_pt, col, lbl in axes_spec:
            e_2d = project_pt(end_pt)
            if e_2d is not None:
                draw.line([o_2d, e_2d], fill=col, width=2)
                draw.text((e_2d[0] + 4, e_2d[1] - 6), lbl, fill=col)

    sp1_ax = project_pt(p1_axis)
    sp2_ax = project_pt(p2_axis)
    if sp1_ax is not None and sp2_ax is not None:
        _draw_dashed_line(draw, sp1_ax, sp2_ax, fill=(215, 38, 120), width=2, dash=8)
        draw.ellipse([sp1_ax[0] - 3, sp1_ax[1] - 3, sp1_ax[0] + 3, sp1_ax[1] + 3], fill=(215, 38, 120))
        draw.ellipse([sp2_ax[0] - 3, sp2_ax[1] - 3, sp2_ax[0] + 3, sp2_ax[1] + 3], fill=(215, 38, 120))
        draw.text((sp1_ax[0] + 5, sp1_ax[1] - 10), "P1", fill=(180, 20, 95))
        draw.text((sp2_ax[0] + 5, sp2_ax[1] - 10), "P2", fill=(180, 20, 95))

    lp_2d = project_pt(light_pos)
    if lp_2d is not None:
        draw.ellipse([lp_2d[0] - 5, lp_2d[1] - 5, lp_2d[0] + 5, lp_2d[1] + 5], fill=(245, 185, 25), outline=(140, 95, 0))
        draw.text((lp_2d[0] + 7, lp_2d[1] - 6), "L", fill=(140, 95, 0))

    return img


def render_orthographic(
    world_verts,
    edges,
    plane,
    p1_axis,
    p2_axis,
    width=340,
    height=280,
):
    img = Image.new("RGB", (width, height), (252, 252, 254))
    draw = ImageDraw.Draw(img)

    pts3 = [(v[0] / v[3], v[1] / v[3], v[2] / v[3]) for v in world_verts]

    def proj_2d(p):
        if plane == "Oxy":
            return (p[0], p[1])
        if plane == "Oxz":
            return (p[0], p[2])
        return (p[2], p[1])

    labels = {
        "Oxy": ("X", "Y"),
        "Oxz": ("X", "Z"),
        "Oyz": ("Z", "Y"),
    }[plane]

    pts2 = [proj_2d(p) for p in pts3]
    ax1_2d = proj_2d(p1_axis)
    ax2_2d = proj_2d(p2_axis)

    all_x = [p[0] for p in pts2] + [0.0, ax1_2d[0], ax2_2d[0]]
    all_y = [p[1] for p in pts2] + [0.0, ax1_2d[1], ax2_2d[1]]

    min_x, max_x = min(all_x), max(all_x)
    min_y, max_y = min(all_y), max(all_y)
    span_x = max(20.0, max_x - min_x)
    span_y = max(20.0, max_y - min_y)
    cx = 0.5 * (min_x + max_x)
    cy = 0.5 * (min_y + max_y)

    margin = 34.0
    scale = min((width - 2.0 * margin) / span_x, (height - 2.0 * margin) / span_y)

    def to_px(pt):
        sx = width * 0.5 + (pt[0] - cx) * scale
        sy = height * 0.5 - (pt[1] - cy) * scale
        return (sx, sy)

    raw_step = max(span_x, span_y) / 6.0
    mag = 10.0 ** math.floor(math.log10(max(raw_step, 1e-3)))
    step = mag
    for cand in (1.0, 2.0, 5.0, 10.0):
        if cand * mag >= raw_step:
            step = cand * mag
            break

    gx_start = math.floor((cx - width * 0.5 / scale) / step) * step
    gx_end = math.ceil((cx + width * 0.5 / scale) / step) * step
    gx = gx_start
    while gx <= gx_end + 1e-6:
        px, _ = to_px((gx, 0.0))
        if 0 <= px <= width:
            draw.line([(px, 0), (px, height)], fill=(234, 238, 243), width=1)
        gx += step

    gy_start = math.floor((cy - height * 0.5 / scale) / step) * step
    gy_end = math.ceil((cy + height * 0.5 / scale) / step) * step
    gy = gy_start
    while gy <= gy_end + 1e-6:
        _, py = to_px((0.0, gy))
        if 0 <= py <= height:
            draw.line([(0, py), (width, py)], fill=(234, 238, 243), width=1)
        gy += step

    ox, oy = to_px((0.0, 0.0))
    if 0 <= oy <= height:
        draw.line([(0, oy), (width, oy)], fill=(150, 160, 175), width=1)
        draw.text((width - 16, max(4, min(height - 16, oy - 14))), labels[0], fill=(80, 90, 105))
    if 0 <= ox <= width:
        draw.line([(ox, 0), (ox, height)], fill=(150, 160, 175), width=1)
        draw.text((max(4, min(width - 16, ox + 5)), 4), labels[1], fill=(80, 90, 105))

    draw.text((8, height - 18), f"Шаг сетки: {step:.0f}", fill=(110, 120, 135))

    px_pts = [to_px(p) for p in pts2]
    for u, v in edges:
        draw.line([px_pts[u], px_pts[v]], fill=(38, 92, 165), width=1)

    sp1 = to_px(ax1_2d)
    sp2 = to_px(ax2_2d)
    _draw_dashed_line(draw, sp1, sp2, fill=(215, 38, 120), width=2, dash=6)

    return img
