import math
import numpy as np
import plotly.graph_objects as go
from PIL import Image, ImageDraw
from math3d import Mat4


def generate_metal_texture(size=256, seed=42):
    rng = np.random.default_rng(int(seed))
    y, x = np.mgrid[0:size, 0:size].astype(np.float64)
    streaks = rng.normal(0.0, 1.0, (size, 1))
    streaks = np.repeat(streaks, size, axis=1)
    fine = rng.normal(0.0, 0.35, (size, size))
    wave = 0.08 * np.sin(2.0 * np.pi * y / 16.0) + 0.05 * np.cos(2.0 * np.pi * x / 64.0)
    grain = np.clip(0.5 + 0.14 * streaks + 0.06 * fine + wave, 0.1, 0.95)
    tex = np.zeros((size, size, 3), dtype=np.float64)
    tex[:, :, 0] = 152.0 + 78.0 * grain
    tex[:, :, 1] = 162.0 + 80.0 * grain
    tex[:, :, 2] = 176.0 + 82.0 * grain
    return np.clip(tex, 0, 255).astype(np.uint8)


def _sample_metal_uv(tex, u, v):
    h, w, _ = tex.shape
    iu = np.mod(np.floor(u * w).astype(np.int64), w)
    iv = np.mod(np.floor(v * h).astype(np.int64), h)
    return tex[iv, iu].astype(np.float64)


def _rasterize_textured_triangle(color_buf, z_buf, p0, p1, p2, uv0, uv1, uv2, tex, shade, spec_add):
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

    b0_p = b0[depth_pass]
    b1_p = b1[depth_pass]
    b2_p = b2[depth_pass]

    u_vals = b0_p * uv0[0] + b1_p * uv1[0] + b2_p * uv2[0]
    v_vals = b0_p * uv0[1] + b1_p * uv1[1] + b2_p * uv2[1]
    albedo = _sample_metal_uv(tex, u_vals, v_vals)
    lit = np.clip(albedo * shade + spec_add, 0, 255).astype(np.uint8)

    my, mx = np.where(mask)
    py = my[depth_pass]
    px = mx[depth_pass]
    sub_z[py, px] = z_vals[depth_pass]
    sub_c[py, px] = lit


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


def build_interactive_3d_scene(
    base_verts,
    world_verts,
    triangles,
    edges,
    det_sign,
    light_pos,
    p1_axis,
    p2_axis,
    metal_preset="Сталь (шлифованная)",
    show_wireframe=False,
):
    pts3 = [(v[0] / v[3], v[1] / v[3], v[2] / v[3]) for v in world_verts]
    xs = [p[0] for p in pts3]
    ys = [p[1] for p in pts3]
    zs = [p[2] for p in pts3]

    palette = {
        "Сталь (шлифованная)": ("#9AA7B8", "#DCE4EE", "#586575", 0.9, 0.85, 0.95),
        "Титан (тёмный)": ("#6B7685", "#B6C2D1", "#3B434E", 0.88, 0.8, 0.9),
        "Бронза / Латунь": ("#B58A4A", "#F3D399", "#6B4E23", 0.92, 0.85, 0.95),
        "Хром (зеркальный)": ("#BCC6D4", "#FFFFFF", "#6E7B8B", 0.96, 1.0, 1.0),
    }[metal_preset]

    base_col, hi_col, lo_col, met_val, spec_val, rough_inv = palette

    vert_colors = []
    for bv in base_verts:
        ang = math.atan2(bv[1], bv[0])
        rad = math.hypot(bv[0], bv[1])
        grain = 0.5 + 0.35 * math.sin(14.0 * ang + 0.12 * bv[2]) + 0.15 * math.cos(0.35 * rad)
        if grain > 0.68:
            vert_colors.append(hi_col)
        elif grain < 0.32:
            vert_colors.append(lo_col)
        else:
            vert_colors.append(base_col)

    flip = det_sign < 0.0
    ti = [t[0] for t in triangles]
    tj = [t[2] if flip else t[1] for t in triangles]
    tk = [t[1] if flip else t[2] for t in triangles]

    fig = go.Figure()

    fig.add_trace(
        go.Mesh3d(
            x=xs,
            y=ys,
            z=zs,
            i=ti,
            j=tj,
            k=tk,
            vertexcolor=vert_colors,
            flatshading=True,
            lighting=dict(
                ambient=0.25,
                diffuse=0.82,
                specular=spec_val,
                roughness=max(0.08, 1.0 - rough_inv * 0.82),
                fresnel=met_val,
            ),
            lightposition=dict(x=float(light_pos[0]), y=float(light_pos[1]), z=float(light_pos[2])),
            name="Металлическая деталь",
            hoverinfo="skip",
        )
    )

    if show_wireframe:
        ex, ey, ez = [], [], []
        for u, v in edges:
            ex.extend([pts3[u][0], pts3[v][0], None])
            ey.extend([pts3[u][1], pts3[v][1], None])
            ez.extend([pts3[u][2], pts3[v][2], None])
        fig.add_trace(
            go.Scatter3d(
                x=ex,
                y=ey,
                z=ez,
                mode="lines",
                line=dict(color="#1E293B", width=2),
                name="Рёбра сетки",
                hoverinfo="skip",
            )
        )

    fig.add_trace(
        go.Scatter3d(
            x=[p1_axis[0], p2_axis[0]],
            y=[p1_axis[1], p2_axis[1]],
            z=[p1_axis[2], p2_axis[2]],
            mode="lines+markers+text",
            line=dict(color="#D72678", width=5, dash="dash"),
            marker=dict(size=5, color="#D72678"),
            text=["P1", "P2"],
            textposition="top center",
            name="Ось вращения P1P2",
        )
    )

    fig.add_trace(
        go.Scatter3d(
            x=[light_pos[0]],
            y=[light_pos[1]],
            z=[light_pos[2]],
            mode="markers+text",
            marker=dict(size=7, color="#F5B819", line=dict(color="#7C5300", width=2)),
            text=["Источник света L"],
            textposition="top center",
            name="Источник света L",
        )
    )

    axes_lines = [
        ([0, 130], [0, 0], [0, 0], "#DC2626", "X"),
        ([0, 0], [0, 130], [0, 0], "#16A34A", "Y"),
        ([0, 0], [0, 0], [0, 130], "#2563EB", "Z"),
    ]
    for ax_x, ax_y, ax_z, col, lbl in axes_lines:
        fig.add_trace(
            go.Scatter3d(
                x=ax_x,
                y=ax_y,
                z=ax_z,
                mode="lines+text",
                line=dict(color=col, width=4),
                text=["", lbl],
                textposition="top center",
                showlegend=False,
                hoverinfo="skip",
            )
        )

    fig.update_layout(
        margin=dict(l=0, r=0, t=10, b=0),
        height=490,
        paper_bgcolor="#F8FAFC",
        legend=dict(orientation="h", yanchor="bottom", y=0.01, xanchor="left", x=0.01, bgcolor="rgba(255,255,255,0.8)"),
        scene=dict(
            aspectmode="data",
            xaxis=dict(title="X", backgroundcolor="#F1F5F9", gridcolor="#CBD5E1", zerolinecolor="#94A3B8"),
            yaxis=dict(title="Y", backgroundcolor="#F1F5F9", gridcolor="#CBD5E1", zerolinecolor="#94A3B8"),
            zaxis=dict(title="Z", backgroundcolor="#E2E8F0", gridcolor="#CBD5E1", zerolinecolor="#94A3B8"),
            camera=dict(eye=dict(x=1.45, y=1.35, z=1.15)),
        ),
    )
    return fig


def render_perspective(
    base_verts,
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
    seed=42,
    metal_preset="Сталь (шлифованная)",
    show_wireframe=False,
    width=520,
    height=380,
):
    color_buf = np.full((height, width, 3), 247, dtype=np.uint8)
    z_buf = np.full((height, width), np.inf, dtype=np.float64)

    tex = generate_metal_texture(256, seed=seed)
    tint = {
        "Сталь (шлифованная)": np.array([0.96, 1.0, 1.06]),
        "Титан (тёмный)": np.array([0.74, 0.78, 0.85]),
        "Бронза / Латунь": np.array([1.15, 0.94, 0.62]),
        "Хром (зеркальный)": np.array([1.05, 1.08, 1.12]),
    }[metal_preset]
    tex = np.clip(tex.astype(np.float64) * tint, 0, 255).astype(np.uint8)

    view_mat = Mat4.look_at(eye, target, (0.0, 1.0, 0.0))
    proj_mat = Mat4.perspective(fov_deg, width / float(height), 1.0, 2500.0)
    vp_mat = Mat4.multiply(proj_mat, view_mat)

    pts3 = [(v[0] / v[3], v[1] / v[3], v[2] / v[3]) for v in world_verts]
    uvs = [
        (
            0.5 + math.atan2(bv[1], bv[0]) / (2.0 * math.pi) * 3.0,
            bv[2] / 60.0 + math.hypot(bv[0], bv[1]) / 120.0,
        )
        for bv in base_verts
    ]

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
        to_cam = Mat4.normalize3(Mat4.sub3(eye, center))
        if Mat4.dot3(normal, to_cam) <= 0.0:
            continue

        to_light = Mat4.normalize3(Mat4.sub3(light_pos, center))
        diff = max(0.0, Mat4.dot3(normal, to_light))
        half_vec = Mat4.normalize3((to_light[0] + to_cam[0], to_light[1] + to_cam[1], to_light[2] + to_cam[2]))
        spec = (max(0.0, Mat4.dot3(normal, half_vec)) ** 28) * 115.0
        shade = 0.24 + 0.86 * diff

        _rasterize_textured_triangle(
            color_buf,
            z_buf,
            sp0,
            sp1,
            sp2,
            uvs[i0],
            uvs[i1],
            uvs[i2],
            tex,
            shade,
            spec,
        )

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
