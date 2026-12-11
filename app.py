import math
import pandas as pd
import streamlit as st
from math3d import Mat4
from mesh_gen import compute_diagnostics, generate_part
from renderer import build_interactive_3d_scene, generate_metal_texture, render_orthographic, render_perspective


st.set_page_config(page_title="Лабораторная работа №6", layout="wide")
st.title("3D-моделирование, металлическая текстура и программный Z-буфер (ЛР №6)")
st.caption("Процедурная генерация по Seed, матричная алгебра 4×4, интерактивный 3D-вьюпорт, программный Z-буфер с текстурой металла и 3 ортографические проекции")

if "reset_counter" not in st.session_state:
    st.session_state["reset_counter"] = 0

rc = st.session_state["reset_counter"]

st.sidebar.header("1. Генерация детали и материал")
seed_val = st.sidebar.number_input("Seed", min_value=0, max_value=999999, value=42, step=1)
twist_layers = st.sidebar.slider("Детализация закрутки (слои)", min_value=1, max_value=10, value=3)
metal_preset = st.sidebar.selectbox(
    "Металлическая текстура",
    ["Сталь (шлифованная)", "Титан (тёмный)", "Бронза / Латунь", "Хром (зеркальный)"],
)

if st.sidebar.button("Сгенерировать", type="primary", use_container_width=True):
    st.session_state["active_seed"] = int(seed_val)
    st.session_state["active_layers"] = int(twist_layers)

active_seed = st.session_state.get("active_seed", int(seed_val))
active_layers = int(twist_layers)

mesh = generate_part(active_seed, twist_layers=active_layers)

st.sidebar.header("2. Преобразования модели")
if st.sidebar.button("Сброс преобразований", use_container_width=True):
    st.session_state["reset_counter"] += 1
    st.rerun()

with st.sidebar.expander("Перенос (Translation)", expanded=False):
    tx = st.slider("ΔX", -120.0, 120.0, 0.0, 2.0, key=f"tx_{rc}")
    ty = st.slider("ΔY", -120.0, 120.0, 0.0, 2.0, key=f"ty_{rc}")
    tz = st.slider("ΔZ", -120.0, 120.0, 0.0, 2.0, key=f"tz_{rc}")

with st.sidebar.expander("Поворот вокруг осей Ox, Oy, Oz", expanded=False):
    rx = st.slider("Угол X (°)", -180.0, 180.0, 0.0, 2.0, key=f"rx_{rc}")
    ry = st.slider("Угол Y (°)", -180.0, 180.0, 0.0, 2.0, key=f"ry_{rc}")
    rz = st.slider("Угол Z (°)", -180.0, 180.0, 0.0, 2.0, key=f"rz_{rc}")

with st.sidebar.expander("Масштабирование (Scaling)", expanded=False):
    sx = st.slider("Sx", -2.0, 2.0, 1.0, 0.1, key=f"sx_{rc}")
    sy = st.slider("Sy", -2.0, 2.0, 1.0, 0.1, key=f"sy_{rc}")
    sz = st.slider("Sz", -2.0, 2.0, 1.0, 0.1, key=f"sz_{rc}")
    if abs(sx) < 0.05:
        sx = 0.1
    if abs(sy) < 0.05:
        sy = 0.1
    if abs(sz) < 0.05:
        sz = 0.1

with st.sidebar.expander("Вращение вокруг оси P1P2", expanded=True):
    c1, c2, c3 = st.columns(3)
    p1x = c1.number_input("P1.x", value=-40.0, step=10.0, key=f"p1x_{rc}")
    p1y = c2.number_input("P1.y", value=-60.0, step=10.0, key=f"p1y_{rc}")
    p1z = c3.number_input("P1.z", value=0.0, step=10.0, key=f"p1z_{rc}")
    p2x = c1.number_input("P2.x", value=50.0, step=10.0, key=f"p2x_{rc}")
    p2y = c2.number_input("P2.y", value=70.0, step=10.0, key=f"p2y_{rc}")
    p2z = c3.number_input("P2.z", value=80.0, step=10.0, key=f"p2z_{rc}")
    theta_p1p2 = st.slider("Угол θ вокруг P1P2 (°)", -180.0, 180.0, 0.0, 2.0, key=f"th_{rc}")

st.sidebar.header("3. Освещение и камера Z-буфера")
show_wire = st.sidebar.checkbox("Показывать рёбра сетки", value=False)

with st.sidebar.expander("Источник света (Ламберт / Фонг)", expanded=True):
    lx = st.slider("Свет X", -400.0, 400.0, 180.0, 10.0)
    ly = st.slider("Свет Y", -400.0, 400.0, 220.0, 10.0)
    lz = st.slider("Свет Z", -400.0, 400.0, 260.0, 10.0)

with st.sidebar.expander("Параметры камеры программного Z-буфера", expanded=False):
    cam_azim = st.slider("Азимут (°)", -180.0, 180.0, 38.0, 2.0)
    cam_elev = st.slider("Высота (°)", -85.0, 85.0, 26.0, 2.0)
    cam_dist = st.slider("Дистанция (Zoom)", 140.0, 650.0, 310.0, 10.0)
    cam_fov = st.slider("Угол обзора FOV (°)", 25.0, 85.0, 48.0, 1.0)

m_scale = Mat4.scaling(sx, sy, sz)
m_rot_xyz = Mat4.multiply(Mat4.rot_z(rz), Mat4.multiply(Mat4.rot_y(ry), Mat4.rot_x(rx)))
m_trans = Mat4.translation(tx, ty, tz)
m_axis = Mat4.rot_axis_p1_p2((p1x, p1y, p1z), (p2x, p2y, p2z), theta_p1p2)

model_mat = Mat4.multiply(m_axis, Mat4.multiply(m_trans, Mat4.multiply(m_rot_xyz, m_scale)))
det_sign = Mat4.det3x3(model_mat)

world_verts = Mat4.transform_points(model_mat, mesh["vertices"])
diag = compute_diagnostics(world_verts, mesh["triangles"], mesh["edges"])

m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Вершины (V)", diag["V"])
m2.metric("Рёбра (E)", diag["E"])
m3.metric("Треугольники (F)", diag["F"])
m4.metric("Эйлер (V − E + F)", f"{diag['euler']} (род g=1)")
m5.metric("Площадь S", f"{diag['area']:.1f}")

cx, cy, cz = diag["center"]
st.caption(
    f"Параметры Seed={active_seed}: зубьев N={mesh['params']['Зубьев (N)']}, "
    f"отверстие M={mesh['params']['Углов отверстия (M)']}, "
    f"R_out/R_in={mesh['params']['R_out / R_in']}, R_hole={mesh['params']['R_hole']}, "
    f"сдвиг={mesh['params']['Смещение (Δx, Δy)']}, H={mesh['params']['Высота (H)']}, "
    f"закрутка={mesh['params']['Закрутка (α)']}, конусность={mesh['params']['Конусность (k)']} | "
    f"Центр масс: ({cx:.2f}; {cy:.2f}; {cz:.2f})"
)

col_main, col_ortho = st.columns([1.35, 1.0])

with col_main:
    tab_3d, tab_zbuf = st.tabs([
        "Интерактивное 3D (вращение мышкой + металл)",
        "Программный Z-буфер (текстурирование + LookAt)",
    ])

    with tab_3d:
        fig_3d = build_interactive_3d_scene(
            base_verts=mesh["vertices"],
            world_verts=world_verts,
            triangles=mesh["triangles"],
            edges=mesh["edges"],
            det_sign=det_sign,
            light_pos=(lx, ly, lz),
            p1_axis=(p1x, p1y, p1z),
            p2_axis=(p2x, p2y, p2z),
            metal_preset=metal_preset,
            show_wireframe=show_wire,
        )
        st.plotly_chart(fig_3d, use_container_width=True)

    with tab_zbuf:
        az = math.radians(cam_azim)
        el = math.radians(cam_elev)
        target_pt = (0.0, 0.0, mesh["params"]["Высота (H)"] * 0.4)
        eye_pt = (
            target_pt[0] + cam_dist * math.cos(el) * math.sin(az),
            target_pt[1] + cam_dist * math.sin(el),
            target_pt[2] + cam_dist * math.cos(el) * math.cos(az),
        )
        persp_img = render_perspective(
            base_verts=mesh["vertices"],
            world_verts=world_verts,
            triangles=mesh["triangles"],
            edges=mesh["edges"],
            det_sign=det_sign,
            eye=eye_pt,
            target=target_pt,
            fov_deg=cam_fov,
            light_pos=(lx, ly, lz),
            p1_axis=(p1x, p1y, p1z),
            p2_axis=(p2x, p2y, p2z),
            seed=active_seed,
            metal_preset=metal_preset,
            show_wireframe=show_wire,
            width=560,
            height=420,
        )
        st.image(persp_img, use_container_width=True)

    st.subheader("Результирующая матрица моделирования M (4×4)")
    df_mat = pd.DataFrame(
        [[round(val, 4) for val in row] for row in model_mat],
        columns=["X", "Y", "Z", "W / T"],
        index=["X'", "Y'", "Z'", "W'"],
    )
    st.dataframe(df_mat, use_container_width=True)

with col_ortho:
    st.subheader("Ортографические проекции")
    img_oxy = render_orthographic(world_verts, mesh["edges"], "Oxy", (p1x, p1y, p1z), (p2x, p2y, p2z), width=380, height=235)
    st.image(img_oxy, caption="Вид спереди (плоскость Oxy)", use_container_width=True)

    img_oxz = render_orthographic(world_verts, mesh["edges"], "Oxz", (p1x, p1y, p1z), (p2x, p2y, p2z), width=380, height=235)
    st.image(img_oxz, caption="Вид сверху (плоскость Oxz)", use_container_width=True)

    img_oyz = render_orthographic(world_verts, mesh["edges"], "Oyz", (p1x, p1y, p1z), (p2x, p2y, p2z), width=380, height=235)
    st.image(img_oyz, caption="Вид сбоку (плоскость Oyz)", use_container_width=True)
