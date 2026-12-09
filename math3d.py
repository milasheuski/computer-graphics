import math
import numpy as np


class Mat4:
    @staticmethod
    def identity():
        return [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]

    @staticmethod
    def multiply(a, b):
        res = [[0.0] * 4 for _ in range(4)]
        for i in range(4):
            for k in range(4):
                aik = a[i][k]
                if aik != 0.0:
                    for j in range(4):
                        res[i][j] += aik * b[k][j]
        return res

    @staticmethod
    def transform_vec4(m, v):
        return [
            m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2] + m[0][3] * v[3],
            m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2] + m[1][3] * v[3],
            m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2] + m[2][3] * v[3],
            m[3][0] * v[0] + m[3][1] * v[1] + m[3][2] * v[2] + m[3][3] * v[3],
        ]

    @staticmethod
    def transform_points(m, verts):
        out = []
        for v in verts:
            out.append(Mat4.transform_vec4(m, v))
        return out

    @staticmethod
    def det3x3(m):
        return (
            m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
        )

    @staticmethod
    def translation(tx, ty, tz):
        return [
            [1.0, 0.0, 0.0, float(tx)],
            [0.0, 1.0, 0.0, float(ty)],
            [0.0, 0.0, 1.0, float(tz)],
            [0.0, 0.0, 0.0, 1.0],
        ]

    @staticmethod
    def scaling(sx, sy, sz):
        return [
            [float(sx), 0.0, 0.0, 0.0],
            [0.0, float(sy), 0.0, 0.0],
            [0.0, 0.0, float(sz), 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]

    @staticmethod
    def rot_x(deg):
        r = math.radians(deg)
        c, s = math.cos(r), math.sin(r)
        return [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, c, -s, 0.0],
            [0.0, s, c, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]

    @staticmethod
    def rot_y(deg):
        r = math.radians(deg)
        c, s = math.cos(r), math.sin(r)
        return [
            [c, 0.0, s, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [-s, 0.0, c, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]

    @staticmethod
    def rot_z(deg):
        r = math.radians(deg)
        c, s = math.cos(r), math.sin(r)
        return [
            [c, -s, 0.0, 0.0],
            [s, c, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]

    @staticmethod
    def rot_axis_p1_p2(p1, p2, deg):
        dx = p2[0] - p1[0]
        dy = p2[1] - p1[1]
        dz = p2[2] - p1[2]
        length = math.sqrt(dx * dx + dy * dy + dz * dz)
        if length < 1e-9 or abs(deg) < 1e-9:
            return Mat4.identity()
        ux, uy, uz = dx / length, dy / length, dz / length
        r = math.radians(deg)
        c = math.cos(r)
        s = math.sin(r)
        t = 1.0 - c
        rot = [
            [t * ux * ux + c, t * ux * uy - s * uz, t * ux * uz + s * uy, 0.0],
            [t * ux * uy + s * uz, t * uy * uy + c, t * uy * uz - s * ux, 0.0],
            [t * ux * uz - s * uy, t * uy * uz + s * ux, t * uz * uz + c, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
        t_to_origin = Mat4.translation(-p1[0], -p1[1], -p1[2])
        t_back = Mat4.translation(p1[0], p1[1], p1[2])
        return Mat4.multiply(t_back, Mat4.multiply(rot, t_to_origin))

    @staticmethod
    def sub3(a, b):
        return (a[0] - b[0], a[1] - b[1], a[2] - b[2])

    @staticmethod
    def dot3(a, b):
        return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]

    @staticmethod
    def cross3(a, b):
        return (
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        )

    @staticmethod
    def normalize3(v):
        n = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
        if n < 1e-12:
            return (0.0, 0.0, 0.0)
        return (v[0] / n, v[1] / n, v[2] / n)

    @staticmethod
    def look_at(eye, target, up):
        f = Mat4.normalize3(Mat4.sub3(target, eye))
        r = Mat4.normalize3(Mat4.cross3(f, up))
        if Mat4.dot3(r, r) < 1e-9:
            alt_up = (0.0, 0.0, 1.0) if abs(f[1]) > 0.9 else (0.0, 1.0, 0.0)
            r = Mat4.normalize3(Mat4.cross3(f, alt_up))
        u = Mat4.cross3(r, f)
        return [
            [r[0], r[1], r[2], -Mat4.dot3(r, eye)],
            [u[0], u[1], u[2], -Mat4.dot3(u, eye)],
            [-f[0], -f[1], -f[2], Mat4.dot3(f, eye)],
            [0.0, 0.0, 0.0, 1.0],
        ]

    @staticmethod
    def perspective(fov_deg, aspect, near, far):
        f = 1.0 / math.tan(math.radians(fov_deg) * 0.5)
        nf = 1.0 / (near - far)
        return [
            [f / aspect, 0.0, 0.0, 0.0],
            [0.0, f, 0.0, 0.0],
            [0.0, 0.0, (far + near) * nf, 2.0 * far * near * nf],
            [0.0, 0.0, -1.0, 0.0],
        ]

    @staticmethod
    def to_numpy(m):
        return np.asarray(m, dtype=np.float64)
