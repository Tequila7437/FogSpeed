import math

W_SCALE, H_SCALE = (1.15, 1.2)
CAM_FRONT = {
    "W": 800,
    "H": 450,
    "cx": 413.294057390699,
    "cy": 234.99233131122904,
    "fovx_deg": 65.12158487224077,
    "fovy_deg": 39.515728607991626,
    "rect_down": 0.3,
}


def cam_from_info(info, rect_down=0.3):
    ci = info["cam_params"]["CAM_FRONT"]["intrinsic"]
    return {
        "W": ci["W"],
        "H": ci["H"],
        "cx": ci["cx"],
        "cy": ci["cy"],
        "fovx_deg": math.degrees(ci["fovx"]),
        "fovy_deg": math.degrees(ci["fovy"]),
        "rect_down": rect_down,
    }


def project_box(ego_box, obj_box, cam=CAM_FRONT, w_scale=W_SCALE, h_scale=H_SCALE):
    fx = cam["W"] / (2 * math.tan(math.radians(cam["fovx_deg"]) / 2))
    fy = cam["H"] / (2 * math.tan(math.radians(cam["fovy_deg"]) / 2))
    ex, ey, ez, _, _, _, epsi = [float(x) for x in ego_box[:7]]
    ox, oy, oz, w, l, h, opsi = [float(x) for x in obj_box[:7]]
    c, s = (math.cos(epsi), math.sin(epsi))
    co, so = (math.cos(opsi), math.sin(opsi))
    U, V, Z = ([], [], [])
    for dl in (-l / 2, l / 2):
        for dw in (-w * w_scale / 2, w * w_scale / 2):
            for dh in (0.0, h * h_scale):
                px, py, pz = (ox + dl * co - dw * so, oy + dl * so + dw * co, oz + dh)
                dx, dy, dz = (px - ex, py - ey, pz - ez)
                fwd = c * dx + s * dy
                left = -s * dx + c * dy
                xc, yc, zc = (-left, -dz - cam["rect_down"], fwd)
                if zc < 0.5:
                    return None
                U.append(cam["cx"] + fx * xc / zc)
                V.append(cam["cy"] + fy * yc / zc)
                Z.append(zc)
    return (min(U), min(V), max(U), max(V), min(Z))
