"""Control baseline: upstream MLM3 example TEM autofocus (verbatim copy)."""
import numpy as np
from autoscript_tem_microscope_client.enumerations import CameraType

SKILL = {
    "name": "control_example_autofocus",
    "task": "tem_autofocus",
    "instrument": "TEM",
    "description": "Upstream example: focus the objective lens by minimising image contrast.",
    "parameters": {},
}


def _contrast(m):
    im = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 512, 0.2).data.astype(float)
    im = im[64:-64, 64:-64]
    return im.std() / max(im.mean(), 1e-9)


def run(m, span_um=4.0, steps=9, rounds=3):
    f = m.optics.focusing.tem
    centre, span = f.defocus, span_um * 1e-6
    for _ in range(rounds):
        zs = centre + np.linspace(-span / 2, span / 2, steps)
        cs = []
        for z in zs:
            f.defocus = float(z)
            cs.append(_contrast(m))
        i = int(np.argmin(cs))
        if 0 < i < steps - 1:
            y0, y1, y2 = cs[i - 1], cs[i], cs[i + 1]
            den = y0 - 2 * y1 + y2
            dz = 0.5 * (y0 - y2) / den if den > 0 else 0.0
            centre = float(zs[i] + dz * (zs[1] - zs[0]))
        else:
            centre = float(zs[i])
        span /= 4
    f.defocus = centre
    return {"defocus_m": centre}
