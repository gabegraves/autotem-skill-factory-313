"""Step through the recorded C2 experiment and run the supplied skill on a new Chrome twin."""

import argparse
import json
import queue
import textwrap
import threading
import tkinter as tk
from functools import lru_cache

import numpy as np
from check_c2_signal import HISTORY, PAIRS, inspect_pair
from matplotlib.font_manager import FontProperties, findfont
from PIL import Image, ImageDraw, ImageFont, ImageTk

from autotem.compliance import MicroscopeProxy, get_captured_frames, get_proxy_trace
from autotem.evaluator import _load_skill_module, discover_skills
from autotem.paths import REPO_ROOT, ensure_vendor_paths
from autotem.twin_manager import TwinServer

TASK = "center_c2_aperture"
FACTORY = REPO_ROOT / "results/factory/factory_v2_c2_3role" / TASK
BLUE, INK, GRAY = "#124da1", "#152330", "#526375"


def evaluate(port, events):
    """Keep truth on the evaluation side. The viewer only observes the proxy and result."""
    ensure_vendor_paths()
    from mlm3 import skills

    path, compliance = discover_skills(REPO_ROOT / "skills")[TASK]
    if not compliance["ok"]:
        raise ValueError(compliance)
    skill, _ = _load_skill_module(path)
    with TwinServer(
        engine="chrome", port=port, link_port=port + 1, workbench_port=port + 2
    ):
        m = skills.connect(port)
        try:
            params, truth = skills.prepare(m, TASK, 1)
            proxy = MicroscopeProxy(
                m, capture_frames=True, max_captured_frames=32, full_resolution=True
            )
            events.put(("camera", proxy))
            result = skill.run(proxy, **params)
            passed, check = skills.check(m, TASK, params, truth, result)
            events.put(("grade", (passed, check, result)))
        finally:
            m.disconnect()


@lru_cache
def face(size, weight):
    prop = FontProperties(
        family=["Liberation Sans", "Arial", "DejaVu Sans"], weight=weight
    )
    return ImageFont.truetype(findfont(prop), size)


class Demo:
    def __init__(self, root, port):
        self.root, self.port = root, port
        self.scale = min(
            root.winfo_screenwidth() / 1280, (root.winfo_screenheight() - 80) / 720
        )
        self.canvas = tk.Canvas(
            root,
            width=self.px(1280),
            height=self.px(720),
            bg="white",
            highlightthickness=0,
        )
        self.canvas.pack()
        self.info = json.loads((HISTORY / "c2_signal/record.json").read_text())[
            "aperture_error"
        ]
        self.records = [
            json.loads(row)
            for row in (FACTORY / "factory_log.jsonl").read_text().splitlines()
        ]
        with np.load(HISTORY / "c2_signal/frames.npz", allow_pickle=False) as archive:
            self.pairs = {k: archive[k] for k in PAIRS}
        self.events = queue.SimpleQueue()
        self.running = False
        self.camera = self.grade = self.error = None
        self.tab = self.setting = self.repair = 0
        self.last_count = 0
        self.draw()
        self.poll()

    def px(self, v):
        return round(v * self.scale)

    def label(self, x, y, text, size=22, color=INK, weight="normal", anchor="w"):
        # Tk builds without Xft otherwise substitute a low-resolution bitmap font.
        font = face(self.px(size), weight)
        width = round(font.getlength(text)) + 6
        img = Image.new("RGBA", (width, self.px(size * 1.7)))
        ImageDraw.Draw(img).text(
            (3, img.height // 2), text, font=font, fill=color, anchor="lm"
        )
        photo = ImageTk.PhotoImage(img)
        self.images.append(photo)
        self.canvas.create_image(self.px(x), self.px(y), image=photo, anchor=anchor)

    def choices(self, y, labels, field, width):
        for i, name in enumerate(labels):
            x, selected = 42 + i * (width + 10), getattr(self, field) == i
            tag = f"{field}{i}"
            self.canvas.create_rectangle(
                *map(self.px, (x, y - 21, x + width, y + 21)),
                fill=BLUE if selected else "#edf2f7",
                outline="",
                tags=tag,
            )
            self.label(
                x + width / 2,
                y,
                name,
                20,
                "white" if selected else INK,
                "bold",
                "center",
            )
            self.canvas.addtag_withtag(tag, self.canvas.find_all()[-1])
            self.canvas.tag_bind(
                tag, "<Enter>", lambda e: self.canvas.config(cursor="hand2")
            )
            self.canvas.tag_bind(
                tag, "<Leave>", lambda e: self.canvas.config(cursor="")
            )
            self.canvas.tag_bind(
                tag, "<Button-1>", lambda e, n=i: self.select(field, n)
            )

    def select(self, field, i):
        if field == "launch":
            if self.running:
                return
            self.running, self.camera, self.grade, self.error = True, None, None, None
            self.last_count = 0
            threading.Thread(target=self.worker).start()
        else:
            setattr(self, field, i)
        self.draw()

    def worker(self):
        try:
            evaluate(self.port, self.events)
        except Exception as exc:
            self.events.put(("error", str(exc)))
            raise
        finally:
            self.events.put(("running", False))

    def poll(self):
        changed = False
        while not self.events.empty():
            key, val = self.events.get()
            setattr(self, key, val)
            changed = True
        if self.camera:
            count = len(get_captured_frames(self.camera))
            changed |= count != self.last_count
            self.last_count = count
        if changed and self.tab == 2:
            self.draw()
        self.root.after(50, self.poll)

    def image(self, x, y, side, image):
        thumb = ImageTk.PhotoImage(
            image.resize((self.px(side), self.px(side)), Image.Resampling.LANCZOS)
        )
        self.images.append(thumb)
        self.canvas.create_image(self.px(x), self.px(y), image=thumb, anchor="nw")

    def draw(self):
        self.canvas.config(cursor="")
        self.canvas.delete("all")
        self.images = []
        self.label(42, 40, "AutoTEM    /    Second condenser aperture", 31, INK, "bold")
        self.label(1238, 40, "EDMORE   ·   simulation", 21, GRAY, anchor="e")
        self.choices(
            103, ["Beam shift", "Factory history", "Run procedure"], "tab", 198
        )
        self.canvas.create_line(
            *map(self.px, (42, 147, 1238, 147)), fill="#b6c3d0", width=self.px(1)
        )
        (self.control, self.history, self.run_view)[self.tab]()

    def control(self):
        self.label(
            1238, 103, "Recorded control   /   earlier simulator", 20, GRAY, anchor="e"
        )
        self.choices(
            194, ["0 µm", "10 µm", "20 µm", "Beam off", "Restored"], "setting", 146
        )
        key = PAIRS[self.setting]
        pair = self.pairs[key]
        means, distance, _ = inspect_pair(pair)
        for i, frame in enumerate(pair):
            x = 42 + 389 * i
            self.label(x, 253, f"Intensity   {(0.35, 0.85)[i]:.2f}", 21, GRAY)
            pixels = np.clip(255 * np.sqrt(frame.clip(0) / 2000), 0, 255).astype(
                "uint8"
            )
            self.image(x, 278, 345, Image.fromarray(pixels))
            self.label(x, 650, f"{means[i]:,.2f} counts / pixel", 22)
        for j, (k, v) in enumerate(
            [
                ("Centroid separation", f"{distance:.2f} px"),
                ("Aperture error", f"{self.info[key]:.3f}"),
                ("Detector", "512 × 512 px"),
            ]
        ):
            self.label(845, 300 + j * 121, k, 22, GRAY)
            self.label(845, 350 + j * 121, v, 36, BLUE if j == 0 else INK, "bold")

    def history(self):
        self.label(
            1238, 103, "Recorded development   /   Python twin", 20, GRAY, anchor="e"
        )
        self.choices(194, ["First repair", "Second repair"], "repair", 198)
        r = self.records[self.repair + 1]
        self.label(42, 258, r["attempt_id"] + ".py", 26, INK, "bold")
        self.label(42, 316, "Code generator", 21, GRAY)
        self.label(42, 353, "GPT-6.3 Astra", 28)
        self.label(42, 422, "Initial checks", 21, GRAY)
        ok = r["stage1_smoke_pass"]
        self.label(
            42, 460, "Passed" if ok else "Failed", 31, BLUE if ok else "#a53516", "bold"
        )
        self.label(
            42, 530, "Development pass rate" if ok else "Recorded failure", 21, GRAY
        )
        self.label(
            42,
            570,
            f"{r['dev_pass_rate']:.0%}   /   6 starts"
            if ok
            else "Aperture outside tolerance",
            27,
        )
        if not ok:
            self.label(490, 258, "Camera frames from the failed test", 23, GRAY)
            im = Image.open(
                FACTORY / "failure_frames" / r["attempt_id"] / f"{TASK}_seed1.png"
            )
            for i in range(6):
                x, y = 68 + 545 * (i % 3), 99 + 493 * (i // 3)
                self.image(
                    490 + (i % 3) * 236,
                    293 + (i // 3) * 187,
                    173,
                    im.crop((x, y, x + 412, y + 412)),
                )
        else:
            self.label(490, 258, "Revised Python file   /   opening comments", 23, GRAY)
            lines = (FACTORY / (r["attempt_id"] + ".py")).read_text().splitlines()[6:10]
            for i, line in enumerate(textwrap.wrap(" ".join(lines), 57)):
                self.label(490, 326 + i * 45, line, 24)

    def run_view(self):
        self.label(
            1238,
            103,
            "Current skill   /   Chrome twin   /   start 1",
            20,
            GRAY,
            anchor="e",
        )
        self.launch = -1
        self.choices(
            194, ["Running…" if self.running else "Start new run"], "launch", 198
        )
        self.label(278, 194, "skills/center_c2_aperture.py", 22, GRAY)
        if self.error:
            self.label(42, 293, self.error[:95], 21, "#a53516")
            return
        frames = get_captured_frames(self.camera) if self.camera else []
        if not frames:
            self.label(
                42,
                329,
                "Preparing the simulated microscope…"
                if self.running
                else "Ready for acquisition",
                31,
            )
            return

        def view(frame):
            a = frame["array"]
            return Image.fromarray(
                (255 * np.clip(a / max(1, np.percentile(a, 99.98)), 0, 1)).astype(
                    "uint8"
                )
            )

        self.image(42, 245, 406, view(frames[-1]))
        self.label(488, 276, f"BM-Ceta    /    Frame {len(frames)}", 27, INK, "bold")
        for i, frame in enumerate(frames[-7:]):
            self.image(488 + i * 106, 315, 96, view(frame))
        if self.grade:
            passed, check, _result = self.grade
            self.label(488, 478, "Normalized aperture error", 22, GRAY)
            self.label(
                488,
                532,
                f"{check['start']:.5f}   →   {check['end']:.6f}",
                37,
                INK,
                "bold",
            )
            self.label(
                488,
                607,
                ("PASS" if passed else "FAIL") + "    /    Limit 0.01",
                28,
                BLUE if passed else "#a53516",
                "bold",
            )
        else:
            self.label(488, 486, "Acquiring camera images", 27, BLUE)
            self.label(
                488,
                537,
                f"{get_proxy_trace(self.camera)['n_calls']} AutoScript operations",
                23,
                GRAY,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=29661)
    args = parser.parse_args()
    window = tk.Tk()
    window.title("AutoTEM")
    Demo(window, args.port)
    window.mainloop()
