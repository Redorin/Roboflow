"""
Helmet Detection GUI
====================
Run: python helmetdetection_gui.py
Requires: pip install inference-sdk opencv-python pillow
"""

import tkinter as tk
from tkinter import filedialog, messagebox
import threading
import json
from pathlib import Path
from PIL import Image, ImageTk, ImageDraw, ImageFont
import io
import sys

# ── Credentials ───────────────────────────────────────────────────────────────
API_KEY     = "99duzQIXuhXGXxu6keFb"
WORKSPACE   = "redorins-workspace"
WORKFLOW_ID = "motorcycle-helmet-detection-1779375570898"
API_URL     = "https://serverless.roboflow.com"
# ─────────────────────────────────────────────────────────────────────────────

# ── Colours ───────────────────────────────────────────────────────────────────
BG_DARK     = "#0d0f14"
BG_PANEL    = "#151820"
BG_CARD     = "#1c2030"
ACCENT      = "#00e5ff"
ACCENT2     = "#ff3d5a"
TEXT_BRIGHT = "#eef2ff"
TEXT_DIM    = "#6b7499"
GREEN       = "#00e676"
RED         = "#ff3d5a"
BORDER      = "#252a3d"

CLASS_COLORS_PIL = {
    "with helmet":    (0, 230, 118),
    "helmet":         (0, 230, 118),
    "without helmet": (255, 61, 90),
    "no helmet":      (255, 61, 90),
    "_default":       (0, 229, 255),
}

def get_pil_color(label: str):
    lbl = label.lower()
    for key, col in CLASS_COLORS_PIL.items():
        if key in lbl:
            return col
    return CLASS_COLORS_PIL["_default"]


# ── Detection logic ───────────────────────────────────────────────────────────

def extract_predictions(result):
    data = result[0] if isinstance(result, list) else result
    for key in ("predictions", "output", "outputs", "results"):
        if key in data:
            value = data[key]
            if isinstance(value, list):
                return value
            if isinstance(value, dict):
                for v in value.values():
                    if isinstance(v, list):
                        return v
    return []


def draw_boxes_pil(pil_image: Image.Image, predictions: list) -> Image.Image:
    img = pil_image.copy().convert("RGBA")
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    try:
        font_label = ImageFont.truetype("arialbd.ttf", 15)
        font_conf  = ImageFont.truetype("arial.ttf",   13)
    except Exception:
        font_label = ImageFont.load_default()
        font_conf  = font_label

    for pred in predictions:
        label      = pred.get("class", pred.get("label", "unknown"))
        confidence = pred.get("confidence", 0)
        cx, cy     = pred.get("x", 0), pred.get("y", 0)
        bw, bh     = pred.get("width", 0), pred.get("height", 0)

        x1 = int(cx - bw / 2)
        y1 = int(cy - bh / 2)
        x2 = int(cx + bw / 2)
        y2 = int(cy + bh / 2)

        color = get_pil_color(label)
        color_a = color + (220,)
        fill_a  = color + (30,)

        # Box fill
        draw.rectangle([x1, y1, x2, y2], fill=fill_a, outline=color_a, width=2)

        # Rounded tag background
        tag_text = f"  {label.upper()}  {confidence*100:.0f}%"
        bbox     = draw.textbbox((0, 0), tag_text, font=font_label)
        tw       = bbox[2] - bbox[0]
        th       = bbox[3] - bbox[1]
        pad      = 6
        tag_x1   = x1
        tag_y1   = max(y1 - th - pad * 2, 0)
        tag_x2   = x1 + tw + pad * 2
        tag_y2   = tag_y1 + th + pad * 2
        draw.rectangle([tag_x1, tag_y1, tag_x2, tag_y2],
                       fill=color + (230,))
        draw.text((tag_x1 + pad, tag_y1 + pad), tag_text,
                  fill=(10, 12, 20), font=font_label)

    img = Image.alpha_composite(img, overlay)
    return img.convert("RGB")


# ── Main App ──────────────────────────────────────────────────────────────────

class HelmetApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Helmet Detection System")
        self.geometry("1100x720")
        self.minsize(900, 600)
        self.configure(bg=BG_DARK)

        self._pil_original  = None
        self._pil_annotated = None
        self._tk_image      = None
        self._show_original = False
        self._predictions   = []

        self._build_ui()

    # ── UI ────────────────────────────────────────────────────────────────────

    def _build_ui(self):
        # ── Header bar ────────────────────────────────────────────────────────
        header = tk.Frame(self, bg=BG_PANEL, height=64)
        header.pack(fill="x", side="top")
        header.pack_propagate(False)

        tk.Label(header, text="⬡", font=("Courier", 22, "bold"),
                 bg=BG_PANEL, fg=ACCENT).pack(side="left", padx=(20, 8), pady=14)
        tk.Label(header, text="HELMET  DETECTION", font=("Courier", 16, "bold"),
                 bg=BG_PANEL, fg=TEXT_BRIGHT).pack(side="left", pady=14)
        tk.Label(header, text="ROBOFLOW SERVERLESS  ·  POWERED BY CV",
                 font=("Courier", 9), bg=BG_PANEL, fg=TEXT_DIM).pack(side="right", padx=20)

        # ── Body ──────────────────────────────────────────────────────────────
        body = tk.Frame(self, bg=BG_DARK)
        body.pack(fill="both", expand=True, padx=16, pady=(12, 16))

        # Left sidebar
        sidebar = tk.Frame(body, bg=BG_PANEL, width=240)
        sidebar.pack(side="left", fill="y", padx=(0, 12))
        sidebar.pack_propagate(False)
        self._build_sidebar(sidebar)

        # Right — image canvas + log
        right = tk.Frame(body, bg=BG_DARK)
        right.pack(side="left", fill="both", expand=True)

        # Canvas card
        canvas_card = tk.Frame(right, bg=BG_CARD, bd=0,
                               highlightthickness=1,
                               highlightbackground=BORDER)
        canvas_card.pack(fill="both", expand=True)

        self.canvas = tk.Canvas(canvas_card, bg=BG_CARD,
                                highlightthickness=0, cursor="crosshair")
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", self._on_canvas_resize)

        self._draw_placeholder()

        # Log strip
        log_frame = tk.Frame(right, bg=BG_PANEL, height=120,
                             highlightthickness=1,
                             highlightbackground=BORDER)
        log_frame.pack(fill="x", pady=(10, 0))
        log_frame.pack_propagate(False)

        tk.Label(log_frame, text="CONSOLE OUTPUT", font=("Courier", 8, "bold"),
                 bg=BG_PANEL, fg=TEXT_DIM).pack(anchor="w", padx=12, pady=(8, 0))

        self.log_text = tk.Text(log_frame, bg=BG_PANEL, fg=ACCENT,
                                font=("Courier", 10), bd=0,
                                highlightthickness=0, state="disabled",
                                wrap="word")
        self.log_text.pack(fill="both", expand=True, padx=12, pady=(4, 10))
        self.log_text.tag_config("green",  foreground=GREEN)
        self.log_text.tag_config("red",    foreground=RED)
        self.log_text.tag_config("accent", foreground=ACCENT)
        self.log_text.tag_config("dim",    foreground=TEXT_DIM)

        self._log("System ready. Load an image to begin.", "accent")

    def _build_sidebar(self, parent):
        pad = dict(padx=16)

        tk.Label(parent, text="CONTROLS", font=("Courier", 9, "bold"),
                 bg=BG_PANEL, fg=TEXT_DIM).pack(anchor="w", padx=16, pady=(20, 10))

        # Upload button
        self.btn_upload = self._sidebar_btn(
            parent, "📂  LOAD IMAGE", self._pick_image, ACCENT)

        tk.Frame(parent, bg=BORDER, height=1).pack(fill="x", padx=16, pady=16)

        # Confidence slider
        tk.Label(parent, text="CONFIDENCE THRESHOLD",
                 font=("Courier", 8, "bold"), bg=BG_PANEL, fg=TEXT_DIM
                 ).pack(anchor="w", **pad, pady=(0, 4))

        self.conf_var = tk.DoubleVar(value=0.35)
        self.conf_label = tk.Label(parent, text="35%",
                                   font=("Courier", 20, "bold"),
                                   bg=BG_PANEL, fg=TEXT_BRIGHT)
        self.conf_label.pack(anchor="w", padx=16)

        slider = tk.Scale(parent, from_=0.10, to=0.95,
                          resolution=0.05, orient="horizontal",
                          variable=self.conf_var,
                          command=self._on_conf_change,
                          bg=BG_PANEL, fg=TEXT_DIM,
                          activebackground=ACCENT,
                          troughcolor=BG_DARK,
                          highlightthickness=0, bd=0,
                          showvalue=False, length=200)
        slider.pack(padx=16, pady=(0, 16))

        tk.Frame(parent, bg=BORDER, height=1).pack(fill="x", padx=16, pady=0)

        # Detect button
        self.btn_detect = self._sidebar_btn(
            parent, "🔍  RUN DETECTION", self._run_detection, ACCENT2,
            state="disabled")

        # Toggle button
        self.btn_toggle = self._sidebar_btn(
            parent, "👁  TOGGLE ORIGINAL", self._toggle_view, "#7c83ff",
            state="disabled")

        # Save button
        self.btn_save = self._sidebar_btn(
            parent, "💾  SAVE RESULT", self._save_result, "#00e676",
            state="disabled")

        tk.Frame(parent, bg=BORDER, height=1).pack(fill="x", padx=16, pady=16)

        # Stats panel
        tk.Label(parent, text="DETECTIONS", font=("Courier", 9, "bold"),
                 bg=BG_PANEL, fg=TEXT_DIM).pack(anchor="w", padx=16, pady=(0, 8))

        self.stat_frame = tk.Frame(parent, bg=BG_PANEL)
        self.stat_frame.pack(fill="x", padx=16)

        self.stat_with    = self._stat_row(self.stat_frame, "With Helmet",    GREEN)
        self.stat_without = self._stat_row(self.stat_frame, "Without Helmet", RED)
        self.stat_total   = self._stat_row(self.stat_frame, "Total",          ACCENT)

    def _sidebar_btn(self, parent, text, cmd, color, state="normal"):
        btn = tk.Button(parent, text=text,
                        font=("Courier", 10, "bold"),
                        bg=BG_DARK, fg=color,
                        activebackground=color,
                        activeforeground=BG_DARK,
                        bd=0, padx=16, pady=10,
                        cursor="hand2", state=state,
                        relief="flat", command=cmd,
                        highlightthickness=1,
                        highlightbackground=color)
        btn.pack(fill="x", padx=16, pady=(10, 0))
        btn.bind("<Enter>", lambda e, b=btn, c=color: b.config(bg=c, fg=BG_DARK))
        btn.bind("<Leave>", lambda e, b=btn, c=color: b.config(bg=BG_DARK, fg=c))
        return btn

    def _stat_row(self, parent, label, color):
        row = tk.Frame(parent, bg=BG_PANEL)
        row.pack(fill="x", pady=2)
        tk.Label(row, text="●", font=("Courier", 10),
                 bg=BG_PANEL, fg=color).pack(side="left")
        tk.Label(row, text=f" {label}", font=("Courier", 9),
                 bg=BG_PANEL, fg=TEXT_DIM).pack(side="left")
        val = tk.Label(row, text="—", font=("Courier", 11, "bold"),
                       bg=BG_PANEL, fg=color)
        val.pack(side="right")
        return val

    # ── Canvas helpers ────────────────────────────────────────────────────────

    def _draw_placeholder(self):
        self.canvas.delete("all")
        w = self.canvas.winfo_width()  or 800
        h = self.canvas.winfo_height() or 460
        cx, cy = w // 2, h // 2
        self.canvas.create_rectangle(cx-80, cy-80, cx+80, cy+80,
                                     outline=BORDER, width=2, dash=(6, 4))
        self.canvas.create_text(cx, cy-10, text="📂",
                                font=("Courier", 32), fill=TEXT_DIM)
        self.canvas.create_text(cx, cy+40, text="Load an image to begin",
                                font=("Courier", 11), fill=TEXT_DIM)

    def _display_image(self, pil_img: Image.Image):
        cw = self.canvas.winfo_width()  or 800
        ch = self.canvas.winfo_height() or 460
        img = pil_img.copy()
        img.thumbnail((cw, ch), Image.LANCZOS)
        self._tk_image = ImageTk.PhotoImage(img)
        self.canvas.delete("all")
        self.canvas.create_image(cw // 2, ch // 2,
                                 anchor="center", image=self._tk_image)

    def _on_canvas_resize(self, event):
        if self._pil_annotated and not self._show_original:
            self._display_image(self._pil_annotated)
        elif self._pil_original and self._show_original:
            self._display_image(self._pil_original)
        elif not self._pil_original:
            self._draw_placeholder()

    # ── Actions ───────────────────────────────────────────────────────────────

    def _pick_image(self):
        path = filedialog.askopenfilename(
            title="Select an Image",
            filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp *.webp"),
                       ("All files", "*.*")]
        )
        if not path:
            return
        try:
            self._pil_original  = Image.open(path).convert("RGB")
            self._pil_annotated = None
            self._predictions   = []
            self._show_original = False
            self._display_image(self._pil_original)
            self._set_btn(self.btn_detect, "normal")
            self._set_btn(self.btn_toggle, "disabled")
            self._set_btn(self.btn_save,   "disabled")
            self._update_stats([])
            self._log(f"Loaded: {Path(path).name}", "accent")
            self._log(f"Size: {self._pil_original.width} × {self._pil_original.height} px", "dim")
        except Exception as exc:
            messagebox.showerror("Error", f"Could not open image:\n{exc}")

    def _run_detection(self):
        if not self._pil_original:
            return
        self._set_btn(self.btn_detect, "disabled")
        self._log("Sending to Roboflow API …", "accent")
        thread = threading.Thread(target=self._detect_thread, daemon=True)
        thread.start()

    def _detect_thread(self):
        try:
            from inference_sdk import InferenceHTTPClient
            import tempfile, os

            client = InferenceHTTPClient(api_url=API_URL, api_key=API_KEY)

            # Save PIL image to temp file for the SDK
            with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
                tmp_path = tmp.name
                self._pil_original.save(tmp_path, "JPEG", quality=95)

            result = client.run_workflow(
                workspace_name=WORKSPACE,
                workflow_id=WORKFLOW_ID,
                images={"image": tmp_path},
                use_cache=True,
            )
            os.unlink(tmp_path)

            predictions = extract_predictions(result)
            conf_thresh = self.conf_var.get()
            predictions = [p for p in predictions
                           if p.get("confidence", 1) >= conf_thresh]

            self._predictions   = predictions
            self._pil_annotated = draw_boxes_pil(self._pil_original, predictions)

            self.after(0, self._on_detection_done, predictions)

        except ImportError:
            self.after(0, self._log,
                       "✗ inference-sdk not installed. Run: pip install inference-sdk", "red")
            self.after(0, self._set_btn, self.btn_detect, "normal")
        except Exception as exc:
            self.after(0, self._log, f"✗ API error: {exc}", "red")
            self.after(0, self._set_btn, self.btn_detect, "normal")

    def _on_detection_done(self, predictions):
        self._display_image(self._pil_annotated)
        self._update_stats(predictions)
        self._set_btn(self.btn_detect, "normal")
        self._set_btn(self.btn_toggle, "normal")
        self._set_btn(self.btn_save,   "normal")

        total = len(predictions)
        self._log(f"✓ Detection complete — {total} object(s) found", "green")
        counts = {}
        for p in predictions:
            lbl = p.get("class", p.get("label", "unknown"))
            counts[lbl] = counts.get(lbl, 0) + 1
        for lbl, n in sorted(counts.items()):
            conf_avg = sum(
                p.get("confidence", 0) for p in predictions
                if p.get("class", p.get("label")) == lbl
            ) / n * 100
            tag = "green" if "with" in lbl.lower() or lbl.lower() == "helmet" else "red"
            self._log(f"  {lbl}: {n}  (avg conf {conf_avg:.0f}%)", tag)

    def _toggle_view(self):
        if not self._pil_original or not self._pil_annotated:
            return
        self._show_original = not self._show_original
        img = self._pil_original if self._show_original else self._pil_annotated
        self._display_image(img)
        label = "SHOW DETECTED" if self._show_original else "👁  TOGGLE ORIGINAL"
        self.btn_toggle.config(text=label)

    def _save_result(self):
        if not self._pil_annotated:
            return
        path = filedialog.asksaveasfilename(
            title="Save Annotated Image",
            defaultextension=".jpg",
            filetypes=[("JPEG", "*.jpg"), ("PNG", "*.png")]
        )
        if path:
            self._pil_annotated.save(path, quality=95)
            self._log(f"💾 Saved → {Path(path).name}", "green")

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _on_conf_change(self, val):
        pct = int(float(val) * 100)
        self.conf_label.config(text=f"{pct}%")

    def _update_stats(self, predictions):
        with_h    = sum(1 for p in predictions
                        if "with" in p.get("class", p.get("label","")).lower()
                        or p.get("class","").lower() == "helmet")
        without_h = sum(1 for p in predictions
                        if "without" in p.get("class", p.get("label","")).lower()
                        or "no helmet" in p.get("class","").lower())
        self.stat_with.config(   text=str(with_h)    if predictions else "—")
        self.stat_without.config(text=str(without_h) if predictions else "—")
        self.stat_total.config(  text=str(len(predictions)) if predictions else "—")

    def _log(self, msg, tag=""):
        self.log_text.config(state="normal")
        self.log_text.insert("end", f"› {msg}\n", tag)
        self.log_text.see("end")
        self.log_text.config(state="disabled")

    def _set_btn(self, btn, state):
        btn.config(state=state)


# ── Entry ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    app = HelmetApp()
    app.mainloop()