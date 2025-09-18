#!/usr/bin/env python3
"""
Redaction Scanner – Simple Tkinter UI

What it does
------------
• Lets you choose a directory of images (incl. multi‑page TIFFs).
• Runs your black‑box redaction detector on each image.
• Shows live progress, a results table, and summary metrics.
• Exports results to CSV.

Requirements
------------
python>=3.9, opencv-python, numpy

Run
---
python3 redaction_gui.py

Notes
-----
• Double‑click a row to open the file in your OS default viewer.
• Accuracy is computed using your file‑name heuristic (prefixes 'redacted_' and 'sentences').
"""

import os
import sys
import csv
import queue
import threading
import subprocess
from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

# ----------------------------
#  Your detection utilities
# ----------------------------

def to_gray_u8(img: np.ndarray) -> np.ndarray:
    if img is None:
        return img
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if img.dtype == np.uint16:
        return (img >> 8).astype(np.uint8)  # keep black level
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    return img


def load_pages(path: str):
    ok, pages = cv2.imreadmulti(path, flags=cv2.IMREAD_UNCHANGED)
    if ok and pages:
        return [to_gray_u8(p) for p in pages if p is not None]
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    return [to_gray_u8(img)] if img is not None else []


def is_black_box_present(
    image: np.ndarray,
    *,
    min_box_px: int = 12,           # min width/height (px)
    min_area_frac: float = 0.0003,  # vs image area (tune 0.00015–0.0005)
    fill_ratio: float = 0.70,       # 0.77–0.80 recommended from your samples
    ar_low: float = 0.03,           # allow very long strips
    ar_high: float = 50.0,
    close_kernel: int = 5           # 0 to disable; 5–7 typical
) -> bool:
    if image is None or image.size == 0:
        return False

    H, W = image.shape
    img = cv2.GaussianBlur(image, (3, 3), 0)

    # Dark→white with Otsu
    _, bin_inv = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)

    # Fill pinholes, merge tiny gaps at edges
    if close_kernel > 0:
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (close_kernel, close_kernel))
        bin_inv = cv2.morphologyEx(bin_inv, cv2.MORPH_CLOSE, k, iterations=1)

    num, labels, stats, _ = cv2.connectedComponentsWithStats(bin_inv, connectivity=8)
    img_area = H * W

    for i in range(1, num):  # skip background
        x, y, w, h, area = stats[i]
        if w < min_box_px or h < min_box_px:
            continue
        if area < (min_area_frac * img_area):
            continue
        ar = w / float(h)
        if ar < ar_low or ar > ar_high:
            continue
        rect_area = w * h
        fill = area / rect_area
        if fill >= fill_ratio:
            return True
    return False


# ----------------------------
#  App data and worker
# ----------------------------

SUPPORTED_EXTS = (".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp")

@dataclass
class Result:
    filename: str
    has_redaction: bool


def iter_image_files(folder: str, extensions: Tuple[str, ...]) -> List[str]:
    try:
        entries = os.listdir(folder)
    except Exception as e:
        raise RuntimeError(f"Cannot list directory: {e}")
    return [
        os.path.join(folder, f)
        for f in entries
        if f.lower().endswith(extensions)
    ]


class ScannerWorker(threading.Thread):
    def __init__(self, folder: str, params: dict, exts: Tuple[str, ...], out_q: queue.Queue, stop_evt: threading.Event):
        super().__init__(daemon=True)
        self.folder = folder
        self.params = params
        self.exts = exts
        self.out_q = out_q
        self.stop_evt = stop_evt

    def run(self):
        try:
            files = iter_image_files(self.folder, self.exts)
            total = len(files)
            self.out_q.put(("meta", {"total": total}))
            for idx, path in enumerate(sorted(files)):
                if self.stop_evt.is_set():
                    break
                try:
                    pages = load_pages(path)
                    has_redaction = any(is_black_box_present(p, **self.params) for p in pages)
                    self.out_q.put(("row", Result(filename=os.path.basename(path), has_redaction=has_redaction)))
                except Exception as e:
                    self.out_q.put(("error", os.path.basename(path), str(e)))
                finally:
                    self.out_q.put(("progress", idx + 1, total))
            self.out_q.put(("done", None))
        except Exception as e:
            self.out_q.put(("fatal", str(e)))


# ----------------------------
#  Tkinter UI
# ----------------------------

class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Redaction Scanner")
        self.geometry("900x700")
        self.minsize(820, 520)

        self.queue = queue.Queue()
        self.stop_evt = threading.Event()
        self.worker: threading.Thread | None = None
        self.results: list[Result] = []

        self._build_ui()
        self._poll_queue()

    # UI construction
    def _build_ui(self):
        # Top frame: path + browse
        top = ttk.Frame(self, padding=10)
        top.pack(fill=tk.X)

        ttk.Label(top, text="Image folder:").pack(side=tk.LEFT)
        self.dir_var = tk.StringVar()
        self.dir_entry = ttk.Entry(top, textvariable=self.dir_var)
        self.dir_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=6)
        ttk.Button(top, text="Browse…", command=self.on_browse).pack(side=tk.LEFT)

        # Params frame
        params = ttk.LabelFrame(self, text="Detection parameters", padding=10)
        params.pack(fill=tk.X, padx=10, pady=(0, 8))

        self.min_box_px = tk.IntVar(value=12)
        self.min_area_frac = tk.DoubleVar(value=0.0003)
        self.fill_ratio = tk.DoubleVar(value=0.70)
        self.ar_low = tk.DoubleVar(value=0.03)
        self.ar_high = tk.DoubleVar(value=50.0)
        self.close_kernel = tk.IntVar(value=5)

        # Parameter descriptions for UI (simplified)
        param_descriptions = [
            ("min_box_px", self.min_box_px, "Smallest box size. Bigger = ignore tiny boxes."),
            ("min_area_frac", self.min_area_frac, "Smallest area (0-1). Bigger = ignore small stuff."),
            ("fill_ratio", self.fill_ratio, "How full a box must be (0-1). Bigger = only solid boxes."),
            ("ar_low", self.ar_low, "Skinniest box allowed. Bigger = ignore flat boxes."),
            ("ar_high", self.ar_high, "Longest box allowed. Smaller = ignore long boxes."),
            ("close_kernel", self.close_kernel, "How much to merge close boxes. Bigger = more merging."),
        ]

        def add_param(row, label, var, desc, width=10):
            ttk.Label(params, text=label).grid(row=row, column=0, sticky=tk.W, pady=2)
            ttk.Entry(params, textvariable=var, width=width).grid(row=row, column=1, sticky=tk.W)
            ttk.Label(params, text=desc, foreground="#555", font=("", 9)).grid(row=row, column=2, sticky=tk.W, padx=(8,0))

        for i, (label, var, desc) in enumerate(param_descriptions):
            add_param(i, label, var, desc)

        # Buttons row
        btns = ttk.Frame(self)
        btns.pack(fill=tk.X, padx=10)
        self.run_btn = ttk.Button(btns, text="Run scan", command=self.on_run)
        self.run_btn.pack(side=tk.LEFT)
        self.stop_btn = ttk.Button(btns, text="Stop", command=self.on_stop, state=tk.DISABLED)
        self.stop_btn.pack(side=tk.LEFT, padx=(6, 0))
        ttk.Button(btns, text="Export CSV", command=self.on_export).pack(side=tk.LEFT, padx=(12, 0))
        ttk.Button(btns, text="Open Folder", command=self.on_open_folder).pack(side=tk.LEFT, padx=(6, 0))

        # Progress + status
        prog = ttk.Frame(self)
        prog.pack(fill=tk.X, padx=10, pady=(6, 6))
        self.pb = ttk.Progressbar(prog, mode="determinate")
        self.pb.pack(fill=tk.X)
        self.status_var = tk.StringVar(value="Idle")
        ttk.Label(prog, textvariable=self.status_var).pack(anchor=tk.W)

        # Results table
        table_fr = ttk.Frame(self)
        table_fr.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 10))

        cols = ("file", "redaction")
        self.tree = ttk.Treeview(table_fr, columns=cols, show="headings", height=12)
        self.tree.heading("file", text="File")
        self.tree.heading("redaction", text="Has redaction")
        self.tree.column("file", width=560, anchor=tk.W)
        self.tree.column("redaction", width=130, anchor=tk.CENTER)
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.tree.bind("<Double-1>", self.on_row_open)

        vsb = ttk.Scrollbar(table_fr, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscroll=vsb.set)
        vsb.pack(side=tk.RIGHT, fill=tk.Y)

        # Summary
        self.summary_var = tk.StringVar(value="")
        summ = ttk.LabelFrame(self, text="Summary", padding=10)
        summ.pack(fill=tk.X, padx=10, pady=(0, 10))
        ttk.Label(summ, textvariable=self.summary_var, justify=tk.LEFT).pack(anchor=tk.W)

    # Event handlers
    def on_browse(self):
        path = filedialog.askdirectory(title="Choose image folder")
        if path:
            self.dir_var.set(path)

    def on_run(self):
        folder = self.dir_var.get().strip()
        if not folder:
            messagebox.showwarning("Missing folder", "Please choose an image folder.")
            return
        if not os.path.isdir(folder):
            messagebox.showerror("Invalid folder", f"Not a directory:\n{folder}")
            return
        # Clear previous
        for i in self.tree.get_children():
            self.tree.delete(i)
        self.results.clear()
        self.summary_var.set("")
        self.pb.config(value=0, maximum=100)

        params = dict(
            min_box_px=self.min_box_px.get(),
            min_area_frac=self.min_area_frac.get(),
            fill_ratio=self.fill_ratio.get(),
            ar_low=self.ar_low.get(),
            ar_high=self.ar_high.get(),
            close_kernel=self.close_kernel.get(),
        )

        self.stop_evt.clear()
        self.run_btn.config(state=tk.DISABLED)
        self.stop_btn.config(state=tk.NORMAL)
        self.status_var.set("Scanning…")

        self.worker = ScannerWorker(folder, params, SUPPORTED_EXTS, self.queue, self.stop_evt)
        self.worker.start()

    def on_stop(self):
        self.stop_evt.set()
        self.status_var.set("Stopping…")

    def on_export(self):
        if not self.results:
            messagebox.showinfo("No data", "Run a scan first.")
            return
        path = filedialog.asksaveasfilename(
            title="Export results to CSV",
            defaultextension=".csv",
            filetypes=[("CSV", ".csv")],
            initialfile="redaction_results.csv",
        )
        if not path:
            return
        try:
            with open(path, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["filename", "has_redaction"])
                for r in self.results:
                    w.writerow([r.filename, r.has_redaction])
            messagebox.showinfo("Export complete", f"Saved to:\n{path}")
        except Exception as e:
            messagebox.showerror("Export failed", str(e))

    def on_open_folder(self):
        folder = self.dir_var.get().strip()
        if not os.path.isdir(folder):
            return
        if sys.platform.startswith("darwin"):
            subprocess.call(["open", folder])
        elif os.name == "nt":
            os.startfile(folder)
        else:
            subprocess.call(["xdg-open", folder])

    def on_row_open(self, event):
        sel = self.tree.selection()
        if not sel:
            return
        item = self.tree.item(sel[0])
        filename = item["values"][0]
        folder = self.dir_var.get().strip()
        path = os.path.join(folder, filename)
        if not os.path.exists(path):
            return
        if sys.platform.startswith("darwin"):
            subprocess.call(["open", path])
        elif os.name == "nt":
            os.startfile(path)
        else:
            subprocess.call(["xdg-open", path])

    # Queue polling
    def _poll_queue(self):
        try:
            while True:
                kind, *payload = self.queue.get_nowait()
                if kind == "meta":
                    total = payload[0]["total"]
                    self.pb.config(value=0, maximum=max(total, 1))
                elif kind == "row":
                    r: Result = payload[0]
                    self.results.append(r)
                    self.tree.insert("", tk.END, values=(r.filename, "Yes" if r.has_redaction else "No"))
                elif kind == "progress":
                    done, total = payload
                    self.pb.config(value=done, maximum=max(total, 1))
                    self.status_var.set(f"Processed {done}/{total}")
                elif kind == "error":
                    fname, msg = payload
                    self.tree.insert("", tk.END, values=(f"{fname} (error)", msg))
                elif kind == "fatal":
                    msg = payload[0]
                    messagebox.showerror("Error", msg)
                    self._finish()
                elif kind == "done":
                    self._finish()
                self.queue.task_done()
        except queue.Empty:
            pass
        self.after(100, self._poll_queue)

    def _finish(self):
        self.stop_evt.set()
        self.run_btn.config(state=tk.NORMAL)
        self.stop_btn.config(state=tk.DISABLED)
        self.status_var.set("Done")
        self._update_summary()

    def _update_summary(self):
        if not self.results:
            self.summary_var.set("No files processed.")
            return
        total = len(self.results)
        redac = sum(1 for r in self.results if r.has_redaction)
        plain = total - redac
        # Heuristic accuracy using prefixes
        true_redacted = sum(1 for r in self.results if r.filename.startswith("redacted_"))
        true_plain = sum(1 for r in self.results if r.filename.startswith("sentences"))
        correct = sum(
            (r.filename.startswith("redacted_") and r.has_redaction) or
            (r.filename.startswith("sentences") and not r.has_redaction)
            for r in self.results
        )
        acc_str = f"Model accuracy: {correct/total:.2%} ({correct}/{total})" if total else ""

        missed = sorted(r.filename for r in self.results if r.filename.startswith("redacted_") and not r.has_redaction)
        falsep = [r.filename for r in self.results if r.filename.startswith("sentences") and r.has_redaction]

        lines = [
            f"Total files: {total}",
            f"Count redacted: {redac}",
            f"Count plain: {plain}",
            acc_str,
        ]
        if missed:
            lines.append("")
            lines.append("Missed redaction examples:")
            lines.extend(f"  • {m}" for m in missed[:10])
            if len(missed) > 10:
                lines.append(f"  … and {len(missed)-10} more")
        if falsep:
            lines.append("")
            lines.append("False positives:")
            lines.extend(f"  • {f}" for f in falsep[:10])
            if len(falsep) > 10:
                lines.append(f"  … and {len(falsep)-10} more")
        self.summary_var.set("\n".join([s for s in lines if s]))


def main():
    app = App()
    app.mainloop()


if __name__ == "__main__":
    main()
