import sys
import threading
import time
import tkinter as tk
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tkinter import filedialog, messagebox

import cv2
import numpy as np
from PIL import Image, ImageTk

from scanner import session
from scanner.adjust import NEUTRAL, apply_adjustments
from scanner.config import ADJUST_RANGES, GLARE_FIX, IMAGE_EXTENSIONS
from scanner.enhance import enhance
from scanner.io_utils import InputError, collect_inputs
from widgets import (BED, BODY, CASE, HEAD, INK, INK_SOFT, ON_BED, ON_BED_SOFT, WARN, Button, FilterStrip,
                     LampLine, LoadingView, PageTray, Slider, fit, to_photo)

HANDLE_RADIUS = 9
GRAB_DISTANCE = 28
LOUPE_SIZE = 160
LOUPE_ZOOM = 4
MODE_LABELS = {"original": "Original", "auto": "Auto Enhance", "magic": "Magic Color", "color": "Clean Colour",
               "gray": "Grayscale", "bw": "Black & White", "lighten": "Lighten", "darken": "Darken"}
SLIDER_STEPS = {"exposure": 0.1, "gamma": 0.05}   # other sliders move in whole numbers
ADJUST_LABELS = {"whiten": "Whiten background"}
COLOR_AUTO, COLOR_MANUAL, COLOR_MISSING = "#22c55e", "#f59e0b", "#ef4444"


class Cancelled(Exception):
    """Raised inside the worker when the user presses Cancel."""


class ScannerApp:
    def __init__(self, root):
        self.root = root
        self.pages = []
        self.current = None
        self.mode = tk.StringVar(value="color")
        self.searchable = tk.BooleanVar(value=False)
        self.glare_fix = tk.BooleanVar(value=GLARE_FIX)
        self.sliders = {}
        self.syncing = False            # True while sliders are set from a page, so that doesn't count as an edit
        self.adjust_job = None
        # one background worker: scans run off the UI thread so the window never freezes
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.busy = False
        self.drag_index = None
        self.view_scale, self.view_offset = 1.0, (0, 0)
        self.photo_ref = self.preview_ref = self.loupe_ref = None
        self.redraw_job = None
        self.thumbs = {}                # id(page) -> (result it was made from, small picture) for the page tray
        self.sampled = None             # straightened page the filter strip currently shows
        self.cancel = threading.Event()
        self.progress = {}              # written by the worker, read by the window (whole dict replaced each time)
        self.build_ui()

    def build_ui(self):
        self.root.title("Intelligent Document Scanner")
        screen_w, screen_h = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
        width, height = min(1400, screen_w - 40), min(850, screen_h - 100)
        self.root.geometry(f"{width}x{height}+{(screen_w - width) // 2}+10")
        self.root.minsize(1040, 600)
        self.root.configure(bg=CASE)
        self.root.protocol("WM_DELETE_WINDOW", self.close)

        header = tk.Frame(self.root, bg=CASE, padx=12, pady=8)
        header.pack(fill="x")
        tk.Label(header, text="Intelligent Document Scanner", bg=CASE, fg=INK, font=(HEAD, 15, "bold")).pack(side="left")
        self.folder_button = Button(header, "Add folder", self.open_folder)
        self.folder_button.pack(side="right", padx=(6, 0))
        self.photos_button = Button(header, "Add photos", self.open_files, primary=True)
        self.photos_button.pack(side="right")
        self.lamp = LampLine(self.root)
        self.lamp.pack(fill="x")

        footer = tk.Frame(self.root, bg=CASE, padx=12, pady=4)
        footer.pack(side="bottom", fill="x")
        self.status = tk.Label(footer, text="Add photos or a folder to start.", bg=CASE, fg=INK_SOFT, font=(BODY, 9),
                               anchor="w")
        self.status.pack(fill="x")
        self.warning = tk.Label(footer, text="", bg=CASE, fg=WARN, font=(BODY, 9), anchor="w")
        self.warning.pack(fill="x")

        body = tk.Frame(self.root, bg=CASE)
        body.pack(fill="both", expand=True)
        self.build_tray(body)
        self.build_controls(body)

        centre = tk.Frame(body, bg=CASE)
        centre.pack(side="left", fill="both", expand=True)
        self.filters = FilterStrip(centre, MODE_LABELS, self.on_filter_pick)
        self.filters.pack(side="bottom", fill="x", pady=(4, 0))
        self.filters.show(self.mode.get())
        self.build_bed(centre)
        self.root.bind("<Control-o>", lambda e: self.open_files())
        self.root.bind("<Control-e>", lambda e: self.export_pdf())
        self.draw_empty()

    def build_tray(self, parent):
        side = tk.Frame(parent, bg=CASE, padx=8, pady=8)
        side.pack(side="left", fill="y")
        self.page_title = tk.Label(side, text="Pages", bg=CASE, fg=INK, font=(HEAD, 11, "bold"), anchor="w")
        self.page_title.pack(fill="x", pady=(0, 4))
        row = tk.Frame(side, bg=CASE)
        row.pack(side="bottom", fill="x", pady=(6, 0))
        for text, command in (("Up", lambda: self.move(-1)), ("Down", lambda: self.move(1)), ("Remove", self.remove)):
            Button(row, text, command, padx=6).pack(side="left", fill="x", expand=True, padx=1)
        self.tray = PageTray(side, self.on_select)
        self.tray.pack(fill="both", expand=True)

    def build_bed(self, parent):
        # the dark scanner bed: the photo lies on the left half and the finished scan on the right half
        self.bed = bed = tk.Frame(parent, bg=BED)
        bed.pack(fill="both", expand=True)
        bed.columnconfigure(0, weight=1, uniform="half")
        bed.columnconfigure(1, weight=1, uniform="half")
        bed.rowconfigure(1, weight=1)
        for column, (title, hint) in enumerate((("Photo", "drag a corner to adjust"), ("Scan", "what will be exported"))):
            head = tk.Frame(bed, bg=BED)
            head.grid(row=0, column=column, sticky="ew", padx=12, pady=(8, 0))
            tk.Label(head, text=title, bg=BED, fg=ON_BED, font=(HEAD, 11, "bold")).pack(side="left")
            tk.Label(head, text=hint, bg=BED, fg=ON_BED_SOFT, font=(BODY, 9)).pack(side="left", padx=8)
        self.photo_canvas = tk.Canvas(bed, width=1, height=1, bg=BED, highlightthickness=0)
        self.photo_canvas.grid(row=1, column=0, sticky="nsew")
        self.preview_canvas = tk.Canvas(bed, width=1, height=1, bg=BED, highlightthickness=0)
        self.preview_canvas.grid(row=1, column=1, sticky="nsew")
        for column, buttons in enumerate(((("Find corners", self.reset_corners), ("Use whole photo", self.whole_photo)),
                                          (("⟲ Turn left", lambda: self.rotate(-1)),
                                           ("⟳ Turn right", lambda: self.rotate(1))))):
            tools = tk.Frame(bed, bg=BED)
            tools.grid(row=2, column=column, pady=(0, 10))
            for text, command in buttons:
                Button(tools, text, command, on_bed=True).pack(side="left", padx=3)
        self.loading = LoadingView(bed, self.cancel_work)
        self.photo_canvas.bind("<ButtonPress-1>", self.on_press)
        self.photo_canvas.bind("<B1-Motion>", self.on_drag)
        self.photo_canvas.bind("<ButtonRelease-1>", self.on_release)
        for canvas in (self.photo_canvas, self.preview_canvas):
            canvas.bind("<Configure>", self.schedule_redraw)

    def build_controls(self, parent):
        side = tk.Frame(parent, bg=CASE, padx=10, pady=8)
        side.pack(side="right", fill="y")
        export = tk.Frame(side, bg=CASE)
        export.pack(side="bottom", fill="x")
        tk.Label(export, text="Export all pages", bg=CASE, fg=INK, font=(HEAD, 11, "bold"), anchor="w").pack(fill="x")
        self.check(export, "Searchable text (OCR)", self.searchable).pack(anchor="w")
        self.pdf_button = Button(export, "Export PDF", self.export_pdf, primary=True)
        self.pdf_button.pack(fill="x", pady=(2, 4))
        self.images_button = Button(export, "Save as images", self.save_images)
        self.images_button.pack(fill="x")
        self.build_adjust_panel(side)

    @staticmethod
    def check(parent, text, variable, command=None):
        return tk.Checkbutton(parent, text=text, variable=variable, command=command or (lambda: None), bg=CASE, fg=INK,
                              activebackground=CASE, activeforeground=INK, selectcolor="white", font=(BODY, 9),
                              bd=0, highlightthickness=1, highlightbackground=CASE, highlightcolor=INK_SOFT)

    def build_adjust_panel(self, parent):
        tk.Label(parent, text="Adjust this page", bg=CASE, fg=INK, font=(HEAD, 11, "bold"), anchor="w").pack(fill="x")
        for name, (low, high, neutral) in ADJUST_RANGES.items():
            slider = Slider(parent, ADJUST_LABELS.get(name, name.capitalize()), low, high, neutral,
                            SLIDER_STEPS.get(name, 1), self.on_adjust)
            slider.pack(fill="x")
            self.sliders[name] = slider
        self.check(parent, "Remove glare", self.glare_fix, self.on_glare_toggle).pack(anchor="w")
        row = tk.Frame(parent, bg=CASE)
        row.pack(fill="x", pady=(2, 8))
        Button(row, "Reset", self.reset_adjustments, padx=6).pack(side="left", fill="x", expand=True, padx=(0, 2))
        Button(row, "Apply to all", self.adjust_all, padx=6).pack(side="left", fill="x", expand=True, padx=(2, 0))

    def slider_values(self):
        values = {}
        for name, scale in self.sliders.items():
            value = scale.get()
            values[name] = int(value) if isinstance(NEUTRAL[name], int) else round(float(value), 2)
        return {k: v for k, v in values.items() if v != NEUTRAL[k]}

    def show_page_settings(self, page):
        self.syncing = True
        for name, scale in self.sliders.items():
            scale.set(page.adjustments.get(name, NEUTRAL[name]))
        self.glare_fix.set(page.glare_fix)
        self.syncing = False

    def on_adjust(self):
        if self.syncing or self.page() is None:
            return
        if self.adjust_job:
            self.root.after_cancel(self.adjust_job)
        # wait until the slider pauses, then redraw only the small preview
        self.adjust_job = self.root.after(60, self.apply_adjust)

    def apply_adjust(self):
        self.adjust_job = None
        page = self.page()
        if page is not None:
            page.adjustments = self.slider_values()
            self.draw_preview()

    def reset_adjustments(self):
        page = self.page()
        if page is not None:
            page.adjustments = {}
            self.show_page_settings(page)
            self.draw_preview()

    def adjust_all(self):
        values = self.slider_values()
        for page in self.pages:
            page.adjustments = dict(values)
        self.set_status(f"Adjustments applied to all {len(self.pages)} page(s)")

    def on_filter_pick(self, mode):
        if self.busy:
            return
        self.mode.set(mode)
        self.filters.show(mode)
        self.on_mode_change()

    def on_glare_toggle(self):
        page = self.page()
        if page is None or self.busy:
            self.glare_fix.set(page.glare_fix if page else GLARE_FIX)
            return
        page.glare_fix = self.glare_fix.get()
        self.reprocess("Removing glare" if page.glare_fix else "Restoring glare")

    def page(self):
        return self.pages[self.current] if self.current is not None and self.pages else None

    def set_status(self, text, warning=""):
        self.status.config(text=text)
        self.warning.config(text=warning)

    def report(self, fraction, title, detail="", image=None, total=1):
        """Called by the worker thread. Tkinter is not thread-safe, so this only stores values for the window to read."""
        if self.cancel.is_set():
            raise Cancelled
        self.progress = {"fraction": fraction, "title": title, "detail": detail, "total": total,
                         "image": image if image is not None else self.progress.get("image")}

    def cancel_work(self):
        self.cancel.set()
        self.loading.cancel_button.config(state="disabled", text="Stopping…")

    def run_async(self, work, done, message, show_progress=False):
        """Run work() off the window's thread. Long jobs show the loading view, short ones the sweeping lamp line."""
        if self.busy:
            return
        self.busy = True
        self.cancel.clear()
        self.progress = {"fraction": 0.0, "title": message, "detail": "", "image": None, "total": 1}
        self.set_status(message + "…")
        self.root.config(cursor="watch")
        main_buttons = (self.photos_button, self.folder_button, self.pdf_button, self.images_button)
        if show_progress:
            self.loading.start()
            for button in main_buttons:
                button.config(state="disabled")
        started = time.perf_counter()
        future = self.worker.submit(work)

        def finish():
            self.busy = False
            self.root.config(cursor="")
            self.lamp.clear()
            self.loading.stop()
            for button in main_buttons:
                button.config(state="normal")

        def poll():
            if not future.done():
                if show_progress:
                    self.loading.render(self.progress)
                elif time.perf_counter() - started > 0.15:
                    self.lamp.animate(time.perf_counter() - started)
                self.root.after(33, poll)
                return
            if show_progress and future.exception() is None and not self.cancel.is_set():
                self.loading.render(self.progress, finished=True)
                self.root.update_idletasks()
            finish()
            try:
                result = future.result()
            except Cancelled:
                self.set_status("Stopped.")
                return
            except Exception as err:  # noqa: BLE001 -- show any failure to the user instead of a silent crash
                self.set_status(f"Error: {err}")
                messagebox.showerror("Error", str(err))
                return
            done(result)
        poll()

    def close(self):
        self.cancel.set()       # a running scan stops at its next step instead of keeping the program alive
        self.root.destroy()

    def open_files(self):
        patterns = " ".join(f"*{ext}" for ext in sorted(IMAGE_EXTENSIONS))
        paths = filedialog.askopenfilenames(title="Open document photos",
                                            filetypes=[("Images", patterns), ("All files", "*")])
        if paths:
            self.load_paths([Path(p) for p in paths])

    def open_folder(self):
        folder = filedialog.askdirectory(title="Open a folder of document photos")
        if folder:
            self.load_paths(collect_inputs(folder))

    def load_paths(self, paths):
        mode, total = self.mode.get(), len(paths)

        def work():
            loaded, failed = [], []
            for i, path in enumerate(paths):
                def progress(fraction, step, image=None, i=i, name=path.name):
                    self.report((i + fraction) / total, f"Photo {i + 1} of {total}", f"{step}: {name}", image, total)
                try:
                    loaded.extend(session.open_pages(path, mode, progress=progress))
                except Cancelled:
                    break       # keep the pages that were already finished
                except InputError as err:
                    failed.append(str(err))
                except Exception as err:  # noqa: BLE001 -- one bad photo must not lose the others
                    failed.append(f"{path.name}: {err}")
            return loaded, failed

        def done(result):
            loaded, failed = result
            first_new = len(self.pages)
            self.pages.extend(loaded)
            session.mark_duplicates(self.pages)
            self.refresh_list()
            if loaded:
                self.select(first_new)
            summary = f"Added {len(loaded)} page(s)" + (f", skipped {len(failed)}" if failed else "")
            self.set_status(summary + (", stopped early" if self.cancel.is_set() else ""))
            if failed:
                messagebox.showwarning("Some files were skipped", "\n".join(failed))
        if paths:
            self.run_async(work, done, "Scanning photos", show_progress=True)
        else:
            self.set_status("That folder has no files in it.")

    def thumbnail(self, page):
        made_from, picture = self.thumbs.get(id(page), (None, None))
        if made_from is not page.result:
            picture = fit(page.result, 46, 60)[0]
            self.thumbs[id(page)] = (page.result, picture)
        return picture

    def refresh_list(self):
        alive = {id(page) for page in self.pages}
        self.thumbs = {key: value for key, value in self.thumbs.items() if key in alive}
        rows = []
        for page in self.pages:
            notes = [{0: "left half", 1: "right half"}[page.half]] if page.half is not None else []
            if page.quality.get("blank"):
                notes.append("blank")
            if page.duplicate_of is not None:
                notes.append(f"same as {page.duplicate_of + 1}")
            warn = bool(page.warnings) or page.duplicate_of is not None
            if page.manual:
                notes.append("edited")
            if not notes and page.warnings:
                notes.append("check this page")
            rows.append({"picture": self.thumbnail(page), "title": page.path.name, "note": ", ".join(notes),
                         "warn": warn})
        self.page_title.config(text=f"Pages ({len(rows)})" if rows else "Pages")
        self.tray.show(rows, self.current)

    def refresh_filters(self):
        page = self.page()
        straight = page.straight if page else None
        if straight is self.sampled:
            return
        self.sampled = straight
        if straight is None:
            self.filters.show(self.mode.get(), {})
            return
        # only the upper part of the page is shown, and at this size all eight filters take a moment, not seconds
        h, w = straight.shape[:2]
        sample = fit(straight[:max(1, int(min(h, 0.8 * w)))], 320, 320)[0]
        self.filters.show(self.mode.get(), {mode: enhance(sample, mode) for mode in MODE_LABELS})

    def select(self, index):
        self.current = index
        page = self.page()
        self.show_page_settings(page)
        if page.result_mode != self.mode.get():
            mode = self.mode.get()
            self.run_async(lambda: session.restyle(page, mode), lambda _: self.show_current(), "Applying mode")
        else:
            self.show_current()

    def on_select(self, index):
        if index != self.current and not self.busy:
            self.select(index)

    def show_current(self):
        self.draw_photo()
        self.draw_preview()
        self.describe(self.page())
        self.refresh_list()
        self.refresh_filters()

    def describe(self, page):
        if page is None:
            return
        det = page.detection
        source = "manual corners" if page.manual else (
            f"detected by {det.method} ({det.confidence:.2f})" if det.found else "page not found")
        text = (f"{page.path.name}  |  {source}  |  paper {page.paper or 'custom'}  |  "
                f"auto-rotated {page.auto_turns * 90}° ({page.orientation_method})  |  skew {page.skew:+.1f}°  |  "
                f"{page.seconds:.1f}s")
        warnings = list(page.warnings)
        if page.duplicate_of is not None:
            warnings.append(f"same page as page {page.duplicate_of + 1}, consider removing it")
        self.set_status(text, "; ".join(warnings))

    def draw_empty(self):
        for canvas, text in ((self.photo_canvas, "Click here to add photos"),
                             (self.preview_canvas, "The clean scan appears here")):
            canvas.delete("all")
            w, h = canvas.winfo_width(), canvas.winfo_height()
            if w < 80 or h < 80:
                continue
            # an empty sheet with corner marks shows where the page will lie
            sheet_h = min(h - 60, (w - 80) * 1.414)
            sheet_w = sheet_h / 1.414
            x0, y0, x1, y1 = (w - sheet_w) / 2, (h - sheet_h) / 2, (w + sheet_w) / 2, (h + sheet_h) / 2
            for x, y, dx, dy in ((x0, y0, 1, 1), (x1, y0, -1, 1), (x1, y1, -1, -1), (x0, y1, 1, -1)):
                canvas.create_line(x + 24 * dx, y, x, y, x, y + 24 * dy, fill=ON_BED_SOFT, width=2)
            canvas.create_text(w / 2, h / 2, text=text, fill=ON_BED, font=(HEAD, 12), width=max(60, sheet_w - 20),
                               justify="center")
        self.photo_canvas.config(cursor="hand2")
        self.refresh_filters()

    def schedule_redraw(self, _event=None):
        if self.redraw_job:
            self.root.after_cancel(self.redraw_job)
        self.redraw_job = self.root.after(80, self.redraw)

    def redraw(self):
        # only the pictures depend on the window size, so the status message is left alone
        if self.page() is None:
            self.draw_empty()
        else:
            self.draw_photo()
            self.draw_preview()

    def draw_photo(self):
        page, canvas = self.page(), self.photo_canvas
        canvas.delete("all")
        canvas.config(cursor="")
        cw, ch = canvas.winfo_width(), canvas.winfo_height()
        self.photo_ref, self.view_scale = to_photo(page.original, cw - 20, ch - 20)
        pw, ph = self.photo_ref.width(), self.photo_ref.height()
        self.view_offset = ((cw - pw) // 2, (ch - ph) // 2)
        canvas.create_image(*self.view_offset, anchor="nw", image=self.photo_ref)
        self.draw_quad()

    def to_view(self, points):
        return points * self.view_scale + np.array(self.view_offset)

    def to_image(self, x, y):
        page = self.page()
        h, w = page.original.shape[:2]
        ix = (x - self.view_offset[0]) / self.view_scale
        iy = (y - self.view_offset[1]) / self.view_scale
        return float(np.clip(ix, 0, w - 1)), float(np.clip(iy, 0, h - 1))

    def draw_quad(self):
        page, canvas = self.page(), self.photo_canvas
        canvas.delete("quad")
        color = COLOR_MANUAL if page.manual else (COLOR_AUTO if page.detection.found else COLOR_MISSING)
        pts = self.to_view(page.corners)
        canvas.create_polygon(*pts.flatten(), outline=color, fill="", width=2, tags="quad")
        for x, y in pts:
            r = HANDLE_RADIUS
            canvas.create_oval(x - r, y - r, x + r, y + r, outline="white", fill=color, width=2, tags="quad")

    def draw_loupe(self, ix, iy):
        page, canvas = self.page(), self.photo_canvas
        half = int(LOUPE_SIZE / (2 * LOUPE_ZOOM * self.view_scale)) + 1
        padded = cv2.copyMakeBorder(page.original, half, half, half, half, cv2.BORDER_CONSTANT, value=(40, 40, 40))
        cx, cy = int(ix) + half, int(iy) + half
        crop = cv2.resize(padded[cy - half:cy + half, cx - half:cx + half], (LOUPE_SIZE, LOUPE_SIZE),
                          interpolation=cv2.INTER_NEAREST)
        mid = LOUPE_SIZE // 2
        cv2.line(crop, (mid, 0), (mid, LOUPE_SIZE), (0, 0, 255), 1)
        cv2.line(crop, (0, mid), (LOUPE_SIZE, mid), (0, 0, 255), 1)
        self.loupe_ref = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)))
        canvas.delete("loupe")
        # show the magnifier in the corner away from the finger so it never hides the point being placed
        x = 10 if ix * self.view_scale > canvas.winfo_width() / 2 else canvas.winfo_width() - LOUPE_SIZE - 10
        canvas.create_image(x, 10, anchor="nw", image=self.loupe_ref, tags="loupe")
        canvas.create_rectangle(x, 10, x + LOUPE_SIZE, 10 + LOUPE_SIZE, outline="white", width=2, tags="loupe")

    def draw_preview(self):
        page, canvas = self.page(), self.preview_canvas
        canvas.delete("all")
        cw, ch = canvas.winfo_width(), canvas.winfo_height()
        small = fit(page.result, cw - 20, ch - 20)[0]
        # sliders are previewed on the screen-sized copy, so they react instantly; export uses full resolution
        self.preview_ref, _ = to_photo(apply_adjustments(small, page.adjustments), cw - 20, ch - 20)
        canvas.create_image(cw // 2, ch // 2, anchor="center", image=self.preview_ref)

    def on_press(self, event):
        page = self.page()
        if self.busy:
            return
        if page is None:
            self.open_files()
            return
        distances = np.linalg.norm(self.to_view(page.corners) - [event.x, event.y], axis=1)
        nearest = int(np.argmin(distances))
        self.drag_index = nearest if distances[nearest] <= GRAB_DISTANCE else None

    def on_drag(self, event):
        if self.drag_index is None:
            return
        page = self.page()
        ix, iy = self.to_image(event.x, event.y)
        page.corners[self.drag_index] = (ix, iy)
        page.manual = True
        self.draw_quad()
        self.draw_loupe(ix, iy)

    def on_release(self, _event):
        if self.drag_index is None:
            return
        self.drag_index = None
        self.photo_canvas.delete("loupe")
        session.set_corners(self.page(), self.page().corners)
        self.reprocess("Applying your corners")

    def reprocess(self, message):
        page, mode = self.page(), self.mode.get()
        if page is not None:
            self.run_async(lambda: session.process(page, mode), lambda _: self.show_current(), message)

    def on_mode_change(self):
        page, mode = self.page(), self.mode.get()
        if page is not None:
            self.run_async(lambda: session.restyle(page, mode), lambda _: self.show_current(),
                           f"Switching to {MODE_LABELS[mode]}")

    def rotate(self, quarter_turns):
        if self.page() is not None and not self.busy:
            session.rotate(self.page(), quarter_turns)
            self.draw_preview()
            self.refresh_list()
            self.refresh_filters()

    def reset_corners(self):
        if self.page() is not None and not self.busy:
            session.reset_corners(self.page())
            self.reprocess("Restoring automatic corners")

    def whole_photo(self):
        if self.page() is not None and not self.busy:
            session.use_whole_photo(self.page())
            self.reprocess("Using the whole photo")

    def move(self, step):
        i = self.current
        if i is None or self.busy or not 0 <= i + step < len(self.pages):
            return
        self.pages[i], self.pages[i + step] = self.pages[i + step], self.pages[i]
        self.current = i + step
        session.mark_duplicates(self.pages)
        self.refresh_list()

    def remove(self):
        if self.current is None or self.busy:
            return
        del self.pages[self.current]
        session.mark_duplicates(self.pages)
        if not self.pages:
            self.current = None
            self.refresh_list()
            self.draw_empty()
            self.set_status("All pages removed.")
            return
        self.select(min(self.current, len(self.pages) - 1))

    def export_pdf(self):
        if not self.pages or self.busy:
            return
        path = filedialog.asksaveasfilename(title="Save PDF", defaultextension=".pdf",
                                            initialfile="scan.pdf", filetypes=[("PDF", "*.pdf")])
        if path:
            pages, mode, searchable = list(self.pages), self.mode.get(), self.searchable.get()
            self.run_async(lambda: session.export_pdf(pages, path, mode, searchable, self.export_progress(len(pages))),
                           lambda out: self.set_status(f"Saved {len(pages)}-page PDF: {out}"),
                           f"Writing {len(pages)}-page PDF" + (" with OCR" if searchable else ""), show_progress=True)

    def export_progress(self, total):
        return lambda fraction, step, image=None: self.report(fraction, "Exporting", step, image, total)

    def save_images(self):
        if not self.pages or self.busy:
            return
        folder = filedialog.askdirectory(title="Choose an output folder")
        if folder:
            pages, mode = list(self.pages), self.mode.get()
            self.run_async(lambda: session.save_pages(pages, folder, mode, self.export_progress(len(pages))),
                           lambda saved: self.set_status(f"Saved {len(saved)} image(s) to {folder}"),
                           f"Saving {len(pages)} image(s)", show_progress=True)


def main():
    root = tk.Tk()
    app = ScannerApp(root)
    preload = [p for arg in sys.argv[1:] for p in collect_inputs(arg)]
    if preload:
        root.after(200, lambda: app.load_paths(preload))
    root.mainloop()


if __name__ == "__main__":
    main()
