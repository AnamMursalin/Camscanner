import sys
import tkinter as tk
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

from scanner import session
from scanner.adjust import NEUTRAL, apply_adjustments
from scanner.config import ADJUST_RANGES, GLARE_FIX, IMAGE_EXTENSIONS
from scanner.io_utils import InputError, collect_inputs

HANDLE_RADIUS = 9
GRAB_DISTANCE = 28
LOUPE_SIZE = 160
LOUPE_ZOOM = 4
MODE_LABELS = {"original": "Original", "auto": "Auto Enhance", "magic": "Magic Color", "color": "Clean Colour",
               "gray": "Grayscale", "bw": "Black & White", "lighten": "Lighten", "darken": "Darken"}
SLIDER_STEPS = {"exposure": 0.1, "gamma": 0.05}   # other sliders move in whole numbers
ADJUST_LABELS = {"whiten": "Whiten background"}
COLOR_AUTO, COLOR_MANUAL, COLOR_MISSING = "#22c55e", "#f59e0b", "#ef4444"


def fit(image, max_w, max_h):
    h, w = image.shape[:2]
    scale = min(max_w / w, max_h / h)
    size = (max(1, int(w * scale)), max(1, int(h * scale)))
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR), scale


def to_photo(image, max_w, max_h):
    resized, scale = fit(image, max_w, max_h)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB) if resized.ndim == 3 else resized
    return ImageTk.PhotoImage(Image.fromarray(rgb)), scale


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
        self.build_ui()

    def build_ui(self):
        self.root.title("Intelligent Document Scanner")
        self.root.geometry("1400x850")
        self.root.minsize(1150, 600)
        ttk.Style().theme_use("clam")

        bar = ttk.Frame(self.root, padding=6)
        bar.pack(fill="x")
        ttk.Button(bar, text="Open images…", command=self.open_files).pack(side="left")
        ttk.Button(bar, text="Open folder…", command=self.open_folder).pack(side="left", padx=(4, 12))
        ttk.Label(bar, text="Filter:").pack(side="left")
        self.filter_box = ttk.Combobox(bar, values=list(MODE_LABELS.values()), state="readonly", width=14)
        self.filter_box.set(MODE_LABELS[self.mode.get()])
        self.filter_box.bind("<<ComboboxSelected>>", self.on_filter_pick)
        self.filter_box.pack(side="left", padx=4)
        ttk.Separator(bar, orient="vertical").pack(side="left", fill="y", padx=10)
        ttk.Button(bar, text="⟲", width=3, command=lambda: self.rotate(-1)).pack(side="left")
        ttk.Button(bar, text="⟳", width=3, command=lambda: self.rotate(1)).pack(side="left", padx=4)
        ttk.Button(bar, text="Auto corners", command=self.reset_corners).pack(side="left", padx=(8, 0))
        ttk.Button(bar, text="Whole photo", command=self.whole_photo).pack(side="left", padx=4)
        ttk.Separator(bar, orient="vertical").pack(side="left", fill="y", padx=10)
        ttk.Checkbutton(bar, text="Remove glare", variable=self.glare_fix,
                        command=self.on_glare_toggle).pack(side="left")

        body = ttk.Frame(self.root)
        body.pack(fill="both", expand=True)
        side = ttk.Frame(body, padding=6, width=230)
        side.pack(side="left", fill="y")
        ttk.Label(side, text="Pages (PDF order)").pack(anchor="w")
        self.page_list = tk.Listbox(side, width=30, activestyle="none", exportselection=False)
        self.page_list.pack(fill="y", expand=True, pady=4)
        self.page_list.bind("<<ListboxSelect>>", self.on_select)
        row = ttk.Frame(side)
        row.pack(fill="x")
        ttk.Button(row, text="▲ Up", width=7, command=lambda: self.move(-1)).pack(side="left")
        ttk.Button(row, text="▼ Down", width=7, command=lambda: self.move(1)).pack(side="left", padx=3)
        ttk.Button(row, text="✕ Remove", width=9, command=self.remove).pack(side="left")
        export = ttk.LabelFrame(side, text="Export all pages", padding=6)
        export.pack(fill="x", pady=(10, 0))
        ttk.Button(export, text="Export PDF…", command=self.export_pdf).pack(fill="x")
        ttk.Checkbutton(export, text="Searchable PDF (OCR text layer)", variable=self.searchable).pack(anchor="w", pady=4)
        ttk.Button(export, text="Save page images…", command=self.save_images).pack(fill="x")

        views = ttk.Frame(body)
        views.pack(side="left", fill="both", expand=True)
        views.columnconfigure(0, weight=3)
        views.columnconfigure(1, weight=2)
        views.columnconfigure(2, weight=0)
        views.rowconfigure(1, weight=1)
        ttk.Label(views, text="Photo: drag the corners to adjust").grid(row=0, column=0, sticky="w", padx=6)
        ttk.Label(views, text="Scan preview").grid(row=0, column=1, sticky="w", padx=6)
        self.photo_canvas = tk.Canvas(views, bg="#1f2933", highlightthickness=0)
        self.photo_canvas.grid(row=1, column=0, sticky="nsew", padx=6, pady=6)
        self.preview_canvas = tk.Canvas(views, bg="#52606d", highlightthickness=0)
        self.preview_canvas.grid(row=1, column=1, sticky="nsew", padx=6, pady=6)
        self.build_adjust_panel(views)

        self.status = ttk.Label(self.root, text="Open images or a folder to start.", padding=6, anchor="w")
        self.status.pack(fill="x")

        self.photo_canvas.bind("<ButtonPress-1>", self.on_press)
        self.photo_canvas.bind("<B1-Motion>", self.on_drag)
        self.photo_canvas.bind("<ButtonRelease-1>", self.on_release)
        for canvas in (self.photo_canvas, self.preview_canvas):
            canvas.bind("<Configure>", self.schedule_redraw)
        self.root.bind("<Control-o>", lambda e: self.open_files())
        self.root.bind("<Control-e>", lambda e: self.export_pdf())
        self.draw_empty()

    def build_adjust_panel(self, parent):
        panel = ttk.LabelFrame(parent, text="Adjust (this page)", padding=6)
        panel.grid(row=0, column=2, rowspan=2, sticky="ns", padx=(0, 6), pady=6)
        for name, (low, high, neutral) in ADJUST_RANGES.items():
            scale = tk.Scale(panel, from_=low, to=high, resolution=SLIDER_STEPS.get(name, 1), orient="horizontal",
                             label=ADJUST_LABELS.get(name, name.capitalize()), length=190, showvalue=True,
                             highlightthickness=0, command=lambda _value: self.on_adjust())
            scale.set(neutral)
            scale.pack(anchor="w")
            self.sliders[name] = scale
        ttk.Button(panel, text="Reset", command=self.reset_adjustments).pack(fill="x", pady=(6, 2))
        ttk.Button(panel, text="Apply to all pages", command=self.adjust_all).pack(fill="x")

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

    def on_filter_pick(self, _event=None):
        label = self.filter_box.get()
        self.mode.set(next(mode for mode, text in MODE_LABELS.items() if text == label))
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

    def set_status(self, text):
        self.status.config(text=text)

    def run_async(self, work, done, message):
        if self.busy:
            return
        self.busy = True
        self.set_status(message + "…")
        self.root.config(cursor="watch")
        future = self.worker.submit(work)

        def poll():
            if not future.done():
                self.root.after(40, poll)
                return
            self.busy = False
            self.root.config(cursor="")
            try:
                result = future.result()
            except Exception as err:  # noqa: BLE001 -- show any failure to the user instead of a silent crash
                self.set_status(f"Error: {err}")
                messagebox.showerror("Error", str(err))
                return
            done(result)
        poll()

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
        mode = self.mode.get()

        def work():
            loaded, failed = [], []
            for path in paths:
                try:
                    loaded.extend(session.open_pages(path, mode))
                except InputError as err:
                    failed.append(str(err))
            return loaded, failed

        def done(result):
            loaded, failed = result
            first_new = len(self.pages)
            self.pages.extend(loaded)
            session.mark_duplicates(self.pages)
            self.refresh_list()
            if loaded:
                self.select(first_new)
            summary = f"Loaded {len(loaded)} page(s)" + (f", skipped {len(failed)}" if failed else "")
            self.set_status(summary)
            if failed:
                messagebox.showwarning("Some files were skipped", "\n".join(failed))
        self.run_async(work, done, f"Scanning {len(paths)} file(s)")

    def refresh_list(self):
        self.page_list.delete(0, "end")
        for i, page in enumerate(self.pages, 1):
            side = {0: " (left)", 1: " (right)"}.get(page.half, "")
            tags = []
            if page.quality.get("blank"):
                tags.append("blank")
            if page.duplicate_of is not None:
                tags.append(f"same as {page.duplicate_of + 1}")
            mark = " ⚠" if page.warnings else (" ✎" if page.manual else "")
            label = f"{i}. {page.path.name}{side}{mark}" + (f"  [{', '.join(tags)}]" if tags else "")
            self.page_list.insert("end", label)
            if tags:
                self.page_list.itemconfig("end", foreground="#b45309")
        if self.current is not None and self.pages:
            self.page_list.selection_set(self.current)

    def select(self, index):
        self.current = index
        self.page_list.selection_clear(0, "end")
        self.page_list.selection_set(index)
        self.page_list.see(index)
        page = self.page()
        self.show_page_settings(page)
        if page.result_mode != self.mode.get():
            mode = self.mode.get()
            self.run_async(lambda: session.restyle(page, mode), lambda _: self.show_current(), "Applying mode")
        else:
            self.show_current()

    def on_select(self, _event):
        chosen = self.page_list.curselection()
        if chosen and chosen[0] != self.current:
            self.select(chosen[0])

    def show_current(self):
        self.draw_photo()
        self.draw_preview()
        self.describe(self.page())
        self.refresh_list()

    def describe(self, page):
        if page is None:
            return
        det = page.detection
        source = "manual corners" if page.manual else (
            f"detected by {det.method} ({det.confidence:.2f})" if det.found else "page not found")
        text = (f"{page.path.name}  |  {source}  |  paper {page.paper or 'custom'}  |  "
                f"auto-rotated {page.auto_turns * 90}° ({page.orientation_method})  |  skew {page.skew:+.1f}°  |  "
                f"{page.seconds:.1f}s")
        if page.duplicate_of is not None:
            text += f"  |  same page as #{page.duplicate_of + 1}, consider removing it"
        if page.warnings:
            text += "  |  ⚠ " + "; ".join(page.warnings)
        self.set_status(text)

    def draw_empty(self):
        for canvas, text in ((self.photo_canvas, "Open images or a folder to start"),
                             (self.preview_canvas, "The scan appears here")):
            canvas.delete("all")
            canvas.create_text(canvas.winfo_width() // 2 or 300, canvas.winfo_height() // 2 or 300,
                               text=text, fill="#cbd2d9", font=("TkDefaultFont", 13))

    def schedule_redraw(self, _event=None):
        if self.redraw_job:
            self.root.after_cancel(self.redraw_job)
        self.redraw_job = self.root.after(80, lambda: self.show_current() if self.page() else self.draw_empty())

    def draw_photo(self):
        page, canvas = self.page(), self.photo_canvas
        canvas.delete("all")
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
        if page is None or self.busy:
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
            self.run_async(lambda: session.export_pdf(pages, path, mode, searchable),
                           lambda out: self.set_status(f"Saved {len(pages)}-page PDF: {out}"),
                           f"Writing {len(pages)}-page PDF" + (" with OCR" if searchable else ""))

    def save_images(self):
        if not self.pages or self.busy:
            return
        folder = filedialog.askdirectory(title="Choose an output folder")
        if folder:
            pages, mode = list(self.pages), self.mode.get()
            self.run_async(lambda: session.save_pages(pages, folder, mode),
                           lambda saved: self.set_status(f"Saved {len(saved)} image(s) to {folder}"),
                           f"Saving {len(pages)} image(s)")


def main():
    root = tk.Tk()
    app = ScannerApp(root)
    preload = [p for arg in sys.argv[1:] for p in collect_inputs(arg)]
    if preload:
        root.after(200, lambda: app.load_paths(preload))
    root.mainloop()


if __name__ == "__main__":
    main()
