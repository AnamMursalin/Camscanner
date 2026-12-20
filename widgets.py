"""Look and custom widgets of the desktop app: the scanner-bed theme, sliders, filter strip, page tray, loading view."""
import sys
import time
import tkinter as tk

import cv2
from PIL import Image, ImageTk

# theme: a dark green scanner bed inside a pale case; lamp yellow is used only for the main action,
# the current selection and the moving scan light
CASE, CASE_EDGE, CASE_HOVER = "#e7ece5", "#c6d0c6", "#d5ded4"
BED, BED_LINE, BED_HOVER, BED_DEEP = "#17322c", "#3b5a52", "#4c6f65", "#0d211d"
INK, INK_SOFT, ON_BED, ON_BED_SOFT = "#15251f", "#51635b", "#eef4ef", "#a9beb5"
LAMP, LAMP_HOVER = "#ffcf33", "#ffdd6b"
WARN = "#9a3412"

if sys.platform == "win32":
    HEAD, BODY = "Bahnschrift", "Segoe UI"
else:
    HEAD = BODY = "DejaVu Sans"


def fit(image, max_w, max_h):
    h, w = image.shape[:2]
    scale = min(max_w / w, max_h / h)
    size = (max(1, int(w * scale)), max(1, int(h * scale)))
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR), scale


def to_tk(image):
    return ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB) if image.ndim == 3 else image))


def to_photo(image, max_w, max_h):
    resized, scale = fit(image, max_w, max_h)
    return to_tk(resized), scale


def shorten(text, limit):
    # keep both ends: the start names the document and the end usually holds the page number
    if len(text) <= limit:
        return text
    head = (limit - 1) * 2 // 3
    return text[:head] + "…" + text[-(limit - 1 - head):]


class Button(tk.Button):
    def __init__(self, parent, text, command, primary=False, on_bed=False, **options):
        if primary:
            self.normal, self.hover, ink = LAMP, LAMP_HOVER, INK
        elif on_bed:
            self.normal, self.hover, ink = BED_LINE, BED_HOVER, ON_BED
        else:
            self.normal, self.hover, ink = CASE_HOVER, CASE_EDGE, INK
        style = {"bg": self.normal, "fg": ink, "activebackground": self.hover, "activeforeground": ink,
                 "disabledforeground": ON_BED_SOFT if on_bed else "#7b8a82", "relief": "flat", "bd": 0, "padx": 10, "pady": 5, "cursor": "hand2",
                 "font": (HEAD, 10, "bold" if primary else "normal"), "highlightthickness": 1,
                 "highlightbackground": self.normal, "highlightcolor": ink}
        super().__init__(parent, text=text, command=command, **{**style, **options})
        self.bind("<Enter>", lambda _e: self["state"] == "normal" and self.config(bg=self.hover))
        self.bind("<Leave>", lambda _e: self.config(bg=self.normal))


class Slider(tk.Canvas):
    """Compact slider filled from its neutral value. Arrow keys nudge it, double-click resets it."""
    HEIGHT, PAD = 37, 8

    def __init__(self, parent, label, low, high, neutral, step, command):
        super().__init__(parent, height=self.HEIGHT, width=200, bg=CASE, highlightthickness=1, takefocus=1,
                         highlightbackground=CASE, highlightcolor=INK_SOFT, cursor="hand2")
        self.label, self.low, self.high, self.neutral, self.step = label, low, high, neutral, step
        self.command, self.value = command, neutral
        self.bind("<Configure>", lambda _e: self.draw())
        self.bind("<ButtonPress-1>", self.on_mouse)
        self.bind("<B1-Motion>", self.on_mouse)
        self.bind("<Double-Button-1>", lambda _e: self.change(self.neutral))
        for key, direction in (("<Left>", -1), ("<Right>", 1), ("<Down>", -1), ("<Up>", 1)):
            self.bind(key, lambda _e, d=direction: self.change(self.value + d * self.step))

    def get(self):
        return self.value

    def set(self, value):
        value = min(self.high, max(self.low, round(value / self.step) * self.step))
        self.value = int(round(value)) if self.step >= 1 else round(value, 2)
        self.draw()

    def change(self, value):
        before = self.value
        self.set(value)
        if self.value != before:
            self.command()

    def track(self):
        return self.PAD, max(self.PAD + 1, self.winfo_width() - self.PAD)

    def to_x(self, value):
        left, right = self.track()
        return left + (value - self.low) / (self.high - self.low) * (right - left)

    def on_mouse(self, event):
        self.focus_set()
        left, right = self.track()
        self.change(self.low + (event.x - left) / (right - left) * (self.high - self.low))

    def draw(self):
        self.delete("all")
        left, right = self.track()
        edited, y = self.value != self.neutral, 27
        self.create_text(left, 10, text=self.label, anchor="w", fill=INK, font=(BODY, 9))
        shown = f"{self.value:+d}" if isinstance(self.value, int) and self.low < 0 and edited else f"{self.value:g}"
        self.create_text(right, 10, text=shown, anchor="e", fill=INK if edited else INK_SOFT,
                         font=(HEAD, 9, "bold" if edited else "normal"))
        self.create_line(left, y, right, y, fill=CASE_EDGE, width=3)
        x, zero = self.to_x(self.value), self.to_x(self.neutral)
        self.create_line(zero, y - 4, zero, y + 5, fill=INK_SOFT)
        if edited:
            self.create_line(zero, y, x, y, fill=INK, width=3)
        self.create_oval(x - 6, y - 6, x + 6, y + 6, fill=LAMP if edited else "white", outline=INK)


class FilterStrip(tk.Canvas):
    """Every filter shown on the current page, so the user compares results instead of names."""
    HEIGHT = 92

    def __init__(self, parent, labels, command):
        super().__init__(parent, height=self.HEIGHT, width=1, bg=CASE, highlightthickness=1, takefocus=1,
                         highlightbackground=CASE, highlightcolor=INK_SOFT, cursor="hand2")
        self.labels, self.command = labels, command
        self.selected, self.samples, self.refs = None, {}, []
        self.bind("<Configure>", lambda _e: self.draw())
        self.bind("<ButtonPress-1>", self.on_click)
        self.bind("<Left>", lambda _e: self.step(-1))
        self.bind("<Right>", lambda _e: self.step(1))

    def show(self, selected, samples=None):
        self.selected = selected
        if samples is not None:
            self.samples = samples
        self.draw()

    def tile_width(self):
        return self.winfo_width() / len(self.labels)

    def on_click(self, event):
        self.focus_set()
        index = min(len(self.labels) - 1, max(0, int(event.x / self.tile_width())))
        self.command(list(self.labels)[index])

    def step(self, direction):
        modes = list(self.labels)
        index = modes.index(self.selected) + direction
        if 0 <= index < len(modes):
            self.command(modes[index])

    def draw(self):
        self.delete("all")
        self.refs = []
        width, picture_h = self.tile_width(), self.HEIGHT - 28
        if width < 20:
            return
        for i, (mode, label) in enumerate(self.labels.items()):
            x0, x1, chosen = int(i * width) + 4, int((i + 1) * width) - 4, mode == self.selected
            sample = self.samples.get(mode)
            if sample is None:
                self.create_rectangle(x0, 5, x1, 5 + picture_h, fill=CASE_HOVER, outline="")
            else:
                w = max(1, x1 - x0)
                picture, _ = fit(sample, w, 10 ** 6)
                self.refs.append(to_tk(picture[:picture_h]))
                self.create_image(x0, 5, anchor="nw", image=self.refs[-1])
            self.create_rectangle(x0, 5, x1, 5 + picture_h, outline=INK if chosen else CASE_EDGE,
                                  width=2 if chosen else 1)
            if chosen:
                self.create_rectangle(x0, 5 + picture_h, x1, self.HEIGHT - 2, fill=LAMP, outline="")
            self.create_text((x0 + x1) / 2, self.HEIGHT - 12, text=label, fill=INK,
                             font=(HEAD, 9, "bold" if chosen else "normal"))


class PageTray(tk.Frame):
    """Scrollable stack of scanned pages in PDF order. Each row is a dict: picture, title, note, warn."""
    ROW = 72

    def __init__(self, parent, command):
        super().__init__(parent, bg=CASE)
        self.command, self.rows, self.current, self.refs = command, [], None, []
        self.canvas = tk.Canvas(self, width=186, height=1, bg=CASE, highlightthickness=1, takefocus=1,
                                highlightbackground=CASE, highlightcolor=INK_SOFT, yscrollincrement=12)
        self.bar = tk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.canvas.config(yscrollcommand=self.bar.set)
        self.canvas.pack(side="left", fill="both", expand=True)
        self.canvas.bind("<ButtonPress-1>", self.on_click)
        self.canvas.bind("<Up>", lambda _e: self.step(-1))
        self.canvas.bind("<Down>", lambda _e: self.step(1))
        self.canvas.bind("<MouseWheel>", lambda e: self.scroll(-3 if e.delta > 0 else 3))
        self.canvas.bind("<Button-4>", lambda _e: self.scroll(-3))
        self.canvas.bind("<Button-5>", lambda _e: self.scroll(3))
        self.canvas.bind("<Configure>", lambda _e: self.draw())

    def overflow(self):
        return len(self.rows) * self.ROW > self.canvas.winfo_height()

    def scroll(self, units):
        if self.overflow():
            self.canvas.yview_scroll(units, "units")

    def on_click(self, event):
        self.canvas.focus_set()
        index = int(self.canvas.canvasy(event.y) // self.ROW)
        if 0 <= index < len(self.rows):
            self.command(index)

    def step(self, direction):
        if self.current is not None and 0 <= self.current + direction < len(self.rows):
            self.command(self.current + direction)

    def show(self, rows, current):
        moved = current != self.current or len(rows) != len(self.rows)
        self.rows, self.current = rows, current
        self.draw()
        if moved and current is not None and rows and self.overflow():
            total, height = len(rows) * self.ROW, self.canvas.winfo_height()
            top = self.canvas.canvasy(0)
            if not top <= current * self.ROW <= top + height - self.ROW:
                self.canvas.yview_moveto(max(0, current * self.ROW - height / 2) / total)

    def draw(self):
        canvas = self.canvas
        canvas.delete("all")
        self.refs = []
        width = canvas.winfo_width()
        canvas.config(scrollregion=(0, 0, width, max(len(self.rows) * self.ROW, canvas.winfo_height())))
        if self.overflow():
            self.bar.pack(side="right", fill="y")
        else:
            self.bar.pack_forget()
        if not self.rows:
            canvas.create_text(10, 12, anchor="nw", width=160, fill=INK_SOFT, font=(BODY, 9),
                               text="Scanned pages stack up here in PDF order.")
        for i, row in enumerate(self.rows):
            y, chosen = i * self.ROW, i == self.current
            if chosen:
                canvas.create_rectangle(0, y + 2, width, y + self.ROW - 2, fill="white", outline="")
                canvas.create_rectangle(0, y + 2, 5, y + self.ROW - 2, fill=LAMP, outline="")
            self.refs.append(to_tk(row["picture"]))
            canvas.create_image(36, y + self.ROW / 2, image=self.refs[-1])
            canvas.create_text(68, y + 12, anchor="nw", text=f"Page {i + 1}", fill=INK, font=(HEAD, 10, "bold"))
            canvas.create_text(68, y + 29, anchor="nw", text=shorten(row["title"], 17), fill=INK_SOFT, font=(BODY, 8))
            canvas.create_text(68, y + 45, anchor="nw", text=row["note"], font=(BODY, 8),
                               fill=WARN if row["warn"] else INK_SOFT)


class LampLine(tk.Canvas):
    """Thin light under the header that sweeps during short jobs such as changing a filter."""

    def __init__(self, parent):
        super().__init__(parent, height=4, bg=BED, highlightthickness=0)

    def animate(self, seconds):
        self.delete("all")
        width = self.winfo_width()
        x = (seconds * 0.9 % 1.3 - 0.3) * width
        self.create_rectangle(x, 0, x + 0.3 * width, 4, fill=LAMP, outline="")

    def clear(self):
        self.delete("all")


class LoadingView(tk.Canvas):
    """Covers the bed while photos load: the current photo under a moving scan light, and a true progress bar."""
    BAR_H = 16

    def __init__(self, parent, on_cancel):
        super().__init__(parent, bg=BED, highlightthickness=0)
        self.cancel_button = Button(self, "Cancel", on_cancel, on_bed=True, padx=18)
        self.image = self.photo = None
        self.shown, self.started, self.size = 0.0, 0.0, None

    def start(self):
        self.image = self.photo = None
        self.shown, self.started = 0.0, time.perf_counter()
        self.cancel_button.config(state="normal", text="Cancel")
        self.place(relx=0, rely=0, relwidth=1, relheight=1)
        tk.Misc.lift(self)      # Canvas.lift would raise a drawing item, not the widget

    def stop(self):
        self.place_forget()
        self.image = self.photo = None

    def render(self, state, finished=False):
        width, height = self.winfo_width(), self.winfo_height()
        if width < 50 or height < 50:
            return
        # ease towards the real value so the bar glides, but never ahead of the work that is done
        self.shown = 1.0 if finished else self.shown + (state["fraction"] - self.shown) * 0.25
        photo_h = max(40, height - 190)
        if state["image"] is not None and (state["image"] is not self.image or self.size != (width, height)):
            self.image, self.size = state["image"], (width, height)
            self.photo, _ = to_photo(self.image, width - 80, photo_h)
        self.delete("all")
        middle = width / 2
        if self.photo is not None:
            pw, ph = self.photo.width(), self.photo.height()
            top = 24 + (photo_h - ph) / 2
            self.create_image(middle, top, anchor="n", image=self.photo)
            phase = (time.perf_counter() - self.started) / 1.4 % 2
            y = top + ph * (phase if phase < 1 else 2 - phase)
            left, right = middle - pw / 2 - 12, middle + pw / 2 + 12
            self.create_line(left, y, right, y, fill=LAMP, width=9, stipple="gray25")
            self.create_line(left, y, right, y, fill=LAMP, width=3)
        bar_w = min(540, width - 80)
        x0, x1, y0 = middle - bar_w / 2, middle + bar_w / 2, height - 98
        self.create_text(x0, y0 - 34, anchor="w", text=state["title"], fill=ON_BED, font=(HEAD, 13, "bold"))
        self.create_text(x1, y0 - 34, anchor="e", text=f"{int(self.shown * 100 + 0.5)}%", fill=LAMP,
                         font=(HEAD, 18, "bold"))
        self.create_text(x0, y0 - 13, anchor="w", text=shorten(state["detail"], int(bar_w / 7)), fill=ON_BED_SOFT,
                         font=(BODY, 9))
        self.create_rectangle(x0, y0, x1, y0 + self.BAR_H, fill=BED_DEEP, outline=BED_LINE)
        if self.shown > 0.002:
            self.create_rectangle(x0 + 2, y0 + 2, x0 + 2 + (bar_w - 4) * self.shown, y0 + self.BAR_H - 2, fill=LAMP,
                                  outline="")
        # one tick per photo, like a ruler, so the bar also shows how many are left
        if 1 < state["total"] <= 60:
            for i in range(1, state["total"]):
                x = x0 + bar_w * i / state["total"]
                self.create_line(x, y0 + self.BAR_H + 3, x, y0 + self.BAR_H + 8, fill=ON_BED_SOFT)
        self.create_window(middle, height - 36, window=self.cancel_button)
