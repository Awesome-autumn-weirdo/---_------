import tkinter as tk
from tkinter import filedialog, ttk, messagebox
from PIL import Image, ImageTk
import cv2
import numpy as np
from ultralytics import YOLO
import threading
import time

MODEL_PATH = "runs/train/electronics_exp/weights/best.pt"
DEFAULT_IMG_MAX_SIZE = (800, 600)


class DetectorBackend:
    def __init__(self, model_path=MODEL_PATH):
        self.model = YOLO(model_path)

    def predict(self, frame, imgsz=640, conf=0.25):
        results = self.model.predict(frame, imgsz=imgsz, conf=conf, verbose=False)
        return results[0]


class DetectorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("YOLO Detector")
        self.backend = DetectorBackend()

        self.video_cap = None
        self.video_running = False
        self.current_frame = None
        self.current_annotated = None
        self.fps = 0

        self._build_ui()

    # ---------------- UI ----------------
    def _build_ui(self):
        top = tk.Frame(self.root)
        top.pack(side="top", fill="x", padx=6, pady=6)

        tk.Button(top, text="Load Image", command=self.load_image).pack(side="left")
        tk.Button(top, text="Load Video", command=self.load_video).pack(side="left")
        tk.Button(top, text="Quit", command=self.on_close).pack(side="right")

        main = tk.Frame(self.root)
        main.pack(fill="both", expand=True)

        # image panel
        self.panel = tk.Label(main, bg="black")
        self.panel.pack(side="left", fill="both", expand=True, padx=6, pady=6)

        # side panel
        right = tk.Frame(main, width=300)
        right.pack(side="right", fill="y", padx=6, pady=6)

        tk.Label(right, text="Detections:").pack(anchor="nw")

        self.tree = ttk.Treeview(
            right,
            columns=("class", "conf", "bbox"),
            show="headings",
            height=30
        )
        self.tree.heading("class", text="Class")
        self.tree.heading("conf", text="Conf")
        self.tree.heading("bbox", text="BBox")

        self.tree.column("class", width=120)
        self.tree.column("conf", width=60)
        self.tree.column("bbox", width=200)

        self.tree.pack(fill="both", expand=True)

    # ---------------- Image loading ----------------
    def load_image(self):
        path = filedialog.askopenfilename(
            filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp")]
        )
        if not path:
            return

        img_bgr = cv2.imread(path)
        if img_bgr is None:
            messagebox.showerror("Error", "Cannot load image.")
            return

        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        res = self.backend.predict(img_rgb)

        annotated = self.draw_results(img_rgb, res)
        self.show_image(annotated)
        self._update_tree(res)

    # ---------------- Video loading ----------------
    def load_video(self):
        path = filedialog.askopenfilename(
            filetypes=[("Video", "*.mp4 *.avi *.mov *.mkv")]
        )
        if not path:
            return

        self.video_cap = cv2.VideoCapture(path)
        if not self.video_cap.isOpened():
            messagebox.showerror("Error", "Cannot open video")
            return

        self.video_running = True
        threading.Thread(target=self._video_loop, daemon=True).start()

    def _video_loop(self):
        last = time.time()
        while self.video_running and self.video_cap.isOpened():
            ret, frame = self.video_cap.read()
            if not ret:
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = self.backend.predict(rgb)
            annotated = self.draw_results(rgb, res)

            now = time.time()
            self.fps = 1 / (now - last + 1e-6)
            last = now

            self.show_image(annotated)
            self._update_tree(res)

        if self.video_cap:
            self.video_cap.release()
        self.video_running = False

    # ---------------- Drawing results ----------------
    def draw_results(self, img_rgb, result):
        img = img_rgb.copy()
        boxes = result.boxes

        if boxes is not None and len(boxes) > 0:
            xyxy = boxes.xyxy.cpu().numpy()  # [[x1,y1,x2,y2], ...]
            conf = boxes.conf.cpu().numpy()  # [0.9, ...]
            cls = boxes.cls.cpu().numpy()    # [0,1,...]

            for box, cf, cl in zip(xyxy, conf, cls):
                x1, y1, x2, y2 = box.astype(int)
                label = f"{self.backend.model.names[int(cl)]} {cf:.2f}"

                # Рисуем прямоугольник
                cv2.rectangle(img, (x1, y1), (x2, y2), (255, 100, 0), 2)
                # Подпись
                cv2.putText(img, label, (x1, max(y1 - 5, 0)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                            (255, 100, 0), 2)

        # FPS
        cv2.putText(img, f"FPS: {self.fps:.1f}", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        return img


    # ---------------- Display image ----------------
    def show_image(self, img_rgb):
        img_pil = Image.fromarray(img_rgb)
        img_pil.thumbnail(DEFAULT_IMG_MAX_SIZE, Image.Resampling.LANCZOS)
        tk_img = ImageTk.PhotoImage(img_pil)

        self.panel.configure(image=tk_img)
        self.panel.image = tk_img

    # ---------------- Update detections list ----------------
    def _update_tree(self, res):
        for i in self.tree.get_children():
            self.tree.delete(i)

        if res.boxes is None:
            return

        xyxy = res.boxes.xyxy.cpu().numpy()
        conf = res.boxes.conf.cpu().numpy()
        cls = res.boxes.cls.cpu().numpy()

        for box, cf, cl in zip(xyxy, conf, cls):
            name = self.backend.model.names[int(cl)]
            self.tree.insert("", "end", values=(name, f"{cf:.2f}", str(box.astype(int).tolist())))

    # ---------------- Closing ----------------
    def on_close(self):
        self.video_running = False
        if self.video_cap:
            self.video_cap.release()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = DetectorApp(root)
    root.mainloop()
