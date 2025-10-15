import cv2
import mediapipe as mp
import numpy as np
import tkinter as tk
import random, time, threading

# --------------- GAZE TRACKER ---------------
mp_face = mp.solutions.face_mesh
face_mesh = mp_face.FaceMesh(max_num_faces=1, refine_landmarks=True)
mp_draw = mp.solutions.drawing_utils

class GazeTracker:
    def __init__(self):
        self.cap = cv2.VideoCapture(0)
        self.calibration_points = []
        self.screen_coords = []
        self.mapping = None
        self.running = True

    def get_eye_center(self, landmarks, indices):
        pts = np.array([[landmarks[i].x, landmarks[i].y] for i in indices])
        return np.mean(pts, axis=0)

    def get_gaze_vector(self, frame):
        success, img = self.cap.read()
        if not success:
            return None
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb)
        h, w, _ = img.shape
        if results.multi_face_landmarks:
            lm = results.multi_face_landmarks[0].landmark
            left_eye_idx = [33, 133, 160, 159, 158, 144]
            right_eye_idx = [362, 263, 387, 386, 385, 373]
            left_center = self.get_eye_center(lm, left_eye_idx)
            right_center = self.get_eye_center(lm, right_eye_idx)
            eye_center = (left_center + right_center) / 2
            return np.array([eye_center[0] * w, eye_center[1] * h])
        return None

    def calibrate(self, screen_points):
        print("Starting calibration...")
        for (x, y) in screen_points:
            input(f"Look at point ({x}, {y}) and press Enter...")
            pos = None
            while pos is None:
                pos = self.get_gaze_vector(None)
            self.calibration_points.append(pos)
            self.screen_coords.append([x, y])
        A = np.hstack((self.calibration_points, np.ones((len(self.calibration_points), 1))))
        self.mapping, _, _, _ = np.linalg.lstsq(A, self.screen_coords, rcond=None)
        print("Calibration complete!")

    def predict_screen_point(self):
        pos = self.get_gaze_vector(None)
        if pos is None or self.mapping is None:
            return None
        vec = np.append(pos, 1)
        pred = vec @ self.mapping
        return pred

    def stop(self):
        self.running = False
        self.cap.release()
        cv2.destroyAllWindows()

# --------------- GUI ---------------
class GazeGUI:
    def __init__(self, gaze_tracker):
        self.gaze = gaze_tracker
        self.root = tk.Tk()
        self.root.title("Gaze Selection Demo")
        self.root.geometry("800x600")
        self.buttons = {}
        self.selected = None
        self.dwell_start = None
        self.dwell_threshold = 1.5  # seconds
        self.running = True
        self.init_buttons()
        threading.Thread(target=self.update_loop, daemon=True).start()
        self.root.mainloop()

    def init_buttons(self):
        positions = {"A": (400, 100), "B": (700, 300), "C": (400, 500), "D": (100, 300)}
        for label, (x, y) in positions.items():
            btn = tk.Label(self.root, text=label, bg="lightgray", font=("Arial", 24), width=5, height=2)
            btn.place(x=x-50, y=y-50)
            self.buttons[label] = (btn, (x, y))

    def update_loop(self):
        while self.running:
            pt = self.gaze.predict_screen_point()
            if pt is None:
                continue
            x, y = pt
            for label, (btn, (bx, by)) in self.buttons.items():
                dist = np.hypot(x - bx, y - by)
                if dist < 100:  # within focus radius
                    if self.selected != label:
                        self.selected = label
                        self.dwell_start = time.time()
                        btn.config(bg="yellow")
                    elif time.time() - self.dwell_start > self.dwell_threshold:
                        btn.config(bg="green")
                        print(f"Selected: {label}")
                        self.running = False
                        break
                else:
                    btn.config(bg="lightgray")
            time.sleep(0.05)

# --------------- MAIN LOGIC ---------------
if __name__ == "__main__":
    g = GazeTracker()
    try:
        # (1) Calibration
        calibration_pts = [[200, 150], [600, 150], [600, 450], [200, 450]]
        g.calibrate(calibration_pts)

        # (2) Accuracy check
        print("Testing accuracy... stare at center and press Enter")
        input()
        for i in range(5):
            pred = g.predict_screen_point()
            print("Predicted gaze:", pred)
            time.sleep(0.5)

        # (3) Cue user with random target
        target = random.choice(["A", "B", "C", "D"])
        print(f"Your target is: {target}. Press Enter when ready.")
        input()

        # (4) Launch GUI for selection
        gui = GazeGUI(g)
    except KeyboardInterrupt:
        pass
    finally:
        g.stop()
