import cv2
import mediapipe as mp
import numpy as np
import tkinter as tk
from tkinter import ttk
import random, time, threading
from collections import deque

class Kalman2D:
    def __init__(self, dt=1/30.0, q=200.0, r=60.0):
        self.dt = dt
        self.F = np.array([[1,0,dt,0],
                           [0,1,0,dt],
                           [0,0,1,0 ],
                           [0,0,0,1 ]], dtype=float)
        self.H = np.array([[1,0,0,0],
                           [0,1,0,0]], dtype=float)
        self.Q = np.array([[dt**4/4, 0, dt**3/2, 0],
                           [0, dt**4/4, 0, dt**3/2],
                           [dt**3/2, 0, dt**2, 0],
                           [0, dt**3/2, 0, dt**2]], dtype=float) * q
        self.R = np.eye(2) * (r**2)
        self.x = np.zeros((4,1))
        self.P = np.eye(4)*500.0

    def reset(self, x0, y0):
        self.x[:] = np.array([[x0],[y0],[0.0],[0.0]])
        self.P = np.eye(4)*50.0

    def step(self, z):
        # Prediction
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q

        # Correction
        z = np.asarray(z).reshape(2,1)
        y = z - (self.H @ self.x)
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(4) - K @ self.H) @ self.P

        pos = self.x[:2].ravel()
        vel = self.x[2:].ravel()
        return pos, vel


# --------------- GAZE TRACKER ---------------
mp_face = mp.solutions.face_mesh
face_mesh = mp_face.FaceMesh(
    max_num_faces=1, 
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

class GazeTracker:
    def __init__(self):
        self.cap = cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.calibration_points = []
        self.screen_coords = []
        self.mapping = None
        self.running = True
        self.smoothing_buffer = deque(maxlen=7)
        self.last_frame_shape = None

        # --- Smoothers ---
        self.smoothing_buffer = deque(maxlen=7)
        self.kf = Kalman2D(dt=1/30.0, q=250.0, r=50.0)
        self.kf_initialized = False

    def get_iris_center(self, landmarks, iris_indices, frame_shape):
        """Get iris center using refined landmarks"""
        h, w = frame_shape[:2]
        pts = np.array([[landmarks[i].x * w, landmarks[i].y * h] for i in iris_indices])
        return np.mean(pts, axis=0)

    def get_gaze_vector(self):
        success, img = self.cap.read()
        if not success:
            return None
        
        self.last_frame_shape = img.shape
        h, w, _ = img.shape
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        results = face_mesh.process(rgb)
        
        if results.multi_face_landmarks:
            lm = results.multi_face_landmarks[0].landmark
            
            # Use iris landmarks (468-477) for better accuracy
            left_iris = [468, 469, 470, 471, 472]
            right_iris = [473, 474, 475, 476, 477]
            
            left_center = self.get_iris_center(lm, left_iris, img.shape)
            right_center = self.get_iris_center(lm, right_iris, img.shape)
            
            # Average both eyes
            gaze_point = (left_center + right_center) / 2
            
            return gaze_point
        return None

    def calibrate(self, screen_points):
        print("Starting calibration...")
        print("Look at each red dot and press SPACE to capture your gaze.")
        print("Keep your head STILL. Move only your EYES.\n")
        
        # Create fullscreen window
        cv2.namedWindow("Calibration", cv2.WND_PROP_FULLSCREEN)
        cv2.setWindowProperty("Calibration", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        
        for idx, (x, y) in enumerate(screen_points):
            print(f"Calibration point {idx + 1}/{len(screen_points)}: ({x}, {y})")
            
            captured = False
            while not captured:
                # Create blank canvas matching your screen size
                blank = np.ones((960, 1536, 3), dtype=np.uint8) * 255
                
                # Draw crosshair at calibration point
                cv2.line(blank, (x-30, y), (x+30, y), (200, 200, 200), 2)
                cv2.line(blank, (x, y-30), (x, y+30), (200, 200, 200), 2)
                cv2.circle(blank, (x, y), 25, (0, 0, 255), -1)
                cv2.circle(blank, (x, y), 27, (0, 0, 180), 3)
                
                cv2.putText(blank, f"Calibration Point {idx+1} of {len(screen_points)}", 
                            (450, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (50, 50, 50), 2)
                cv2.putText(blank, "Focus on the RED circle center", (500, 880),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (80, 80, 80), 2)
                cv2.putText(blank, "Press SPACE when ready", (550, 920),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (80, 80, 80), 2)
                cv2.imshow("Calibration", blank)
                
                key = cv2.waitKey(30) & 0xFF
                if key == 32:  # SPACE
                    # Collect multiple samples for better accuracy
                    samples = []
                    for _ in range(5):
                        pos = self.get_gaze_vector()
                        if pos is not None:
                            samples.append(pos)
                        time.sleep(0.05)
                    
                    if len(samples) >= 3:
                        avg_pos = np.mean(samples, axis=0)
                        self.calibration_points.append(avg_pos)
                        self.screen_coords.append([x, y])
                        print(f"✓ Captured gaze at: {avg_pos} (from {len(samples)} samples)")
                        captured = True
                    else:
                        print("✗ Failed to detect face consistently. Try again.")
        
        cv2.destroyWindow("Calibration")

        # Use SIMPLE LINEAR regression (no polynomial!)
        print("\nComputing calibration mapping (linear)...")
        
        # LINEAR REGRESSION
        # A = np.hstack((
        #     self.calibration_points, 
        #     np.ones((len(self.calibration_points), 1))
        # ))
        
        gaze_pts = np.array(self.calibration_points)
        x_gaze = gaze_pts[:, 0]
        y_gaze = gaze_pts[:, 1]

        # Create the feature matrix A with quadratic terms: [x^2, y^2, xy, x, y, 1]
        A = np.c_[
            x_gaze**2,
            y_gaze**2,
            x_gaze * y_gaze,
            x_gaze,
            y_gaze,
            np.ones(len(self.calibration_points))
        ]
        
        
        self.mapping, residuals, rank, s = np.linalg.lstsq(A, self.screen_coords, rcond=None)


        
        if len(residuals) > 0:
            avg_residual = np.sqrt(np.mean(residuals))
            print(f"✅ Calibration complete! RMS error: {avg_residual:.2f}")
        else:
            print(f"✅ Calibration complete!")
        
        print(f"Mapping matrix:\n{self.mapping}")

    def predict_screen_point(self, smooth=True):
        pos = self.get_gaze_vector()
        if pos is None or self.mapping is None:
            return None

        # Linear mapping
        # vec = np.hstack([pos, [1]])
        # pred = vec @ self.mapping
        # pred = np.clip(pred, [0, 0], [1536, 960])

        # Quadratic mapping
        x_pos, y_pos = pos
        vec = np.array([
            x_pos**2, 
            y_pos**2, 
            x_pos * y_pos, 
            x_pos, 
            y_pos, 
            1
        ])

        pred = vec @ self.mapping
        pred = np.clip(pred, [0, 0], [1536, 960])


        # Initialize Kalman on first call
        if not self.kf_initialized:
            self.kf.reset(pred[0], pred[1])
            self.kf_initialized = True

        # Step the filter
        filtered_pos, vel = self.kf.step(pred)

        # (Optional) print to debug stability
        # print(f"KF speed: {np.linalg.norm(vel):.1f}px/s")

        if smooth:
            self.smoothing_buffer.append(filtered_pos)
            filtered_pos = np.mean(self.smoothing_buffer, axis=0)

        return filtered_pos


    def stop(self):
        self.running = False
        self.cap.release()
        cv2.destroyAllWindows()

# --------------- ACCURACY TEST GUI ---------------
class AccuracyTestGUI:
    def __init__(self, gaze_tracker, test_points):
        self.gaze = gaze_tracker
        self.test_points = test_points
        self.current_idx = 0
        self.errors = []
        self.running = True
        
        self.root = tk.Tk()
        self.root.title("Accuracy Test")
        
        # Force fullscreen BEFORE getting dimensions
        self.root.attributes('-fullscreen', True)
        self.root.attributes('-topmost', True)
        self.root.update_idletasks()
        
        self.root.bind('<Escape>', lambda e: self.exit_fullscreen())
        
        # Get actual screen dimensions AFTER fullscreen is set
        self.root.update()
        screen_width = self.root.winfo_width()
        screen_height = self.root.winfo_height()
        
        print(f"Accuracy Test window size: {screen_width}x{screen_height}")
        
        self.root.configure(bg='#f0f0f0')
        
        self.canvas = tk.Canvas(self.root, width=screen_width, height=screen_height, 
                               bg='white', highlightthickness=0, bd=0)
        self.canvas.pack(fill=tk.BOTH, expand=True)
        
        # Gaze cursor
        self.cursor = self.canvas.create_oval(0, 0, 20, 20, fill='#4CAF50', outline='#2E7D32', width=2)
        self.cursor_trail = []
        self.target = None
        
        self.info_label = tk.Label(self.root, text="Press ESC to exit", font=("Arial", 14, "bold"), 
                                   bg='white', fg='#333')
        self.info_label.place(x=20, y=20)
        
        self.root.after(500, self.start_threads)
        self.root.mainloop()
    
    def start_threads(self):
        threading.Thread(target=self.test_loop, daemon=True).start()
        threading.Thread(target=self.update_cursor, daemon=True).start()
    
    def exit_fullscreen(self):
        self.running = False
        self.root.destroy()

    def update_cursor(self):
        while self.running:
            pred = self.gaze.predict_screen_point()
            if pred is not None:
                x, y = pred
                self.canvas.coords(self.cursor, x-10, y-10, x+10, y+10)
                
                trail = self.canvas.create_oval(x-3, y-3, x+3, y+3, fill='#81C784', outline='')
                self.cursor_trail.append(trail)
                if len(self.cursor_trail) > 15:
                    self.canvas.delete(self.cursor_trail.pop(0))
                    
            time.sleep(0.03)

    def test_loop(self):
        time.sleep(1)
        for idx, (x, y) in enumerate(self.test_points):
            if not self.running:
                break
            
            self.info_label.config(text=f"Test {idx+1}/{len(self.test_points)}: Look at the RED target | ESC to exit")
            
            line1 = self.canvas.create_line(x-20, y, x+20, y, fill='#BDBDBD', width=2)
            line2 = self.canvas.create_line(x, y-20, x, y+20, fill='#BDBDBD', width=2)
            self.target = self.canvas.create_oval(x-15, y-15, x+15, y+15, fill='#FF5722', outline='#D84315', width=3)
            
            time.sleep(2.5)
            
            predictions = []
            for _ in range(15):
                pred = self.gaze.predict_screen_point(smooth=False)
                if pred is not None:
                    predictions.append(pred)
                time.sleep(0.05)
            
            if predictions:
                avg_pred = np.mean(predictions, axis=0)
                error = np.linalg.norm(avg_pred - np.array([x, y]))
                self.errors.append(error)
                
                pred_dot = self.canvas.create_oval(
                    avg_pred[0]-8, avg_pred[1]-8, avg_pred[0]+8, avg_pred[1]+8,
                    fill='#2196F3', outline='#1976D2', width=2
                )
                self.canvas.create_line(x, y, avg_pred[0], avg_pred[1], fill='#9E9E9E', dash=(4, 4), width=2)
                
                print(f"Point ({x},{y}): Predicted ({avg_pred[0]:.1f},{avg_pred[1]:.1f}), Error: {error:.1f}px")
                time.sleep(1)
                self.canvas.delete(pred_dot)
            
            self.canvas.delete(self.target)
            self.canvas.delete(line1)
            self.canvas.delete(line2)
        
        avg_error = np.mean(self.errors) if self.errors else 0
        max_error = np.max(self.errors) if self.errors else 0
        self.info_label.config(text=f"Complete! Avg: {avg_error:.1f}px | Max: {max_error:.1f}px | Closing in 3s...")
        print(f"\n📊 Average error: {avg_error:.1f}px | Max error: {max_error:.1f}px")
        time.sleep(3)
        self.running = False
        self.root.destroy()

# --------------- MAIN SELECTION GUI ---------------
class GazeGUI:
    def __init__(self, gaze_tracker, target_labels):
        self.gaze = gaze_tracker
        self.target_labels = target_labels
        self.current_target_idx = 0
        self.current_target = target_labels[0]
        self.results = []
        
        self.root = tk.Tk()
        self.root.title("Gaze Selection Interface")
        
        self.root.attributes('-fullscreen', True)
        self.root.attributes('-topmost', True)
        self.root.update_idletasks()
        
        self.root.bind('<Escape>', lambda e: self.exit_fullscreen())
        
        self.root.update()
        screen_width = self.root.winfo_width()
        screen_height = self.root.winfo_height()
        
        print(f"Selection GUI window size: {screen_width}x{screen_height}")
        
        self.root.configure(bg='#2c3e50')
        
        self.title_label = tk.Label(self.root, text="Gaze Selection Task", 
                        font=("Arial", 28, "bold"), fg='white', bg='#2c3e50')
        self.title_label.pack(pady=30)
        
        self.progress_label = tk.Label(self.root, text=f"Trial 1 of {len(target_labels)}", 
                                      font=("Arial", 16), fg='#95a5a6', bg='#2c3e50')
        self.progress_label.pack(pady=5)
        
        self.instruction = tk.Label(self.root, text=f"Select Target: {self.current_target} | Press ESC to exit", 
                                   font=("Arial", 22), fg='#3498db', bg='#2c3e50')
        self.instruction.pack(pady=15)
        
        canvas_height = screen_height - 200
        self.canvas = tk.Canvas(self.root, width=screen_width, height=canvas_height, 
                               bg='#34495e', highlightthickness=0, bd=0)
        self.canvas.pack(pady=10, fill=tk.BOTH, expand=True)
        
        self.cursor = self.canvas.create_oval(0, 0, 24, 24, fill='#e74c3c', outline='#c0392b', width=3)
        self.cursor_trail = []
        
        self.buttons = {}
        self.selected = None
        self.dwell_start = None
        self.dwell_threshold = 1.5
        self.running = True
        
        self.screen_width = screen_width
        self.screen_height = canvas_height
        
        self.init_buttons()
        self.progress_bar = None
        
        self.root.after(500, self.start_tracking)
        self.root.mainloop()
    
    def start_tracking(self):
        threading.Thread(target=self.update_loop, daemon=True).start()
    
    def exit_fullscreen(self):
        self.running = False
        self.print_results()
        self.root.destroy()
    
    def print_results(self):
        print("\n" + "="*50)
        print("FINAL RESULTS")
        print("="*50)
        if len(self.results) == 0:
            print("No trials completed.")
            return
        correct = sum(1 for r in self.results if r['correct'])
        total = len(self.results)
        print(f"Accuracy: {correct}/{total} ({100*correct/total:.1f}%)")
        for i, r in enumerate(self.results, 1):
            status = "✅" if r['correct'] else "❌"
            print(f"Trial {i}: Target={r['target']}, Selected={r['selected']}, Time={r['time']:.2f}s {status}")
    
    def next_trial(self):
        self.current_target_idx += 1
        
        if self.current_target_idx >= len(self.target_labels):
            print("\n🎉 All trials complete!")
            self.print_results()
            self.running = False
            self.root.after(2000, lambda: self.root.destroy())
            return
        
        self.current_target = self.target_labels[self.current_target_idx]
        self.progress_label.config(text=f"Trial {self.current_target_idx + 1} of {len(self.target_labels)}")
        self.instruction.config(text=f"Select Target: {self.current_target} | Press ESC to exit")
        
        for label, btn in self.buttons.items():
            btn_bg = '#3498db' if label == self.current_target else '#95a5a6'
            btn['base_color'] = btn_bg
            self.canvas.itemconfig(btn['circle'], fill=btn_bg)
        
        self.selected = None
        self.dwell_start = None
        if self.progress_bar:
            self.canvas.delete(self.progress_bar)
            self.progress_bar = None
        
        print(f"\n--- Trial {self.current_target_idx + 1}: Target = {self.current_target} ---")

    def init_buttons(self):
        w, h = self.screen_width, self.screen_height
        margin = 150
        
        positions = {
            "A": (margin, margin), 
            "B": (w - margin, margin), 
            "C": (w - margin, h - margin), 
            "D": (margin, h - margin)
        }
        
        for label, (x, y) in positions.items():
            btn_bg = '#3498db' if label == self.current_target else '#95a5a6'
            circle = self.canvas.create_oval(x-50, y-50, x+50, y+50, 
                                            fill=btn_bg, outline='white', width=3)
            text = self.canvas.create_text(x, y, text=label, 
                                          font=("Arial", 32, "bold"), fill='white')
            self.buttons[label] = {
                'circle': circle,
                'text': text,
                'pos': (x, y),
                'base_color': btn_bg
            }

    def update_loop(self):
        while self.running:
            pt = self.gaze.predict_screen_point()
            
            if hasattr(self.gaze.kf, 'x'):
                vx, vy = self.gaze.kf.x[2], self.gaze.kf.x[3]
                speed = np.sqrt(vx**2 + vy**2)
                if speed > 800:  # fast movement -> saccade, cancel dwell
                    self.dwell_start = None
                    continue
            
            if pt is None:
                time.sleep(0.03)
                continue
            
            x, y = pt
            
            self.canvas.coords(self.cursor, x-12, y-12, x+12, y+12)
            
            trail = self.canvas.create_oval(x-5, y-5, x+5, y+5, fill='#e67e73', outline='')
            self.cursor_trail.append(trail)
            if len(self.cursor_trail) > 10:
                self.canvas.delete(self.cursor_trail.pop(0))
            
            found_focus = False
            for label, btn in self.buttons.items():
                bx, by = btn['pos']
                dist = np.hypot(x - bx, y - by)
                
                if dist < 80:
                    found_focus = True
                    if self.selected != label:
                        self.selected = label
                        self.dwell_start = time.time()
                        self.canvas.itemconfig(btn['circle'], fill='#f39c12')
                        if self.progress_bar:
                            self.canvas.delete(self.progress_bar)
                        self.progress_bar = self.canvas.create_arc(
                            bx-60, by-60, bx+60, by+60,
                            start=90, extent=0, outline='#2ecc71', width=6, style=tk.ARC
                        )
                    else:
                        elapsed = time.time() - self.dwell_start
                        progress = min(elapsed / self.dwell_threshold, 1.0)
                        if self.progress_bar:
                            self.canvas.itemconfig(self.progress_bar, extent=-360*progress)
                        
                        if elapsed > self.dwell_threshold:
                            self.canvas.itemconfig(btn['circle'], fill='#2ecc71')
                            
                            correct = (label == self.current_target)
                            self.results.append({
                                'target': self.current_target,
                                'selected': label,
                                'correct': correct,
                                'time': elapsed
                            })
                            
                            if correct:
                                print(f"✅ Selected: {label} - CORRECT!")
                            else:
                                print(f"❌ Selected: {label} - INCORRECT! Target was {self.current_target}")
                            
                            self.running = False
                            break
                else:
                    if self.selected == label:
                        self.canvas.itemconfig(btn['circle'], fill=btn['base_color'])
                        if self.progress_bar:
                            self.canvas.delete(self.progress_bar)
                            self.progress_bar = None
            
            if not found_focus:
                if self.selected and self.progress_bar:
                    self.canvas.delete(self.progress_bar)
                    self.progress_bar = None
                self.selected = None
                self.dwell_start = None
            
            if not self.running:
                break
            
            time.sleep(0.03)
        
        if not self.running:
            self.root.after(1500, self.prepare_next_trial)
    
    def prepare_next_trial(self):
        self.running = True
        self.next_trial()
        if self.running:
            threading.Thread(target=self.update_loop, daemon=True).start()

# --------------- MAIN LOGIC ---------------
if __name__ == "__main__":
    print("=== Camera Test ===")
    test_cap = cv2.VideoCapture(0)
    if not test_cap.isOpened():
        print("❌ Camera failed to open! Check permissions or try index 1.")
        exit()
    else:
        print("✅ Camera opened successfully!")
        print("Press ESC to continue to calibration...")
        while True:
            ret, frame = test_cap.read()
            if not ret:
                print("⚠️ Failed to read frame.")
                break
            cv2.imshow("Camera Test", frame)
            if cv2.waitKey(1) & 0xFF == 27:
                break
        test_cap.release()
        cv2.destroyAllWindows()

    g = GazeTracker()
    try:
        print("\n" + "="*50)
        print("CALIBRATION PHASE")
        print("="*50)
        print("TIP: Keep your head STILL. Move only your EYES.\n")
        
        # 16-point calibration grid covering full screen (1536x960)
        margin = 100
        w, h = 1536, 960
        
        x_points = [margin, w//3, 2*w//3, w-margin]
        y_points = [margin, h//3, 2*h//3, h-margin]
        
        calibration_pts = []
        for y in y_points:
            for x in x_points:
                calibration_pts.append([x, y])
        
        print(f"Using {len(calibration_pts)} calibration points for full coverage")
        g.calibrate(calibration_pts)

        print("\n" + "="*50)
        print("ACCURACY TEST")
        print("="*50)
        test_points = [[400, 150], [1100, 300], [400, 700], [200, 480], [768, 480]]
        accuracy_gui = AccuracyTestGUI(g, test_points)

        print("\n" + "="*50)
        print("SELECTION TASK")
        print("="*50)
        
        targets = ["A", "B", "C", "D"] * 3
        random.shuffle(targets)
        
        print(f"You will complete {len(targets)} trials.")
        print("Look at each target for 1.5 seconds to select it.")
        print(f"Target sequence: {' → '.join(targets)}\n")
        time.sleep(3)

        gui = GazeGUI(g, targets)
        
    except KeyboardInterrupt:
        print("\n\nInterrupted by user.")
    finally:
        g.stop()
        print("\n👋 Gaze tracking session complete!")