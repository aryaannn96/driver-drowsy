
import cv2
import numpy as np
import mediapipe as mp
import tkinter as tk
from tkinter import Label, messagebox
from PIL import Image, ImageTk


# Detection settings
EAR_THRESHOLD = 0.20
MAR_THRESHOLD = 0.40
CONSEC_FRAMES = 5
YAWN_CONSEC_FRAMES = 3

LEFT_EYE_INDICES = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_INDICES = [362, 385, 387, 263, 373, 380]
MOUTH_INDICES = [61, 291, 13, 14]


def calculate_ear(landmarks, indices, width, height):
    eye = np.array([
        (landmarks[i].x * width, landmarks[i].y * height)
        for i in indices
    ])

    horizontal = np.linalg.norm(eye[0] - eye[3])
    if horizontal == 0:
        return 0.0

    vertical1 = np.linalg.norm(eye[1] - eye[5])
    vertical2 = np.linalg.norm(eye[2] - eye[4])

    return (vertical1 + vertical2) / (2.0 * horizontal)


def calculate_mar(landmarks, indices, width, height):
    mouth = np.array([
        (landmarks[i].x * width, landmarks[i].y * height)
        for i in indices
    ])

    horizontal = np.linalg.norm(mouth[0] - mouth[1])
    if horizontal == 0:
        return 0.0

    vertical = np.linalg.norm(mouth[2] - mouth[3])
    return vertical / horizontal


class DrowsinessApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Driver Drowsiness and Yawning Detection")
        self.root.configure(bg="lightblue")
        self.root.protocol("WM_DELETE_WINDOW", self.close_application)

        self.cap = None
        self.face_mesh = None
        self.is_live = False
        self.after_id = None

        self.eye_frames = 0
        self.yawn_frames = 0
        self.eye_count = 0
        self.yawn_count = 0
        self.eye_counted = False
        self.yawn_counted = False

        frame = tk.Frame(root, bg="lightblue")
        frame.pack(pady=10)

        Label(
            frame,
            text="Driver Drowsiness and Yawning Detection",
            font=("Helvetica", 16, "bold"),
            bg="lightblue"
        ).pack(pady=8)

        self.status_label = Label(
            frame,
            text="Status: Click Start Live",
            font=("Helvetica", 13),
            bg="lightblue"
        )
        self.status_label.pack(pady=4)

        self.eye_label = Label(
            frame, text="Eye-closure events: 0",
            font=("Helvetica", 12), bg="lightblue"
        )
        self.eye_label.pack()

        self.yawn_label = Label(
            frame, text="Yawning events: 0",
            font=("Helvetica", 12), bg="lightblue"
        )
        self.yawn_label.pack()

        self.video_label = Label(root, bg="black")
        self.video_label.pack(padx=10, pady=10)

        buttons = tk.Frame(root, bg="lightblue")
        buttons.pack(pady=10)

        self.start_button = tk.Button(
            buttons, text="Start Live",
            command=self.toggle_detection,
            font=("Helvetica", 12), bg="lightgreen", width=12
        )
        self.start_button.grid(row=0, column=0, padx=5)

        tk.Button(
            buttons, text="Exit",
            command=self.close_application,
            font=("Helvetica", 12), bg="tomato", width=12
        ).grid(row=0, column=1, padx=5)

    def toggle_detection(self):
        if self.is_live:
            self.stop_detection()
        else:
            self.start_detection()

    def start_detection(self):
        self.cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

        if not self.cap.isOpened():
            self.cap.release()
            self.cap = cv2.VideoCapture(0)

        if not self.cap.isOpened():
            self.cap.release()
            self.cap = None
            messagebox.showerror(
                "Camera Error",
                "Cannot open webcam. Close other camera apps "
                "and check Windows camera permissions."
            )
            return

        try:
            self.face_mesh = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=False,
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5
            )
        except Exception as error:
            self.cap.release()
            self.cap = None
            messagebox.showerror("MediaPipe Error", str(error))
            return

        self.is_live = True
        self.start_button.config(text="Stop Live")
        self.update_frame()

    def stop_detection(self):
        self.is_live = False

        if self.after_id is not None:
            self.root.after_cancel(self.after_id)
            self.after_id = None

        if self.cap is not None:
            self.cap.release()
            self.cap = None

        if self.face_mesh is not None:
            self.face_mesh.close()
            self.face_mesh = None

        self.start_button.config(text="Start Live")
        self.status_label.config(text="Status: Detection stopped")

    def update_frame(self):
        if not self.is_live or self.cap is None:
            return

        success, frame = self.cap.read()

        if not success or frame is None:
            self.stop_detection()
            messagebox.showwarning(
                "Camera Error", "Unable to read webcam frames."
            )
            return

        frame = cv2.flip(frame, 1)
        height, width = frame.shape[:2]

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb)

        status = "Active"
        color = (0, 180, 0)

        if results.multi_face_landmarks:
            landmarks = results.multi_face_landmarks[0].landmark

            left_ear = calculate_ear(
                landmarks, LEFT_EYE_INDICES, width, height
            )
            right_ear = calculate_ear(
                landmarks, RIGHT_EYE_INDICES, width, height
            )
            ear = (left_ear + right_ear) / 2.0

            mar = calculate_mar(
                landmarks, MOUTH_INDICES, width, height
            )

            # Eye-closure detection
            if ear < EAR_THRESHOLD:
                self.eye_frames += 1

                if (
                    self.eye_frames >= CONSEC_FRAMES
                    and not self.eye_counted
                ):
                    self.eye_count += 1
                    self.eye_counted = True
            else:
                self.eye_frames = 0
                self.eye_counted = False

            # Yawning detection
            if mar > MAR_THRESHOLD:
                self.yawn_frames += 1

                if (
                    self.yawn_frames >= YAWN_CONSEC_FRAMES
                    and not self.yawn_counted
                ):
                    self.yawn_count += 1
                    self.yawn_counted = True
            else:
                self.yawn_frames = 0
                self.yawn_counted = False

            if self.eye_frames >= CONSEC_FRAMES:
                status = "DROWSY - Eyes Closed!"
                color = (0, 0, 255)
            elif self.yawn_frames >= YAWN_CONSEC_FRAMES:
                status = "Possible Yawn Detected"
                color = (0, 0, 255)

            # Draw a face rectangle
            xs = [p.x for p in landmarks]
            ys = [p.y for p in landmarks]

            x1 = max(0, int(min(xs) * width))
            x2 = min(width - 1, int(max(xs) * width))
            y1 = max(0, int(min(ys) * height))
            y2 = min(height - 1, int(max(ys) * height))

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)

            # Draw eye and mouth points
            for index in (
                LEFT_EYE_INDICES + RIGHT_EYE_INDICES + MOUTH_INDICES
            ):
                x = int(landmarks[index].x * width)
                y = int(landmarks[index].y * height)
                cv2.circle(frame, (x, y), 2, (0, 255, 0), -1)

            cv2.putText(
                frame, f"EAR: {ear:.2f}  MAR: {mar:.2f}",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                0.65, (255, 255, 0), 2
            )
        else:
            status = "No Face Detected"
            color = (0, 165, 255)
            self.eye_frames = 0
            self.yawn_frames = 0
            self.eye_counted = False
            self.yawn_counted = False

        cv2.putText(
            frame, status, (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2
        )

        self.status_label.config(text=f"Status: {status}")
        self.eye_label.config(
            text=f"Eye-closure events: {self.eye_count}"
        )
        self.yawn_label.config(
            text=f"Yawning events: {self.yawn_count}"
        )

        # Show webcam video in Tkinter
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(frame_rgb)
        image.thumbnail((800, 600))
        photo = ImageTk.PhotoImage(image=image)

        self.video_label.configure(image=photo)
        self.video_label.image = photo

        if self.is_live:
            self.after_id = self.root.after(15, self.update_frame)

    def close_application(self):
        self.stop_detection()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = DrowsinessApp(root)
    root.mainloop()
