# Install these if not already installed:
# pip install ultralytics opencv-python pillow

import cv2                           # OpenCV for video capture, image processing
import time                          # For timestamps (snapshots, recordings, FPS calculation)
import tkinter as tk                 # Tkinter for GUI windows and buttons
from PIL import Image, ImageTk       # Pillow for converting OpenCV frames to Tkinter
from ultralytics import YOLO         # YOLOv8 object detection model

# -------------------------------
# Load YOLO model (choose pretrained or your own trained model)
# -------------------------------
model = YOLO("yolov8n.pt")  # Replace with "model.pt" if you trained your own YOLO model

# -------------------------------
# Global variables
# -------------------------------
cap = None                 # Will hold the webcam capture object
running = False            # Flag → is the camera running or not
recording = False          # Flag → are we recording video or not
out = None                 # Will hold the VideoWriter object if recording
fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # Codec for saving videos (MP4)
last_frame = None          # Will store the last YOLO-processed frame
class_counts = {}          # Dictionary to store object counts per class (e.g., {"person": 2})
fps = 0.0                  # Frames per second counter

# -------------------------------
# Function: Start the webcam feed
# -------------------------------
def start_camera():
    global cap, running
    if not running:                                # Only start if not already running
        cap = cv2.VideoCapture(0)                  # Open default webcam (0 = first camera)
        running = True                             # Set running flag to True
        update_frame()                             # Start the loop to continuously update frames

# -------------------------------
# Function: Stop the webcam feed
# -------------------------------
def stop_camera():
    global running, cap, out, recording
    running = False                                # Stop the loop
    if cap:                                        # If camera object exists
        cap.release()                              # Release the webcam
    if recording and out:                          # If we were recording
        out.release()                              # Stop and save the video file

# -------------------------------
# Function: Take a snapshot
# -------------------------------
def take_snapshot():
    if last_frame is not None:                     # Ensure there is a frame to save
        filename = f"snapshot_{int(time.time())}.jpg"  # Unique filename with timestamp
        cv2.imwrite(filename, last_frame)          # Save current YOLO frame as image
        print(f"📸 Saved {filename}")               # Print confirmation in terminal

# -------------------------------
# Function: Start/Stop video recording
# -------------------------------
def toggle_recording():
    global recording, out
    if not recording:                              # If recording is OFF → turn it ON
        filename = f"record_{int(time.time())}.mp4"   # Unique video filename
        out = cv2.VideoWriter(                     # Initialize video writer
            filename, fourcc, 20.0,                # Filename, codec, FPS
            (last_frame.shape[1], last_frame.shape[0])  # Width, Height from frame
        )
        recording = True                           # Update flag
        print("🔴 Recording started...")            # Print status
    else:                                          # If recording is ON → turn it OFF
        recording = False                          # Update flag
        if out:                                    # If writer exists
            out.release()                          # Stop and save file
        print("⏹ Recording stopped.")              # Print status

# -------------------------------
# Function: Update video frame and stats
# -------------------------------
def update_frame():
    global cap, running, last_frame, recording, out, class_counts, fps
    if running and cap.isOpened():                 # Only run if camera is ON and working
        start_time = time.time()                   # Record start time for FPS calculation
        ret, frame = cap.read()                    # Read one frame from webcam
        if ret:                                    # If a frame is successfully captured
            # Run YOLO detection
            results = model.predict(frame, conf=0.6, imgsz=480)

            # Get YOLO annotated frame with bounding boxes
            annotated = results[0].plot()

            # Save this annotated frame globally (for snapshot or recording)
            last_frame = annotated.copy()

            # Save frame to video file if recording is active
            if recording and out:
                out.write(annotated)

            # Count objects per class in current frame
            class_counts = {}                      # Reset counts each frame
            for box in results[0].boxes:           # Loop over all detected boxes
                cls = int(box.cls[0])              # Class ID
                label = model.names[cls]           # Class name (e.g., "person")
                class_counts[label] = class_counts.get(label, 0) + 1  # Increment count

            # Calculate FPS = 1 / (time taken for this frame)
            fps = 1 / (time.time() - start_time + 1e-6)

            # Convert annotated OpenCV frame (BGR) → Tkinter display format (RGB)
            img = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(img)             # Convert to Pillow Image
            img = ImageTk.PhotoImage(image=img)    # Convert Pillow → Tkinter compatible

            # Display the image inside Tkinter video label
            video_label.imgtk = img
            video_label.configure(image=img)

            # Update stats panel (FPS + object counts)
            stats_text = f"FPS: {fps:.2f}\n"       # Start with FPS
            for label, count in class_counts.items():  # Add class counts
                stats_text += f"{label}: {count}\n"
            stats_label.config(text=stats_text)    # Update stats label

    # Call this function again after 10ms (loop effect)
    if running:
        video_label.after(10, update_frame)

# -------------------------------
# Tkinter GUI setup
# -------------------------------
root = tk.Tk()                                     # Create main Tkinter window
root.title("YOLO Dashboard")                       # Set window title
root.geometry("1000x700")                          # Initial window size (resizable)
root.resizable(True, True)                         # Allow window resizing by dragging

# Frame to hold video + stats side by side
main_frame = tk.Frame(root)
main_frame.pack(fill="both", expand=True)

# Left side → Video feed
video_label = tk.Label(main_frame, bg="black")     # Black background before video starts
video_label.pack(side="left", fill="both", expand=True)

# Right side → Stats panel
stats_frame = tk.Frame(main_frame, width=200, bg="white")  # Sidebar background white
stats_frame.pack(side="right", fill="y")                   # Fill vertically
stats_label = tk.Label(stats_frame, text="Stats will appear here",
                       font=("Arial", 12), justify="left", bg="white")
stats_label.pack(padx=10, pady=10, anchor="n")    # Align to top with padding

# Bottom → Control buttons
btn_frame = tk.Frame(root)
btn_frame.pack(fill="x")

# Create control buttons
tk.Button(btn_frame, text="▶️ Start", command=start_camera).pack(side="left", padx=5, pady=5)
tk.Button(btn_frame, text="⏹ Stop", command=stop_camera).pack(side="left", padx=5, pady=5)
tk.Button(btn_frame, text="📸 Snapshot", command=take_snapshot).pack(side="left", padx=5, pady=5)
tk.Button(btn_frame, text="🔴 Record", command=toggle_recording).pack(side="left", padx=5, pady=5)
tk.Button(btn_frame, text="❌ Quit", command=root.quit).pack(side="right", padx=5, pady=5)

# -------------------------------
# Run Tkinter event loop (keeps window open)
# -------------------------------
root.mainloop()

# -------------------------------
# Cleanup when window is closed
# -------------------------------
stop_camera()            # Ensure camera is released
cv2.destroyAllWindows()  # Close any OpenCV windows if left open
