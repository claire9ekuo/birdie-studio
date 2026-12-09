
import cv2
import numpy as np

video = cv2.VideoCapture("video.mov")
success, frame = video.read()
video.release()

if not success:
    raise RuntimeError("Could not read the video")

points = []

def select_corner(event, x, y, flags, userdata):
    if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
        points.append([x, y])
        print(f"Corner {len(points)}: ({x}, {y})")

        cv2.circle(frame, (x, y), 6, (0, 0, 255), -1)
        cv2.imshow("Select corners", frame)

cv2.imshow("Select corners", frame)
cv2.setMouseCallback("Select corners", select_corner)

print("Click corners in this order:")
print("1. Top-left")
print("2. Top-right")
print("3. Bottom-right")
print("4. Bottom-left")

while len(points) < 4:
    if cv2.waitKey(20) & 0xFF == 27:
        break

cv2.destroyAllWindows()

if len(points) != 4:
    raise RuntimeError("Four corners were not selected")

# Image coordinates
src = np.float32(points)

# Real-world coordinates in centimetres
dst = np.float32([
    [0, 0],
    [60, 0],
    [60, 120],
    [0, 120]
])

# Calculate perspective transformation
matrix = cv2.getPerspectiveTransform(src, dst)

np.save("calibration_120x60.npy", matrix)

print("Calibration complete!")
print("Saved calibration_120x60.npy")
