import cv2
import mediapipe as mp
import threading
import json
import numpy as np
from deepface import DeepFace

# Initialize MediaPipe Face Mesh
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False, max_num_faces=1, min_detection_confidence=0.5, min_tracking_confidence=0.5
)

# Initialize Camera
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not cap.isOpened():
    print("Error: Unable to access the camera.")
    exit()

# Store JSON data
expression_data = []

# Map numerical indices of landmarks to facial features
FEATURES_TO_LANDMARKS = {
    "left_eye": [33, 133],
    "right_eye": [362, 263],
    "nose": [1, 2, 5, 98],
    "lips": [78, 95, 308, 324],
    "teeth": [80, 90, 310, 320]
}

# Analyze emotions using DeepFace
def analyze_emotion(frame, feature_states):
    global expression_data
    try:
        analysis = DeepFace.analyze(frame, actions=["emotion"], enforce_detection=False)
        base_emotion = analysis.get("dominant_emotion", "Unknown")
        confidence = analysis.get("emotion", {}).get(base_emotion, 0.0)

        # Adjust emotion based on feature states
        adjusted_emotion = base_emotion
        if feature_states["lips"] == "open" and feature_states["left_eye"] == "closed":
            adjusted_emotion = "crying"
        elif feature_states["lips"] == "smiling":
            adjusted_emotion = "smiling"

        print(f"Detected Emotion: {adjusted_emotion} ({confidence:.2f})")
        expression_data.append({"emotion": adjusted_emotion, "confidence": confidence, "features": feature_states})
    except Exception as e:
        print(f"Emotion Detection Error: {e}")

# Helper function to calculate distances between points
def calculate_distance(p1, p2):
    return np.linalg.norm(np.array(p1) - np.array(p2))

# Main Loop
while True:
    ret, frame = cap.read()
    if not ret:
        print("Warning: Unable to capture frame. Retrying...")
        continue

    # Convert to RGB for MediaPipe
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb_frame)

    ih, iw, _ = frame.shape

    feature_states = {feature: "unknown" for feature in FEATURES_TO_LANDMARKS.keys()}

    if results.multi_face_landmarks:
        for landmarks in results.multi_face_landmarks:
            for feature, indices in FEATURES_TO_LANDMARKS.items():
                positions = []
                for idx in indices:
                    x, y = int(landmarks.landmark[idx].x * iw), int(landmarks.landmark[idx].y * ih)
                    positions.append((x, y))
                    cv2.circle(frame, (x, y), 2, (0, 255, 0), -1)

                # Calculate feature state based on positions
                if feature == "lips" and len(positions) >= 2:
                    distance = calculate_distance(positions[0], positions[1])
                    feature_states[feature] = "open" if distance > 20 else "closed"
                elif feature == "left_eye" and len(positions) >= 2:
                    distance = calculate_distance(positions[0], positions[1])
                    feature_states[feature] = "closed" if distance < 5 else "open"
                elif feature == "teeth" and len(positions) > 0:
                    feature_states[feature] = "visible"

            # Update JSON data for each change
            expression_data.append({"frame": len(expression_data) + 1, "features": feature_states})

    # Display detected features and their states
    y_offset = 60
    for i, (feature, state) in enumerate(feature_states.items()):
        color = (0, 255, 0) if state != "unknown" else (0, 0, 255)
        cv2.putText(frame, f"{feature}: {state}", (10, y_offset + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

    cv2.putText(frame, "Press 'q' to quit.", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.imshow("Live Expression Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("Exiting program...")
        break

cap.release()
cv2.destroyAllWindows()

# Save data to JSON
with open("expression_data.json", "w") as f:
    json.dump(expression_data, f, indent=4)
