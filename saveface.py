import cv2
import os
import numpy as np

SAVE_DIR = "FACES"
os.makedirs(SAVE_DIR, exist_ok=True)

# 1. Initialize Face Detector and Recognizer
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
if face_cascade.empty():
    raise SystemExit("Error: Could not load face detector.")

if not hasattr(cv2, "face") or not hasattr(cv2.face, "LBPHFaceRecognizer_create"):
    raise SystemExit("Error: Install opencv-contrib-python for this demo.")
recognizer = cv2.face.LBPHFaceRecognizer_create()

camera = cv2.VideoCapture(0)
try:
    if not camera.isOpened():
        print("Error: Could not open camera.")
        raise SystemExit(1)

    print("Instructions: Press 's' to save the baseline face, 'q' to quit.")
    img_count = 0
    is_trained = False  # Track if we have a face to compare against

    while True:
        success, frame = camera.read()
        if not success or frame is None or frame.size == 0:
            print("Error: Could not read frame.")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
    
        cropped_faces = []
    
        for (x, y, w, h) in faces:
            # Get the face region in grayscale (LBPH recognizer requires gray images)
            gray_face = gray[y:y + h, x:x + w]
            cropped_faces.append(gray_face)
        
            # Default box color is Green
            box_color = (0, 255, 0)
            label = "Face Detected"

            # 2. If a baseline face exists, compare the current face to it
            if is_trained:
                # predict() returns (label_id, confidence)
                # Lower confidence score means a closer match for LBPH (0 is a perfect match)
                label_id, confidence = recognizer.predict(gray_face)
                if confidence < 70:  # Threshold: lower than 70 generally means it's the same person
                    box_color = (0, 255, 258)  # Change box to Yellow/Cyan on match
                    label = f"MATCH SAME PERSON! ({round(confidence, 1)})"
                    print(f"well done! you are the same person. ")
                else:
                    box_color = (0, 0, 255)    # Red box for different person
                    label = "Unknown / Different Person"
                    print(f"not the same person. confidence: {round(confidence, 1)}")
        
            # Draw bounding box and label text
            cv2.rectangle(frame, (x, y), (x + w, y + h), box_color, 2)
            cv2.putText(frame, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, box_color, 2)

        cv2.imshow("Main Camera Feed", frame)
        key = cv2.waitKey(1) & 0xFF

        # 3. Capture the baseline face
        if key == ord('s'):
            if len(cropped_faces) > 0:
                file_path = os.path.join(SAVE_DIR, f"face_{img_count}.jpg")
            
                # Save the image file as you did before
                if not cv2.imwrite(file_path, frame[y:y+h, x:x+w]):
                    print(f"Error: Could not save base face image to {file_path}")
                    continue
                print(f"Saved base face image to {file_path}")
            
                # Train the recognizer with this specific face assigned to ID '1'
                # LBPH expects arrays of images and corresponding integer labels
                recognizer.train([cropped_faces[-1]], np.array([1]))
                is_trained = True
            
                print("--- Baseline face scanned! System is now comparing live feed. ---")
                img_count += 1
            else:
                print("No face detected in this frame to save.")
            
        elif key == ord('q'):
            print("Quitting...")
            break
finally:
    camera.release()
    cv2.destroyAllWindows()