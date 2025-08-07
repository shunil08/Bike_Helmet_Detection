import cv2
import math
import cvzone
from ultralytics import YOLO

def initialize_camera():
    """
    Initialize the camera with macOS-compatible backend (AVFoundation).
    Tries multiple camera indices if needed.
    """
    for index in [0, 1, 2]:  # Try common camera indices
        cap = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
        if cap.isOpened():
            print(f"✅ Camera opened successfully at index {index}")
            cap.set(3, 1280)  # Width
            cap.set(4, 720)   # Height
            return cap
    return None

def load_model(model_path):
    """
    Load the YOLO model with error handling.
    """
    try:
        model = YOLO(model_path)
        print("✅ Model loaded successfully")
        return model
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return None

def main():
    # Initialize camera
    cap = initialize_camera()
    if not cap:
        print("""
        ❌ Camera Error: Could not access webcam. Possible fixes:
        1. Check if another app is using the camera (Zoom, FaceTime, etc.)
        2. Grant camera permissions:
           - Go to: System Preferences → Security & Privacy → Privacy → Camera
           - Enable your terminal app (Terminal, iTerm, VS Code)
        3. Restart your computer and try again.
        """)
        return

    # Load YOLO model
    model_path = "Weights/best.pt"  # Update path if needed
    model = load_model(model_path)
    if not model:
        cap.release()
        return

    # Class names
    classNames = ['With Helmet', 'Without Helmet']
    conf_threshold = 0.5  # Confidence threshold

    print("\n🚀 Starting Helmet Detection. Press 'Q' to quit...\n")

    while True:
        success, img = cap.read()
        if not success:
            print("⚠️ Failed to capture frame. Retrying...")
            continue

        # Run YOLO inference
        results = model(img, stream=True, conf=conf_threshold, verbose=False)
        
        helmet_detected = False
        no_helmet_detected = False

        for r in results:
            boxes = r.boxes
            for box in boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                w, h = x2 - x1, y2 - y1
                conf = math.ceil((box.conf[0] * 100)) / 100
                cls = int(box.cls[0])

                if conf >= conf_threshold:
                    # Set color (Green for helmet, Red for no helmet)
                    color = (0, 255, 0) if cls == 0 else (0, 0, 255)
                    
                    # Draw bounding box
                    cvzone.cornerRect(img, (x1, y1, w, h), colorC=color, colorR=color)
                    
                    # Display class and confidence
                    cvzone.putTextRect(
                        img, 
                        f"{classNames[cls]} {conf}", 
                        (max(20, x1), max(35, y1)), 
                        scale=3, 
                        thickness=3,
                        colorR=color,
                        colorB=color
                    )

                    # Update detection status
                    if cls == 0:
                        helmet_detected = True
                    else:
                        no_helmet_detected = True

        # Display status (Safe/Warning/No detection)
        status = "Safe ✅" if helmet_detected else ("Warning! ⚠️" if no_helmet_detected else "No detection")
        cv2.putText(
            img, 
            f"Status: {status}", 
            (20, 50), 
            cv2.FONT_HERSHEY_SIMPLEX, 
            1, 
            (0, 255, 0) if status == "Safe ✅" else (0, 0, 255), 
            2
        )

        # Show the output
        cv2.imshow("Helmet Detection", img)

        # Exit on 'Q' key
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Release resources
    cap.release()
    cv2.destroyAllWindows()
    print("\n🛑 Detection ended. Camera released.")

if __name__ == "__main__":
    main()