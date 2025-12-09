import cv2
import numpy as np
import os
from ultralytics import RTDETR
import supervision as sv
import time

# --- GLOBAL CONFIGURATION ---
BASE_INPUT_DIR = "/kaggle/input/khel-cricket-assignment-2/"
GROUND_IMAGE_PATH = "/kaggle/input/khel-cricket-assignment-2/Ground Image.png"
MODEL_TYPE = "rtdetr-l.pt"

# --- CONSTANT MAP POINTS (Destination - Ground Image) ---
DST_PTS = np.array([
    [542, 81],
    [770, 162],
    [966, 515],
    [853, 841],
    [550, 992],
    [274, 896],
    [117, 540],
    [284, 178]
], dtype=np.float32)

# --- VIDEO SPECIFIC CONFIGURATIONS ---
VIDEO_JOBS = [
    {
        "filename": "2025-08-23 20-34-30.mp4",
        "src_pts": np.array([
            [1485, 447], [1835, 531], [1698, 846], [766, 934],
            [4, 779], [161, 520], [590, 434], [1054, 418],
        ], dtype=np.float32)
    },
    {
        "filename": "2025-08-23 19-58-53.mp4",
        "src_pts": np.array([
            [1192, 633], [1446, 656], [1841, 783], [1161, 945],
            [142, 861], [215, 718], [549, 658], [908, 639],
        ], dtype=np.float32)
    },
    {
        "filename": "2025-08-23 17-37-53.mp4",
        "src_pts": np.array([
            [1188, 635], [1419, 648], [1845, 797], [1279, 936],
            [179, 873], [173, 727], [474, 664], [824, 641],
        ], dtype=np.float32)
    }
]

def main():
    # 1. Load Model (Requirement 3.1)
    print(f"Loading Model {MODEL_TYPE}...")
    model = RTDETR(MODEL_TYPE)

    # 2. Load Ground Image
    ground_img = cv2.imread(GROUND_IMAGE_PATH)
    if ground_img is None:
        print(f"❌ Error: Could not load Ground Image at {GROUND_IMAGE_PATH}")
        return

    orig_h, orig_w = ground_img.shape[:2]
    
    # 3. Setup Ground Image Resize (Based on First Video Height)
    first_vid = os.path.join(BASE_INPUT_DIR, VIDEO_JOBS[0]["filename"])
    if not os.path.exists(first_vid):
         print(f"❌ Error: Video not found at {first_vid}")
         return

    cap_ref = cv2.VideoCapture(first_vid)
    vid_h_ref = int(cap_ref.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap_ref.release()
    
    scale_factor = vid_h_ref / orig_h
    ground_w = int(orig_w * scale_factor)
    ground_h = int(orig_h * scale_factor)
    ground_img_resized = cv2.resize(ground_img, (ground_w, ground_h))
    
    # Resize Destination Points to match the new image size
    DST_PTS_RESIZED = DST_PTS * scale_factor

    print(f"Ground Image Resized: {ground_w}x{ground_h} (Scale: {scale_factor:.3f})")
    
    # 4. Process Each Video
    for job in VIDEO_JOBS:
        if np.all(job["src_pts"] == 0):
            print(f"⚠️ SKIPPING {job['filename']} - Coordinates are 0,0")
            continue
            
        try:
            filename = job["filename"]
            src_pts = job["src_pts"]
            
            input_path = os.path.join(BASE_INPUT_DIR, filename)
            output_path = f"final_submission_{filename}"
            
            cap = cv2.VideoCapture(input_path)
            fps = int(cap.get(cv2.CAP_PROP_FPS))
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            
            #  4.1: Top-View Projection Matrix
            matrix, _ = cv2.findHomography(src_pts, DST_PTS_RESIZED)
            
            #  3.3: Output Video (Side-by-Side)
            out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width + ground_w, height))
            
            box_annotator = sv.BoxAnnotator(thickness=2)
            label_annotator = sv.LabelAnnotator(text_scale=0.5)
            
            #  4.2: Trajectory Canvas
            # We start with a copy of the clean map
            ground_canvas = ground_img_resized.copy()
            
            frame_count = 0
            print(f"Starting {filename} ({total_frames} frames)...")
            
            while True:
                ret, frame = cap.read()
                if not ret: break
                frame_count += 1
                
                # --- NEW FADE EFFECT LOGIC ---
                # Every frame, we blend the current canvas with the original clean image.
                ground_canvas = cv2.addWeighted(ground_canvas, 0.99, ground_img_resized, 0.01, 0)

                #  3.1 & 3.2: Detection & Tracking
                results = model.track(frame, persist=True, tracker="bytetrack.yaml", classes=[0], verbose=False)
                detections = sv.Detections.from_ultralytics(results[0])

                if detections.tracker_id is not None:
                    labels = [f"{tid}" for tid in detections.tracker_id]
                    frame = box_annotator.annotate(frame, detections)
                    frame = label_annotator.annotate(frame, detections, labels)
                    
                    # Projection Logic
                    points = detections.xyxy
                    feet_points = []
                    for box in points:
                        # Use bottom center of box for feet
                        feet_points.append([(box[0] + box[2])/2, box[3]])
                    
                    if len(feet_points) > 0:
                        feet_arr = np.array(feet_points, dtype=np.float32).reshape(-1, 1, 2)
                        proj_pts = cv2.perspectiveTransform(feet_arr, matrix)
                        
                        for pt in proj_pts:
                            px, py = int(pt[0][0]), int(pt[0][1])
                            
                            # Draw Red Dot on Canvas
                            if 0 <= px < ground_w and 0 <= py < ground_h:
                                cv2.circle(ground_canvas, (px, py), 5, (0,0,255), -1)
                
                # Combine Views
                combined = np.hstack((frame, ground_canvas))
                out.write(combined)
                
                if frame_count % 1000 == 0:
                    print(f"[{filename}] {frame_count}/{total_frames}")

            cap.release()
            out.release()
            print(f"✅ Done! Saved {output_path}")
            
        except Exception as e:
            print(f"Error in {job['filename']}: {e}")

if __name__ == "__main__":
    main()