import cv2
from ultralytics import YOLO
import os
import time
from datetime import datetime
import sys
import numpy as np
from collections import defaultdict

def resource_path(relative_path):
    """Get absolute path to resource for dev and PyInstaller."""
    try:
        base_path = sys._MEIPASS if getattr(sys, "frozen", False) else os.path.dirname(__file__)
    except Exception:
        base_path = os.path.abspath(".")
    return os.path.join(base_path, relative_path)

def TempDictonaryPath(filename):
    """Get path to temporary files directory for Jarvis GUI integration."""
    temp_dir = resource_path("Frontend/Files")
    os.makedirs(temp_dir, exist_ok=True)
    return os.path.join(temp_dir, filename)

class AdvancedObjectDetector:
    def __init__(self, model_size='m'):
        self.model = None
        self.pose_model = None
        self.face_cascade = None
        self.model_loaded = False
        self.model_size = model_size
        self._load_models()
    
    def _load_models(self):
        """Load detection and pose estimation models."""
        try:
            # Load YOLO for object detection
            model_name = f'yolov8{self.model_size}.pt'
            sizes = {'n': '6MB', 's': '22MB', 'm': '50MB', 'l': '90MB', 'x': '130MB'}
            print(f"Loading YOLOv8-{self.model_size.upper()} (~{sizes.get(self.model_size, '?')})...")
            self.model = YOLO(model_name)
            
            # Load YOLOv8 Pose model for human pose detection
            print("Loading YOLOv8-Pose for action detection...")
            self.pose_model = YOLO('yolov8n-pose.pt')
            
            # Load Haar Cascade for face detection
            cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            self.face_cascade = cv2.CascadeClassifier(cascade_path)
            
            self.model_loaded = True
            print("✓ All models loaded")
        except Exception as e:
            print(f"✗ Model load failed: {e}")
            self.model_loaded = False
    
    def _get_color_name_hsv(self, bgr_color):
        """Get color name from BGR using HSV color space for better accuracy."""
        b, g, r = bgr_color
        
        # Handle grayscale colors first
        if max(r, g, b) - min(r, g, b) < 30:
            brightness = (r + g + b) / 3
            if brightness > 200:
                return "white"
            elif brightness > 150:
                return "light gray"
            elif brightness > 100:
                return "gray"
            elif brightness > 50:
                return "dark gray"
            else:
                return "black"
        
        # Convert to HSV
        hsv = cv2.cvtColor(np.uint8([[[b, g, r]]]), cv2.COLOR_BGR2HSV)[0][0]
        h, s, v = hsv
        
        # Low saturation = grayish
        if s < 40:
            if v > 200:
                return "white"
            elif v > 100:
                return "light gray"
            else:
                return "dark gray"
        
        # Color detection based on hue
        if h < 10 or h > 170:
            return "red"
        elif h < 25:
            return "orange"
        elif h < 35:
            return "yellow"
        elif h < 85:
            return "green"
        elif h < 130:
            return "blue"
        elif h < 160:
            return "purple"
        else:
            return "pink"
    
    def _get_dominant_colors(self, roi, n_colors=2):
        """Get dominant and secondary colors from region."""
        if roi.size == 0:
            return None, None
        
        # Reshape the image to be a list of pixels
        pixels = roi.reshape(-1, 3)
        pixels = np.float32(pixels)
        
        # K-means clustering
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
        _, labels, centers = cv2.kmeans(pixels, n_colors, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
        
        # Count labels to get dominant color
        unique, counts = np.unique(labels, return_counts=True)
        sorted_indices = np.argsort(-counts)
        
        dominant = self._get_color_name_hsv(centers[sorted_indices[0]])
        secondary = self._get_color_name_hsv(centers[sorted_indices[1]]) if len(sorted_indices) > 1 else None
        
        return dominant, secondary
    
    def _analyze_skin_tone(self, face_roi):
        """Enhanced skin tone detection."""
        if face_roi.size == 0:
            return None
        
        # Convert to YCrCb for better skin detection
        ycrcb = cv2.cvtColor(face_roi, cv2.COLOR_BGR2YCrCb)
        
        # Skin detection mask
        lower = np.array([0, 133, 77], dtype=np.uint8)
        upper = np.array([255, 173, 127], dtype=np.uint8)
        mask = cv2.inRange(ycrcb, lower, upper)
        
        # Get average color of skin pixels
        skin_pixels = face_roi[mask > 0]
        
        if len(skin_pixels) == 0:
            return None
        
        avg_color = skin_pixels.mean(axis=0)
        brightness = avg_color.mean()
        
        # Classify skin tone
        if brightness > 200:
            return "very light"
        elif brightness > 170:
            return "light"
        elif brightness > 130:
            return "medium"
        elif brightness > 90:
            return "tan"
        elif brightness > 60:
            return "brown"
        else:
            return "dark"
    
    def _analyze_hair_color(self, frame, x1, y1, x2, y2):
        """Detect hair color - FIXED for dark hair detection."""
        try:
            person_height = y2 - y1
            person_width = x2 - x1
            
            # Hair region: top 5-20% of person (just above face)
            # Use center 60% of width
            hair_start = int(person_height * 0.05)
            hair_end = int(person_height * 0.20)
            width_margin = int(person_width * 0.20)
            
            hair_roi = frame[y1+hair_start:y1+hair_end, x1+width_margin:x2-width_margin]
            
            if hair_roi.size == 0 or hair_roi.shape[0] < 5 or hair_roi.shape[1] < 5:
                return None
            
            # Convert to HSV for better color detection
            hsv_hair = cv2.cvtColor(hair_roi, cv2.COLOR_BGR2HSV)
            
            # Method 1: Filter out VERY bright pixels (background/ceiling/lights)
            # But keep darker pixels (actual hair)
            brightness_mask = hsv_hair[:,:,2] < 220  # Less strict
            
            if brightness_mask.sum() < 20:  # Not enough valid pixels
                return None
            
            # Get pixels that are likely hair (not too bright)
            valid_hair_pixels = hair_roi[brightness_mask]
            
            if len(valid_hair_pixels) < 20:
                return None
            
            # Convert to grayscale to check overall darkness
            gray_hair = cv2.cvtColor(hair_roi, cv2.COLOR_BGR2GRAY)
            avg_brightness = gray_hair[brightness_mask].mean()
            
            # Get color for darker pixels
            avg_color = valid_hair_pixels.mean(axis=0)
            b, g, r = avg_color
            
            # Check if hair is very dark (black/dark brown)
            if avg_brightness < 60:  # Very dark
                # Check if it's true black or dark brown
                if max(r, g, b) - min(r, g, b) < 15:  # Low color variation = black
                    return "black"
                else:
                    return "dark brown"
            
            # Check for brown hair
            elif avg_brightness < 100:
                return "black"
            
            # For other colors, use HSV-based detection
            else:
                hair_color = self._get_color_name_hsv(avg_color)
                
                # Don't return "gray" or "white" unless brightness is very high
                # (likely detecting background/light)
                if hair_color in ["gray", "light gray", "white"] and avg_brightness < 180:
                    return "black"  # Default to brown for uncertain cases
                
                return hair_color
            
        except Exception:
            return None
    
    def _estimate_gender(self, keypoints, box):
        """Estimate gender from body proportions and pose."""
        try:
            if keypoints is None or len(keypoints) == 0:
                return None
            
            kp = keypoints[0]
            if len(kp) < 17:
                return None
            
            # Get key body points
            left_shoulder = kp[5]
            right_shoulder = kp[6]
            left_hip = kp[11]
            right_hip = kp[12]
            
            # Calculate shoulder width and hip width
            shoulder_width = abs(left_shoulder[0] - right_shoulder[0])
            hip_width = abs(left_hip[0] - right_hip[0])
            
            # Shoulder to hip ratio
            if shoulder_width > 0 and hip_width > 0:
                ratio = shoulder_width / hip_width
                
                # Generally: males have wider shoulders relative to hips
                if ratio > 1.15:
                    return "male"
                elif ratio < 0.95:
                    return "female"
            
            return None  # Uncertain
            
        except Exception:
            return None
    
    def _estimate_age_group(self, box, keypoints):
        """Estimate age group from body proportions."""
        try:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            height = y2 - y1
            width = x2 - x1
            
            # Height-to-width ratio
            aspect_ratio = height / width if width > 0 else 0
            
            # Children are typically more square (lower ratio)
            # Adults are taller relative to width
            if aspect_ratio < 1.5:
                return "child"
            elif aspect_ratio < 2.3:
                return "adult"
            else:
                return "tall adult"
            
            # Could also use head-to-body ratio if keypoints available
            if keypoints is not None and len(keypoints) > 0:
                kp = keypoints[0]
                if len(kp) >= 17:
                    nose = kp[0]
                    left_ankle = kp[15]
                    right_ankle = kp[16]
                    
                    # Head position relative to body
                    ankle_y = (left_ankle[1] + right_ankle[1]) / 2
                    body_height = ankle_y - nose[1]
                    
                    if body_height < height * 0.6:
                        return "child"
            
            return "adult"
            
        except Exception:
            return None
    
    def _detect_object_state(self, label, roi):
        """Detect object state (open/closed for scissors, books, etc.) - FIXED."""
        try:
            if label not in ['scissors', 'book']:
                return None
            
            # Convert to grayscale
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            
            # For scissors: better open/closed detection
            if label == 'scissors':
                h, w = gray.shape
                aspect_ratio = w / h if h > 0 else 0
                
                # Method 1: Aspect ratio analysis
                # Open scissors form a V shape = TALLER (more vertical)
                # Closed scissors are more horizontal/narrow
                
                # Apply threshold and count white pixels
                _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
                white_pixels = np.sum(binary == 255)
                total_pixels = h * w
                fill_ratio = white_pixels / total_pixels if total_pixels > 0 else 0
                
                # Method 2: Check vertical spread
                # Open scissors have more vertical spread
                edges = cv2.Canny(gray, 50, 150)
                
                # Find topmost and bottommost edge pixels
                edge_rows = np.where(np.any(edges > 0, axis=1))[0]
                if len(edge_rows) > 0:
                    vertical_spread = (edge_rows[-1] - edge_rows[0]) / h if h > 0 else 0
                else:
                    vertical_spread = 0
                
                # Decision logic:
                # Open scissors: taller shape (aspect < 1.8) OR high vertical spread
                # Closed scissors: wider shape (aspect > 2.2) OR low vertical spread
                
                if aspect_ratio < 1.5 or vertical_spread > 0.7:
                    return "open"
                elif aspect_ratio > 2.5 or vertical_spread < 0.4:
                    return "closed"
                else:
                    # Borderline case - use fill ratio
                    if fill_ratio > 0.3:
                        return "closed"
                    else:
                        return "open"
            
            # For books: check aspect ratio
            elif label == 'book':
                h, w = roi.shape[:2]
                aspect = w / h if h > 0 else 0
                
                # Open books are significantly wider
                if aspect > 1.4:
                    return "open"
                else:
                    return "closed"
            
            return None
            
        except Exception:
            return None
    
    def _detect_text_ocr(self, roi):
        """Simple text detection (optional - uses Tesseract if available)."""
        try:
            import pytesseract
            
            # Convert to grayscale
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            
            # Apply threshold to get better OCR results
            _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            
            # Perform OCR
            text = pytesseract.image_to_string(thresh, config='--psm 6')
            text = text.strip()
            
            if len(text) > 2:
                # Return first few words
                words = text.split()[:3]
                return " ".join(words)
            
            return None
            
        except:
            # Tesseract not available
            return None
    
    def _analyze_person_pose(self, keypoints):
        """Analyze person's pose to determine action."""
        if keypoints is None or len(keypoints) == 0:
            return None
        
        try:
            kp = keypoints[0]
            if len(kp) < 17:  # COCO format has 17 keypoints
                return None
            
            # Extract key points (x, y, confidence)
            nose = kp[0]
            left_shoulder = kp[5]
            right_shoulder = kp[6]
            left_elbow = kp[7]
            right_elbow = kp[8]
            left_wrist = kp[9]
            right_wrist = kp[10]
            
            actions = []
            
            # Check if hands are raised (waving/celebrating)
            if (left_wrist[1] < left_shoulder[1] - 50 or 
                right_wrist[1] < right_shoulder[1] - 50):
                actions.append("raising hands")
            
            # Check if person is sitting (hips higher than knees)
            left_hip = kp[11]
            right_hip = kp[12]
            left_knee = kp[13]
            right_knee = kp[14]
            
            if (left_hip[1] < left_knee[1] - 50 and right_hip[1] < right_knee[1] - 50):
                actions.append("sitting")
            elif (left_hip[1] > left_knee[1] + 30 and right_hip[1] > right_knee[1] + 30):
                actions.append("standing")
            
            # Check if person is holding something (hands close together)
            if (abs(left_wrist[0] - right_wrist[0]) < 100 and 
                abs(left_wrist[1] - right_wrist[1]) < 100):
                actions.append("holding something")
            
            return ", ".join(actions) if actions else None
            
        except Exception:
            return None
    
    def _analyze_face(self, frame, x1, y1, x2, y2):
        """Analyze face for basic features."""
        try:
            face_region = frame[y1:y2, x1:x2]
            gray_face = cv2.cvtColor(face_region, cv2.COLOR_BGR2GRAY)
            
            # Detect face
            faces = self.face_cascade.detectMultiScale(
                gray_face, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
            )
            
            if len(faces) == 0:
                return None
            
            features = []
            
            # Analyze brightness (rough skin tone indicator)
            avg_brightness = gray_face.mean()
            if avg_brightness > 180:
                features.append("bright lighting")
            elif avg_brightness < 80:
                features.append("low lighting")
            
            # Detect if wearing glasses (look for rectangular regions)
            edges = cv2.Canny(gray_face, 50, 150)
            contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            rectangular_count = 0
            for contour in contours:
                perimeter = cv2.arcLength(contour, True)
                approx = cv2.approxPolyDP(contour, 0.04 * perimeter, True)
                if len(approx) == 4:  # Rectangle
                    rectangular_count += 1
            
            if rectangular_count > 2:
                features.append("possibly wearing glasses")
            
            return ", ".join(features) if features else "visible face"
            
        except Exception:
            return None
    
    def _analyze_object_interaction(self, person_box, object_boxes, object_labels):
        """Determine if person is interacting with objects."""
        px1, py1, px2, py2 = person_box
        person_center_x = (px1 + px2) / 2
        person_center_y = (py1 + py2) / 2
        
        interactions = []
        
        for (ox1, oy1, ox2, oy2), label in zip(object_boxes, object_labels):
            obj_center_x = (ox1 + ox2) / 2
            obj_center_y = (oy1 + oy2) / 2
            
            # Check if object is near person's hands (roughly middle-lower region)
            distance = np.sqrt((person_center_x - obj_center_x)**2 + (person_center_y - obj_center_y)**2)
            person_height = py2 - py1
            
            # If object is within person's reach
            if distance < person_height * 0.8:
                # Check if object is in hand region (middle height, left or right)
                if py1 + person_height * 0.3 < obj_center_y < py2:
                    interactions.append(f"holding {label}")
        
        return ", ".join(interactions) if interactions else None
    
    def _get_detailed_description(self, label, box, frame, all_detections, pose_keypoints=None):
        """Generate detailed description including interactions."""
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        width = x2 - x1
        height = y2 - y1
        area = width * height
        frame_area = frame.shape[0] * frame.shape[1]
        size_percent = (area / frame_area) * 100
        
        # Size
        if size_percent > 40:
            size = "large"
        elif size_percent > 15:
            size = "medium"
        else:
            size = "small"
        
        # Position
        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2
        frame_width = frame.shape[1]
        frame_height = frame.shape[0]
        
        if center_x < frame_width * 0.33:
            h_pos = "left"
        elif center_x > frame_width * 0.66:
            h_pos = "right"
        else:
            h_pos = "center"
        
        if center_y < frame_height * 0.33:
            v_pos = "top"
        elif center_y > frame_height * 0.66:
            v_pos = "bottom"
        else:
            v_pos = "middle"
        
        position = f"{v_pos}-{h_pos}" if v_pos != "middle" or h_pos != "center" else "center"
        
        # Color analysis for objects
        roi = frame[y1:y2, x1:x2]
        dominant_color = None
        secondary_color = None
        
        if roi.size > 0:
            dominant_color, secondary_color = self._get_dominant_colors(roi, n_colors=2)
        
        # Build base description
        desc_parts = []
        
        # Person-specific detailed analysis
        if label == "person":
            # Age group
            age_group = self._estimate_age_group(box, pose_keypoints)
            if age_group:
                desc_parts.append(age_group)
            
            # Gender
            gender = self._estimate_gender(pose_keypoints, box)
            if gender:
                desc_parts.append(gender)
            
            desc_parts.append(size)
            desc_parts.append("person")
            
            # Skin tone
            skin_tone = self._analyze_skin_tone(roi)
            if skin_tone:
                desc_parts.append(f"({skin_tone} skin)")
            
            # Hair color
            hair_color = self._analyze_hair_color(frame, x1, y1, x2, y2)
            if hair_color:
                desc_parts.append(f"{hair_color} hair")
            
            
            # Face features
            face_info = self._analyze_face(frame, x1, y1, x2, y2)
            if face_info:
                desc_parts.append(f"({face_info})")
            
            # Check for interactions with other objects
            object_boxes = []
            object_labels = []
            for det in all_detections:
                if det['label'] != 'person':
                    ox1, oy1, ox2, oy2 = det['box']
                    object_boxes.append((ox1, oy1, ox2, oy2))
                    object_labels.append(det['label'])
            
            if object_boxes:
                interaction = self._analyze_object_interaction(
                    (x1, y1, x2, y2), object_boxes, object_labels
                )
                if interaction:
                    desc_parts.append(f"[{interaction}]")
        
        # Object-specific analysis
        else:
            # Color for objects
            color_desc = []
            if dominant_color:
                color_desc.append(dominant_color)
            if secondary_color and secondary_color != dominant_color:
                color_desc.append("/".join([dominant_color, secondary_color]))
            
            if color_desc:
                desc_parts.append(color_desc[0])
            
            desc_parts.extend([size, label])
            
            # Object state
            state = self._detect_object_state(label, roi)
            if state:
                desc_parts.append(f"({state})")
            
            # Text detection (optional)
            text = self._detect_text_ocr(roi)
            if text:
                desc_parts.append(f"[text: {text}]")
        
        return " ".join(desc_parts), position, size_percent
    
    def scan_for_objects(self, num_frames=4):
        """Scan environment by capturing and analyzing specific number of frames."""
        if not self.model_loaded:
            print("✗ Models not loaded")
            return []
        
        cap = None
        captured_frames = []
        
        try:
            print(f"🔍 Capturing {num_frames} frames for analysis...")
            cap = cv2.VideoCapture(0)
            if not cap.isOpened():
                print("✗ Webcam unavailable")
                return []
            
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            
            # Allow camera to warm up
            for _ in range(5):
                cap.read()
            
            # Capture frames
            print("📸 Capturing frames...", end=" ")
            
            for i in range(num_frames):
                ret, frame = cap.read()
                if not ret:
                    print(f"\n✗ Failed to capture frame {i+1}")
                    continue
                captured_frames.append(frame.copy())  # Make a copy to store
                print(f"{i+1}", end=" ")
                time.sleep(0.1)  # Small delay between captures
            
            print(f"\n✓ Captured {len(captured_frames)} frames")
            
            # CLOSE CAMERA IMMEDIATELY AFTER CAPTURE
            cap.release()
            cv2.destroyAllWindows()
            print("📷 Camera closed")
            cap = None  # Set to None so finally block doesn't try to release again
            
            if not captured_frames:
                print("✗ No frames captured")
                return []
            
            # Analyze all captured frames
            print("🔬 Analyzing frames...")
            detected_objects = defaultdict(lambda: {
                "count": 0, "max_conf": 0, "details": None, "pose_actions": []
            })
            
            for frame_idx, frame in enumerate(captured_frames):
                print(f"  Frame {frame_idx + 1}/{len(captured_frames)}...", end=" ")
                
                # Run object detection
                results = self.model(frame, verbose=False, conf=0.45, iou=0.4)
                
                # Collect all detections for interaction analysis
                all_detections = []
                
                for r in results:
                    if r.boxes is not None:
                        for box in r.boxes:
                            class_id = int(box.cls[0].item())
                            confidence = float(box.conf[0].item())
                            label = r.names[class_id]
                            x1, y1, x2, y2 = map(int, box.xyxy[0])
                            
                            all_detections.append({
                                'label': label,
                                'box': (x1, y1, x2, y2),
                                'confidence': confidence,
                                'box_obj': box
                            })
                
                # Get pose information for people
                pose_results = self.pose_model(frame, verbose=False)
                pose_keypoints_list = []
                pose_actions = {}
                
                for pr in pose_results:
                    if pr.keypoints is not None:
                        for idx, kp in enumerate(pr.keypoints.data):
                            kp_numpy = kp.cpu().numpy()
                            pose_keypoints_list.append(kp_numpy)
                            action = self._analyze_person_pose([kp_numpy])
                            if action:
                                pose_actions[idx] = action
                
                # Process detections with context
                person_idx = 0
                for det in all_detections:
                    label = det['label']
                    confidence = det['confidence']
                    box = det['box_obj']
                    
                    # Get keypoints for this person if available
                    current_keypoints = None
                    if label == "person" and person_idx < len(pose_keypoints_list):
                        current_keypoints = [pose_keypoints_list[person_idx]]
                    
                    # Get detailed description
                    description, position, size_pct = self._get_detailed_description(
                        label, box, frame, all_detections, current_keypoints
                    )
                    
                    # Add pose action for people
                    if label == "person" and person_idx in pose_actions:
                        action = pose_actions[person_idx]
                        description += f" [{action}]"
                        person_idx += 1
                    
                    key = f"{label}_{position}"
                    detected_objects[key]["count"] += 1
                    
                    if confidence > detected_objects[key]["max_conf"]:
                        detected_objects[key]["max_conf"] = confidence
                        detected_objects[key]["details"] = (description, position, confidence)
                
                print("✓")
            
            print(f"✓ Analysis complete")
            
            # Compile results - keep objects seen in at least 1 frame
            final_objects = []
            for obj_data in detected_objects.values():
                if obj_data["details"]:
                    desc, pos, conf = obj_data["details"]
                    final_objects.append({
                        "description": desc,
                        "position": pos,
                        "confidence": conf,
                        "frequency": obj_data["count"]
                    })
            
            final_objects.sort(key=lambda x: x["confidence"], reverse=True)
            self._save_results(final_objects)
            
            return final_objects
            
        except Exception as e:
            print(f"✗ Scan error: {e}")
            import traceback
            traceback.print_exc()
            return []
        finally:
            if cap:
                cap.release()
            cv2.destroyAllWindows()
    
    def _save_results(self, objects):
        """Save results to file."""
        try:
            timestamp = datetime.now().strftime("%H:%M:%S")
            result = f"[{timestamp}] Objects: {len(objects)}\n\n"
            
            if objects:
                for i, obj in enumerate(objects, 1):
                    result += f"{i}. {obj['description']} at {obj['position']} ({obj['confidence']:.0%})\n"
            else:
                result += "No objects detected\n"
            
            with open(TempDictonaryPath("ObjectDetectionResults.data"), "w") as f:
                f.write(result.strip())
            
            with open(TempDictonaryPath("Status.data"), "w") as f:
                f.write("Available...")
                
        except Exception as e:
            print(f"✗ Save error: {e}")

def run_object_detection(num_frames=4, model_size='m'):
    """Run advanced object detection by capturing specific number of frames."""
    num_frames = max(3, min(5, num_frames))  # Limit between 3-5 frames
    
    detector = AdvancedObjectDetector(model_size=model_size)
    
    if not detector.model_loaded:
        return []
    
    objects = detector.scan_for_objects(num_frames=num_frames)
    
    descriptions = []
    for obj in objects:
        descriptions.append(obj['description'])
    
    return descriptions

def print_detection_results(objects):
    """Pretty print results."""
    print("\n" + "=" * 70)
    print(f"📋 ADVANCED DETECTION RESULTS ({len(objects)} objects)")
    print("=" * 70)
    
    if objects:
        for i, obj in enumerate(objects, 1):
            print(f"{i:2d}. {obj}")
    else:
        print("No objects detected")
    
    print("=" * 70)

def object_detection_fun():
    num_frames = 4  # Capture 4 frames by default (3-5 range)
    model = 'm'
    
    print("=" * 70)
    
    try:
        objects = run_object_detection(num_frames=num_frames, model_size=model)
        if objects == []:
            print('it was empty :(')    
        return(objects)
    except Exception as e:
        print(f"\n✗ Failed: {e}")
        return([f"\n✗ Failed: {e}"])


if __name__ == "__main__":
    print("=" * 70)
    print("🖥️  JARVIS ENHANCED OBJECT DETECTION")
    print("=" * 70)
    print(object_detection_fun())