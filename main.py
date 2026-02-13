import cv2
import os
from wound_detector import detect_wound
from bandage_overlay import overlay_bandage

input_folder = "input_images"
bandage_path = "bandage.png"

for file in os.listdir(input_folder):

    # Create output directory for results
    output_dir = "output_images"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    if file.endswith(".jpg"):

        print("Processing", file)

        img = cv2.imread(os.path.join(input_folder, file))
        original = img.copy()

        # Updated detection returns dict
        detection_result = detect_wound(img)
        
        # --- MANUAL CONFIGURATION (Overrides) ---
        # Format: "filename.jpg": {
        #    "angle": degrees (relative), 
        #    "fixed_angle": degrees (absolute, ignores detection),
        #    "offset": (dx, dy), 
        #    "scale": multiplier
        # }
        MANUAL_CONFIG = {
            "arm2.jpg": {"fixed_angle": 8, "offset": (-10, 10), "scale": 1.3}, # CW 8, Left 10, Down 10
            "arm1.jpg": {"offset": (0, 10)}, # LOCKED: Optimized position
            "arm3.jpg": {"scale": 1.2},      # LOCKED: Increased size
        }
        
        scale_val = 1.0
        
        if detection_result and file in MANUAL_CONFIG:
            config = MANUAL_CONFIG[file]
            print(f"Applying manual config for {file}: {config}")
            
            # Use fixed_angle if present, otherwise add relative angle
            if "fixed_angle" in config:
                detection_result["angle"] = config["fixed_angle"]
            elif "angle" in config:
                detection_result["angle"] += config["angle"]
                
            if "offset" in config:
                cx, cy = detection_result["center"]
                dx, dy = config["offset"]
                detection_result["center"] = (cx + dx, cy + dy)
                
            if "scale" in config:
                scale_val = config["scale"]
        # ----------------------------------------
        
        if detection_result:
            # Use imread with alpha flag for bandage just in case, though overlay handles conversion
            bandage = cv2.imread(bandage_path, cv2.IMREAD_UNCHANGED)
            result = overlay_bandage(img, bandage, detection_result, scale_mult=scale_val)
        else:
            print("No wound detected")
            result = img

        # Save the result image
        save_path = os.path.join(output_dir, f"result_{file}")
        cv2.imwrite(save_path, result)
        print(f"Saved result to {save_path}")

        cv2.imshow("Original", original)
        cv2.imshow("Bandage Applied", result)

        cv2.waitKey(0)
        cv2.destroyAllWindows()
