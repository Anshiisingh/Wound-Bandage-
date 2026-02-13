import cv2
import numpy as np

def detect_wound(image):
    # Preprocessing
    blur = cv2.GaussianBlur(image, (5, 5), 0)
    
    # 1. Skin Segmentation (Arm Detection) using YCrCb
    ycrcb = cv2.cvtColor(blur, cv2.COLOR_BGR2YCrCb)
    
    # Standard skin color range in YCrCb
    # Note: OpenCV YCrCb order is Y, Cr, Cb
    # Range: Cr [133, 173], Cb [77, 127]
    min_YCrCb = np.array([0, 133, 77], np.uint8)
    max_YCrCb = np.array([255, 173, 127], np.uint8)
    
    mask_skin = cv2.inRange(ycrcb, min_YCrCb, max_YCrCb)
    
    # Clean up skin mask
    kernel = np.ones((5,5), np.uint8)
    mask_skin = cv2.morphologyEx(mask_skin, cv2.MORPH_OPEN, kernel)
    mask_skin = cv2.morphologyEx(mask_skin, cv2.MORPH_CLOSE, kernel, iterations=3)
    
    # Debug: Save arm mask
    cv2.imwrite("debug_arm_mask.jpg", mask_skin)
    
    # Find largest contour for the arm
    contours, _ = cv2.findContours(mask_skin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, 0
    
    arm_contour = max(contours, key=cv2.contourArea)
    mask_arm = np.zeros_like(mask_skin)
    cv2.drawContours(mask_arm, [arm_contour], -1, 255, -1)
    
    # 2. Adaptive Anomaly Detection (Wound within Skin)
    # Convert to Lab to use 'a' channel (Green-Red)
    lab = cv2.cvtColor(blur, cv2.COLOR_BGR2Lab)
    l, a, b = cv2.split(lab)
    
    # Mask out background to calculate stats only on the arm
    # Note: mask_arm is uint8 0 or 255
    
    if np.count_nonzero(mask_arm) == 0:
        return None, 0

    # Get 'a' values where mask_arm is true
    a_skin_pixels = a[mask_arm > 0]
    
    if len(a_skin_pixels) == 0:
        return None, 0
        
    mean_a = np.mean(a_skin_pixels)
    std_a = np.std(a_skin_pixels)
    
    # Adaptive Threshold: Wounds are "redder" than average skin
    # Tune K factor. 2.5 was found effective in testing.
    k_factor = 2.5
    threshold = mean_a + k_factor * std_a
    
    # 3. Create Wound Mask
    # Pixel must be in arm AND have high redness
    _, mask_redness = cv2.threshold(a, threshold, 255, cv2.THRESH_BINARY)
    mask_wound = cv2.bitwise_and(mask_redness, mask_redness, mask=mask_arm)
    
    # Clean up wound mask
    mask_wound = cv2.morphologyEx(mask_wound, cv2.MORPH_OPEN, kernel)
    mask_wound = cv2.morphologyEx(mask_wound, cv2.MORPH_CLOSE, kernel)
    
    # Debug: Save wound mask
    cv2.imwrite("debug_wound_mask.jpg", mask_wound)
    
    # 4. Find Wound Contour
    contours, _ = cv2.findContours(mask_wound, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if not contours:
        return None
    
    # Filter very small noise
    valid_contours = [c for c in contours if cv2.contourArea(c) > 50]
    
    if not valid_contours:
        return None
        
    # --- Distance-Based Merging ---
    # 1. Find the largest contour (primary wound candidate)
    main_contour = max(valid_contours, key=cv2.contourArea)
    M = cv2.moments(main_contour)
    if M["m00"] == 0: return None
    cx = int(M["m10"] / M["m00"])
    cy = int(M["m01"] / M["m00"])
    main_center = np.array([cx, cy])
    
    merged_contours = [main_contour]
    
    # 2. Merge other contours only if they are close enough
    # Distance threshold: e.g., 100 pixels (adjustable)
    MAX_DIST = 100 
    
    for c in valid_contours:
        if c is main_contour: continue
        
        M_c = cv2.moments(c)
        if M_c["m00"] == 0: continue
        cx_c = int(M_c["m10"] / M_c["m00"])
        cy_c = int(M_c["m01"] / M_c["m00"])
        c_center = np.array([cx_c, cy_c])
        
        dist = np.linalg.norm(main_center - c_center)
        
        if dist < MAX_DIST:
            merged_contours.append(c)
            
    # Combine valid merged contours
    if len(merged_contours) == 1:
        # Just use the single main contour
        all_points = main_contour
    else:
        all_points = np.vstack(merged_contours)
    
    # Calculate convex hull for bounding box
    hull = cv2.convexHull(all_points)
    x, y, w, h = cv2.boundingRect(hull)
    
    angle = 0
    center = (x + w//2, y + h//2)
    major_axis = max(w, h)
    minor_axis = min(w, h)
    
    # Use fitEllipse on the specific points (merged)
    if len(all_points) >= 5:
        (x_e, y_e), (MA, ma), angle = cv2.fitEllipse(all_points)
        center = (int(x_e), int(y_e))
        major_axis = MA
        minor_axis = ma
        
    return {
        "bbox": (x, y, w, h),
        "angle": angle,
        "center": center,
        "axes": (major_axis, minor_axis)
    }