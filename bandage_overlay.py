import cv2
import numpy as np

def overlay_bandage(background_img, bandage_img, detection_info, scale_mult=1.0):
    if not detection_info:
        return background_img
    
    bbox = detection_info["bbox"]
    angle = detection_info["angle"]
    center = detection_info["center"]
    major_axis, minor_axis = detection_info["axes"]
    
    # Ensure bandage has alpha channel
    if len(bandage_img.shape) == 3: # Check if BGR
        bandage_img = cv2.cvtColor(bandage_img, cv2.COLOR_BGR2BGRA)
    
    bg_h, bg_w = background_img.shape[:2]
    bd_h, bd_w = bandage_img.shape[:2]
    
    # Scale band-aid based on the coverage needed
    # We need to cover the Major Axis (length) AND the Minor Axis (width)
    # Bandage aspect ratio (w/h) is typically > 1 (long).
    
    # Scale band-aid based on the coverage needed
    # We need to cover the Major Axis (length) AND the Minor Axis (width)
    
    # Buffer factor: previously 1.3. User requested a bit larger, so 1.5.
    BUFFER = 1.5 * scale_mult
    
    # Calculate scale needed for length
    scale_len = major_axis * BUFFER / bd_w
    
    # Calculate scale needed for width (ensure it's wide enough)
    scale_wid = minor_axis * BUFFER / bd_h
    
    # Use the larger scale to ensure full coverage
    scale_factor = max(scale_len, scale_wid)
    
    # Cap the scale to avoid massive bandages on large images/wounds
    # Optional: ensure bandage isn't larger than the background image
    # For now, just relying on the smaller buffer.
    
    new_w = int(bd_w * scale_factor)
    new_h = int(bd_h * scale_factor)
    res_bandaid = cv2.resize(bandage_img, (new_w, new_h))
    
    # Create a canvas large enough to hold the rotated band-aid
    diag = int(np.sqrt(new_w**2 + new_h**2))
    canvas = np.zeros((diag, diag, 4), dtype=np.uint8)
    
    # Center the band-aid on this canvas
    off_x = (diag - new_w) // 2
    off_y = (diag - new_h) // 2
    canvas[off_y:off_y+new_h, off_x:off_x+new_w] = res_bandaid
    
    # Rotate the canvas
    # Adjust angle: Bandage is horizontal, fitEllipse angle needs -90 offset to align
    adjusted_angle = angle - 90
    M = cv2.getRotationMatrix2D((diag//2, diag//2), adjusted_angle, 1.0)
    rotated_bandaid = cv2.warpAffine(canvas, M, (diag, diag))
    
    # Calculate top-left position to place this rotated canvas on background so its center matches wound center
    tl_x = center[0] - diag // 2
    tl_y = center[1] - diag // 2
    
    result = background_img.copy()
    
    # Alpha Blending logic adapted for the crop
    y1, y2 = max(0, tl_y), min(bg_h, tl_y + diag)
    x1, x2 = max(0, tl_x), min(bg_w, tl_x + diag)
    
    # Define corresponding slice on band-aid canvas
    by1, by2 = y1 - tl_y, y2 - tl_y
    bx1, bx2 = x1 - tl_x, x2 - tl_x
    
    if y2 <= y1 or x2 <= x1:
        return result
        
    fg = rotated_bandaid[by1:by2, bx1:bx2]
    bg_slice = result[y1:y2, x1:x2]
    
    # Extract alpha
    alpha = fg[:, :, 3] / 255.0
    alpha = np.stack([alpha]*3, axis=2)
    
    fg_rgb = fg[:, :, :3]
    
    # Blend
    blended = (fg_rgb * alpha + bg_slice * (1 - alpha)).astype(np.uint8)
    
    result[y1:y2, x1:x2] = blended
    
    return result