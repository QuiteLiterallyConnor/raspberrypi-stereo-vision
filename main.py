import cv2
import numpy as np
import matplotlib.pyplot as plt

# ---------- Step 1: Load images ----------
cams = ['cam1', 'cam2', 'cam3']
images = {}

for cam in cams:
    img0 = cv2.imread(f'{cam}_0000.jpg', cv2.IMREAD_GRAYSCALE)
    img2 = cv2.imread(f'{cam}_0002.jpg', cv2.IMREAD_GRAYSCALE)
    if img0 is None or img2 is None:
        raise FileNotFoundError(f"Images for {cam} not found")
    images[cam] = (img0, img2)

# ---------- Step 2: Compute optical flow (motion maps) ----------
def compute_motion_map(img0, img2):
    flow = cv2.calcOpticalFlowFarneback(
        img0, img2, None,
        pyr_scale=0.5, levels=3, winsize=15,
        iterations=3, poly_n=5, poly_sigma=1.2, flags=0
    )
    mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    return mag

motion_maps = {}
for cam in cams:
    motion_maps[cam] = compute_motion_map(*images[cam])

# ---------- Step 3: Stereo vision (disparity → depth) ----------
stereo = cv2.StereoBM_create(numDisparities=64, blockSize=15)

img1_L, img1_R = images['cam1'][0], images['cam2'][0]
img2_L, img2_R = images['cam1'][0], images['cam3'][0]

disp_12 = stereo.compute(img1_L, img1_R).astype(np.float32) / 16.0
disp_13 = stereo.compute(img2_L, img2_R).astype(np.float32) / 16.0

# ---------- Step 4: Fuse depth maps ----------
disp_fused = np.nanmean(np.stack([disp_12, disp_13]), axis=0)

# Normalize disparity for segmentation
disp_norm = cv2.normalize(disp_fused, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

# ---------- Step 5: Segment small clumps ----------
_, thresh = cv2.threshold(disp_norm, 30, 255, cv2.THRESH_BINARY)
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
clean = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)
clean = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, kernel, iterations=1)

# Connected component analysis
num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(clean, connectivity=8)

# ---------- Step 6: Filter and label small clumps ----------
min_size = 20
max_size = 500

segmented = cv2.cvtColor(disp_norm, cv2.COLOR_GRAY2BGR)

for i in range(1, num_labels):  # skip background
    x, y, w, h, area = stats[i]
    cx, cy = centroids[i]
    if min_size <= area <= max_size:
        cv2.rectangle(segmented, (x, y), (x + w, y + h), (0, 0, 255), 2)
        cv2.putText(segmented, f"Clump {i} ({area}px)", (x, y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)

# ---------- Step 7: Save segmented result as JPG ----------
output_filename = "segmented_clumps.jpg"
cv2.imwrite(output_filename, segmented)
print(f"[✓] Segmented clumps image saved as {output_filename}")

# ---------- Step 8: Visualization ----------
titles = ["Cam1 motion", "Cam2 motion", "Cam3 motion", 
          "Stereo Cam1-Cam2", "Stereo Cam1-Cam3", "Fused disparity", "Segmented small clumps"]
images_to_show = [motion_maps['cam1'], motion_maps['cam2'], motion_maps['cam3'],
                  disp_12, disp_13, disp_fused, segmented]

plt.figure(figsize=(16, 12))
for i, (title, img) in enumerate(zip(titles, images_to_show)):
    plt.subplot(3, 3, i + 1)
    plt.title(title)
    cmap = 'inferno' if len(img.shape) == 2 else None
    plt.imshow(img, cmap=cmap)
    plt.axis('off')

plt.tight_layout()
plt.show()
