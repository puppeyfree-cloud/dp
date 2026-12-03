import cv2
import numpy as np
import matplotlib.pyplot as plt

# Read grayscale image
img = cv2.imread("spidy.jpg", 0)

if img is None:
    print("Image not found")
    exit()

# FFT and shift zero frequency to center
f = np.fft.fftshift(np.fft.fft2(img))
magnitude = 20 * np.log(np.abs(f) + 1)

# Image center
rows, cols = img.shape
crow, ccol = rows // 2, cols // 2

# Radius for low-pass filter
r = 30

# Create low-pass mask
low = np.zeros((rows, cols), np.uint8)
cv2.circle(low, (ccol, crow), r, 1, -1)

# Create high-pass mask
high = 1 - low

# Apply filters
low_img = np.abs(np.fft.ifft2(np.fft.ifftshift(f * low)))
high_img = np.abs(np.fft.ifft2(np.fft.ifftshift(f * high)))

# Normalize outputs for display
low_img = cv2.normalize(
    low_img, None, 0, 255, cv2.NORM_MINMAX
).astype(np.uint8)

high_img = cv2.normalize(
    high_img, None, 0, 255, cv2.NORM_MINMAX
).astype(np.uint8)

# Display results
images = [img, magnitude, low, low_img, high, high_img]

titles = [
    "Original",
    "FFT Spectrum",
    "Low Pass Mask",
    "Low Pass Output",
    "High Pass Mask",
    "High Pass Output"
]

for i in range(6):
    plt.subplot(2, 3, i + 1)
    plt.imshow(images[i], cmap="gray")
    plt.title(titles[i])
    plt.axis("off")

plt.tight_layout()
plt.show()