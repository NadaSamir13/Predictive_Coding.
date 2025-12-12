import cv2
import numpy as np
import os


def predictor(image):
    # if the image has 2 channels (grayscale)
    if len(image.shape) == 2:
        row, col = image.shape
        channel = 1
        img = image.reshape(row, col, 1)
    else: # RGB image
        row, col, channel = image.shape
        img = image

    predicted = np.zeros((row, col, channel), dtype=np.float64)
    predicted[0, :, :] = img[0, :, :]
    predicted[:, 0, :] = img[:, 0, :]

    # predict each pixel value
    for ch in range(channel):
        for r in range(1, row):
            for c in range(1, col):
                x = img[r, c - 1, ch]  # left
                y = img[r - 1, c - 1, ch]  # top left
                z = img[r - 1, c, ch]  # top

                if y <= min(x, z):
                    P1 = max(x, z)
                elif y > max(x, z):
                    P1 = min(x, z)
                else:
                    P1 = x + z - y

                predicted[r, c, ch] = P1

    if channel == 1:
        return predicted.reshape(row, col)
    return predicted


def compress():
    print("=" * 50)

    imgPath = input("Enter image path: ").strip()

    if imgPath == "":
        originalImg = np.array([
            [5, 7, 8, 10],
            [6, 9, 10, 12],
            [7, 8, 11, 11],
            [9, 10, 11, 14]
        ], dtype=np.uint8)
        print("Using default 4x4 test matrix.")
        is_RGB = False
    else:
        image_RGB = cv2.imread(imgPath)
        if image_RGB is None:
            print("Error: Image could not be loaded!")
            return

        originalImg = cv2.cvtColor(image_RGB, cv2.COLOR_BGR2RGB)

        if len(originalImg.shape) == 2:
            is_RGB = False
            print("Grayscale image loaded.")
        else:
            is_RGB = True
            print("RGB image loaded.")

    print(f"\nImage shape: {originalImg.shape}")

    image_float = originalImg.astype(np.float64)

    predicted = predictor(image_float)
    error = image_float - predicted

    os.makedirs("Temp_Data", exist_ok=True)

    np.save("Temp_Data/original_img.npy", originalImg)
    np.save("Temp_Data/predicted.npy", predicted)
    np.save("Temp_Data/error.npy", error)

    with open("Temp_Data/image_info.txt", "w") as g:
        g.write(f"is_rgb={is_RGB}\n")
        g.write(f"shape={originalImg.shape}\n")

    print("Saved files in 'Temp_Data' folder:")
    print("  - original_img.npy")
    print("  - predicted.npy")
    print("  - error.npy")
    print("  - image_info.txt")

    min_error = np.min(error)
    max_error = np.max(error)
    print(f"\nError range: [{min_error:.2f}, {max_error:.2f}]")


def decompress():
    return
