import cv2
import numpy as np
import os

def predic(imag):
    if len(imag.shape) == 2:
        row, col = imag.shape
        chann = 1
        img = imag.reshape(row, col, 1)
    else:
        row, col, chann = imag.shape
        img = imag
    
    predicted1 = np.zeros((row, col, chann), dtype=np.float64)
    predicted1[0, :, :] = img[0, :, :]
    predicted1[:, 0, :] = img[:, 0, :]

    for cha in range(chann):
        for ir in range(1, row):
            for ic in range(1, col):
                x = img[ir, ic-1, cha]
                y = img[ir-1, ic-1, cha]
                z = img[ir-1, ic, cha]

                if y <= min(x, z):
                    P1 = max(x, z)
                elif y > max(x, z):
                    P1 = min(x, z)
                else:
                    P1 = x + z - y

                predicted1[ir, ic, cha] = P1
    
    if chann == 1:
        return predicted1.reshape(row, col)
    return predicted1

def Compression():
    print("="*50)
    
    imagpath = input("Enter image path: ").strip()
    
    if imagpath == "":
        originimag = np.array([
            [5, 7, 8, 10],
            [6, 9, 10, 12],
            [7, 8, 11, 11],
            [9, 10, 11, 14]
        ], dtype=np.uint8)
        print("Using default 4x4 test matrix.")
        is_RGB = False
    else:
        imag_BGR = cv2.imread(imagpath)
        if imag_BGR is None:
            print("Error: Image could not be loaded!")
            return
        
        originimag = cv2.cvtColor(imag_BGR, cv2.COLOR_BGR2RGB)
        
        if len(originimag.shape) == 2:
            is_RGB = False
            print("Grayscale image loaded.")
        else:
            is_RGB = True
            print("RGB image loaded.")
    
    print(f"\nImage shape: {originimag.shape}")
    
    imag_float = originimag.astype(np.float64)
    
    predicted = predic(imag_float)
    error = imag_float - predicted
    
    os.makedirs("Temp_Data", exist_ok=True)
    
    np.save("Temp_Data/original_img.npy", originimag)
    np.save("Temp_Data/predicted.npy", predicted)
    np.save("Temp_Data/error.npy", error)
    
    with open("Temp_Data/image_info.txt", "w") as g:
        g.write(f"is_rgb={is_RGB}\n")
        g.write(f"shape={originimag.shape}\n")
    
    print("Saved files in 'Temp_Data' folder:")
    print("  - original_img.npy")
    print("  - predicted.npy")
    print("  - error.npy")
    print("  - image_info.txt")
    
    min_error = np.min(error)
    max_error = np.max(error)
    print(f"\nError range: [{min_error:.2f}, {max_error:.2f}]")

if __name__ == "__main__":
    Compression()
