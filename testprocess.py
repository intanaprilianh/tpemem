#import

import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

#baca path folder
folder_path = r'C:\Users\LENOVO\Desktop\coding\python\tpm\processimg'

#list file gambar
image_files = [f for f in os.listdir(folder_path) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.tiff'))]
print(f"Found {len(image_files)} images: {image_files}")

#loop untuk process semua gambar
for img_file in image_files:
    gambar = os.path.join(folder_path, img_file)
    print(f"\nProcessing: {img_file}")
    
    #inisiasi open cv
    baca_gambar = cv2.imread(gambar)
    
    if baca_gambar is None:
        print(f"Error reading {img_file}")
        continue

    #bikin var pengolahan

    #RGB
    gambar_rgb = cv2.cvtColor(baca_gambar, cv2.COLOR_BGR2RGB)

    #greyscale
    greyscale = cv2.cvtColor(baca_gambar, cv2.COLOR_RGB2GRAY)
    greyscale2 = cv2.cvtColor(gambar_rgb, cv2.COLOR_RGB2GRAY)

    #histogram equ (kontras global)
    gambar_equalized = cv2.equalizeHist (greyscale2)

    #clahe (kontras lokal) (image enchancement)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(12,12))
    gambar_clahe = clahe.apply(greyscale2)

    #thresholding (memutlakkan gambar putih/hitam)
    _, gambar_binary = cv2.threshold(greyscale2, 127, 255, cv2.THRESH_BINARY)

    #adaptive threshold (buat sketch)
    adaptive_thresh = cv2.adaptiveThreshold(greyscale2, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)

    #canny (edge detection) (kyk adaptive thresh cmn sketchnya item)
    edges = cv2.Canny(greyscale2, 100, 200)
    edges2 = cv2.Canny(greyscale2, 150, 250)

    #dilation (menebalkan dengan spidol)
    spidol = cv2.getStructuringElement(cv2.MORPH_RECT, (3,3))
    gambar_dilation = cv2.dilate(edges, spidol, iterations=1)

    #erosion (kebalikan dilation)
    gambar_erotion = cv2.erode(edges2, spidol, iterations=1)

    #opening and closing
    gambar_open = cv2.morphologyEx(gambar_binary, cv2.MORPH_OPEN, spidol)

    gambar_close = cv2.morphologyEx(gambar_binary, cv2.MORPH_CLOSE, spidol)

    #median blur
    median_blur = cv2.medianBlur(greyscale2, 5)

    #gaussian blur
    gaussian_blur = cv2.GaussianBlur(greyscale, (3,3), 0)

    #bilateral filter (beauty cam)
    bilateral_filter = cv2.bilateralFilter(gambar_rgb, 9, 75, 75)

    #watershed
    _, markers = cv2.connectedComponents(gambar_binary)
    markers = markers + 1
    markers[gambar_binary==0] = 0

    gambar_watershed = gambar_rgb.copy() 
    cv2.watershed(gambar_rgb, markers)
    gambar_watershed[markers==1] = [255, 0, 0]

    #object counting 
    anno_img = gambar_rgb.copy()
    countours, _ = cv2.findContours(gambar_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    print(f"objects: {len(countours)}")

    for cnt in countours:
        x,y,w,h = cv2.boundingRect(cnt)
        cv2.rectangle(anno_img, (x,y), (x+w, y+h), (0, 255,0), 2)

    #hough transform
    lines = cv2.HoughLines(edges2, 1, np.pi/180, 100)
    gambar_hough = np.copy(gambar_rgb)
    if lines is not None:
        for rho, theta in lines[:, 0]:
            a = np.cos(theta)
            b = np.sin(theta)
            x0 = a * rho
            y0 = b * rho
            x1 = int(x0 + 1000 * (-b))
            y1 = int(y0 + 1000 * a)
            x2 = int(x0 - 1000 * (-b))
            y2 = int(y0 - 1000 * a)
            cv2.line(gambar_hough, (x1, y1), (x2, y2), (0, 0, 255), 2)

    #hough circle detection
    circles = cv2.HoughCircles(greyscale2, cv2.HOUGH_GRADIENT, dp=1, minDist=20,
                               param1=50, param2=30, minRadius=0, maxRadius=0)
    gambar_circle = np.copy(gambar_rgb)
    if circles is not None:
        circles = np.uint16(np.around(circles))
        for i in circles[0, :]:
            center = (i[0], i[1])
            radius = i[2]
            cv2.circle(gambar_circle, center, radius, (255, 0, 0), 2)
            cv2.circle(gambar_circle, center, 2, (0, 255, 0), 3)

    #fast fourier transform
    fft_image = np.fft.fft2(greyscale2)
    fft_shift = np.fft.fftshift(fft_image)
    magnitude_spectrum = np.abs(fft_shift)
    magnitude_spectrum_log = np.log1p(magnitude_spectrum)

    #inverse fft
    ifft_image = np.fft.ifft2(fft_shift)
    ifft_magnitude = np.abs(ifft_image)


    #inisiasi subplot
    plt.figure (figsize=(35,5))

    #inisiasi matplotlib untuk menampilkan
    plt.subplot(1,7,1) # 1 baris 7 kolom gambar ke 1
    plt.imshow (gambar_rgb)
    plt.title (f'{img_file} - awal')
    plt.axis ('off')

    plt.subplot(1,7,2)
    plt.imshow (gambar_watershed)
    plt.title ('watershed')
    plt.axis ('off') 

    plt.subplot(1,7,3)
    plt.imshow (anno_img)
    plt.title ('bilateral filter')
    plt.axis ('off')

    plt.subplot(1,7,4)
    plt.imshow (gambar_hough)
    plt.title ('hough line transform')
    plt.axis ('off')

    plt.subplot(1,7,5)
    plt.imshow (gambar_circle)
    plt.title ('hough circle detection')
    plt.axis ('off')

    plt.subplot(1,7,6)
    plt.imshow (magnitude_spectrum_log, cmap='gray')
    plt.title ('FFT magnitude spectrum')
    plt.axis ('off')

    plt.subplot(1,7,7)
    plt.imshow (ifft_magnitude, cmap='gray')
    plt.title ('inverse FFT')
    plt.axis ('off')

    plt.tight_layout()
    plt.show()
    
    print(f"Finished processing {img_file}\n")