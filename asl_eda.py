import os
import random
import cv2
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
import kagglehub

def main():
    print("Downloading dataset via kagglehub...")
    download_path = kagglehub.dataset_download("grassknoted/asl-alphabet")
    DATA_DIR = os.path.join(download_path, "asl_alphabet_train", "asl_alphabet_train")
    
    print("Classes found:", sorted(os.listdir(DATA_DIR)))


    print("\nGenerating class distribution chart...")
    class_counts = {}
    for class_name in sorted(os.listdir(DATA_DIR)):
        class_path = os.path.join(DATA_DIR, class_name)
        if os.path.isdir(class_path):
            class_counts[class_name] = len(os.listdir(class_path))

    class_dist = pd.Series(class_counts)
    
    plt.figure(figsize=(12, 4))
    class_dist.plot(kind="bar", color="steelblue")
    plt.title("Image Count per ASL Class")
    plt.tight_layout()
    plt.savefig("class_distribution.png")
    plt.close()


    print("Generating sample image grid...")
    fig, axes = plt.subplots(3, 5, figsize=(10, 6))
    axes = axes.flatten()
    classes = sorted(os.listdir(DATA_DIR))[:15]

    for i, class_name in enumerate(classes):
        class_path = os.path.join(DATA_DIR, class_name)
        sample_file = random.choice(os.listdir(class_path))
        img = Image.open(os.path.join(class_path, sample_file))
        axes[i].imshow(img)
        axes[i].set_title(class_name)
        axes[i].axis("off")

    plt.tight_layout()
    plt.savefig("sample_grid.png")
    plt.close()


    print("Generating grayscale sample grid...")
    fig, axes = plt.subplots(3, 5, figsize=(10, 6))
    axes = axes.flatten()

    for i, class_name in enumerate(classes):
        class_path = os.path.join(DATA_DIR, class_name)
        sample_file = random.choice(os.listdir(class_path))
        
        img_gray = cv2.imread(os.path.join(class_path, sample_file), cv2.IMREAD_GRAYSCALE)
        
        axes[i].imshow(img_gray, cmap="gray")
        axes[i].set_title(class_name)
        axes[i].axis("off")

    plt.tight_layout()
    plt.savefig("grayscale_grid.png")
    plt.close()


    print("Generating edge detection comparison...")
    sample_img_path = os.path.join(DATA_DIR, "A", os.listdir(os.path.join(DATA_DIR, "A"))[0])
    img_gray_single = cv2.imread(sample_img_path, cv2.IMREAD_GRAYSCALE)
    edges = cv2.Canny(img_gray_single, 50, 150)

    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    axes[0].imshow(img_gray_single, cmap="gray")
    axes[0].set_title("Original Grayscale")
    axes[0].axis("off")

    axes[1].imshow(edges, cmap="gray")
    axes[1].set_title("Canny Edge Detection")
    axes[1].axis("off")

    plt.tight_layout()
    plt.savefig("edge_detection.png")
    plt.close()


    print("Generating grayscale histogram...")
    
    hist = cv2.calcHist([img_gray_single], [0], None, [256], [0, 256])

    plt.figure(figsize=(8, 4))
    plt.plot(hist, color="black")
    plt.title("Grayscale Pixel Intensity Histogram")
    plt.xlabel("Pixel Intensity (0 = Black, 255 = White)")
    plt.ylabel("Frequency")
    plt.xlim([0, 256])
    plt.tight_layout()
    plt.savefig("grayscale_histogram.png")
    plt.close()


if __name__ == "__main__":
    main()