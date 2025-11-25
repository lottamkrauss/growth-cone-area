#import libraries
import os
import cv2
from skimage import io, measure
import glob
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import pandas as pd

#parameters
pixel_size_um = 0.0766  
growthcone_folder = "/Volumes/Macintosh HD/Users/lottakrauss/Documents/Python_code/area/growthcone_test"
file_pattern = "*.TIF"  

median_size = 6
k = 1.5
sigma = 15
thresh_value = 50
kernel_size = 5

#preprocess image and return area in um2
def process_image_get_area(path, pixel_size_um):
    #load image and make max intensity z projection
    img = io.imread(path)
    max_img = np.max(img, axis=0)

    #intensity scaling
    scaled = cv2.normalize(max_img, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX)

    #boundary enhancement (large median filter, sharpening)
    from scipy.ndimage import median_filter
    median = median_filter(scaled, size=6)

    k = 1.5
    sigma = 15
    blurred = cv2.GaussianBlur(median, (0, 0), sigma)
    sharpened = cv2.addWeighted(median, 1 + k, blurred, -k, 0)

    #threshold
    thresh_value = 50
    ret, mask = cv2.threshold(sharpened, thresh_value, 255, cv2.THRESH_BINARY)

    #morphological close (radius 2 = 5x5 kernel)
    kernel = np.ones((5,5), np.uint8)
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    #convert mask to boolean
    binary_mask = closed > 0
    labels = measure.label(binary_mask)
    regions = measure.regionprops(labels)
    largest_region = max(regions, key=lambda r: r.area)
    largest_mask = labels == largest_region.label

    #calculate area in um2
    area_pixels = np.sum(largest_mask)
    pixel_size_um = 0.0766
    area_um2 = area_pixels * (pixel_size_um**2)
    print("file name:", os.path.basename(path))
    print("area (μm^2):", area_um2)
    return area_um2


#process images in wildtype vs mutant folders
areas_um2_growthcones = []
growthcone_files = sorted(glob.glob(os.path.join(growthcone_folder, file_pattern)))

for i, path in enumerate(growthcone_files, start=1):
    area = process_image_get_area(path, pixel_size_um)
    areas_um2_growthcones.append(area)

#combine lists into data frame
df = pd.DataFrame({
    'genotype': (['wildtype'] * len(areas_um2_growthcones)), #add other genotypes (+)
    'area': areas_um2_growthcones #add other genotypes
})

#scatterpot and boxplot
plt.figure(figsize=(6,6))
palette = ["#ffd500"] #add colors as needed
plt.rcParams.update({'font.size': 12, 'font.family': 'Arial'})
sns.boxplot(
    x='genotype',
    y='area',
    data=df,
    width=0.4, 
    boxprops=dict(facecolor='none', edgecolor='black'),
    whiskerprops=dict(color='black'),
    capprops=dict(color='black'),
    medianprops=dict(color='black')
)
sns.stripplot(x='genotype', y='area', data=df, palette=palette, jitter=True, size=6, alpha=0.7)


#display plot
plt.xlabel('$gene$ genotype', fontsize=16) #insert gene name, e.g. $gdnfa$
plt.ylabel('Growth cone area (μm²)', fontsize=16)
plt.ylim(0, 500)

plt.xticks([0], ['+/+']) #add as needed

sns.despine()

plt.tight_layout()
plt.show()