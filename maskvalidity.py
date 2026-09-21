import os
import numpy as np
from scipy.ndimage import label

def validate_mask(mask_array):

    if not np.any(mask_array == 0):
            return False

    if not np.any(mask_array == 1):
        return False

    labeled_fluid,num_features = label(mask_array == 1) #Label areas of 1's in mask array (fluid sections)

    left_edge_labels = set(labeled_fluid[:,0])
    right_edge_labels = set(labeled_fluid[:,-1])

    left_edge_labels.discard(0)
    right_edge_labels.discard(0)

    path_exists = len(left_edge_labels.intersection(right_edge_labels)) > 0

    return path_exists

def validate_dataset(directory = "./masks"):
    valid_count = 0
    failed_files = []

    for filename in os.listdir(directory):
         if filename.endswith(".npy"):
              filepath = os.path.join(directory,filename)
              mask = np.load(filepath)

              if validate_mask(mask):
                   valid_count +=1
              else:
                   failed_files.append(filename)

    print(f"Valid masks: {valid_count}")
    if failed_files:
         print(f"Invalid masks found: {failed_files}")

validate_dataset()

