import argparse
import os
import glob
import numpy as np
import pandas as pd
from pydicom import dcmread
from tqdm import tqdm
import cv2

import warnings
warnings.filterwarnings('error')

parser = argparse.ArgumentParser(description='Export the chosen CT slices of each scan as PNG files.')
parser.add_argument('--data-dir', required=True, help='root folder of the DICOM files')
parser.add_argument('--paths-csv', required=True, help='CSV with a header and two columns: the first DICOM path of each series, and the path to stop before')
parser.add_argument('--paths-root', required=True, help='folder that the paths in the CSV are relative to')
parser.add_argument('--out-dir', required=True, help='where to write the PNG files')
args = parser.parse_args()
data_dir, out_dir = args.data_dir, args.out_dir
paths = pd.read_csv(args.paths_csv)
os.makedirs(out_dir, exist_ok=True)

def read_and_process_dicom(image_file, target_size=256):
    ds = dcmread(image_file)
    img = ds.pixel_array
    img = ((img - np.min(img)) / np.max(img) * 255).astype(np.uint8)
    img = cv2.resize(img, (target_size, target_size))
    return img

def get_slice_idxs(image_dir, start_id, end_id):
    # match with position
    indexed_slices = []
    for slice_path in glob.glob(os.path.join(image_dir, '*')):
        # read slice
        ds = dcmread(slice_path)
        # compute projection onto imaging axis
        IOP = ds.ImageOrientationPatient
        IPP = ds.ImagePositionPatient
        normal = np.cross(IOP[0:3], IOP[3:])
        slice_pos = np.dot(IPP, normal)
        # record slice position
        indexed_slices.append((slice_path, slice_pos))
    # sort by descending position along imaging axis
    indexed_slices = sorted(indexed_slices, key = lambda x: x[1], reverse=False)
    # limit by distal radius range
    slice_filenames = [os.path.basename(name) for name in list(dict(indexed_slices).keys())]
    start_idx, end_idx = slice_filenames.index(start_id), slice_filenames.index(end_id)
    indexed_slices = indexed_slices[start_idx:end_idx]
    # return final set of indexed slices
    indexed_slices = list(dict(indexed_slices).keys())
    return indexed_slices

for _, row in tqdm(paths.iterrows(), total=len(paths)):
    start_file, end_file = row.iloc[0], row.iloc[1]
    
    # Extract the CT directory from the DICOM file path
    series = os.path.join(data_dir, os.path.relpath(os.path.dirname(start_file), args.paths_root))
    
    accession = series.split('/')[-3]  # Extract accession number from path
    file_list = [os.path.basename(file) for file in glob.glob(os.path.join(series, '*'))]
    start_id, end_id = os.path.basename(start_file), os.path.basename(end_file)
    indexed_slices = get_slice_idxs(series, start_id, end_id)
    
    for i, dcm_path in enumerate(indexed_slices):
        img = read_and_process_dicom(dcm_path)
        filename = os.path.join(out_dir, f'{accession}_{i}.png')
        print(filename)
        cv2.imwrite(filename, img)
