"""Write a small synthetic data set."""
import os

import cv2
import numpy as np
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid

for folder in ('datasets/query', 'datasets/support/images', 'datasets/support/masks', 'datasets/output', 'example_dicom/scan/EXAMPLE/CT/series'):
    os.makedirs(folder, exist_ok=True)

rng = np.random.default_rng(0)


def draw(z, shift=0):
    mask = np.zeros((256, 256), np.uint8)
    cv2.ellipse(mask, (128 + shift, 128), (60 - 2 * z, 40 - z), 0, 0, 360, 255, -1)
    image = np.clip(60 + mask * 0.5 + rng.normal(0, 8, mask.shape), 0, 255).astype(np.uint8)
    return image, mask


for i, shift in enumerate((-15, 15)):
    image, mask = draw(2, shift)
    cv2.imwrite(f'datasets/support/images/{i}.png', image)
    cv2.imwrite(f'datasets/support/masks/{i}.png', mask)

series = generate_uid()
for z in range(6):
    image, mask = draw(z)
    cv2.imwrite(f'datasets/query/EXAMPLE_{z}.png', image)
    if z == 0:
        cv2.imwrite('datasets/output/EXAMPLE_0.png', mask)
    path = f'example_dicom/scan/EXAMPLE/CT/series/{z}.dcm'
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID, meta.MediaStorageSOPInstanceUID, meta.TransferSyntaxUID = CTImageStorage, generate_uid(), ExplicitVRLittleEndian
    ds = FileDataset(path, {}, file_meta=meta, preamble=b'\0' * 128)
    ds.is_little_endian, ds.is_implicit_VR = True, False
    ds.SOPClassUID, ds.SOPInstanceUID, ds.SeriesInstanceUID = CTImageStorage, meta.MediaStorageSOPInstanceUID, series
    ds.Rows, ds.Columns, ds.SamplesPerPixel, ds.PhotometricInterpretation = 256, 256, 1, 'MONOCHROME2'
    ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 0
    ds.ImageOrientationPatient, ds.ImagePositionPatient = [1, 0, 0, 0, 1, 0], [0, 0, z]
    ds.PixelData = image.astype(np.uint16).tobytes()
    ds.save_as(path)

with open('example_dicom/paths.csv', 'w') as f:
    f.write('start,end\n/scans/scan/EXAMPLE/CT/series/0.dcm,/scans/scan/EXAMPLE/CT/series/5.dcm\n')
