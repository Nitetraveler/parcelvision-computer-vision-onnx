# ParcelVision — Classical Computer Vision

Author: Tariq Hussain

## Task 1: Image representation

- OpenCV uses BGR channel ordering.
- NumPy images are indexed by row, column and channel.
- Images use uint8 values between 0 and 255.
- OpenCV HSV hue ranges from 0 to 179.
- Red hue wraps around both ends of the hue scale.
- Blue parcels have luminance close to the grey conveyor belt.

## Task 2: Denoising and segmentation

- Median filtering is robust against salt-and-pepper outliers.
- Gaussian averaging can spread impulse noise across nearby pixels.
- HSV saturation separates coloured parcels from the grey belt.
- Otsu thresholding automatically selects a binary threshold.
- Morphological opening removes small foreground artefacts.
- Morphological closing fills small gaps.
- Mask IoU measures overlap against ground-truth segmentation.
- PSNR measures image reconstruction quality in decibels.

## Task 3: Classical detection

- External contours localise individual parcels.
- Minimum-area rectangles provide rotation-invariant fill ratios.
- Squares approach a fill ratio of 1.
- Circles approach pi/4.
- Triangles approach 0.5.
- Hue voting avoids incorrect arithmetic averaging of circular hue.
- Bounding-box IoU supports one-to-one detection matching.
- Morphological operations can slightly shrink parcel corners.
- Physical area estimates assume a calibration of 0.8 mm per pixel.

Actual measured results are preserved in out/ and evidence/.
