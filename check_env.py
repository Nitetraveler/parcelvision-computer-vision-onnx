import sys
import cv2, numpy, onnx, onnxruntime
import skimage, sklearn, torch, torchvision, requests

print('python      ', sys.version.split()[0])
print('numpy       ', numpy.__version__)
print('opencv      ', cv2.__version__)
print('torch       ', torch.__version__, '| cuda available:', torch.cuda.is_available())
print('torchvision ', torchvision.__version__)
print('onnx        ', onnx.__version__)
print('onnxruntime ', onnxruntime.__version__)
print('scikit-image', skimage.__version__)
print('scikit-learn', sklearn.__version__)
print('requests    ', requests.__version__)

assert sys.version.split()[0] == '3.12.3'
assert numpy.__version__ == '1.26.4'
assert cv2.__version__ == '4.9.0'
assert torch.__version__ == '2.2.2+cpu'
assert torchvision.__version__ == '0.17.2+cpu'
assert onnx.__version__ == '1.16.0'
assert onnxruntime.__version__ == '1.17.3'
assert skimage.__version__ == '0.22.0'
assert sklearn.__version__ == '1.4.2'
assert requests.__version__ == '2.31.0'
assert not torch.cuda.is_available()

print('PASS: All exact toolchain versions verified')
