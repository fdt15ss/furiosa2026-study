import torch

print("torch 버전 : ", torch.__version__)

cuda_available = torch.cuda.is_available()
print('CUDA 사용 가능 여부 :', cuda_available)

gpu_count = torch.cuda.device_count()
print('사용 가능 GPU 갯수 :', gpu_count)

if cuda_available:
    device = torch.cuda.current_device()
    print("현재 사용중인 GPU 장치 ID :", device)
    print("현재 GPU 이름 :", torch.cuda.get_device_name(device))
else:
    print('GPU 없음')

print('CUDA 버전 :', torch.version.cuda)
cudnn_version = torch.backends.cudnn.version()
if cudnn_version is not None:
    print('cuDNN 버전 :', cudnn_version)
else:
    print("cuDNN 없다")