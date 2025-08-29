import torch, platform, sys
print("torch:", torch.__version__)
print("cuda available:", torch.cuda.is_available())
print("built w/ cuda:", torch.version.cuda)
print("python:", sys.version.split()[0], " |", platform.platform())
