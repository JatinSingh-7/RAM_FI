# Environment observed 29 December 2026

The worktree was fast-forwarded to 487d560 on the managed Linux runner. The three GitHub files matched the original attachments byte for byte. The original README, PyTorch pipeline, test suite and previous scores were preserved or updated in place.

| Resource | Observed |
|---|---|
| CPU quota | 2 cores |
| Memory limit | 8 GiB |
| Disk initially free | about 7.5 GiB |
| NVIDIA / CUDA | no nvidia-smi, CPU PyTorch |
| Python | 3.12.14 |
| FFmpeg | 7.1.5 |
| PyTorch / torchvision | 2.7.1+cpu / 0.22.1+cpu |
| Transformers / timm | 4.56.2 / 1.0.20 |
| NumPy / PyAV / OpenCV | 2.2.6 / 16.1.0 / 4.12.0.88 |
| Content Credentials | c2pa-python 0.39.2 |

Local packages were installed in an isolated project environment with access to the runner's preinstalled scientific libraries. No global PyTorch environment was changed. Model weights and licensed data are ignored by Git. The user's RTX 4050 laptop was not available for testing. No GPU latency, utilization or mixed-precision claims are made. Resource limits bound media size, decoded dimensions, sample budget and duration. The Linux measurements include model loading on cold starts. CPU and resident memory are process measurements, not capacity estimates for deployments.
