# Kubernetes Deployment Guide

## 1. Build & Push Container Images

```bash
# Default CUDA + CPU image (auto-falls back to CPU when no NVIDIA GPU is attached)
docker build -t ghcr.io/elvin-mark/qw3n-rs:latest .

# Lightweight CPU + Vulkan image
docker build --target runtime-cpu -t ghcr.io/elvin-mark/qw3n-rs:cpu .
```

## 2. Deploy to Kubernetes

### GPU Deployment (Default via Kustomize)
```bash
kubectl apply -k k8s/
```

### Pre-pull a Model into the PVC (Optional)
```bash
kubectl apply -f k8s/pvc.yaml
kubectl apply -f k8s/job-pull.yaml
kubectl logs -f job/qw3n-pull-model
```

### CPU-Only Deployment
```bash
kubectl apply -f k8s/pvc.yaml
kubectl apply -f k8s/deployment-cpu.yaml
```

## 3. Run Inference or Interactive Chat Inside the Pod

```bash
# Single-shot generation
kubectl exec -it deploy/qw3n-gpu -- \
  qw3n run --model qwen3.5-9b --kv-type q8_0 --no-mmproj --prompt "Hello!"

# Interactive ChatML REPL
kubectl exec -it deploy/qw3n-gpu -- \
  qw3n chat --model qwen3.5-9b --kv-type q8_0 --no-mmproj

# 35B-A3B on a 22–24 GB GPU (IQ4_XS full VRAM or Q4_K_M with auto/manual MoE CPU offload)
kubectl exec -it deploy/qw3n-gpu -- \
  qw3n run --model qwen3.5-35b-a3b:IQ4_XS --kv-type q8_0 --no-mmproj --prompt "Hello!"
```
