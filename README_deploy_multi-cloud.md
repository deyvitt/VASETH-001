# VASETH-001 — Multi‑Cloud GPU Deployment Guide (EKS / GKE / AKS)

This guide shows a portable path to deploy VASETH‑001 on any cloud that runs Kubernetes (AWS EKS, GCP GKE, Azure AKS). It assumes you have a container image (GPU-capable) built from `Dockerfile.gpu` and the Helm chart in `helm/vaseth/`.

Primary steps (high-level)
1. Build and push a GPU-capable container image to a registry (GHCR, Docker Hub, or cloud registry like ECR/GCR/ACR).
2. Create a Kubernetes cluster with a GPU node pool (EKS/GKE/AKS). Ensure nodes have NVIDIA drivers (use vendor AMIs or install drivers with a daemonset/user-data).
3. Install NVIDIA device plugin on the cluster.
4. Deploy the Helm chart (`helm/vaseth`) or the plain k8s manifests under `k8s/` and set node selectors/tolerations for GPU nodes.
5. Monitor logs and validate with `/health` and `/predict-dummy` endpoints.

Contents
- Build & push image (examples for PowerShell + Bash)
- Cluster creation notes for EKS / GKE / AKS
- Install NVIDIA device plugin
- Helm deploy (values overrides for GPU)
- Health checks & troubleshooting
- Sizing and cost considerations

---

## 1) Build and push image
You can push to GHCR, Docker Hub, ECR, GCR, or ACR. Replace `<REGISTRY>` accordingly.

PowerShell (GHCR example):
```powershell
# Build (uses Dockerfile.gpu)
docker build -f Dockerfile.gpu -t vaseth-gpu:latest .
# Tag for GHCR (replace OWNER)
docker tag vaseth-gpu:latest ghcr.io/OWNER/vaseth:latest
# Login & push (GHCR uses GitHub token or PAT)
echo $env:GITHUB_TOKEN | docker login ghcr.io -u YOUR_GH_USERNAME --password-stdin
docker push ghcr.io/OWNER/vaseth:latest
```

Bash (ECR example):
```bash
aws ecr get-login-password --region us-west-2 | docker login --username AWS --password-stdin <ACCOUNT_ID>.dkr.ecr.us-west-2.amazonaws.com
docker build -f Dockerfile.gpu -t vaseth-gpu:latest .
docker tag vaseth-gpu:latest <ACCOUNT_ID>.dkr.ecr.us-west-2.amazonaws.com/vaseth:latest
docker push <ACCOUNT_ID>.dkr.ecr.us-west-2.amazonaws.com/vaseth:latest
```

Notes:
- If you cannot obtain a CUDA wheel for PyTorch matching your target GPU driver locally, you can push a container and rebuild in the cloud (or use cloud CI with the correct wheel index).
- Always verify the target cluster driver/CUDA compatibility (see the Driver & CUDA section below).

---

## 2) Create a Kubernetes cluster with GPU nodes
Create a cluster in your cloud provider and add a GPU node pool.

EKS (AWS) — high level
- Create EKS cluster (managed) using eksctl or AWS console.
- Add a nodegroup with GPU instances (e.g., `g4dn.xlarge`, `g5.xlarge`, `p3.xlarge`).

Example using eksctl (Linux/macOS):
```bash
eksctl create cluster --name vaseth-cluster --region us-west-2 --version 1.27 \
  --managed --nodegroup-name gpu-nodes --node-type g5.xlarge --nodes 1 --nodes-min 1 --nodes-max 4
```

GKE (GCP)
- Create a cluster and add a node pool with GPU accelerators (e.g., NVIDIA T4 or A10).
- Enable `Compute Engine API` and `Kubernetes Engine API`, and create GPU node pool via `gcloud`.

Example (gcloud):
```bash
gcloud container clusters create vaseth-gke --region us-west1 --num-nodes=1
gcloud container node-pools create gpu-pool --cluster vaseth-gke --region us-west1 --accelerator type=nvidia-tesla-t4,count=1 --machine-type n1-standard-8 --num-nodes=1
```

AKS (Azure)
- Create AKS cluster and add GPU node pool (e.g., `Standard_NC6` or `Standard_ND40rs_v2`).

Example (az cli):
```bash
az aks create -g myRg -n vaseth-aks --node-count 1 --enable-addons monitoring --generate-ssh-keys
az aks nodepool add -g myRg --cluster-name vaseth-aks --name gpupool --node-count 1 --node-vm-size Standard_NC6
```

Important: Use the vendor-provided GPU AMIs/Images or ensure drivers are installed on nodes.

---

## 3) Install NVIDIA device plugin + drivers
On Kubernetes, install the NVIDIA device plugin to expose `nvidia.com/gpu` to pods.

Apply the official device plugin DaemonSet:

```bash
kubectl apply -f https://raw.githubusercontent.com/NVIDIA/k8s-device-plugin/main/nvidia-device-plugin.yml
```

Driver install notes:
- Many cloud images (EKS optimized AMI, GKE GPU images, AKS GPU images) come with drivers preinstalled.
- If drivers are missing, follow cloud-specific guidance to provision drivers on the node (user-data scripts on EC2, node-init, or NVIDIA driver installer DaemonSets).
- Verify GPU availability with `kubectl` (run on a GPU node):

```bash
kubectl get nodes -o wide
kubectl describe node <GPU_NODE_NAME>
kubectl run -it --rm --restart=Never --image=nvidia/cuda:11.8.0-base-ubuntu22.04 gpu-test -- nvidia-smi
```

If `nvidia-smi` works inside the test pod, your cluster is ready.

---

## 4) Deploy Helm chart or k8s manifests
### Helm (recommended)
Edit `helm/vaseth/values.yaml` to set your image repository and tag (or set via `--set`). Example:

PowerShell:
```powershell
helm upgrade --install vaseth helm/vaseth -f helm/vaseth/values.yaml --set image.repository=<REGISTRY>/vaseth --set image.tag=latest --set nodeSelector.node-role.kubernetes.io/gpu="true"
```

Bash:
```bash
helm upgrade --install vaseth helm/vaseth -f helm/vaseth/values.yaml \
  --set image.repository=<REGISTRY>/vaseth --set image.tag=latest \
  --set nodeSelector.node-role.kubernetes.io/gpu="true"
```

### Raw manifests
If you prefer raw manifests, update `k8s/deployment.yaml` `image` field and set the proper `nodeSelector` and `tolerations` for your GPU nodes, then apply:

```bash
kubectl apply -f k8s/deployment.yaml
kubectl apply -f k8s/service.yaml
```

---

## 5) Verify deployment
Check pods and logs:

```bash
kubectl get pods -l app.kubernetes.io/name=vaseth -o wide
kubectl logs -l app.kubernetes.io/name=vaseth --tail=200
```

Port-forward to test locally:

```bash
kubectl port-forward svc/vaseth-svc 8080:80
# then open http://localhost:8080/health
```

Test the dummy inference API (curl example):

```bash
curl -X POST http://localhost:8080/predict-dummy -H "Content-Type: application/json" -d '{"batch_size":1}'
```

---

## Driver & CUDA compatibility checklist
- Container CUDA version must be compatible with host NVIDIA driver. For example, containers built with CUDA 11.8 images expect drivers that support CUDA 11.8.
- If you see PyTorch complaining about missing CUDA, ensure the installed torch binary matches the available CUDA or install a compatible wheel.
- If GPU is not visible inside container, verify the node's `nvidia-smi` output and the device plugin status.

---

## GPU node labeling and scheduling
- Label your GPU nodes so the Helm chart or manifest schedules pods there. Example:

```bash
kubectl label node <GPU_NODE_NAME> node-role.kubernetes.io/gpu=true
```

- If your cluster uses taints on GPU nodes, add tolerations to the Helm values or manifest so pods can be scheduled.

---

## Resource & scaling notes
- For inference with T5 + diffusion, start with at least one GPU with 16–40GB GPU RAM (g5.xlarge / g4dn.xlarge / p3 instances). Model memory needs depend on which T5 variant and whether weights are quantized.
- Use node autoscaling for GPU node pools to scale GPU nodes; HorizontalPodAutoscaler doesn't directly scale GPU resource allocation (it scales pods), but GPU pods typically require manual node scaling.

---

## Troubleshooting
- `CrashLoopBackOff` on pod start: check `kubectl logs` and `kubectl describe pod`. Common causes: missing GPU driver, incompatible PyTorch/CUDA wheel, or OOM (increase memory limits).
- `nvidia-smi` not found in pod: device plugin not installed or driver issues on node.
- `ImagePullBackOff`: ensure image exists in the registry and imagePullSecrets are configured if private.

---

## Example workflow (summary)
1. Build & push image:
   - `docker build -f Dockerfile.gpu -t <REG>/vaseth:latest .` then push to registry.
2. Create cluster + GPU nodepool.
3. Install NVIDIA device plugin.
4. Label nodes and set tolerations if necessary.
5. Helm upgrade/install with GPU count set in `values.yaml`.
6. Verify endpoints and logs.

---

If you want, I can now:
- Add example `kubectl` / Terraform snippets to create GPU node pools in each cloud provider, or
- Add a small `deploy.sh` that builds the image and runs `helm upgrade --install` for a quick demo.

Which would you like next?
