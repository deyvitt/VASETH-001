# Deploying VASETH-001 on AWS with GPU

This guide explains two practical ways to deploy the VASETH container on AWS so it can use GPU instances: (A) push a GPU-enabled container to ECR and run on ECS with EC2 GPU instances, or (B) use SageMaker endpoints to host the container on managed GPU instances.

Prerequisites
- AWS CLI configured with appropriate IAM permissions (ECR, ECS/EKS/EC2 or SageMaker) and an AWS account.
- Docker installed locally (for building and pushing images) and NVIDIA Container Toolkit if building/running locally with GPUs.
- Choose target instance types: `g5`, `g4dn`, `p3`, `p4` families are typical GPU options.

Important notes
- The container must include a CUDA-compatible PyTorch build that matches the NVIDIA driver on the target instance (CUDA 11.8 shown in `Dockerfile.gpu`).
- For ECS EC2 launch type, the underlying AMI must have NVIDIA drivers and the NVIDIA container runtime enabled (use NVIDIA AMIs or install drivers via user-data).
- AWS Fargate does not (as of this writing) support GPUs; use ECS EC2 launch type, EKS with GPU nodes, or SageMaker for managed GPU endpoints.

A) Build & push GPU container to ECR
1. Create an ECR repo (or reuse existing):
```powershell
aws ecr create-repository --repository-name vaseth-gpu --region us-west-2
```
2. Authenticate Docker to ECR and push:
```powershell
aws ecr get-login-password --region us-west-2 | docker login --username AWS --password-stdin <ACCOUNT_ID>.dkr.ecr.us-west-2.amazonaws.com
# build locally (uses Dockerfile.gpu)
docker build -f Dockerfile.gpu -t vaseth-gpu:latest .
# tag and push
docker tag vaseth-gpu:latest <ACCOUNT_ID>.dkr.ecr.us-west-2.amazonaws.com/vaseth-gpu:latest
docker push <ACCOUNT_ID>.dkr.ecr.us-west-2.amazonaws.com/vaseth-gpu:latest
```

B) Option 1 — Run on ECS (EC2 Launch Type with GPU instances)
1. Create an ECS cluster with EC2 GPU instances (launch type EC2). When creating the EC2 instances, use an AMI with NVIDIA drivers or run a user-data script to install drivers and NVIDIA container runtime.
2. Create a task definition that requests GPUs (resourceRequirements):
```json
{
  "family": "vaseth-gpu-task",
  "networkMode": "awsvpc",
  "containerDefinitions": [
    {
      "name": "vaseth",
      "image": "<ACCOUNT_ID>.dkr.ecr.us-west-2.amazonaws.com/vaseth-gpu:latest",
      "essential": true,
      "portMappings": [{"containerPort":8080,"hostPort":8080,"protocol":"tcp"}],
      "resourceRequirements": [{"type":"GPU","value":"1"}],
      "memory": 4096,
      "cpu": 1024
    }
  ]
}
```
3. Run the service on the cluster using that task definition. ECS will schedule the task on GPU-enabled EC2 instances that have available GPUs.

C) Option 2 — SageMaker endpoint (managed GPU)
SageMaker can host any custom container and will manage the GPU instances for you.
1. Push the container to ECR (same as above).
2. Create an IAM role for SageMaker with ECR pull permissions.
3. Create a SageMaker model and endpoint config:
```powershell
aws sagemaker create-model --model-name vaseth-model --primary-container Image=<ACCOUNT_ID>.dkr.ecr.us-west-2.amazonaws.com/vaseth-gpu:latest --execution-role-arn arn:aws:iam::<ACCOUNT_ID>:role/sagemaker-exec-role

aws sagemaker create-endpoint-config --endpoint-config-name vaseth-config --production-variants VariantName=AllTraffic,ModelName=vaseth-model,InitialInstanceCount=1,InstanceType=ml.g5.xlarge

aws sagemaker create-endpoint --endpoint-name vaseth-endpoint --endpoint-config-name vaseth-config
```
4. Wait for the endpoint to be `InService`, then call it via SageMaker SDK or invoke using HTTPS if you expose an API gateway in front.

Driver & CUDA compatibility checklist
- The CUDA version baked into the container must be compatible with the NVIDIA driver installed on the instance. For example, containers built from `nvidia/cuda:11.8` expect drivers that support CUDA 11.8.
- When using ECS EC2, prefer AMIs like the NVIDIA GPU Cloud or AWS Deep Learning AMI that include compatible drivers, or use user-data scripts to install drivers on launch.

Resource sizing guidance
- For inference using T5 and diffusion modules, start with `g5.xlarge` or `g4dn.xlarge` for light loads (1 GPU, 16–32GB GPU RAM depending on instance). For high throughput or large batch/latency-sensitive use, scale up to `g5.2xlarge`, `g5.4xlarge` etc.
- Memory: ensure host memory >= 16GB for comfortable operation alongside GPU usage.

Security & cost
- Lock down access to the service (use private subnets, ALBs with IAM, or API Gateway + Cognito/token auth).
- GPUs cost significantly more than CPU instances. Use autoscaling and spot instances for cost savings where appropriate.

Troubleshooting tips
- If the container fails to access GPU on ECS EC2, verify `nvidia-smi` on the instance and that the NVIDIA container runtime is configured for Docker. The container runtime allows containers to see GPUs.
- If PyTorch cannot find CUDA, check the installed torch wheel matches the CUDA version.

If you want, I can next:
- Add a `Dockerfile.gpu` (already added) and the above README (already added).
- Optionally create an example CloudFormation or Terraform snippet for ECS with GPU nodes or a SageMaker deployment script.

Tell me which deployment path you prefer (ECS with EC2 GPU, EKS with GPU nodes, or SageMaker) and I will produce exact infrastructure-as-code snippets and a tested push/run checklist tailored to your choice.
