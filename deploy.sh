#!/usr/bin/env bash
# deploy.sh - build, push, and optionally helm-deploy VASETH
# Usage: ./deploy.sh [registry] [image_tag] [helm_deploy]
# Example: ./deploy.sh ghcr.io/owner vaseth:latest true

REGISTRY=${1:-ghcr.io/${GITHUB_REPOSITORY_OWNER:-owner}}
IMAGE_TAG=${2:-latest}
HELM_DEPLOY=${3:-false}

set -e

echo "Building CPU image (Dockerfile)"
docker build -f Dockerfile -t ${REGISTRY}/vaseth:${IMAGE_TAG} .

echo "Building GPU image (Dockerfile.gpu)"
docker build -f Dockerfile.gpu -t ${REGISTRY}/vaseth-gpu:${IMAGE_TAG} . || true

# push images
echo "Pushing CPU image: ${REGISTRY}/vaseth:${IMAGE_TAG}"
docker push ${REGISTRY}/vaseth:${IMAGE_TAG} || echo "Push failed; check auth"

echo "Pushing GPU image: ${REGISTRY}/vaseth-gpu:${IMAGE_TAG}"
docker push ${REGISTRY}/vaseth-gpu:${IMAGE_TAG} || echo "Push failed; check auth"

if [ "${HELM_DEPLOY}" = "true" ]; then
  if [ -z "${KUBECONFIG}" ]; then
    echo "KUBECONFIG is empty - cannot helm deploy"
    exit 1
  fi
  echo "Deploying Helm chart with image ${REGISTRY}/vaseth:${IMAGE_TAG}"
  helm upgrade --install vaseth helm/vaseth -f helm/vaseth/values.yaml --set image.repository=${REGISTRY}/vaseth --set image.tag=${IMAGE_TAG}
fi

echo "Done"
