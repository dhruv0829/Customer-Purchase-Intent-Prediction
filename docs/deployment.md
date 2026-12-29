# Deployment notes

The local stack runs with Docker Compose. For AWS, build and push the API and frontend images to ECR, then run each as a separate ECS service behind an Application Load Balancer. Keep model artifacts in the image for this small demo or use a versioned private object store for larger artifacts. Set ports and environment values through the deployment environment, restrict API access, and configure health checks. This repository does not create cloud resources or contain credentials.
