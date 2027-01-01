# Deployment notes

The local stack runs with Docker Compose. For AWS, build and push the API and frontend images to ECR, then run each as a separate ECS service behind an Application Load Balancer. Keep model artifacts in the image for this small demo or use a versioned private object store for larger artifacts. Set ports and environment values through the deployment environment, restrict API access, and configure health checks. This repository does not create cloud resources or contain credentials.

## Render

Create two Docker web services from the repository. Leave the root directory blank so both Docker builds can access the project files. Use `backend/Dockerfile` for the API with `PORT=8000` and health check path `/health`. Use `frontend/Dockerfile` for Streamlit with `PORT=8501`. Set `API_BASE_URL` on the frontend to the deployed API's HTTPS URL, without a trailing path. Redeploy both services after updating the code.
