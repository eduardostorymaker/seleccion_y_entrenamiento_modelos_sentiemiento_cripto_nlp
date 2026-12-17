# Despliegue en Google Cloud Run (GCP) — Pulse Analytics

Tanto `backend/Dockerfile` como `frontend/Dockerfile` respetan la variable `$PORT` que inyecta **Google Cloud Run** (`0.0.0.0:$PORT`) y empaquetan los modelos/datos para ejecución 100% offline.

## 1. Variables de tu proyecto GCP (PowerShell)
```powershell
$PROJECT_ID = "tu-proyecto-gcp"
$REGION     = "us-central1"
$REPO       = "pulse-analytics"

gcloud config set project $PROJECT_ID
gcloud services enable run.googleapis.com artifactregistry.googleapis.com cloudbuild.googleapis.com

gcloud artifacts repositories create $REPO `
  --repository-format=docker `
  --location=$REGION `
  --description="Imagenes Docker de Pulse Analytics"
```

## 2. Subir y desplegar el Backend (FastAPI + Motor Ensemble)
> El ensemble de 4 modelos requiere **8 GiB RAM** y **2–4 vCPU** en Cloud Run.

```powershell
$BACKEND_IMG = "$REGION-docker.pkg.dev/$PROJECT_ID/$REPO/backend:latest"

# Construir y subir imagen (recomendado build local si tienes buena subida, o gcloud builds submit)
docker build -t $BACKEND_IMG ./backend
gcloud auth configure-docker "$REGION-docker.pkg.dev"
docker push $BACKEND_IMG

gcloud run deploy pulse-analytics-backend `
  --image $BACKEND_IMG `
  --region $REGION `
  --platform managed `
  --allow-unauthenticated `
  --memory 8Gi `
  --cpu 2 `
  --timeout 300 `
  --min-instances 0 `
  --max-instances 2 `
  --set-env-vars "MOTOR_DEVICE=cpu,MOTOR_PRELOAD=1,HF_HUB_OFFLINE=1"
```

Copia la URL que devuelve Cloud Run (ej. `https://pulse-analytics-backend-xxxxx-uc.a.run.app`).

## 3. Subir y desplegar el Frontend (Next.js Standalone)
```powershell
$BACKEND_URL  = "https://pulse-analytics-backend-xxxxx-uc.a.run.app"
$FRONTEND_IMG = "$REGION-docker.pkg.dev/$PROJECT_ID/$REPO/frontend:latest"

docker build `
  --build-arg NEXT_PUBLIC_API_URL=$BACKEND_URL `
  -t $FRONTEND_IMG `
  ./frontend

docker push $FRONTEND_IMG

gcloud run deploy pulse-analytics-frontend `
  --image $FRONTEND_IMG `
  --region $REGION `
  --platform managed `
  --allow-unauthenticated `
  --memory 512Mi `
  --cpu 1 `
  --min-instances 0 `
  --max-instances 3
```

## 4. Ejecución local con Docker Compose
```powershell
docker compose up --build -d
```
- Frontend: `http://localhost:3000`
- Backend Swagger: `http://localhost:8000/docs`
