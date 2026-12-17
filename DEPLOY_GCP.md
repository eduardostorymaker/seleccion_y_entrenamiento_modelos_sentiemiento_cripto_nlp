# Despliegue en Google Cloud Run (GCP) — Pulse Analytics

Guía paso a paso (para **Windows PowerShell**) para empaquetar y desplegar **Pulse Analytics** (Backend FastAPI + Motor Ensemble 100% offline y Frontend Next.js) en **Google Cloud Run**.

Tanto [backend/Dockerfile](backend/Dockerfile) como [frontend/Dockerfile](frontend/Dockerfile) respetan la variable `$PORT` inyectada por Cloud Run (`0.0.0.0:$PORT`) y embeben los modelos y datos Parquet para ejecución autónoma.

---

## Requisitos Previos

1. **Docker Desktop** abierto y en ejecución en tu PC.
2. Una cuenta en [Google Cloud Console](https://console.cloud.google.com) con **facturación activada** (puedes usar el crédito gratuito inicial de \$300 o la capa gratuita mensual de Cloud Run).
3. **Google Cloud CLI (`gcloud`)** instalado en Windows:
   - Descárgalo desde [cloud.google.com/sdk/docs/install](https://cloud.google.com/sdk/docs/install), instálalo y abre una **nueva ventana de PowerShell**.

---

## Paso 1: Crear o Seleccionar el Proyecto en Google Cloud

1. Entra a [console.cloud.google.com](https://console.cloud.google.com).
2. Haz clic en el selector de proyectos (arriba a la izquierda) → **Proyecto nuevo** (o utiliza un proyecto existente que ya tenga facturación activa).
3. Copia el **ID del proyecto** (por ejemplo `pulse-analytics-123456`; *usa el ID, no el nombre visible*).

---

## Paso 2: Iniciar Sesión y Configurar `gcloud` (PowerShell)

Abre PowerShell en la raíz del repositorio y ejecuta:

```powershell
# 1. Iniciar sesión con tu cuenta de Google (abrirá el navegador)
gcloud auth login

# 2. Definir variables de tu proyecto (reemplaza "tu-proyecto-gcp" por tu ID real)
$PROJECT_ID = "tu-proyecto-gcp"
$REGION     = "us-central1"
$REPO       = "pulse-analytics"

# 3. Seleccionar el proyecto y habilitar las APIs requeridas
gcloud config set project $PROJECT_ID
gcloud services enable run.googleapis.com artifactregistry.googleapis.com
```

---

## Paso 3: Crear el Repositorio Docker en Artifact Registry

**Artifact Registry** almacena tus imágenes Docker dentro de Google Cloud antes de ejecutarlas en Cloud Run. Solo se crea una vez:

```powershell
# Crear el repositorio de imágenes Docker
gcloud artifacts repositories create $REPO `
  --repository-format=docker `
  --location=$REGION `
  --description="Imagenes Docker de Pulse Analytics"

# Autenticar tu Docker local contra Artifact Registry
gcloud auth configure-docker "$REGION-docker.pkg.dev"
```

> Si te solicita confirmación (`Do you want to continue (Y/n)?`), responde `Y` y presiona Enter.

---

## Paso 4: Subir y Desplegar el Backend (FastAPI + Motor Ensemble)

> El ensemble local de 4 modelos (`Opus-MT`, `FinBERT`, `XLM-RoBERTa FT`, `mDeBERTa-v3 FT`) requiere **8 GiB RAM** y **2–4 vCPU** en Cloud Run.

```powershell
$BACKEND_IMG = "$REGION-docker.pkg.dev/$PROJECT_ID/$REPO/backend:latest"

# Opción A: Construir la imagen desde cero
docker build -t $BACKEND_IMG ./backend

# Opción B (más rápida si ya construiste la imagen local con docker compose):
# docker tag pulse-analytics-backend:latest $BACKEND_IMG

# Subir la imagen a GCP (~3.03 GB, puede tardar varios minutos)
docker push $BACKEND_IMG

# Desplegar en Cloud Run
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

Al finalizar, Cloud Run devolverá la URL pública del backend, por ejemplo:
`https://pulse-analytics-backend-xxxxx-uc.a.run.app`

- **Verificación:** abre `https://pulse-analytics-backend-xxxxx-uc.a.run.app/health` en el navegador. La primera petición tardará ~15–20 s mientras carga los 4 modelos en RAM; luego responderá `{"status": "ok", ...}`.

---

## Paso 5: Construir, Subir y Desplegar el Frontend (Next.js Standalone)

El frontend debe construirse pasando la URL real del backend en `--build-arg NEXT_PUBLIC_API_URL`:

```powershell
# Pega aquí la URL exacta del backend obtenida en el Paso 4 (sin "/" al final)
$BACKEND_URL  = "https://pulse-analytics-backend-xxxxx-uc.a.run.app"
$FRONTEND_IMG = "$REGION-docker.pkg.dev/$PROJECT_ID/$REPO/frontend:latest"

# Construir imagen standalone (~82 MB)
docker build `
  --build-arg NEXT_PUBLIC_API_URL=$BACKEND_URL `
  -t $FRONTEND_IMG `
  ./frontend

# Subir imagen a Artifact Registry
docker push $FRONTEND_IMG

# Desplegar en Cloud Run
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

Al finalizar, abre la **Service URL** devuelta por Cloud Run para acceder a **Pulse Analytics** en producción.

---

## Paso 6: Verificación, Monitoreo y Diagnóstico

### Comandos útiles en PowerShell

```powershell
# Verificar cuenta de Google y proyecto activo en gcloud
gcloud config list --format="value(core.account, core.project)"

# Listar todos tus proyectos y su organización/carpeta
gcloud projects list --format="table(projectId, name, parent.type, parent.id)"

# Ver estado y URLs de los servicios desplegados en Cloud Run
gcloud run services list --platform managed
```

### Enlaces directos en Google Cloud Console
Reemplaza `TU_PROJECT_ID` por el ID de tu proyecto:
- **Cloud Run (servicios, instancias activas, métricas CPU/RAM y logs en vivo):**
  `https://console.cloud.google.com/run?project=TU_PROJECT_ID`
- **Artifact Registry (imágenes Docker subidas):**
  `https://console.cloud.google.com/artifacts?project=TU_PROJECT_ID`
- **Facturación y créditos:**
  `https://console.cloud.google.com/billing?project=TU_PROJECT_ID`

> Si acabas de crear el proyecto y no aparece en *"Recientes"* en el panel web, revisa la pestaña **"Todos"**, cambia el selector de organización si aplica, o abre directamente el enlace de Cloud Run anterior y recarga (`Ctrl + F5`).

---

## Consejos para Presentaciones y Control de Costos

- **Precalentamiento antes de exponer:** con `--min-instances 0`, Cloud Run apaga el contenedor tras ~15 min sin tráfico para no generar cobros. Abre la URL del frontend **1 minuto antes de tu demostración** para que el backend precargue los 4 modelos en RAM.
- **Limpieza de recursos (opcional):** cuando ya no necesites los servicios desplegados, puedes eliminarlos con:

```powershell
gcloud run services delete pulse-analytics-frontend --region $REGION
gcloud run services delete pulse-analytics-backend --region $REGION
```

---

## Ejecución Local con Docker Compose

Para correr ambos contenedores en tu PC de forma local:

```powershell
docker compose up --build -d
```

- **Frontend:** `http://localhost:3000`
- **Backend Swagger:** `http://localhost:8000/docs`
