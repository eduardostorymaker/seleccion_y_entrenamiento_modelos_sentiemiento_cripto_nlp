# Despliegue Completo en Google Cloud Platform (GCP) — Pulse Analytics

Guía paso a paso (para **Windows PowerShell**) para desplegar la arquitectura completa de **Pulse Analytics** en GCP:
- **Cloud SQL (PostgreSQL 18/16):** almacenamiento persistente (`noticias`, `precios_usdt`, `sync_estado`, `sync_historial`).
- **Artifact Registry:** repositorio privado de imágenes Docker.
- **Cloud Run (Backend FastAPI + Motor Ensemble Offline):** conectado internamente a Cloud SQL mediante **Unix Socket** (`--add-cloudsql-instances`, sin depender de IPs públicas).
- **Cloud Run (Frontend Next.js 15):** dashboard (`/`) y panel operativo de ingesta/análisis (`/backoffice`).

Tanto [backend/Dockerfile](backend/Dockerfile) como [frontend/Dockerfile](frontend/Dockerfile) respetan la variable `$PORT` inyectada por Cloud Run (`0.0.0.0:$PORT`).

---

## Requisitos Previos

1. **Docker Desktop** abierto y en ejecución (*Engine running* en verde; si está apagado, `docker build` / `docker push` fallarán).
2. Una cuenta en [Google Cloud Console](https://console.cloud.google.com) con **facturación activada** (puedes usar el crédito gratuito inicial o la capa gratuita de Cloud Run + prueba gratuita de 30 días de Cloud SQL).
3. **Google Cloud CLI (`gcloud`)** instalado en Windows ([cloud.google.com/sdk/docs/install](https://cloud.google.com/sdk/docs/install)).

---

## Paso 1: Crear o Seleccionar el Proyecto en GCP

1. Entra a [console.cloud.google.com](https://console.cloud.google.com).
2. Haz clic en el selector de proyectos (arriba a la izquierda) → **Proyecto nuevo** (o selecciona uno existente con facturación activa).
3. Copia el **ID del proyecto** (ej. `tu-proyecto-gcp`; *usa el ID, no el nombre visible*).

---

## Paso 2: Iniciar Sesión y Habilitar APIs (PowerShell)

Abre PowerShell en la raíz del repositorio y ejecuta:

```powershell
# 1. Iniciar sesión en Google Cloud (abrirá el navegador)
gcloud auth login

# 2. Variables de tu proyecto (reemplaza "tu-proyecto-gcp" por tu ID real)
$PROJECT_ID = "tu-proyecto-gcp"
$REGION     = "us-central1"
$REPO       = "pulse-analytics"

# 3. Configurar proyecto y habilitar APIs requeridas
gcloud config set project $PROJECT_ID
gcloud services enable run.googleapis.com artifactregistry.googleapis.com sqladmin.googleapis.com
```

---

## Paso 3: Crear Cloud SQL (PostgreSQL), Esquema y Migración de Datos

### 3.1 Crear la instancia en la consola web
1. Abre **Cloud SQL** (`https://console.cloud.google.com/sql/instances?project=TU_PROJECT_ID`) → **Crear instancia** → **PostgreSQL**.
2. Opciones recomendadas de costo mínimo:
   - **Opción A (Gratis 30 días):** si aparece *"Prueba Cloud SQL sin costo durante 30 días"*, selecciónala (`PostgreSQL 18`), elige región **`us-central1`**, ID **`pulse-analytics-db`** y define la contraseña de `postgres`.
   - **Opción B (Económica):** Edición **`Enterprise`** (no *Enterprise Plus*), preset **`Zona de pruebas` (Sandbox)**, máquina **`Núcleo compartido → db-f1-micro`**, **`10 GB` SSD**, **`Zona única`** (sin Alta Disponibilidad).
3. Cuando la instancia esté en verde, entra a **`Bases de datos`** (menú izquierdo) → **Crear base de datos** → nombre: **`pulse_analytics`**.

### 3.2 Crear las 4 tablas en Cloud SQL Studio
1. Dentro de `pulse-analytics-db`, abre **`Cloud SQL Studio`** (menú izquierdo) e inicia sesión (`pulse_analytics` / `postgres` / tu contraseña).
2. Crea un nuevo editor (`+`), pega todo el contenido de [backend/db/schema.sql](backend/db/schema.sql) y haz clic en **`EJECUTAR`**.
3. Verifica las tablas ejecutando `SELECT * FROM sync_estado;`.

### 3.3 Migrar los datos históricos Parquet (`7,601` noticias + `56,883` velas)
Autoriza temporalmente tu IP pública actual para correr el script desde tu PC:

```powershell
# 1. Autorizar tu IPv4 pública temporalmente en Cloud SQL
$MI_IP = (Invoke-RestMethod https://api4.ipify.org)
gcloud sql instances patch pulse-analytics-db --authorized-networks="$MI_IP/32" --quiet

# 2. Obtener IP pública de Cloud SQL y verificar puerto 5432
$DB_IP = (gcloud sql instances describe pulse-analytics-db --format="value(ipAddresses[0].ipAddress)")
Test-NetConnection $DB_IP -Port 5432   # Debe devolver TcpTestSucceeded : True

# 3. Ejecutar la migración idempotente (ON CONFLICT)
$DB_PASS = "TU_PASSWORD_POSTGRES"
$env:DATABASE_URL = "postgresql://postgres:$DB_PASS@${DB_IP}:5432/pulse_analytics?sslmode=require"
.\venv\Scripts\python.exe backend\scripts\migrar_parquet_a_postgres.py
```

---

## Paso 4: Crear el Repositorio Docker en Artifact Registry

Solo se ejecuta una vez por proyecto:

```powershell
gcloud artifacts repositories create $REPO `
  --repository-format=docker `
  --location=$REGION `
  --description="Imagenes Docker de Pulse Analytics"

gcloud auth configure-docker "$REGION-docker.pkg.dev"
```

---

## Paso 5: Subir y Desplegar el Backend Conectado a Cloud SQL (Unix Socket)

> En Cloud Run **no** se usa la IP pública de Cloud SQL (porque Cloud Run no tiene IP fija). Se usa **`--add-cloudsql-instances`**, que monta un socket cifrado interno en `/cloudsql/<CONNECTION_NAME>`.

```powershell
$DB_PASS       = "TU_PASSWORD_POSTGRES"
$CLOUDSQL_CONN = (gcloud sql instances describe pulse-analytics-db --format="value(connectionName)")
$DB_URL        = "postgresql://postgres:$DB_PASS@/pulse_analytics?host=/cloudsql/$CLOUDSQL_CONN"
$BACKEND_IMG   = "$REGION-docker.pkg.dev/$PROJECT_ID/$REPO/backend:latest"

# Construir y subir la imagen (~3.03 GB; con caché de capas tarda pocos segundos en cambios de código)
docker build -t $BACKEND_IMG ./backend
docker push $BACKEND_IMG

# Desplegar en Cloud Run conectado internamente a Cloud SQL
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
  --add-cloudsql-instances $CLOUDSQL_CONN `
  --set-env-vars "MOTOR_DEVICE=cpu,MOTOR_PRELOAD=1,HF_HUB_OFFLINE=1,DATABASE_URL=$DB_URL"
```

- **Verificación:** abre `https://TU-BACKEND-URL.a.run.app/health`. La primera petición tarda ~15–20 s mientras precarga los 4 modelos; luego debe devolver `"fuente_datos": "postgresql"` y `"total_noticias": 7601` (o superior).

---

## Paso 6: Construir, Subir y Desplegar el Frontend (`/` y `/backoffice`)

```powershell
# Pega aquí la URL exacta del backend devuelta en el Paso 5 (sin "/" al final)
$BACKEND_URL  = "https://pulse-analytics-backend-xxxxx-uc.a.run.app"
$FRONTEND_IMG = "$REGION-docker.pkg.dev/$PROJECT_ID/$REPO/frontend:latest"

# Construir imagen standalone (~82 MB)
docker build `
  --build-arg NEXT_PUBLIC_API_URL=$BACKEND_URL `
  -t $FRONTEND_IMG `
  ./frontend

# Subir imagen y desplegar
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

Al terminar, prueba ambos módulos en la URL devuelta:
- **Dashboard:** `https://TU-FRONTEND-URL.a.run.app`
- **Backoffice (ingesta incremental + análisis Ensemble):** `https://TU-FRONTEND-URL.a.run.app/backoffice`

> **Seguridad recomendada:** una vez que Cloud Run funcione con el Unix Socket interno, puedes retirar tu IP personal de *Redes autorizadas* en Cloud SQL si ya no vas a conectar desde local.

---

## Paso 7: Ejecución Local con Docker Compose y `.env`

Docker Compose lee automáticamente el archivo `.env` en la raíz del proyecto (ignorado por `.gitignore`; plantilla en [.env.example](.env.example)).

1. Crea `.env` en la raíz con tu cadena de conexión por IP pública:
   ```env
   DATABASE_URL=postgresql://postgres:TU_PASSWORD@IP_PUBLICA_CLOUDSQL:5432/pulse_analytics?sslmode=require
   ```
   *(Si dejas `DATABASE_URL` vacía o sin archivo `.env`, el backend usa automáticamente los archivos Parquet locales como respaldo).*

2. Levanta ambos contenedores:
   ```powershell
   docker compose up --build -d
   ```

- **Dashboard local:** `http://localhost:3000`
- **Backoffice local:** `http://localhost:3000/backoffice`
- **Backend Swagger / Health:** `http://localhost:8000/docs` · `http://localhost:8000/health`

---

## Paso 8: Monitoreo, Diagnóstico y Limpieza de Costos

### Comandos útiles en PowerShell
```powershell
# Ver cuenta y proyecto activos en gcloud
gcloud config list --format="value(core.account, core.project)"

# Ver proyectos y su organización
gcloud projects list --format="table(projectId, name, parent.type, parent.id)"

# Ver servicios Cloud Run desplegados y sus URLs
gcloud run services list --platform managed
```

### Problemas frecuentes y solución rápida
- **`failed to connect to the docker API`:** Docker Desktop está apagado. Ábrelo, espera a que diga *Engine running* y vuelve a correr `docker build` + `docker push` antes de `gcloud run deploy`.
- **`Reauthentication required`:** expiró tu sesión de Google Workspace en `gcloud`. Presiona `Ctrl + C` y ejecuta `gcloud auth login`.
- **`ConnectionTimeout` al conectar desde tu PC a Cloud SQL:** tu IP pública cambió o faltó guardarla en *Redes autorizadas* (repite los 2 primeros comandos del Paso 3.3).

### Enlaces directos en Google Cloud Console
Reemplaza `TU_PROJECT_ID` por el ID de tu proyecto:
- **Cloud Run (servicios, métricas, instancias y logs):** `https://console.cloud.google.com/run?project=TU_PROJECT_ID`
- **Cloud SQL (instancias, Cloud SQL Studio y redes):** `https://console.cloud.google.com/sql/instances?project=TU_PROJECT_ID`
- **Artifact Registry (imágenes Docker):** `https://console.cloud.google.com/artifacts?project=TU_PROJECT_ID`
- **Facturación y créditos:** `https://console.cloud.google.com/billing?project=TU_PROJECT_ID`

### Consejos para presentaciones y limpieza final
- **Precalentamiento:** con `--min-instances 0`, Cloud Run apaga el contenedor tras ~15 min sin tráfico (costo \$0 en reposo). Abre la web **1 minuto antes de exponer** para que el backend precargue los 4 modelos.
- **Limpieza total al terminar el proyecto (evita cobros futuros):**

```powershell
gcloud run services delete pulse-analytics-frontend --region $REGION --quiet
gcloud run services delete pulse-analytics-backend --region $REGION --quiet
gcloud artifacts repositories delete $REPO --location $REGION --quiet
gcloud sql instances delete pulse-analytics-db --quiet
```
