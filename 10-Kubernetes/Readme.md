Complete end-to-end Working Steps (From Installation to Inference) including downloading the homework05 deployment files (both online via curl/Invoke-WebRequest and offline fallback using your existing local files if the proxy blocks GitHub).

 Run python homework10.py to  generate valid manifests

Working Steps (From Installation to Inference)
Install CLI Tools (kind & kubectl) via winget

PowerShell
winget install Kubernetes.kind --proxy "http://<PROXY>:<PORT>"
winget install Kubernetes.kubectl --source winget --proxy "http://<PROXY>:<PORT>"
Refresh PATH in active PowerShell sessions so docker, kind, and kubectl resolve:

PowerShell
$env:Path = [System.Environment]::GetEnvironmentVariable("Path","Machine") + ";" + [System.Environment]::GetEnvironmentVariable("Path","User")
Configure Proxy & Loopback Bypass (NO_PROXY)

PowerShell
$env:HTTP_PROXY  = "http://<PROXY>:<PORT>"
$env:HTTPS_PROXY = "http://<PROXY>:<PORT>"
$env:NO_PROXY    = "localhost,127.0.0.1,0.0.0.0,::1,.local"
Download / Prepare homework05 Deployment Files

Option A — Download directly from the DataTalksClub repository (when GitHub raw downloads are allowed through the proxy):

PowerShell
New-Item -ItemType Directory -Force -Path "C:\Users\raghurak\Documents\Python_Scripts\homework05" | Out-Null
cd C:\Users\raghurak\Documents\Python_Scripts\homework05

$baseUrl = "https://raw.githubusercontent.com/DataTalksClub/machine-learning-zoomcamp/master/cohorts/2025/05-deployment/homework"
foreach ($file in @("Dockerfile", "main.py", "pyproject.toml", "uv.lock", "q6_test.py")) {
    Invoke-WebRequest -Uri "$baseUrl/$file" -Proxy "http://<PROXY>:<PORT>" -OutFile $file
}
Option B — Offline /  Proxy Fallback (if the proxy resets raw.githubusercontent.com connections):
Use your local C:\Users\raghurak\Documents\Python_Scripts\homework05 directory containing:

main.py configured to load pipeline_v2.bin

Dockerfile based on agrigorev/zoomcamp-model:2025 that installs flask, gunicorn, and scikit-learn==1.6.1, copies pipeline_v2.bin into /app/, and starts gunicorn --bind=0.0.0.0:9696 main:app

Build the Docker Image Offline (homework05)

PowerShell
cd C:\Users\raghurak\Documents\Python_Scripts\homework05
docker build --pull=false -t zoomcamp-model:2026-hw10 .
Create the kind Cluster & Sideload the Image

PowerShell
cd C:\Users\raghurak\Documents\Python_Scripts\HW10
kind create cluster --name mlzoomcamp-2026
kind load docker-image zoomcamp-model:2026-hw10 --name mlzoomcamp-2026
Apply Kubernetes Manifests (deployment.yaml, service.yaml, hpa.yaml)

PowerShell
kubectl apply -f k8s\deployment.yaml --context kind-mlzoomcamp-2026
kubectl apply -f k8s\service.yaml    --context kind-mlzoomcamp-2026
kubectl apply -f k8s\hpa.yaml        --context kind-mlzoomcamp-2026
kubectl get pods,svc,hpa --context kind-mlzoomcamp-2026
Wait until pod/subscription-... shows 1/1 Running.

Port-Forward & Run Inference Test

PowerShell
Start-Process powershell -ArgumentList "-NoExit", "-Command", "kubectl port-forward service/subscription 9696:80 --context kind-mlzoomcamp-2026"
Start-Sleep -Seconds 3

$body = @{
    lead_source = "organic_search"
    number_of_courses_viewed = 4
    annual_income = 80304.0
} | ConvertTo-Json

Invoke-RestMethod -Uri "http://localhost:9696/predict" -Method Post -Body $body -ContentType "application/json"
Expected output: churn: True and probability: 0.9933071490756734.

Cleanup (Optional)
PowerShell
kind delete cluster --name mlzoomcamp-2026
PowerShell
kind delete cluster --name mlzoomcamp-2026
