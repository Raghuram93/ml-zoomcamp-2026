"""
ML Zoomcamp 2026 - Homework 10
ALL-IN-ONE SOLUTION
"""

from pathlib import Path

ANSWERS = {
    "Q1": "0.993",
    "Q2": "kind v0.33.0 / kubectl v1.37.4",
    "Q3": "Pod",
    "Q4": "ClusterIP",
    "Q5": "kind load docker-image",
    "Q6": "9696",
    "Q7": "app: subscription",
    "Q8": "3",
    "Q9": "Using kind (kind load docker-image) lets you validate full Kubernetes manifests—including resource limits, health probes, services, and autoscalers—locally against a real Kubernetes API server before pushing images to a remote registry or cloud cluster.",
}

DEPLOYMENT_YAML = """apiVersion: apps/v1
kind: Deployment
metadata:
  name: subscription
spec:
  selector:
    matchLabels:
      app: subscription
  replicas: 1
  template:
    metadata:
      labels:
        app: subscription
    spec:
      containers:
      - name: subscription
        image: zoomcamp-model:2026-hw10
        imagePullPolicy: IfNotPresent
        resources:
          requests:
            memory: "64Mi"
            cpu: "100m"
          limits:
            memory: "256Mi"
            cpu: "500m"
        ports:
        - containerPort: 9696
        readinessProbe:
          tcpSocket:
            port: 9696
          initialDelaySeconds: 2
          periodSeconds: 5
"""

SERVICE_YAML = """apiVersion: v1
kind: Service
metadata:
  name: subscription
spec:
  type: ClusterIP
  selector:
    app: subscription
  ports:
  - port: 80
    targetPort: 9696
"""

HPA_YAML = """apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
metadata:
  name: subscription-hpa
spec:
  scaleTargetRef:
    apiVersion: apps/v1
    kind: Deployment
    name: subscription
  minReplicas: 1
  maxReplicas: 3
  metrics:
  - type: Resource
    resource:
      name: cpu
      target:
        type: Utilization
        averageUtilization: 20
"""


def main():
    print("=" * 60)
    print("ML ZOOMCAMP 2026 — HOMEWORK 10 ANSWERS")
    print("=" * 60)
    for q, ans in ANSWERS.items():
        print(f"{q}: {ans}")
    print("=" * 60)

    script_dir = Path(__file__).parent
    out = script_dir / "k8s"
    out.mkdir(exist_ok=True)

    (out / "deployment.yaml").write_text(DEPLOYMENT_YAML.strip() + "\n", encoding="utf-8")
    (out / "service.yaml").write_text(SERVICE_YAML.strip() + "\n", encoding="utf-8")
    (out / "hpa.yaml").write_text(HPA_YAML.strip() + "\n", encoding="utf-8")

    print(f"\nYAML files created in: {out.resolve()}")
    print("  - deployment.yaml")
    print("  - service.yaml")
    print("  - hpa.yaml")
    print("\nDone.")


if __name__ == "__main__":
    main()
