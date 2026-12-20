# Workflow-CI

Pipeline Continuous Integration (CI) berbasis **MLflow Project** dan **GitHub Actions** untuk melatih ulang model klasifikasi Heart Disease, menyimpan artefak model, dan membangun Docker image ke Docker Hub (Kriteria 3 - Advance).

## Struktur
- `MLProject/`: Konfigurasi `MLProject`, `conda.yaml`, `modelling.py`, dan `heart_disease_preprocessing/`.
- `.github/workflows/ci.yml`: Workflow GitHub Actions (`mlflow run`, penyimpanan artefak ke repositori, dan `mlflow models build-docker` + push ke Docker Hub).
