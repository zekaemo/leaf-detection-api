# Leaf Detection API

Machine Learning API for plant/leaf identification deployed on Railway.

## Features

- FastAPI-based REST API
- Image upload and prediction
- CORS enabled for web integration
- Health check endpoints

## Endpoints

- `GET /` - API information
- `POST /predict` - Upload image for prediction
- `GET /health` - Health check

## Local Development

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Run the server:
```bash
python main.py
```

3. Access API at `http://localhost:8000`

## Deployment

This API is deployed on Railway. See Railway documentation for deployment details.

## Usage

### Test with curl:
```bash
curl -X POST "https://your-api-url.railway.app/predict" \
  -F "image=@/path/to/leaf.jpg"
```

### Test with Python:
```python
import requests

url = "https://your-api-url.railway.app/predict"
files = {"image": open("leaf.jpg", "rb")}
response = requests.post(url, files=files)
print(response.json())
```

## Model

Add your trained model file (`.pkl`, `.h5`, or `.pth`) to the `model/` directory.
