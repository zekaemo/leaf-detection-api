from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import numpy as np
from PIL import Image
import io
import os
import uvicorn

# Initialize FastAPI
app = FastAPI(
    title="Leaf Detection API",
    description="API for plant/leaf identification using ML model",
    version="1.0"
)

# Add CORS middleware to allow requests from your Laravel app
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, replace with your Laravel domain
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load your ML model (adjust path and model type as needed)
# Example: model = joblib.load("model/leaf_classification_model.pkl")
# For now, we'll create a placeholder
MODEL_PATH = "model/leaf_model.pkl"
model = None

try:
    if os.path.exists(MODEL_PATH):
        model = joblib.load(MODEL_PATH)
        print("✅ Model loaded successfully!")
    else:
        print("⚠️ Model file not found. Using mock predictions.")
except Exception as e:
    print(f"⚠️ Error loading model: {e}")

# Plant/leaf categories (adjust based on your model)
CATEGORIES = [
    "Tanaman Sehat",
    "Tanaman Sakit",
    "Daun Mangga",
    "Daun Jambu",
    "Daun Jati",
    # Add your actual categories here
]

# Endpoint: Home / Health Check
@app.get("/")
def home():
    return {
        "message": "🌿 Welcome to Leaf Detection API",
        "status": "running",
        "version": "1.0",
        "endpoints": {
            "predict": "/predict (POST - multipart/form-data with 'image' field)"
        }
    }

# Endpoint: Predict leaf/plant type
@app.post("/predict")
async def predict_leaf(image: UploadFile = File(...)):
    """
    Endpoint to predict plant/leaf type from uploaded image
    
    Parameters:
    - image: Image file (jpg, jpeg, png)
    
    Returns:
    - prediction: Predicted class
    - confidence: Confidence score
    - all_predictions: All class probabilities
    """
    try:
        # Validate file type
        if not image.content_type.startswith("image/"):
            raise HTTPException(status_code=400, detail="File must be an image")
        
        # Read and process image
        contents = await image.read()
        img = Image.open(io.BytesIO(contents))
        
        # Convert to RGB if necessary
        if img.mode != 'RGB':
            img = img.convert('RGB')
        
        # Resize image (adjust size based on your model's input requirements)
        img = img.resize((224, 224))
        
        # Convert to numpy array and normalize
        img_array = np.array(img) / 255.0
        
        # Reshape for model input (adjust based on your model)
        # Example: img_array = img_array.reshape(1, -1) for traditional ML
        # Or: img_array = img_array.reshape(1, 224, 224, 3) for deep learning
        
        if model is not None:
            # Make prediction with actual model
            prediction = model.predict(img_array.reshape(1, -1))
            
            # Get probabilities if available
            if hasattr(model, 'predict_proba'):
                probabilities = model.predict_proba(img_array.reshape(1, -1))[0]
                
                # Create response with all predictions
                all_predictions = [
                    {
                        "class": CATEGORIES[i] if i < len(CATEGORIES) else f"Class_{i}",
                        "confidence": float(prob)
                    }
                    for i, prob in enumerate(probabilities)
                ]
                all_predictions.sort(key=lambda x: x['confidence'], reverse=True)
                
                return {
                    "success": True,
                    "prediction": all_predictions[0]["class"],
                    "confidence": all_predictions[0]["confidence"],
                    "all_predictions": all_predictions[:5],  # Top 5 predictions
                    "image_size": f"{img.width}x{img.height}"
                }
            else:
                predicted_class = int(prediction[0])
                return {
                    "success": True,
                    "prediction": CATEGORIES[predicted_class] if predicted_class < len(CATEGORIES) else f"Class_{predicted_class}",
                    "confidence": 0.95,  # Placeholder
                    "image_size": f"{img.width}x{img.height}"
                }
        else:
            # Mock prediction for testing (remove when you have actual model)
            return {
                "success": True,
                "prediction": "Daun Mangga",
                "confidence": 0.87,
                "all_predictions": [
                    {"class": "Daun Mangga", "confidence": 0.87},
                    {"class": "Daun Jambu", "confidence": 0.08},
                    {"class": "Daun Jati", "confidence": 0.05}
                ],
                "image_size": f"{img.width}x{img.height}",
                "note": "This is a mock prediction. Add your trained model to get real results."
            }
            
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing image: {str(e)}")

# Health check endpoint
@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "model_loaded": model is not None
    }

# Run with uvicorn (for local testing)
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=True)
