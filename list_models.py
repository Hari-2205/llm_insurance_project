import os
import google.generativeai as genai
from dotenv import load_dotenv

# Load your API key from the .env file
load_dotenv()
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

# Print all available models and their capabilities
models = genai.list_models()
for model in models:
    print(model.name, "→", model.supported_generation_methods)
