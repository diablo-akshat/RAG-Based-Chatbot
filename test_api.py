from dotenv import load_dotenv
import os
load_dotenv(override=True)

import google.generativeai as genai

key = os.environ.get('GOOGLE_API_KEY', '')
print(f'Key: {key[:8]}...{key[-4:]} (length={len(key)})')
genai.configure(api_key=key)

# Try all candidate models
candidates = [
    'gemini-2.5-flash',
    'gemini-2.5-pro',
    'gemini-flash-latest',
    'gemini-1.5-flash',
    'gemini-1.5-pro',
    'gemini-pro',
]

for model_name in candidates:
    try:
        model = genai.GenerativeModel(model_name)
        print(f'Trying {model_name}...')
        response = model.generate_content('Say hello in one word.')
        print(f'SUCCESS with {model_name}: {response.text}')
        break
    except Exception as e:
        print(f'FAILED {model_name}: {type(e).__name__}: {str(e)[:120]}')
