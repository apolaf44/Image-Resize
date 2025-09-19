import requests
from PIL import Image
import io

# Crear una imagen de prueba pequeña
img = Image.new('RGB', (100, 100), color='red')
img_bytes = io.BytesIO()
img.save(img_bytes, format='PNG')
img_bytes.seek(0)

# Hacer petición al endpoint
files = {'image': ('test.png', img_bytes, 'image/png')}
data = {
    'prompt': 'extend the background seamlessly',
    'target_width': 200,
    'target_height': 200,
    'gravity': 'center',
    'focal': 'false',
    'dual_focal': 'false',
    'color_fix': 'true',
    'auto_prompt': 'false',
    'use_llm': 'false',
    'use_gemini': 'false'
}

try:
    response = requests.post('http://127.0.0.1:8001/outpaint/image', files=files, data=data)
    print(f"Status: {response.status_code}")
    print(f"Headers: {dict(response.headers)}")
    if response.headers.get('content-type', '').startswith('application/json'):
        import json
        print(f"JSON Response: {json.dumps(response.json(), indent=2)}")
    elif response.headers.get('content-type', '').startswith('image/'):
        print(f"Image Response: {len(response.content)} bytes")
        # Save the image to verify it works
        with open('test_output.png', 'wb') as f:
            f.write(response.content)
        print("Image saved as test_output.png")
    else:
        print(f"Response text: {response.text[:500]}...")
except Exception as e:
    print(f"Error: {e}")