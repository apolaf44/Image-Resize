import requests

# Test with just text data first
data = {
    'prompt': 'test',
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

# Test without image first
try:
    response = requests.post('http://127.0.0.1:8000/outpaint/image', data=data)
    print(f"Status without image: {response.status_code}")
    print(f"Response: {response.text}")
except Exception as e:
    print(f"Error: {e}")