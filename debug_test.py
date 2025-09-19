import sys
sys.path.append('.')

from app.jobs import outpaint
from PIL import Image
import io

# Crear una imagen de prueba pequeña
img = Image.new('RGB', (100, 100), color='red')
img_bytes = io.BytesIO()
img.save(img_bytes, format='PNG')
img_bytes.seek(0)

try:
    result = outpaint(
        file_bytes=img_bytes.getvalue(),
        prompt="extend the background seamlessly",
        target_w=200,
        target_h=200,
        gravity="center",
        focal=False,
        dual_focal=False,
        color_fix=True,
        auto_prompt=False,
        use_llm_for_prompt=False,
        use_gemini_for_prompt=False
    )
    print("Success!")
    print(f"Result length: {len(result[0])}")
except Exception as e:
    import traceback
    print("ERROR:")
    traceback.print_exc()
    print(f"Error: {e}")