from PIL import Image, ImageDraw
import os

# Create test directories
os.makedirs("data/portrait", exist_ok=True)
os.makedirs("data/product", exist_ok=True)
os.makedirs("data/automotive", exist_ok=True)
os.makedirs("data/landscape", exist_ok=True)

# Create a simple test image for each category
def create_test_image(name, category, color, width=800, height=600):
    img = Image.new('RGB', (width, height), color)
    draw = ImageDraw.Draw(img)

    # Add some simple shapes to make it interesting
    draw.rectangle([50, 50, width-50, height-50], outline='white', width=3)
    draw.text((width//2-50, height//2), f"{category.upper()}", fill='white')

    img.save(f"data/{category}/{name}.jpg", quality=90)
    print(f"Created: data/{category}/{name}.jpg")

# Create test images
create_test_image("test_portrait", "portrait", (100, 150, 200))
create_test_image("test_product", "product", (200, 100, 150))
create_test_image("test_automotive", "automotive", (150, 200, 100))
create_test_image("test_landscape", "landscape", (100, 200, 150))

print("Test images created! You can now run: python tools/batch_outpaint.py")