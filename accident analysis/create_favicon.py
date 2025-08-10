from PIL import Image, ImageDraw

# Create a 32x32 red square
img = Image.new('RGB', (32, 32), color='red')
d = ImageDraw.Draw(img)

# Save as favicon.ico
img.save('static/images/favicon.ico') 