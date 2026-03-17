from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
import torch

# Load fine-tuned model
processor = TrOCRProcessor.from_pretrained("../models/trocr_finetuned")
model = VisionEncoderDecoderModel.from_pretrained("../models/trocr_finetuned")

device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)

def predict(image_path):
    image = Image.open(image_path).convert("RGB")

    pixel_values = processor(image, return_tensors="pt").pixel_values.to(device)

    generated_ids = model.generate(pixel_values)
    text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]

    return text

# Test
if __name__ == "__main__":
    img_path = "../data/test_v2/test/img_0001.jpg"  # change this
    print("Prediction:", predict(img_path))
