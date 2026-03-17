import torch
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from transformers import Trainer, TrainingArguments
from dataset import OCRDataset

# Load model + processor
processor = TrOCRProcessor.from_pretrained("microsoft/trocr-base-handwritten")
model = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-base-handwritten")

# Config
model.config.decoder_start_token_id = processor.tokenizer.cls_token_id
model.config.pad_token_id = processor.tokenizer.pad_token_id
model.config.eos_token_id = processor.tokenizer.sep_token_id

# Datasets
train_dataset = OCRDataset(
    csv_file="../data/written_name_train_v2.csv",
    image_dir="../data/train_v2/train",
    processor=processor
)

val_dataset = OCRDataset(
    csv_file="../data/written_name_validation_v2.csv",
    image_dir="../data/validation_v2/validation",
    processor=processor
)

# Training args
training_args = TrainingArguments(
    output_dir="../models/trocr_finetuned",
    per_device_train_batch_size=4,
    per_device_eval_batch_size=4,
    eval_strategy="steps",
    num_train_epochs=5,
    logging_steps=100,
    save_steps=500,
    eval_steps=500,
    save_total_limit=2,
    fp16=torch.cuda.is_available(),
    report_to="none"
)

# Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
)

# Train
trainer.train()

# Save final model
trainer.save_model("../models/trocr_finetuned")
processor.save_pretrained("../models/trocr_finetuned")
