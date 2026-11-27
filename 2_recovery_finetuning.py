import os
import torch
from transformers import (
    AutoModelForCausalLM, 
    AutoTokenizer, 
    TrainingArguments, 
    Trainer, 
    DataCollatorForLanguageModeling
)
from datasets import Dataset
from peft import LoraConfig, get_peft_model

MODEL_PRUNED_PATH = "./model_pruned"
OUTPUT_DIR = "./model_recovered"

print("1. Cargando modelo podado y tokenizador local...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PRUNED_PATH)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    MODEL_PRUNED_PATH,
    torch_dtype=torch.float32,
    device_map="cpu"
)

print("2. Creando dataset local de alineación (100% offline)...")
base_data = [
    {"text": "<|im_start|>user\nHola, ¿quién eres?\n<|im_end|>\n<|im_start|>assistant\nHola, soy un asistente virtual optimizado con TinyML para responder tus preguntas.<|im_end|>"},
    {"text": "<|im_start|>user\n¿Cuál es la capital de Colombia?\n<|im_end|>\n<|im_start|>assistant\nLa capital de Colombia es Bogotá, situada en el centro del país.<|im_end|>"},
    {"text": "<|im_start|>user\nEscribe un comando para listar archivos en Linux.\n<|im_end|>\n<|im_start|>assistant\nPuedes usar el comando 'ls -la' en la terminal para ver los archivos.<|im_end|>"},
    {"text": "<|im_start|>user\n¿Qué es la poda en redes neuronales?\n<|im_end|>\n<|im_start|>assistant\nLa poda elimina pesos menos importantes para reducir el tamaño del modelo y acelerar la inferencia.<|im_end|>"},
    {"text": "<|im_start|>user\nEscribe un saludo breve.\n<|im_end|>\n<|im_start|>assistant\n¡Hola! Es un gusto ayudarte hoy. ¿En qué puedo colaborar?\n<|im_end|>"},
    {"text": "<|im_start|>user\nCrea un archivo de texto con el comando echo.\n<|im_end|>\n<|im_start|>assistant\nPuedes usar: echo 'Hola mundo' > archivo.txt<|im_end|>"},
    {"text": "<|im_start|>user\nWhat is your purpose?\n<|im_end|>\n<|im_start|>assistant\nMy purpose is to process language efficiently on resource-constrained devices.<|im_end|>"}
]

dataset = Dataset.from_list(base_data * 30)

print("3. Tokenizando datos de alineación...")
def tokenize_function(examples):
    return tokenizer(examples["text"], truncation=True, max_length=256)

tokenized_dataset = dataset.map(tokenize_function, batched=True, remove_columns=["text"])

print("4. Aplicando configuración LoRA (PEFT)...")
peft_config = LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)
model = get_peft_model(model, peft_config)

training_args = TrainingArguments(
    output_dir="./results",
    num_train_epochs=3,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,
    learning_rate=3e-4,
    logging_steps=10,
    save_strategy="no",
    use_cpu=True,
    report_to="none"
)

print("5. Iniciando Recovery Fine-Tuning en CPU...")
trainer = Trainer(
    model=model,
    train_dataset=tokenized_dataset,
    args=training_args,
    data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
)

trainer.train()

print("6. Fusionando capas LoRA con el modelo base podado...")
final_model = model.merge_and_unload()

print(f"7. Guardando modelo recuperado en '{OUTPUT_DIR}'...")
final_model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

print("✓ RECOVERY FINE-TUNING LOCAL COMPLETADO EXITOSAMENTE.")
