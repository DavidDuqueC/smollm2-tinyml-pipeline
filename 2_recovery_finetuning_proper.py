import torch
from transformers import (
    AutoModelForCausalLM, 
    AutoTokenizer, 
    TrainingArguments, 
    Trainer, 
    DataCollatorForLanguageModeling
)
from datasets import load_dataset
from peft import LoraConfig, get_peft_model

MODEL_PRUNED_PATH = "./model_pruned"
OUTPUT_DIR = "./model_recovered_proper"

print("1. Cargando modelo podado y tokenizador local...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PRUNED_PATH)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    MODEL_PRUNED_PATH,
    torch_dtype=torch.float32,
    device_map="cpu"
)

print("2. Descargando 3,000 muestras del dataset oficial smoltalk...")
# Dataset real con conversaciones variadas en formato de mensajes
dataset = load_dataset("HuggingFaceTB/smoltalk", "all", split="train[:3000]")

print("3. Aplicando plantilla de chat (ChatML) y tokenización...")
def format_and_tokenize(examples):
    texts = []
    for messages in examples["messages"]:
        # Convierte el historial de mensajes al formato nativo ChatML de SmolLM2
        formatted_text = tokenizer.apply_chat_template(
            messages, 
            tokenize=False, 
            add_generation_prompt=False
        )
        texts.append(formatted_text)
    
    return tokenizer(texts, truncation=True, max_length=512)

tokenized_dataset = dataset.map(
    format_and_tokenize, 
    batched=True, 
    remove_columns=dataset.column_names
)

print("4. Configurando LoRA Completo (Atención + Capas MLP Factuales)...")
peft_config = LoraConfig(
    r=16,
    lora_alpha=32,
    # Incluimos gate, up y down_proj para recuperar la memoria factual del modelo
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)
model = get_peft_model(model, peft_config)

training_args = TrainingArguments(
    output_dir="./results_proper",
    num_train_epochs=1,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=8,
    learning_rate=2e-4,
    logging_steps=20,
    save_strategy="no",
    use_cpu=True,
    report_to="none"
)

print("5. Iniciando Fine-Tuning de Recuperación...")
trainer = Trainer(
    model=model,
    train_dataset=tokenized_dataset,
    args=training_args,
    data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
)

trainer.train()

print("6. Fusionando capas LoRA con el modelo podado base...")
final_model = model.merge_and_unload()

print(f"7. Guardando modelo recuperado en '{OUTPUT_DIR}'...")
final_model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

print("✓ REENTRENAMIENTO COMPLETO FINALIZADO.")
