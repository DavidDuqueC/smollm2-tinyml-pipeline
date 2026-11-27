import os
import torch
import torch.nn.utils.prune as prune
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "HuggingFaceTB/SmolLM2-360M-Instruct"
OUTPUT_DIR = "./model_pruned"
PRUNING_RATIO = 0.15  # 15% de reducción de pesos

print(f"1. Cargando modelo base desde Hugging Face: {MODEL_ID}...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float16,
    device_map="cpu"
)

print(f"2. Aplicando Poda (Pruning) por Magnitud L1 ({PRUNING_RATIO * 100}%)...")
total_layers = 0
for name, module in model.named_modules():
    if isinstance(module, torch.nn.Linear):
        prune.l1_unstructured(module, name='weight', amount=PRUNING_RATIO)
        prune.remove(module, 'weight')  # Hace permanente la poda
        total_layers += 1

print(f"   Poda aplicada exitosamente en {total_layers} capas lineales.")

print(f"3. Guardando modelo podado en: {OUTPUT_DIR}...")
os.makedirs(OUTPUT_DIR, exist_ok=True)
model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

print("✓ FASE DE PODA COMPLETADA EXITOSAMENTE.")
