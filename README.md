# Pipeline TinyML: Compresión y Despliegue de SmolLM2-360M

Pipeline para comprimir **SmolLM2-360M-Instruct** mediante poda por magnitud (L1),
fine-tuning de recuperación con LoRA y cuantización a GGUF, y desplegarlo localmente
en un dispositivo Android con [llama.cpp](https://github.com/ggerganov/llama.cpp)
sobre Termux.

Todo el entrenamiento se ejecuta en **CPU** (no requiere GPU dedicada).

## Resultado

| Etapa | Artefacto | Tamaño |
|---|---|---|
| GGUF cuantizado (Q4_K_M) | `smollm2_360m_proper_q4km.gguf` | ~270 MB |

## Requisitos

- Python 3.10+ (probado en 3.12)
- CPU (no se necesita GPU)

```bash
python3 -m venv venv
source venv/bin/activate
pip install torch transformers peft datasets accelerate
```

> Nota: los modelos `.gguf` y las carpetas de pesos NO se incluyen en el repositorio
> (están en `.gitignore` por su tamaño). Se regeneran ejecutando el pipeline.

## Pipeline paso a paso

```bash
# Fase 1: poda por magnitud L1 (15%) sobre todas las capas lineales
python 1_prune_model.py
#   -> ./model_pruned

# Fase 2: fine-tuning de recuperación con LoRA (dataset smoltalk, formato ChatML)
python 2_recovery_finetuning_proper.py
#   -> ./model_recovered_proper  (adaptadores ya fusionados)

# Fase 3: conversión a GGUF FP16 y cuantización a Q4_K_M
./3_convert_to_gguf.sh
#   -> ./smollm2_360m_proper_q4km.gguf
```

El script `3_convert_to_gguf.sh` compila `llama-quantize` si hace falta, convierte el
modelo a GGUF FP16 y lo cuantiza a Q4_K_M automáticamente.

## Despliegue on-device (Termux en Android)

En el dispositivo Android (ARM64), dentro de Termux:

```bash
pkg update && pkg upgrade -y
pkg install -y git cmake clang
git clone https://github.com/ggerganov/llama.cpp
cd llama.cpp && cmake -B build && cmake --build build --config Release -j$(nproc)
```

Transferir el `.gguf` al dispositivo (por ejemplo con `scp -P 8022`) y ejecutar:

```bash
./build/bin/llama-cli -m smollm2_360m_proper_q4km.gguf -n 256
```

El modelo corre 100% local, sin conexión a internet.

## Scripts

| Archivo | Función |
|---|---|
| `1_prune_model.py` | Poda por magnitud L1 (15%) sobre capas lineales de SmolLM2-360M |
| `2_recovery_finetuning_proper.py` | Fine-tuning de recuperación con LoRA (dataset smoltalk) |
| `2_recovery_finetuning.py` | Variante del fine-tuning de recuperación |
| `3_convert_to_gguf.sh` | Conversión a GGUF FP16 y cuantización a Q4_K_M |

## Notas técnicas

- **Modelo base:** `HuggingFaceTB/SmolLM2-360M-Instruct`.
- **Poda:** no estructurada, por magnitud L1, 15% (`torch.nn.utils.prune`).
- **Dataset de recuperación:** `HuggingFaceTB/smoltalk` (3.000 muestras, formato ChatML).
- **Cuantización final:** Q4_K_M (4 bits), pensada para dispositivos con poca RAM.

## Licencia

Revisa la licencia del modelo base SmolLM2 (HuggingFaceTB) antes de redistribuir
pesos derivados.
