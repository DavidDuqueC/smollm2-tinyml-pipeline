#!/usr/bin/env bash
#
# FASE 3 del pipeline TinyML: Conversión y cuantización a GGUF.
#
# Toma el modelo recuperado (salida de 2_recovery_finetuning_proper.py),
# lo convierte a GGUF en FP16 con las herramientas de llama.cpp y luego
# lo cuantiza a Q4_K_M, produciendo el archivo final listo para inferencia
# en CPU / dispositivos con recursos limitados.
#
# Reproduce los comandos originales:
#   python llama.cpp/convert_hf_to_gguf.py ./model_recovered_proper --outfile ./model_proper_fp16.gguf
#   ./llama.cpp/build/bin/llama-quantize ./model_proper_fp16.gguf ./smollm2_360m_proper_q4km.gguf Q4_K_M
#
# Uso:
#   ./3_convert_to_gguf.sh
#
set -euo pipefail

# --- Configuración -----------------------------------------------------------
# Directorio del modelo recuperado (salida de la Fase 2 "proper").
MODEL_DIR="./model_recovered_proper"

# Archivos intermedios y de salida.
FP16_GGUF="./model_proper_fp16.gguf"
FINAL_GGUF="./smollm2_360m_proper_q4km.gguf"

# Tipo de cuantización final.
QUANT_TYPE="Q4_K_M"

# Rutas de llama.cpp.
LLAMA_DIR="./llama.cpp"
CONVERT_SCRIPT="${LLAMA_DIR}/convert_hf_to_gguf.py"
QUANTIZE_BIN="${LLAMA_DIR}/build/bin/llama-quantize"

# Intérprete de Python: usa el venv del proyecto si existe.
if [ -x "./venv/bin/python" ]; then
    PYTHON="./venv/bin/python"
else
    PYTHON="python3"
fi

# --- Verificaciones previas --------------------------------------------------
echo "==> Fase 3: conversión y cuantización a GGUF"

if [ ! -d "${MODEL_DIR}" ]; then
    echo "ERROR: no se encuentra el directorio del modelo recuperado: ${MODEL_DIR}" >&2
    echo "       Ejecuta antes la Fase 2: ${PYTHON} 2_recovery_finetuning_proper.py" >&2
    exit 1
fi

if [ ! -f "${CONVERT_SCRIPT}" ]; then
    echo "ERROR: no se encuentra el script de conversión: ${CONVERT_SCRIPT}" >&2
    exit 1
fi

# --- 0. Compilar llama-quantize si hace falta --------------------------------
if [ ! -x "${QUANTIZE_BIN}" ]; then
    echo "==> El binario llama-quantize no existe. Compilando con CMake..."
    cmake -S "${LLAMA_DIR}" -B "${LLAMA_DIR}/build" -DCMAKE_BUILD_TYPE=Release
    cmake --build "${LLAMA_DIR}/build" --config Release --target llama-quantize -j
fi

if [ ! -x "${QUANTIZE_BIN}" ]; then
    echo "ERROR: la compilación no produjo ${QUANTIZE_BIN}" >&2
    exit 1
fi

# --- 1. Convertir el modelo HF a GGUF (FP16) ---------------------------------
echo "==> 1/2 Convirtiendo '${MODEL_DIR}' a GGUF FP16: ${FP16_GGUF}"
"${PYTHON}" "${CONVERT_SCRIPT}" "${MODEL_DIR}" --outfile "${FP16_GGUF}"

# --- 2. Cuantizar a Q4_K_M ---------------------------------------------------
echo "==> 2/2 Cuantizando a ${QUANT_TYPE}: ${FINAL_GGUF}"
"${QUANTIZE_BIN}" "${FP16_GGUF}" "${FINAL_GGUF}" "${QUANT_TYPE}"

echo
echo "✓ FASE 3 COMPLETADA. Modelo final: ${FINAL_GGUF}"
ls -lh "${FINAL_GGUF}"
