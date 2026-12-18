"""
Script para decuantizar de INT4 W4A16 GPTQ a BF16.
Autor: TOWINIA (Enmanuel Torras Mata).
"""

from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

def dequantize_to_bf16(model_path: str, output_path: str):
    """
    Carga un modelo cuantizado en INT4 y lo guarda en BF16.

    Args:
        model_path: Ruta al modelo INT4 W4A16 GPTQ.
        output_path: Ruta para guardar el modelo en BF16.
    """
    print("Cargando modelo INT4 W4A16 GPTQ...")
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        device_map="auto",
        torch_dtype=torch.float16,  # Fuerza BF16
        trust_remote_code=True,
    )

    print("Guardando modelo en BF16...")
    model.save_pretrained(output_path)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    tokenizer.save_pretrained(output_path)
    print(f"Modelo guardado en: {output_path}")

if __name__ == "__main__":
    model_path = "/mnt/repositorio_ai/QUANTUM/maestros/Devstral-2-123B-Instruct-2512-INT4-W4A16-GPTQ_20261209-1619"
    output_path = "./Devstral-2-123B-Instruct-2512-BF16"
    dequantize_to_bf16(model_path, output_path)
