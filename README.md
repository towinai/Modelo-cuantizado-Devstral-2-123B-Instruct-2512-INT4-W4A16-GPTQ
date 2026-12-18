---
license: apache-2.0
language:
  - es
  - en
library_name: transformers
pipeline_tag: text-generation
tags:
  - quantized
  - gptq
  - int4
  - w4a16
  - devstral
  - 123b
  - instruct
  - bf16
  - high-efficiency
  - low-memory
  - spanish
  - multilingual
---

# Devstral 2 123B Instruct 2512 INT4 W4A16 GPTQ

Modelo **Devstral 2 123B Instruct 2512** cuantizado a **INT4 W4A16 GPTQ**, derivado de una conversión previa a **BF16** a partir del modelo base en **F8_E4M3**.

## Autores

- **Erik Crespo Pera** (Estudio)
- **Enmanuel Torras Mata** (Cuantizador), CEO de [TOWINIA](https://towinia.es)

## Descripción

El proceso de creación de este modelo consta de tres etapas:

1. **Decuantización** de F8_E4M3 a BF16.
2. **Pruebas de configuración** en BF16.
3. **Cuantización final** a INT4 W4A16 GPTQ.

> ⚠️ **Nota:** este modelo no ha sido desplegado en infraestructura propia. Se proporciona para uso local o en entornos compatibles.

## Detalles técnicos

| Concepto | Valor |
|---|---|
| Modelo base | Devstral 2 123B Instruct 2512 (F8_E4M3) |
| Conversión intermedia | BF16 |
| Cuantización final | INT4 W4A16 GPTQ |
| Método | GPTQ (cuantización por grupos) |
| Bits | 4 |
| Tamaño de grupo | 128 |
| `desc_act` | False |

## Estructura del repositorio

| Archivo / carpeta | Descripción |
|---|---|
| `safetensors/` | Pesos del modelo cuantizado (INT4 W4A16 GPTQ). |
| `quantization_report.md` | Informe técnico del proceso de cuantización. |
| `benchmark_results.md` | Resultados de rendimiento y precisión. |
| `evaluation_notes.md` | Notas de las pruebas realizadas durante el desarrollo. |
| `original_model_info.txt` | Información del modelo base (sin datos sensibles). |

## Uso

### Requisitos

- Python 3.10+
- `transformers` >= 4.40.0
- `accelerate` >= 0.27.0
- `gptqmodel` o `auto-gptq` (necesario para cargar pesos GPTQ)
- `optimum` (opcional)

### Carga del modelo

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model_name = "TOWINIA/Devstral-2-123B-Instruct-2512-INT4-W4A16-GPTQ"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    device_map="auto",
)
```

### Ejemplo de inferencia

```python
input_text = "Explica la teoría de la relatividad de Einstein."
inputs = tokenizer(input_text, return_tensors="pt").to(model.device)
outputs = model.generate(**inputs, max_new_tokens=200)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```

## Rendimiento

Consulta los resultados detallados en:

- [Informe de cuantización](https://chat.towinia.es/quantization_report.md)
- [Benchmark](https://chat.towinia.es/benchmark_results.md)

## Licencia

Distribuido bajo la licencia [Apache 2.0](https://chat.towinia.es/LICENSE).

## Reconocimientos

- Agradecimientos a **Mistral AI** por el modelo base.
- Proceso de cuantización realizado por **TOWINIA**.
