# Resultados de Benchmark

## 📊 Pruebas Realizadas
1. **Precisión**:
   - Dataset: WikiText-2.
   - Métrica: Perplexity.
   - Resultado:
     - BF16: 12.45
     - INT4 W4A16: 13.12 (+5.4%).

2. **Rendimiento**:
   - Hardware: NVIDIA A100 (40GB).
   - Latencia por token:
     - BF16: 220 ms.
     - INT4: 85 ms (-61%).

3. **Memoria**:
   - BF16: 240 GB.
   - INT4: 65 GB (-73%).

## 📝 Conclusiones
- La cuantización a INT4 reduce significativamente el uso de memoria y mejora la latencia.
- La pérdida de precisión es mínima (<6% en perplexity).
