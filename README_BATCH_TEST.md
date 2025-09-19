# Batch Test Setup

## 📁 Estructura de Datos Requerida

Necesitas agregar imágenes en estas carpetas:

```
data/
├── portrait/     # 5 imágenes de rostros/personas
├── product/      # 5 imágenes de productos/objetos
├── automotive/   # 5 imágenes de autos/vehículos
└── landscape/    # 5 imágenes de paisajes/arquitectura
```

## 🖼️ Especificaciones de Imágenes

- **Formato**: PNG, JPG, JPEG, WebP
- **Tamaño**: 1500-3000px lado mayor
- **Variedad**: Mezcla fondos simples y complejos
- **Orientación**: Mezcla vertical y horizontal

## 🚀 Cómo Ejecutar

1. **Asegurate que FastAPI esté corriendo** en `http://127.0.0.1:8001`
2. **Agregar imágenes** a las carpetas correspondientes
3. **Ejecutar el script**:
   ```bash
   python tools/batch_outpaint.py
   ```

## 📊 Interpretación de Resultados

### Métricas de Calidad:
- **ΔColor (LAB)**:
  - ≤ 8: ✅ Excelente (seam imperceptible)
  - 8-12: ⚠️ Bueno (revisar visualmente)
  - >12: ❌ Necesita ajuste

- **Edge Continuity (0-1)**:
  - ≥ 0.85: ✅ Bueno
  - 0.75-0.85: ⚠️ Revisar
  - < 0.75: ❌ Problemas de bordes

### Criterios de Éxito:
- **80%** de casos con ΔColor ≤ 10 y Edge ≥ 0.85
- **<5%** con hallucination_flag=True (objetos inventados)

## 📋 Outputs

- **batch_results/**: Imágenes procesadas organizadas por dataset
- **report_TIMESTAMP.csv**: Métricas detalladas con columna para marcar manualmente las alucinaciones

## 🔄 Preview Mode (Opcional)

Para test rápido, edita el script y comenta las carpetas que no quieras procesar, o reduce RATIOS a `[(4,5)]` y GRAVITIES a `["right"]`.