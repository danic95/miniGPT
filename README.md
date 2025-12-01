# miniGPT

Pequeño proyecto educativo que implementa un "mini" GPT en PyTorch. Está pensado para experimentar con un modelo muy reducido y con datasets pequeños.

**Estado:** prototipo / aprendizaje

**Lenguaje:** Python

**Requisitos principales:** `torch`, `tqdm`

**¿Qué incluye este repo?**
- Código modularizado: `data.py`, `model.py`, `train.py` y `mini_gpt.py` (entrypoint).
- Un dataset de ejemplo en `Datasets/data_enriched.txt` (si existe) o `Datasets/data.txt`.

**Instalación rápida**

Usa PowerShell en Windows (o tu shell preferido):

```powershell
python -m pip install -U pip
python -m pip install -U torch tqdm
```

Si usas un entorno virtual, actívalo antes.

**Ejecutar (entrenamiento + generación)**

Comando por defecto (entrena y genera texto):

```powershell
python mini_gpt.py
```

Ejemplo rápido para pruebas (reduce pasos para validar instalación):

```powershell
python mini_gpt.py --steps 50 --batch-size 16 --max-new-tokens 100
```

Parámetros útiles del `train.py`:
- `--data-path` : ruta al archivo de texto a usar (por defecto busca `Datasets/data_enriched.txt`, luego `Datasets/data.txt`, luego `data.txt`).
- `--steps` : número de iteraciones de entrenamiento (por defecto `2000`).
- `--batch-size` : tamaño de batch (por defecto `32`).
- `--block-size` : longitud del contexto (por defecto `64`).
- `--embed-size` : tamaño de embeddings (por defecto `64`).
- `--lr` : tasa de aprendizaje (por defecto `3e-3`).
- `--max-new-tokens` : tokens a generar después del prompt.

**Estructura de archivos**

- `mini_gpt.py` : entrypoint que llama a `train.main()`.
- `train.py` : lógica de entrenamiento y generación, CLI.
- `model.py` : definición de la arquitectura (clases `Head`, `MiniGPT`).
- `data.py` : carga de datos, vocabulario, `get_batch`, `encode`/`decode`.
- `Datasets/` : carpeta donde puedes colocar `data.txt` o `data_enriched.txt`.

**Notas y recomendaciones**
- Este modelo es intencionalmente simple para propósitos pedagógicos. No está optimizado para producción ni para entrenamientos largos.
- Para experimentar más rápido, reduce `--steps` y `--batch-size`.
- Si cuentas con GPU y PyTorch la detectará si está instalada correctamente.
- Si deseas reproducibilidad, añade semillas (`torch.manual_seed(...)`) antes del entrenamiento.

**Siguientes pasos sugeridos**
- Añadir un `requirements.txt` con versiones fijadas.
- Crear scripts para dividir el dataset en `train/val/test`.
- Guardar checkpoints del modelo y permitir cargar pesos pre-entrenados.
