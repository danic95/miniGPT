"""Entrypoint pequeño que delega en `train.py`.

Ejecuta `python mini_gpt.py` para entrenar con los valores por defecto.
"""

from train import main


if __name__ == "__main__":
    main()
