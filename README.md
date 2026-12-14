# Clasificador de Perros y Gatos (CNN + TensorFlow.js)

Aplicación web de clasificación de imágenes en tiempo real que distingue entre **perros** y **gatos** utilizando una **Red Neuronal Convolucional (CNN)** entrenada en Google Colab con TensorFlow/Keras y ejecutada directamente en el navegador (PC o teléfono celular) mediante **TensorFlow.js**.

> **Demo en vivo (HTTPS — compatible con cámara de celular):**
> https://rarexz08.github.io/clasificador-perros-gatos/

---

## Descripción del proyecto

Este proyecto implementa el flujo completo de una red neuronal convolucional aplicada a visión por computadora, tomando como referencia el tutorial de *Ringa Tech*:

1. **Dataset y preprocesamiento:** Se utilizó el conjunto de datos `cats_vs_dogs` de `tensorflow_datasets` (~23,262 imágenes: `0` = Gato, `1` = Perro). Todas las imágenes se redimensionaron a **`100 x 100` píxeles**, se convirtieron a **escala de grises** (`1` canal) y se normalizaron al rango `[0, 1]`.
2. **Aumento de datos (*Data Augmentation*):** Para evitar el sobreajuste (*overfitting*) y mejorar la generalización ante distintos ángulos y distancias de cámara, se aplicaron transformaciones aleatorias durante el entrenamiento (rotación, desplazamientos, inclinación, zoom y volteos) con `ImageDataGenerator`.
3. **Arquitectura de la CNN:**
   - `Conv2D(32, 3x3, ReLU)` + `MaxPooling2D(2x2)`
   - `Conv2D(64, 3x3, ReLU)` + `MaxPooling2D(2x2)`
   - `Conv2D(128, 3x3, ReLU)` + `MaxPooling2D(2x2)`
   - `Dropout(0.5)`
   - `Flatten`
   - `Dense(250, ReLU)`
   - `Dense(1, Sigmoid)` *(clasificación binaria con pérdida `binary_crossentropy` y optimizador `adam`)*
4. **Exportación e inferencia en web:** El modelo entrenado se exportó al formato **TensorFlow.js** (`model.json` y archivos de pesos `.bin`), permitiendo realizar las predicciones localmente en el navegador sin necesidad de un servidor backend.

---

## Estructura del repositorio

```text
├── index.html                                      # Interfaz web con selector de modelo (GPU/CPU/Comparar) y TensorFlow.js
├── entrenamiento_perros_gatos_Camaton_Pozo.ipynb   # Notebook de entrenamiento (100 épocas en GPU T4) y exportación
├── entrenamiento_perros_gatos_Camaton_Pozo2.ipynb  # Notebook de entrenamiento (10 épocas en CPU) y exportación
├── carpeta_salida/                                 # Modelo entrenado en GPU (100 épocas) para TensorFlow.js
│   ├── model.json                                  # Arquitectura del modelo y manifiesto de pesos
│   └── group1-shard1of4.bin ... 4of4.bin           # Pesos entrenados en formato binario
└── carpeta_salida2/                                # Modelo entrenado en CPU (10 épocas) para TensorFlow.js
    ├── model.json                                  # Arquitectura del modelo y manifiesto de pesos
    └── group1-shard1of4.bin ... 4of4.bin           # Pesos entrenados en formato binario
```

---

## Comparativa de entrenamientos

| Notebook | Entorno | Épocas | Precisión (validación) | Pérdida (validación) | Carpeta exportada |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `entrenamiento_perros_gatos_Camaton_Pozo.ipynb` | Google Colab (GPU Tesla T4) | 100 | 87.62% | 0.2937 | `carpeta_salida/` *(usada en `index.html`)* |
| `entrenamiento_perros_gatos_Camaton_Pozo2.ipynb` | Google Colab (CPU) | 10 | 74.31% | 0.5169 | `carpeta_salida2/` |

---

## Cómo probar la aplicación

### Opción 1: Desde GitHub Pages (recomendado para celular y PC)
1. Abre https://rarexz08.github.io/clasificador-perros-gatos/ en el navegador de tu teléfono o computadora.
2. Acepta el permiso de acceso a la cámara.
3. Apunta a un perro o un gato (o a una foto en pantalla). Puedes usar el botón **Cambiar cámara** para alternar entre la cámara frontal y trasera en el celular, y los botones **Modelo GPU (100 épocas)**, **Modelo CPU (10 épocas)** o **Comparar ambos** para ver la diferencia entre los dos modelos entrenados.

### Opción 2: En entorno local
1. Clona el repositorio:
   ```bash
   git clone https://github.com/Rarexz08/clasificador-perros-gatos.git
   cd clasificador-perros-gatos
   ```
2. Inicia un servidor HTTP local:
   ```bash
   python -m http.server 8000
   ```
3. Abre `http://localhost:8000` en tu PC. Si deseas probarlo desde el celular en local, expón el puerto por HTTPS usando `ngrok http 8000`.

---

## Tecnologías utilizadas

- **Entrenamiento:** Python, TensorFlow / Keras, `tensorflow_datasets`, OpenCV, NumPy, Matplotlib, Google Colab (GPU T4 y CPU).
- **Despliegue web:** HTML5, Bootstrap 5, JavaScript, TensorFlow.js, GitHub Pages.
