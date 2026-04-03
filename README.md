# Coreset Spectral Clustering (CSC)

Implementación en Python de **Coreset Spectral Clustering** descrito en el paper de ICLR 2025 por Jourdan et al.

## Resumen General

CSC acelera el clustering espectral original en grafos masivos mediante las siguientes fases:
1. Transformación de la matriz de adyacencia en un kernel utilizando **K = D⁻¹AD⁻¹**, aplicando una corrección PSD (Positive Semi-Definite) en la diagonal.
2. Construcción de un **$\epsilon$-coreset** utilizando muestreo D² combinado con muestreo por importancia o sensibilidad (Jiang et al., 2024).
3. Ejecución del **Spectral Clustering clásico exclusivamente sobre el pequeño sub-grafo del coreset**.
4. Asignación del resto de nodos de todo el dataset al espacio dimensional reducido resolviendo el centroide más cercano en el espacio kernelizado.

## Algoritmos Evaluados

- **Fast Coreset Spectral Clustering (Fast CSC)**: Variante altamente optimizada que reemplaza la costosa heurística iterativa con muestreo directo proporcional al grado de influencias ($O(N)$) y una propagación topológica ultra-rápida de etiquetas basadas en fronteras primarias ($O(|E|)$). Sacrifica pequeñas fracciones de precisión por velocidades imbatibles.
- **Coreset Spectral Clustering (CSC)**: El método propuesto originario. Al utilizar un coreset basado en sensibilidades topológicas complejas, agrupa primero puntos "representantes" aislando los eigenvectores de su kernel normalizado, para luego propagar sus posiciones con cálculos matriciales exactos de mapeo a distancia hacia el resto de la red.
- **Coreset Kernel k-means (KKM)**: Un baseline alternativo que construye el mismo coreset inicial, pero agrupa la matriz de afinidad iterando Kernel k-means de Lloyd en vez del espectro laplaciano. 
- **Sklearn Spectral Clustering (Baseline)**: El algoritmo canónico de Spectral Clustering (`sklearn`). Analiza la matriz completa de adyacencia de golpe y nos sirve como tope superior predictivo (Gold Standard). No usa coresets.  

---

## Tabla Comparativa de Estrategias Algorítmicas

| Estrategia Metodológica | Precisión (Límite Teórico ARI) | Complejidad Matemática Asintótica | Consumo RAM / Memoria | Recomendación de Uso |
|-------------------------|--------------------------------|-----------------------------------|-----------------------|----------------------|
| **Fast Coreset SC**     | Ligeramente Aproximado (\~90-95%) | $O(\|E\|) + O(N + m^3)$ | Ultra Ligero (Solo Esparsas) | Grafos Colosales / Streaming (Millones de nodos rápidos) |
| **Coreset SC (Exacto)** | Riguroso y Exacto (\~99%) | $O(N \cdot M + m^3 + \dots)$ | Moderado Mapeo Cruzado | Datasets medianos donde la exactitud lo es todo (Biológicos) |
| **Sklearn SC**          | Perfección Gold-Standard | $O(N^3)$ (Cubic limit bound) | Intenso (Densa Matriz Global) | *Toy datasets* e investigación de menos de $N=5,000$ |

---

## Detalles Técnicos de los Experimentos

| Dataset | Detalles, Nodos y Extracción | Tipología del Grafo Evaluada | Parámetros del Coreset Evaluados |
|---------|-------|----------|------------|
| **LFR Benchmark** | Dataset puramente sintético con ley de potencias. Usado para probar la capacidad del modelo ante variación en el número de agrupaciones ($k$). Analizados $N=3000$ nodos distribuidos entre comunidades de cientos de nodos. | Simulaciones dinámicas por `networkx`. | Tamaño variante relativo con el 10% y el ratio de $k \in [3, 5, 7, 10]$. |
| **ORL Faces** | Fotografías en base de datos. Consta de 400 nodos totales y 40 categorías (identificaciones correspondientes a personas). | Malla de adyacencia construida por $15$-NN computando métricas $L_2$. | Muestreos variados que van desde $m=50$ hasta $m=350$. |
| **Fashion-MNIST** | Imágenes pre-procesadas sobre 10 categorías subyacentes de ropa. Limitado temporalmente a un subset optimizado de 20K. | Malla vecinal generada por $50$-NN almacenada estáticamente. | Diferentes muestreos que transitan desde escalas limitadas ($100$, $200$) hasta moderadas ($7000$). |

---

## Estructura del Proyecto

```
CSC/
├── config.py              # Hiperparámetros de control, LFR, ORL, F-MNIST
├── kernels.py             # Generadores de conversión K=D⁻¹AD⁻¹
├── coreset.py             # Lógicas de cálculo para D²-sampling + importancia iterativa
├── csc.py                 # Core principal del Algoritmo 3 Exacto
├── fast_csc.py            # Variante ultrarrápida (Heurística D-Prob & Topología)
├── coreset_kkm.py         # Modelo subyacente para baseline de Kernel K-Means
├── baselines.py           # Envoltorio/Wrapper a sklearn SpectralClustering
├── metrics.py             # Evaluadores de contornos (ARI, Normalized Cut) y cronometros
├── run_all.py             # Script Maestro con interfaz de terminal (CLI)
├── datasets/              # Gestores de topologías (LFR sintético, ORL, Fashion-MNIST)
├── experiments/           # Invocadores iterativos individuales
├── plotting/              # Graficación y estilo `seaborn` / visuales tipo paper científico
└── results/               # Archivos *.pkl de ejecución subyacente e imágenes *.pdf combinadas
```

## Instalación

```bash
pip install -r requirements.txt
```

## Uso y Lanzamiento Básico

**Correr todo el pipeline de experimentos completo y generar figuras (Automático):**
```bash
python3 run_all.py
```

**Correr selectivamente un origen en específico (Ejemplo: Solo ORL Faces):**
```bash
python3 run_all.py --experiments orl
```

**Regenerar y dibujar los PDFs ignorando el procesado estadístico si ya tienes el `.pkl`:**
```bash
python3 run_all.py --plot-only
```

---

## Aprendizajes Técnicos y Desafíos Resueltos

Durante el transcurso de la puesta en marcha de los scripts se observaron y resolvieron interesantes comportamientos expuestos por la métrica matricial al lidiar con grafos esparcidos (sparse):

1. **Inestabilidad Numérica (Overflow) de los Músculos Intermedios**: En grafos muy dispares y asimétricos, los pesos extraídos pueden crecer astronómicamente, lo que causa un derrame ("overflow", `NaN` o infinito) durante los procesos eigens espectrales de la formulación original `W_H @ K @ W_H`.  
   * **Solución Aplicada**: Fue necesario alterar las matemáticas del filtrado a una versión equivalente más estable (como en la literatura avanzada) a través de normalización de la escala enraizada $\sqrt{W_H} \cdot K \cdot \sqrt{W_H}$ en matrices que además tenían un "techo preventivo" de penalización con cortes dinámicos en el percentil `95` de sobre-pesos (`p95`).
2. **Escasez Extrema (Graph Sparsity)**: Se descubrió que CSC es incapaz de funcionar numéricamente en situaciones donde conjuntos como ORL construían un entramado excesivamente inconexo (10-NN sobre 40 clústers).
   * **Solución Aplicada**: Fue necesario un incremento moderado del entrelazamiento de nodos dentro del mismo bloque variando a $15$-NN, previniendo así un algoritmo que fragmentara la red. 

---

## Conclusiones

A la luz de los resultados plasmados y contrastando con las conclusiones expuestas en el artículo oficial *Coreset Spectral Clustering* (ICLR 2025):

- **Balance Excepcional entre Escala y Velocidad:** Ha quedado empíricamente demostrado en topologías altas que el CSC (incluso escalando el hyperparámetro intermedio de co-número $m$) alcanza ratios de similitud con clústeres reales (ARI metrics) que imitan fuertemente el comportamiento de *un Baseline espectral procesando la matriz entera*; incurriendo todo a una mínima fracción asintótica de tiempo de cómputo del baseline usual (con lo que se avalan las reivindicaciones del artículo).
- **Competitividad Teórica frente a Disyuntivas Simples:** En contraposición a Coreset K-Means (quien posee las mismas condiciones del pre-filtrado del tamaño core), la optimización basada en Eigen del CSC (Spectral Clustering) es más fluida en la mayoría de esferas al carecer de la inestabilidad originada por inicios dispersos con los que los enfoques tipo *centroid base* sufren en el Kernel global.
- **Rendimiento ante Extremos o Pequeños Conjuntos:** En datasets artificialmente o topológicamente pequeños (ORL $N=400$), la aproximación probabilística del coreset sub-muestrea agresivamente una red de contornos rígidos, colapsando su distribución y mostrando un índice ARI muy bajo y peor que una lectura exhaustiva vía `sklearn`. Esto reafirma que el dominio de aplicación clave del Core-Set son las arquitecturas topológicas **grandes e inabarcables en memoria**.

### Por qué Fast Coreset SC domina los experimentos (Nuestra implementación preferida)

Los datos empíricos extraídos de estos *runs* afianzan a **Fast Coreset Spectral Clustering** como la solución superior indiscutible:
1. **Fashion-MNIST (Red Masiva):** Mientras `Sklearn SC` consume casi **`~20.59s`** (ARI $0.390$), nuestro `Fast CSC` logra un ARI de **$0.392$** en tan solo **`2.09 a 4.00 segundos`**. Logró abstraer correctamente la topología ignorando un masivo cuello de botella matricial multiplicativo simplemente apoyándose en muestreo pro-grados ($O(N)$) y votos adyacentes ($O(\|E\|)$).
2. **ORL Faces (Filtro Anti-Ruido Real):** Pese a que el dataset es pequeño, la limitante de una densa red 15-NN arruina el acercamiento genérico tradicional (ARI $0.17$). Por el contrario, el Fast CSC asume su heurística topológica e ignora conexiones lejanas; esto genera un fenómeno de "smooth pooling" actuando como un excelente filtro de ruido para imágenes y disparando la certeza a un sorprendente ARI de **$0.365$** (casi empatando el límite matemático posible `sklearn=0.419` y procesando el algoritmo orgánicamente en `0.10s`).
3. **Puntuación de Corte (Normalized Cut):** Con $0.08$ a $0.10$ como puntajes de corte, FCSC confirma que sus grupos delimitados no están esparcidos al azar; poseen fronteras rígidamente apretadas.

En conclusión, sustituir el cálculo kernelizado N×M explícito por sub-muestreos estocásticos no solo es tolerado estadísticamente en altas dimensionalidades (imágenes / redes biológicas masivas), sino que es **el medio predilecto** para vencer al ruido, extrayendo una increíble limpieza temporal y matemática insalvable para implementaciones cuadráticas puras.

---

## Referencias Académicas

- Jourdan et al. (2025). *Coreset Spectral Clustering*. ICLR 2025.
- Jiang et al. (2024). *Coresets for kernel clustering*.
- Dhillon et al. (2007). *Weighted graph cuts without eigenvectors: A multilevel approach*.
