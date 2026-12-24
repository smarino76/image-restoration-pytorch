# Guía de la red de restauración de imágenes

Esta guía explica el proyecto **desde cero y anclada al código exacto** que hoy
está en este repositorio. No es la descripción de un sistema profesional de
restauración: es una red experimental, chica y legible, pensada para que puedas
entender cada pieza, entrenarla, romperla un poco y mejorarla.

La idea en una frase:

> La red recibe una foto dañada **y una máscara que marca dónde está el daño**;
> aprende a inventar píxeles plausibles solo en esa zona, usando el contexto
> sano que la rodea. Al final, los píxeles sanos se copian tal cual de la foto
> original y solo se reemplaza la zona dañada.

Todo el proyecto gira alrededor de tres objetos:

| Objeto | Qué es | Forma típica |
|---|---|---|
| `clean` | Foto limpia, la respuesta correcta durante el entrenamiento | `(3, 128, 128)` |
| `damaged` | La misma foto con rayones, manchas o pedazos borrados | `(3, 128, 128)` |
| `mask` | Mapa binario: `1` = píxel dañado, `0` = píxel sano | `(1, 128, 128)` |

Los valores de color están normalizados a `[0, 1]`: `0` es negro, `1` es blanco
y, por ejemplo, un píxel RGB `(1.0, 0.5, 0.0)` es naranja.

---

## 1. Qué hace exactamente la red

Imaginá una foto cuadrada de **128×128 píxeles** con:

- un rayón blanco que cruza una pared;
- una mancha amarillenta sobre una mesa;
- un rectángulo borrado en una esquina.

La red **no** recibe solamente la foto. Recibe cuatro canales apilados:

```text
canal 0: rojo de la foto dañada
canal 1: verde de la foto dañada
canal 2: azul de la foto dañada
canal 3: máscara del daño
```

En código, esa unión es literalmente una concatenación por el eje de canales.
En `train.py` e `infer.py` aparece esta línea:

```python
model(torch.cat([damaged, mask], 1))
```

Si trabajamos con una sola foto:

```text
damaged: (1, 3, 128, 128)
mask:    (1, 1, 128, 128)
entrada: (1, 4, 128, 128)
salida:  (1, 3, 128, 128)
```

El primer número es el **batch**: cuántas imágenes procesa juntas. Durante el
entrenamiento, con el valor por defecto `--batch-size 16`, las formas serían:

```text
damaged: (16, 3, 128, 128)
mask:    (16, 1, 128, 128)
entrada: (16, 4, 128, 128)
salida:  (16, 3, 128, 128)
```

### Por qué la máscara es tan importante

Sin máscara, la red tendría que adivinar qué parte es daño y qué parte es
contenido real. Una pared blanca y un pedazo borrado pintado de blanco se ven
igual. Con la máscara, el problema queda bien definido:

> «Estos píxeles están mal. Reconstruilos mirando todo lo que los rodea.»

La contracara es importante: **la red no detecta sola el daño**. Alguien o algo
tiene que darle la máscara. En entrenamiento la máscara es perfecta porque el
daño lo generamos nosotros por código. En inferencia sobre una foto real, la
máscara la pintás vos o se estima con una heurística simple.

### La red no entrega directamente la foto final

La U-Net produce una reconstrucción completa de la imagen, pero el resultado
final se arma con la función `compose` de `src/model.py`:

```python
return damaged * (1.0 - mask) + reconstructed * mask
```

Leída en castellano:

- donde `mask = 0`, queda el píxel original de `damaged`;
- donde `mask = 1`, entra el píxel inventado por la red.

Esto protege la parte sana: una red chica suele correr apenas los colores o
suavizar texturas en toda la imagen; con `compose`, eso no importa fuera del
hueco. El precio es que puede verse una **costura** en el borde de la máscara
si el color reconstruido no empalma con el entorno. Por eso la loss se calcula
sobre la imagen ya compuesta: la red aprende también a empalmar.

---

## 2. Cómo está estructurada la U-Net

El modelo está en `src/model.py`. Es una **U-Net** clásica, chica:

- entrada: 4 canales;
- salida: 3 canales RGB con `sigmoid`, para que cada valor quede en `[0, 1]`;
- ancho base por defecto: `base=32`;
- parámetros con `base=32`: **1.948.643**, aproximadamente 2 millones.

La forma de U viene de dos caminos:

1. **Encoder:** achica la imagen y aumenta los canales. Pierde detalle espacial,
   pero gana contexto: cada posición «ve» una zona cada vez más grande.
2. **Decoder:** vuelve a agrandar la imagen hasta el tamaño original.
3. **Skip connections:** atajos que llevan detalle fino del encoder directo al
   decoder, para que bordes y texturas no se pierdan en el achique.

### Shapes etapa por etapa con una foto de 128×128

Con batch `B=1` y `base=32`, el recorrido exacto de `UNet.forward` es:

| Etapa | Qué hace | Shape de salida |
|---|---|---:|
| Entrada | RGB dañada + máscara | `(1, 4, 128, 128)` |
| `enc1` | Dos convoluciones 3×3, 32 canales | `(1, 32, 128, 128)` → se guarda como `e1` |
| `pool` | MaxPool 2×2: mitad de alto y ancho | `(1, 32, 64, 64)` |
| `enc2` | Dos convoluciones 3×3, 64 canales | `(1, 64, 64, 64)` → `e2` |
| `pool` | Achica otra vez | `(1, 64, 32, 32)` |
| `enc3` | Dos convoluciones 3×3, 128 canales | `(1, 128, 32, 32)` → `e3` |
| `pool` | Achica otra vez | `(1, 128, 16, 16)` |
| `bottleneck` | Dos convoluciones 3×3, 256 canales | `(1, 256, 16, 16)` → `b` |
| Upsample de `b` | Interpolación bilineal a 32×32 | `(1, 256, 32, 32)` |
| Concat con `e3` | 256 canales de contexto + 128 de detalle | `(1, 384, 32, 32)` |
| `dec3` | Dos convoluciones 3×3, vuelve a 128 canales | `(1, 128, 32, 32)` → `d3` |
| Upsample de `d3` | Interpolación bilineal a 64×64 | `(1, 128, 64, 64)` |
| Concat con `e2` | 128 + 64 canales | `(1, 192, 64, 64)` |
| `dec2` | Dos convoluciones 3×3, 64 canales | `(1, 64, 64, 64)` → `d2` |
| Upsample de `d2` | Interpolación bilineal a 128×128 | `(1, 64, 128, 128)` |
| Concat con `e1` | 64 + 32 canales | `(1, 96, 128, 128)` |
| `dec1` | Dos convoluciones 3×3, 32 canales | `(1, 32, 128, 128)` → `d1` |
| `head` | Convolución 1×1 de 32 a 3 canales + sigmoid | `(1, 3, 128, 128)` |

Si el batch es 16, cambia solo el primer número: `(16, 4, 128, 128)` entra y
`(16, 3, 128, 128)` sale. Todas las shapes intermedias llevan ese 16 adelante.

### Qué es un `ConvBlock`

Cada bloque del encoder, bottleneck y decoder es la clase `ConvBlock`:

```text
Conv2d 3×3 con padding=1
GroupNorm(4 grupos)
SiLU
Conv2d 3×3 con padding=1
GroupNorm(4 grupos)
SiLU
```

Tres detalles:

- El `padding=1` hace que una convolución 3×3 **no achique** la imagen. El
  achique lo hace únicamente el `MaxPool2d(2)` entre bloques.
- `GroupNorm` normaliza activaciones y funciona bien con batches chicos. Por
  eso se usa en vez de BatchNorm.
- `SiLU` es la no linealidad: sin ella, apilar convoluciones equivaldría a una
  sola transformación lineal y la red no podría aprender gran cosa.

### Encoder, bottleneck y decoder en lenguaje humano

Pensalo como restaurar una foto mirándola en tres distancias:

- **`enc1` a 128×128** ve detalle fino: bordes, textura, el rayón exacto.
- **`enc2` a 64×64** ve estructuras chicas: una ventana, una mano, una letra.
- **`enc3` a 32×32** ve objetos y zonas: la mesa, la pared, el cielo.
- **`bottleneck` a 16×16 con 256 canales** es el punto de máximo contexto.
  Cada una de sus 256 posiciones resume una zona amplia de la foto. Ahí la red
  decide, por ejemplo: «este hueco está en una pared lisa» o «este hueco corta
  una línea que debería continuar del otro lado».
- **El decoder** reconstruye el tamaño paso a paso. En cada paso mezcla dos
  fuentes: el contexto que viene de abajo y el detalle que llega por la skip
  connection desde el encoder.

Las skip connections son la razón de ser de la U-Net. Sin ellas, todo el
detalle tendría que sobrevivir al cuello de botella de 16×16 y la
reconstrucción sería una mancha borrosa. Con ellas, el decoder recibe los
bordes reales de la zona sana y puede alinear lo inventado con el entorno.

### Qué significa `--base`

`base` es el ancho de la red: la cantidad de canales del primer bloque.

| `base` | Canales por etapa | Parámetros aprox. | Uso |
|---:|---|---:|---|
| 16 | 16/32/64/128 | ~0,5 millones | Pruebas rápidas, CPU |
| 32 | 32/64/128/256 | ~1,95 millones | Valor por defecto, equilibrio |
| 64 | 64/128/256/512 | ~7,8 millones | Más capacidad, necesita GPU y más datos |

Duplicar `base` multiplica los parámetros aproximadamente por cuatro, porque
cada convolución conecta canales de entrada con canales de salida.

---

## 3. De dónde salen los datos de entrenamiento

Esta es la parte más ingeniosa del proyecto: **no necesitás fotos dañadas
reales para entrenar**. Necesitás fotos limpias. El daño se fabrica por código,
así que siempre conocemos la respuesta correcta y la máscara exacta.

El flujo es:

```text
foto limpia
   │
   ├─ se copia
   │
   ▼
make_damage() aplica rayones / manchas / rectángulos
   │
   ├─► damaged  (entrada, junto con la máscara)
   ├─► mask     (entrada, cuarto canal)
   └─► clean    (respuesta correcta para comparar)
```

### Los daños sintéticos, uno por uno

Están en `src/damage.py`, escritos solo con NumPy. Los que están **activos por
defecto** en `make_damage` son tres:

1. **Rayones (`add_scratches`)**
   - Entre 1 y 5 líneas por imagen.
   - Largo entre 20% y 90% del lado mayor, ángulo aleatorio.
   - Grosor de 1 a 3 píxeles.
   - Color negro o blanco, como un rayón en una copia en papel.

2. **Manchas (`add_blobs`)**
   - Entre 1 y 3 manchas por imagen.
   - Cada mancha es la unión de 3 a 7 elipses superpuestas, por eso el borde
     es irregular.
   - Se tiñe con un color aleatorio, mezclado con el original entre 60% y 100%.

3. **Rectángulos borrados (`add_rectangles`)**
   - Entre 1 y 3 rectángulos.
   - Cada lado mide entre 8% y 35% del tamaño de la imagen.
   - Relleno plano negro, blanco o gris medio: simula un pedazo faltante.

Además, siempre se suma **ruido leve global** (`add_light_noise`, sigma 0,03).
Ojo con un detalle: ese ruido **no** se marca en la máscara. Como `compose`
copia los píxeles sanos tal cual, el ruido fuera de la máscara queda en la
salida. Es intencional y está documentado como limitación: esta red repara el
hueco, no limpia el grano de toda la foto.

Existe una cuarta operación, **decoloración local**
(`add_local_discoloration`: una elipse grande donde los colores se corren, como
una zona amarillenta), pero **no está activa por defecto**. Está registrada en
`DAMAGE_OPS` y se puede prender cambiando las operaciones por defecto de
`make_damage` o pasándole `ops` desde `src/dataset.py`. Es un buen primer
experimento, ver la sección 9.

### Cómo decide `make_damage` cuánto daño aplicar

Cada operación activa se aplica con probabilidad 75%, con un mínimo de una.
Si la máscara termina cubriendo más del **45%** de la imagen, se descarta y se
reintenta, hasta 10 veces. La razón: reconstruir más de media foto desde el
contexto ya no es restauración, es adivinación. El límite se controla con el
parámetro `max_mask_fraction=0.45`.

En la demo sintética que ya corrimos, las máscaras cubrieron entre 6,8% y
17,6% de la imagen. Ese es el régimen donde esta red trabaja cómoda.

### Los dos modos del dataset

`src/dataset.py` define `RestorationDataset`, con dos modos:

**Modo carpeta — el modo real.** Le pasás una carpeta de fotos limpias:

```bash
python train.py --data data/clean --epochs 50 --size 128 --batch-size 16
```

- Busca imágenes `.jpg`, `.jpeg`, `.png`, `.bmp` y `.webp`, también en
  subcarpetas.
- Cada foto se recorta al cuadrado central y se redimensiona a `--size`.
  Una foto 4000×3000 queda en 128×128: se pierde detalle, es el precio de
  trabajar chico.
- Con probabilidad 50% se espeja horizontalmente.
- El daño se genera **al vuelo, en cada visita**: la misma foto aparece cada
  época con rayones y manchas distintos. Es aumento de datos gratis y la razón
  por la que unos cientos de fotos ya alcanzan para empezar.
- La cantidad de muestras por época es la cantidad de fotos, salvo que uses
  `--length` para forzar más muestras por época repitiendo fotos con daños
  nuevos.

**Modo sintético — el modo smoke test.** Si no pasás `--data`, las fotos
limpias se inventan con `synthetic_clean_image`: gradientes, círculos,
rectángulos y un poco de textura. Son 256 muestras por época. Sirve para
verificar que el pipeline aprende, no para restaurar fotos de verdad.

En ambos modos, cada muestra que entrega el dataset es un diccionario:

```python
{
    "damaged": tensor (3, H, W),
    "mask":    tensor (1, H, W),
    "clean":   tensor (3, H, W),
}
```

Notá el cambio de orden: NumPy y PIL trabajan en `(alto, ancho, canales)`,
PyTorch trabaja en `(canales, alto, ancho)`. La transposición ocurre en
`__getitem__` con `transpose(2, 0, 1)`.

### Una advertencia sobre la validación

`train.py` separa el dataset en entrenamiento y validación con `random_split`:
10% para validar, con un mínimo de 8 muestras. Pero como el daño se regenera
en cada visita y en modo sintético hasta la foto limpia es nueva cada vez, **la
validación no es un examen fijo**: cada época valida sobre daños distintos.
Las métricas son orientativas y pueden oscilar un poco entre épocas sin que la
red empeore. Tenelo presente al interpretar `holePSNR` y al elegir `best.pt`.

Consecuencia práctica: necesitás **más de 8 fotos** sí o sí, y en la práctica
cientos. Con 20 fotos, la validación serían 8 y el entrenamiento 12: la red
memorizaría en vez de aprender.

### Crear el dataset en disco, con mapas de deterioro

Hasta acá el daño se generaba al vuelo durante el entrenamiento. A veces
conviene materializarlo: para inspeccionar ejemplos, compartir el dataset,
entrenar una futura cabeza de segmentación que prediga la máscara, o fijar
un examen train/val/test que no cambie entre corridas. Para eso está
`make_dataset.py`, que no necesita PyTorch:

```bash
# Desde tus fotos limpias: 4 variantes dañadas por foto,
# incluyendo decoloración local
python make_dataset.py --input data/clean --out data/restoration \
  --variants-per-image 4 --size 128 --seed 42 \
  --damage scratches,blobs,rectangles,discoloration

# Sin fotos todavía: dataset demo con escenas sintéticas
python make_dataset.py --out data/demo --synthetic-images 20
```

Si `--input` se omite o la carpeta no tiene imágenes, entra solo en modo
sintético demo. La estructura que escribe es:

```text
data/restoration/
├── train/clean/    train/damaged/    train/mask/
├── val/clean/      val/damaged/      val/mask/
├── test/clean/     test/damaged/     test/mask/
├── metadata.csv
└── metadata.jsonl
```

Tres decisiones importantes:

- **El split es por foto origen, no por variante.** Todas las variantes
  dañadas de una misma foto caen en el mismo split. Si una variante fuera a
  train y otra a test, la red ya habría visto esa foto y el examen estaría
  filtrado. Los ratios se cambian con `--train-ratio`, `--val-ratio` y
  `--test-ratio` (defecto 0,8 / 0,1 / 0,1).
- **La máscara es el mapa del deterioro**: PNG blanco (255) donde hay daño,
  negro (0) donde la foto está sana. Es exactamente la etiqueta que
  necesitaría una cabeza de segmentación para aprender a reconocer
  deterioros sin que vos pintes la máscara en inferencia.
- **Todo queda registrado en `metadata.csv` y `metadata.jsonl`**: split,
  archivo origen, número de variante, seed de esa variante, rutas relativas
  de clean/damaged/mask, cobertura de la máscara y qué daños se aplicaron de
  verdad en esa variante. Con la misma `--seed`, el dataset se regenera
  idéntico.

Opciones útiles: `--damage scratches` para especializar en un solo daño,
`--include-discoloration` como atajo para sumar decoloración a los daños por
defecto, `--no-noise` para apagar el ruido global, `--size` para el tamaño
cuadrado de trabajo y `--overwrite` para regenerar en una carpeta que ya
tiene un dataset.

---

## 4. Cómo aprende: la loss

En cada paso de entrenamiento pasa esto:

```text
damaged + mask ─► U-Net ─► reconstructed ─► compose ─► restored
                                                          │
clean (respuesta correcta) ───────────────────────────────┤
                                                          ▼
                                              restoration_loss()
                                                          │
                                              backward + AdamW.step()
```

La loss está en `src/losses.py` y es una suma de cuatro términos:

```text
loss = 1,0 · L1
     + 0,5 · MSE
     + 0,5 · (1 − SSIM)
     + 2,0 · L1 dentro del hueco
```

Qué castiga cada término:

- **L1** — error absoluto promedio por píxel. Es el término principal: busca
  colores correctos y es menos borroso que MSE solo.
- **MSE** — error cuadrático. Castiga mucho los errores grandes; ayuda a la
  métrica PSNR.
- **1 − SSIM** — SSIM mide similitud estructural con una ventana gaussiana de
  11×11: bordes, contraste y textura, más parecido a lo que nota el ojo. Si la
  imagen es idéntica, SSIM vale 1 y este término vale 0.
- **L1 dentro del hueco, con peso 2** — el truco clave. Si la máscara cubre
  solo el 10% de la foto, sin este término el 90% del gradiente vendría de
  píxeles que `compose` ya copia perfectos, y la red aprendería sobre todo a
  copiar. El término del hueco concentra el aprendizaje donde realmente hay
  que reconstruir.

La loss se calcula sobre la imagen **compuesta**, no sobre la salida cruda de
la red. Así, el borde de la máscara también entra en la cuenta y la red
aprende a empalmar colores con el entorno.

### El optimizador

En `train.py`:

- **AdamW** con `lr=2e-4` por defecto y `weight_decay=1e-4`.
- **CosineAnnealingLR**: el learning rate baja suavemente siguiendo un coseno
  hasta casi cero al final de las épocas pedidas. Por eso importa declarar
  bien `--epochs` desde el principio: el cronograma se calcula sobre ese total.
- Semilla fija (`--seed 42` por defecto) para que las corridas sean
  comparables.

---

## 5. Cómo se mide si va bien: las métricas

Están en `src/metrics.py` y se calculan en validación al final de cada época:

| Métrica | Qué mide | Dirección |
|---|---|---|
| `train_loss` | Loss promedio sobre el entrenamiento | Baja |
| `PSNR` | Calidad de la imagen completa, en decibeles | Sube |
| `holePSNR` | Calidad **solo dentro de la zona dañada** | Sube |
| `MAE` | Error absoluto promedio por píxel, en escala 0–1 | Baja |

**`holePSNR` es el número honesto.** El PSNR total está inflado porque la
mayoría de los píxeles sanos se copian perfectos con `compose`. El hole PSNR
mira únicamente el hueco, que es donde la red trabaja de verdad. Por eso
`best.pt` se elige por hole PSNR y no por PSNR total.

Referencia de la corrida smoke que ya hicimos en Codespaces (datos sintéticos,
3 épocas, 64×64, CPU):

| Época | PSNR | holePSNR | MAE |
|---:|---:|---:|---:|
| 0 | 17,63 | 16,30 | 0,0897 |
| 1 | 18,07 | 16,66 | 0,0852 |
| 2 | 18,24 | 17,01 | 0,0842 |

Eso prueba que el pipeline aprende. No dice nada sobre fotos reales: son
formas sintéticas, 3 épocas y tamaño 64.

Y una regla de oro: **mirar las grillas de ejemplos vale más que cualquier
métrica**. Cada época se guarda `examples_epochNNN.png` con filas
`dañada | máscara | restaurada | limpia`. Ahí ves si empalma, si inventa
textura creíble o si deja manchas de color.

---

## 6. Cómo se entrena, paso a paso

### Instalación

```bash
git clone https://github.com/smarino76/image-restoration-pytorch.git
cd image-restoration-pytorch
pip install -r requirements.txt
```

`requirements.txt` pide solo `torch>=2.0`, `numpy>=1.24` y `Pillow>=9.0`.
En Colab, PyTorch ya viene instalado: alcanza con clonar el repo. Para GPU
local, instalá la build de torch que coincida con tu CUDA desde pytorch.org.

El dispositivo se elige solo: `--device auto` usa CUDA si está disponible y
CPU si no. Podés forzarlo con `--device cpu` o `--device cuda`.

### Paso 1 — Ver el daño que va a aprender

Antes de entrenar nada, mirá qué daño se genera. No necesita PyTorch:

```bash
python demo_synthetic.py --out examples --n 4
```

Genera 12 imágenes en `examples/`: para cada escena, `demo{i}_clean.png`,
`demo{i}_damaged.png` y `demo{i}_mask.png`, y te dice qué porcentaje cubre
cada máscara. Abrilas y fijate si ese daño se parece al que querés reparar.
Si no se parece, el problema está en `src/damage.py`, no en la red.

### Paso 2 — Smoke train: ¿el pipeline aprende?

```bash
python train.py --epochs 3 --size 64 --batch-size 8 --out runs/smoke
```

Sin dataset, con formas sintéticas, tamaño chico. En Codespaces tardó 27
segundos en CPU. Lo que tenés que ver:

- imprime `device=... data=SYNTHETIC size=64` y la cantidad de parámetros;
- una línea por época con loss, PSNR, holePSNR y MAE;
- el holePSNR debería subir y la loss bajar;
- en `runs/smoke/` quedan `best.pt`, `last.pt`, `history.json` y las grillas
  `examples_epoch001.png` en adelante.

Si esto no aprende, no sigas: hay un bug o un problema de instalación.

### Paso 3 — Entrenar con fotos reales

Juntá fotos **limpias** en una carpeta. No hacen falta fotos dañadas: el daño
lo fabrica el código. Cuanto más se parezcan a las fotos que querés restaurar
(retratos, paisajes, documentos, fotos viejas escaneadas), mejor.

```bash
mkdir -p data/clean
# copiá tus fotos limpias a data/clean/
python train.py --data data/clean --epochs 50 --size 128 --batch-size 16 --out runs/exp1
```

Qué esperar:

- Con unos cientos de fotos y GPU de Colab, 50 épocas a 128×128 es una corrida
  razonable para un primer modelo serio.
- En CPU va a ser lento. Para probar en CPU bajá a `--size 64 --base 16`.
- Cada época tarda en proporción a: cantidad de fotos × tamaño² × ancho².
  Duplicar `--size` cuadruplica el trabajo por imagen.

### Qué guarda el entrenamiento

Todo va a la carpeta de `--out` (por defecto `runs/exp1`):

| Archivo | Qué es |
|---|---|
| `last.pt` | Checkpoint de la última época terminada |
| `best.pt` | Checkpoint de la época con mejor holePSNR de validación |
| `history.json` | Una fila por época: loss, PSNR, holePSNR, MAE, segundos |
| `examples_epochNNN.png` | Grilla visual dañada \| máscara \| restaurada \| limpia |

Un checkpoint no es solo la red. Es un diccionario con:

```python
{
    "model": pesos de la U-Net,
    "opt":   estado del optimizador AdamW,
    "epoch": época en la que se guardó,
    "best":  mejor holePSNR hasta ese momento,
    "args":  argumentos con los que se entrenó,
}
```

Por eso el archivo pesa unos 23 MB aunque la red tiene 2 millones de
parámetros: también guarda el estado del optimizador. Y por eso `infer.py`
puede reconstruir la red con el `base` correcto sin que se lo digas: lo lee de
`args` dentro del checkpoint.

**¿Cuál uso, `best.pt` o `last.pt`?** Para inferencia, `best.pt`: es la época
que mejor reconstruyó huecos en validación. `last.pt` sirve para retomar un
entrenamiento interrumpido. Como la validación no es fija, tratá `best.pt`
como «probablemente el mejor» y confirmalo mirando las grillas.

### Retomar un entrenamiento

```bash
python train.py --data data/clean --epochs 100 --size 128 --batch-size 16 \
  --out runs/exp1 --resume runs/exp1/last.pt
```

Detalles a saber:

- `--epochs` es el **total** al que querés llegar, no las épocas extra. Si el
  checkpoint es de la época 49 y pedís `--epochs 100`, corre de la 50 a la 99.
- Se restauran pesos, optimizador y mejor holePSNR.
- El scheduler coseno **no** se guarda: arranca de nuevo calculado sobre el
  nuevo total. Es una simplificación del proyecto.
- `history.json` también arranca de cero y pisa el anterior. Si te importa la
  curva completa, copialo antes de retomar.

### Argumentos de `train.py`

| Argumento | Defecto | Qué controla |
|---|---|---|
| `--data` | — | Carpeta de fotos limpias. Sin esto, modo sintético |
| `--out` | `runs/exp1` | Carpeta de checkpoints, historia y grillas |
| `--epochs` | 30 | Épocas totales |
| `--size` | 128 | Lado de la imagen cuadrada de trabajo |
| `--batch-size` | 16 | Imágenes por paso de gradiente |
| `--lr` | 2e-4 | Learning rate inicial de AdamW |
| `--base` | 32 | Ancho de la U-Net |
| `--length` | — | Muestras por época, repitiendo fotos con daño nuevo |
| `--device` | auto | `auto`, `cpu` o `cuda` |
| `--seed` | 42 | Semilla de reproducibilidad |
| `--resume` | — | Checkpoint desde el que retomar |

---

## 7. Cómo se hace inferencia: restaurar una foto real

Inferencia es usar la red ya entrenada sobre una foto dañada de verdad. El
script es `infer.py` y necesita tres cosas: un checkpoint, la foto y la
máscara.

### Opción A — Máscara manual, la que mejor funciona

Pintás la máscara vos en cualquier editor de imágenes:

1. Abrí la foto dañada.
2. Creá una imagen nueva del mismo tamaño, fondo **negro**.
3. Pintá de **blanco** encima de cada rayón, mancha o pedazo faltante.
   Mejor pasarse un poco que quedarse corto: lo que no marques de blanco,
   `compose` lo va a copiar tal cual, daño incluido.
4. Guardala como `mask.png`.

```bash
python infer.py --checkpoint runs/exp1/best.pt \
  --input foto_danada.jpg --mask mask.png \
  --output restaurada.png --size 128
```

Qué hace el script por dentro:

- Lee el `base` desde el checkpoint y reconstruye la misma U-Net.
- Carga los pesos y pone el modelo en `eval()`.
- Redimensiona foto y máscara a `--size`×`--size`. La foto con interpolación
  bilineal; la máscara con vecino más cercano, para que siga siendo binaria.
  Todo píxel de máscara con valor mayor a 127 cuenta como dañado.
- Corre la red bajo `torch.no_grad()`: no hay gradientes ni aprendizaje, solo
  el forward.
- Compone con `compose` y guarda el PNG de salida.

Dos advertencias prácticas:

- **`--size` debería coincidir con el tamaño de entrenamiento.** El defecto de
  `infer.py` es 256, pero si entrenaste a 128, inferí a 128: la red aprendió
  texturas y daños a esa escala. La salida va a ser de 128×128, no del tamaño
  original de tu foto. Esta red trabaja chico; es su limitación principal.
- La foto se redimensiona **sin recorte**: si es rectangular, se deforma a
  cuadrado. Para una foto 4:3, recortala cuadrada antes o aceptá la deformación
  en la salida.

### Opción B — Máscara estimada, solo para rayones marcados

```bash
python infer.py --checkpoint runs/exp1/best.pt \
  --input foto_danada.jpg --estimate-mask \
  --save-mask mascara_usada.png --output restaurada.png --size 128
```

La heurística de `estimate_mask` es simple y está declarada como cruda:

1. Difumina fuerte la foto con un blur gaussiano.
2. Marca como daño los píxeles que difieren mucho de su versión difuminada
   (umbral `--threshold`, defecto 0,35).
3. Dilata la máscara un poco para cubrir los bordes del rayón.

Funciona para rayones brillantes u oscuros sobre fondos suaves. Falla con
manchas que se parecen al entorno, pedazos borrados del color del fondo y
texturas naturales con detalle fino, que marca como daño sin serlo. Por eso
`--save-mask` es casi obligatorio: mirá la máscara antes de confiar en el
resultado. Si la máscara estimada cubre media foto, bajá la confianza, no el
umbral a ciegas: subí `--threshold` para marcar solo lo más evidente.

Sin `--mask` ni `--estimate-mask`, el script se niega a adivinar. Es una
decisión de diseño: la red necesita saber qué reparar.

### Argumentos de `infer.py`

| Argumento | Defecto | Qué controla |
|---|---|---|
| `--checkpoint` | obligatorio | `best.pt` o `last.pt` del entrenamiento |
| `--input` | obligatorio | Foto dañada |
| `--mask` | — | Máscara manual, blanco = daño |
| `--estimate-mask` | apagado | Estimar la máscara con la heurística |
| `--threshold` | 0,35 | Sensibilidad de la estimación |
| `--output` | `restored.png` | Archivo de salida |
| `--save-mask` | — | Guardar también la máscara usada |
| `--size` | 256 | Tamaño cuadrado de trabajo; igualalo al de entrenamiento |
| `--device` | auto | `auto`, `cpu` o `cuda` |

---

## 8. Mapa de archivos: qué hace cada uno

```text
image-restoration-pytorch/
├── README.md              Presentación pública del repo, en inglés
├── GUIA.md               Esta guía
├── requirements.txt       torch, numpy, Pillow. Nada más
├── demo_synthetic.py      Genera ejemplos limpio/dañado/máscara sin PyTorch
├── make_dataset.py        Dataset train/val/test en disco + máscaras + metadata
├── train.py               Entrenamiento: loop, validación, checkpoints
├── infer.py               Restaurar una foto con un checkpoint
├── src/
│   ├── model.py           U-Net, ConvBlock y compose
│   ├── damage.py          Daño sintético y fotos sintéticas, solo NumPy
│   ├── dataset.py         Fotos limpias → triples dañada/máscara/limpia
│   ├── losses.py          L1 + MSE + SSIM + peso extra en el hueco
│   ├── metrics.py         PSNR, hole PSNR y MAE
│   └── utils.py           Dispositivo y grillas de ejemplos
├── tests/
│   ├── test_damage.py     Tests del daño, corren sin PyTorch
│   └── test_model.py      Forward, compose, loss y métricas
└── notebooks/
    └── demo.ipynb         Demo guiada para Colab o local
```

Cómo se conectan:

```text
demo_synthetic.py ──► src/damage.py
train.py ──► src/dataset.py ──► src/damage.py
         ──► src/model.py
         ──► src/losses.py
         ──► src/metrics.py
         ──► src/utils.py
infer.py ──► src/model.py
         ──► src/utils.py
```

Orden de lectura recomendado si querés entender el código:

1. `src/model.py` — la red entera entra en 84 líneas.
2. `src/damage.py` — qué daño aprende a reparar.
3. `src/dataset.py` — cómo se arma cada ejemplo.
4. `train.py` — el loop de aprendizaje.
5. `src/losses.py` y `src/metrics.py` — cómo se castiga y cómo se mide.
6. `infer.py` — cómo se usa el modelo entrenado.

Los tests se corren así:

```bash
python tests/test_damage.py
python tests/test_make_dataset.py
python tests/test_model.py
```

Verifican, entre otras cosas, que la máscara cubre exactamente los píxeles
modificados, que los píxeles sanos quedan intactos, que el forward devuelve la
shape correcta en `[0, 1]` y que un paso de entrenamiento baja la loss.

Una nota: el notebook `notebooks/demo.ipynb` muestra
`runs/smoke/examples_epoch002.png`, pero desde que las grillas se numeran
desde 001, una corrida de 3 épocas genera `examples_epoch003.png` como última.
Si el notebook no encuentra la imagen, es eso.

---

## 9. Qué tocar primero para experimentar

Regla de experimentación: **una variable por vez**, misma semilla, y comparar
holePSNR más grillas visuales. Si cambiás tres cosas juntas, no sabés cuál
funcionó.

### Experimentos en orden de valor

1. **Más épocas con fotos reales.** Es lo que más mueve la aguja. El smoke
   train con formas sintéticas no restaura fotos; 50 épocas sobre tus fotos
   limpias sí empieza a hacerlo.

2. **Prender la decoloración local.** Hoy el daño por defecto es rayones,
   manchas y rectángulos. En `src/damage.py`, `make_damage` tiene
   `ops=("scratches", "blobs", "rectangles")`. Agregá `"discoloration"` y la
   red aprende también a corregir zonas amarillentas o desvaídas. Compará
   antes y después con la misma semilla.

3. **Daño parecido a tu problema real.** Si tus fotos tienen solo rayones,
   entrená solo con rayones: `ops=("scratches",)`. Una red especializada en un
   daño suele rendir mejor que una generalista chica. Si tus manchas son
   grandes, subí los radios en `add_blobs`. El daño sintético es el currículum
   de la red: enseñale lo que va a rendir.

4. **`--size 256`.** Más detalle en la salida, cuatro veces más cómputo por
   imagen que 128. Tiene sentido con GPU y cuando 128 ya se ve bien pero
   chico. Recordá inferir al mismo tamaño.

5. **`--base 64`.** Más capacidad para texturas complejas. Solo paga si tenés
   datos y épocas suficientes; con pocas fotos, una red más grande memoriza.

6. **`--lr`.** El defecto 2e-4 es conservador y estable. Si la loss baja muy
   lento, probá 5e-4. Si oscila o explota, bajá a 1e-4. El coseno ya se
   encarga de afinar al final.

7. **Pesos de la loss.** En `src/losses.py`, `restoration_loss` acepta
   `w_l1`, `w_mse`, `w_ssim` y `w_hole`. Subir `w_ssim` busca más textura y
   bordes; subir `w_hole` concentra aún más el aprendizaje en el hueco. Hoy
   `train.py` usa los valores por defecto; para experimentar hay que tocar la
   llamada o los defectos.

8. **`--length` con pocas fotos.** Si tenés 100 fotos y querés épocas más
   largas, `--length 1000` genera 1000 muestras por época repitiendo fotos con
   daño nuevo cada vez. Ojo: como la separación train/validación es por
   índice, con `--length` mayor que la cantidad de fotos la misma foto puede
   caer de los dos lados y la validación deja de ser independiente.

### Qué mirar en cada experimento

- La curva de `holePSNR` en `history.json`, no un valor suelto.
- Las grillas `examples_epochNNN.png` de la primera, una intermedia y la
  última época.
- Una foto real de prueba, siempre la misma, restaurada con cada checkpoint.
  Esa es tu prueba de verdad; las métricas sintéticas son solo el termómetro.

---

## 10. Limitaciones honestas

- **La red no detecta el daño.** Necesita máscara. La manual funciona; la
  estimada solo caza rayones marcados. Una cabeza de detección de daño es el
  paso natural siguiente, pero hoy no existe.
- **Entrena con daño sintético.** Los rayones y manchas reales tienen otra
  textura y color. Esperá una brecha entre lo que rinde en validación y lo que
  rinde en una foto vieja de verdad.
- **Trabaja en cuadrado chico.** Entrenamiento con recorte central e inferencia
  con deformación a cuadrado, a 128 o 256 píxeles. Una foto grande sale chica
  y con menos detalle. No hay inferencia por tiles a resolución nativa.
- **Huecos grandes y contenido semántico.** Si falta media cara o un texto, la
  red inventa textura plausible, no recupera lo original. Nadie puede: esa
  información no está en la foto. La máscara está topada al 45% por eso.
- **Reconstrucciones suaves.** Sin loss perceptual ni adversarial, lo inventado
  tiende a ser borroso comparado con la textura real. Es el comportamiento
  típico de L1+MSE: ante la duda, promedia.
- **El ruido global queda.** `compose` copia los píxeles sanos con su grano
  incluido. Esta red repara huecos, no limpia la foto entera.
- **Validación no fija.** Daño y, en modo sintético, hasta la foto cambian en
  cada visita. Las métricas orientan; no son un examen cerrado.
- **Sin licencia todavía.** El repo no tiene archivo de licencia definido.

---

## 11. Resumen operativo

```bash
# Instalar
pip install -r requirements.txt

# Ver el daño sintético
python demo_synthetic.py --out examples --n 4

# Crear dataset en disco con mapas de deterioro
python make_dataset.py --input data/clean --out data/restoration \
  --variants-per-image 4 --size 128 --seed 42 --include-discoloration

# Smoke train, sin dataset
python train.py --epochs 3 --size 64 --batch-size 8 --out runs/smoke

# Entrenar con fotos limpias reales
python train.py --data data/clean --epochs 50 --size 128 --batch-size 16 --out runs/exp1

# Restaurar con máscara manual, la opción recomendada
python infer.py --checkpoint runs/exp1/best.pt --input foto.jpg \
  --mask mask.png --output restaurada.png --size 128

# Restaurar con máscara estimada, solo rayones marcados
python infer.py --checkpoint runs/exp1/best.pt --input foto.jpg \
  --estimate-mask --save-mask mascara_usada.png \
  --output restaurada.png --size 128
```

Y la idea que resume todo el proyecto:

> Fotos limpias + daño fabricado por código = pares de entrenamiento con
> respuesta y máscara perfectas. La U-Net aprende a rellenar el hueco desde el
> contexto, y `compose` garantiza que lo sano no se toca.
