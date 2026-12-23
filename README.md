# KinectScan 3D

Escáner 3D para el **Kinect de Xbox 360** en Linux (CachyOS/Arch), escrito en Rust y empaquetado como AppImage.

- Reconstrucción en tiempo real estilo **KinectFusion**: ICP punto‑a‑plano + volumen TSDF con color.
- **Malla limpia**: quita ruido flotante, rellena huecos, suaviza sin encoger y **decima de forma adaptativa** (QEM): conserva polígonos donde hay detalle y los quita en zonas planas. Tú eliges la tolerancia en milímetros.
- **Textura horneada**: el color sale de la malla densa, así que una pared con dibujo se conserva aunque quede en dos triángulos.
- Exporta **GLB** y **OBJ** con textura, **PLY** con color por vértice y **STL** (en mm, Z arriba, para impresión 3D). Nunca pisa un archivo anterior: agrega `_2`, `_3`…
- **Se recupera solo** si pierde el seguimiento: apunta a una zona ya escaneada.
- **Gaussian Splatting**: splats iniciales `.ply` (formato 3DGS) y un **dataset** (fotos nítidas + poses + máscaras, formato Nerfstudio) para entrenar en [Brush](https://github.com/ArthurBrussee/brush), que funciona con GPU Intel.
- Presets para **objeto pequeño, mediano, cara/busto y cuerpo completo**.
- Graba sesiones para reconstruirlas después con otros ajustes. Incluye un modo **demo** sin Kinect.

## Compilar el AppImage

```bash
sudo pacman -S --needed git cmake base-devel pkgconf curl libusb rustup
rustup default stable
bash packaging/build-appimage.sh --install-udev
./KinectScan3D-x86_64.AppImage
```

El script compila libfreenect (OpenKinect), la app, y arma `KinectScan3D-x86_64.AppImage` con la biblioteca adentro. `--install-udev` instala la regla USB para usar el Kinect sin `sudo` (se hace una sola vez).

## Antes de escanear

- El Kinect **modelo 1414** necesita su **adaptador de corriente** (12 V). Si `lsusb` solo muestra "Xbox NUI Motor", la cámara no tiene corriente.
- Distancia mínima del sensor: **~50 cm**.
- Luz pareja y superficies mate. Lo negro, brillante o transparente sale con huecos (es limitación del sensor infrarrojo).

## Cómo escanear

1. Elige el tipo (objeto, cara, cuerpo) y pulsa **Conectar Kinect**.
2. Acomoda el objeto dentro de la **caja amarilla** (se ve sobre la imagen RGB).
3. **▶ Escanear** (o barra espaciadora) y gira el objeto, o camina alrededor, **despacio**.
   Si sale "Seguimiento perdido", apunta a una zona ya escaneada y espera un momento quieto.
4. **Generar malla** → revísala en la pestaña *Malla* ("Ver polígonos" muestra la densidad).
5. **Guardar malla** y, si quieres, **Splats iniciales** o **Dataset para entrenar**.

### Consejos por tipo

| Tipo | Distancia | Cómo |
|---|---|---|
| Objeto pequeño | ~65 cm | Sobre una base giratoria (lazy Susan). Si es liso o simétrico, pon objetos con forma alrededor para que el seguimiento no se pierda. |
| Cara / busto | ~70 cm | Silla giratoria, gira muy despacio sin mover la cara ni los hombros. |
| Cuerpo | ~2.6 m | Postura A, quieto. Gira despacio sobre tus pies o que alguien mueva el Kinect alrededor. |

## Calidad: qué esperar

El Kinect 360 mide con un ruido de ~1–3 mm a 70 cm, así que los detalles finos reales rondan los **2–3 mm**. La fusión de muchos fotogramas promedia ese ruido. Vóxeles menores a 1.5 mm casi no agregan detalle y gastan mucha RAM.

**Tolerancia de la malla**: 0.2–0.4 mm conserva casi todo lo que capturó el sensor; 1 mm da modelos ligeros para web o juegos. "Máx. triángulos" fija un tope duro si lo necesitas.

## Gaussian Splatting

- **Splats iniciales**: gaussianas planas sobre la superficie escaneada, alineadas con la malla. Se abren directo en [SuperSplat](https://superspl.at/editor) o Brush.
- **Dataset para entrenar**: `images/`, `masks/`, `transforms.json` y `points3D.ply`. En Brush, abre la carpeta del dataset para entrenar splats fotorrealistas. Si las máscaras salen al revés, usa `--invert-masks`.
  Genera la malla **antes** de exportar el dataset para que quede alineado y con nube inicial.
  La cámara RGB del Kinect es de 640×480, así que los splats tendrán ese nivel de nitidez.

## Rendimiento

La fusión a 1.5–2 mm de vóxel va a unos 16 fps en 2 núcleos de servidor; en una laptop depende del procesador. Si el seguimiento sufre en la laptop lenta, sube el vóxel, desmarca *Seguimiento a 640×480* o graba la sesión y reconstrúyela después.

## Estructura

```
core/   núcleo sin dependencias: fusión, ICP, malla, decimación, exportadores, splats, libfreenect (dlopen)
app/    interfaz egui/eframe, grabación de sesiones
packaging/  script del AppImage, regla udev, .desktop e ícono
```

## Pruebas

```
cargo test -p scan_core --release                    # escena sintética de extremo a extremo
cargo run -p scan_core --release --example audit     # mide geometría, topología, color y deriva
```

El driver se prueba contra un libfreenect falso:

```
gcc -shared -fPIC -O2 core/tests/mock_freenect.c -o /tmp/mock.so
env KINECTSCAN_FREENECT=/tmp/mock.so cargo test -p scan_core --release --test freenect_ffi
```

Los cambios de cada versión están en [CHANGELOG.md](CHANGELOG.md). El AppImage publicado está en `release/`.
