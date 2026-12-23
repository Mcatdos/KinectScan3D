# Cambios

## 0.2.0

Auditoría completa. Medido con `--example audit` (simula fondo, sombra infrarroja,
bordes mezclados y cuantización del Kinect; una vuelta de 360°, vóxel de 2 mm):

| | 0.1.0 | 0.2.0 |
|---|---|---|
| Error medio de la malla final | 0.84 mm | 0.43 mm |
| Desviación máxima del objeto | 1.0 mm | 0.4 mm |
| Vértices ennegrecidos (malla final) | 17 % | 0 % |
| Velocidad de fusión (2 núcleos) | 20 fps | 16 fps |

### Escaneo
- El raycast ubicaba la superficie con el punto medio entre pasos; ahora resuelve el cruce exacto.
- El color se promediaba con negro en los vóxeles vistos antes como vacíos. Ahora lleva su propio peso.
- El fondo borra el ruido flotante y lo que pasó un instante por delante (una mano).
- Relocalización automática al perderse, comprobando silueta, profundidad y color: un objeto casi simétrico encaja también girado 180°.
- El ICP gira alrededor del objeto y va amortiguado; las poses malas se rechazan antes (hacía falta solo 12 % de coincidencia).
- Una cámara que dejaba de mandar imágenes seguía contando con su última imagen.
- Las fotos clave se acababan a las 200: ahora se espacian y cubren todo el escaneo.

### Malla
- «Máx. triángulos» hacía lo contrario: con tope de 50 mil daba 50 mil aunque la tolerancia pidiera 2 mil.
- Mallas siempre manifold, y cerradas de verdad al rellenar todos los huecos.
- Los relieves pequeños junto a paredes grandes ya no se borran al simplificar.
- El suavizado ya no encoge los bordes abiertos.
- Textura horneada en GLB y OBJ. STL con Z hacia arriba.
- El mismo escaneo da siempre la misma malla.

### Aplicación
- Al pasar de Demo a Kinect se seguía contra el modelo del demo y salía «PERDIDO» para siempre.
- Guardar dos veces pisaba el archivo anterior.
- El dataset podía mezclar fotos de un escaneo con la malla de otro.
- «Aplicar» reservaba el volumen nuevo sin soltar el viejo.
- La barra de seguimiento marcaba 25 % como máximo a media resolución.
- «Grabar» quedaba marcado sin grabar tras desconectar.
- Nombres con la hora local (eran UTC); se acepta `~` en las carpetas.
