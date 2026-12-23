#!/usr/bin/env bash
# Compila KinectScan 3D y lo empaqueta como AppImage (CachyOS / Arch).
#
#   ./packaging/build-appimage.sh            # todo
#   ./packaging/build-appimage.sh --install-udev   # además instala la regla USB
#
# Resultado: ./KinectScan3D-x86_64.AppImage (incluye libfreenect).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD="$ROOT/packaging/build"
APPDIR="$BUILD/AppDir"
OUT="$ROOT/KinectScan3D-x86_64.AppImage"
INSTALL_UDEV=0
[[ "${1:-}" == "--install-udev" ]] && INSTALL_UDEV=1

say() { printf '\n\033[1;36m==> %s\033[0m\n' "$*"; }
die() { printf '\n\033[1;31mError: %s\033[0m\n' "$*" >&2; exit 1; }

# ---------------------------------------------------------------- dependencias
say "Revisando dependencias"
missing=()
for cmd in git cmake make gcc pkg-config curl; do
  command -v "$cmd" >/dev/null || missing+=("$cmd")
done
if ! pkg-config --exists libusb-1.0; then missing+=("libusb"); fi
if ((${#missing[@]})); then
  echo "Faltan: ${missing[*]}"
  echo "Instálalas con:  sudo pacman -S --needed git cmake base-devel pkgconf curl libusb"
  exit 1
fi
if ! command -v cargo >/dev/null; then
  die "No se encontró cargo. Instala Rust:  sudo pacman -S rustup && rustup default stable"
fi
echo "cargo: $(cargo --version)"

mkdir -p "$BUILD"

# ---------------------------------------------------------------- libfreenect
FN_SRC="$BUILD/libfreenect"
FN_PREFIX="$BUILD/freenect-install"
if [[ ! -f "$FN_PREFIX/lib/libfreenect.so" && ! -f "$FN_PREFIX/lib64/libfreenect.so" ]]; then
  say "Compilando libfreenect (OpenKinect)"
  rm -rf "$FN_SRC"
  git clone --depth 1 --branch v0.7.5 https://github.com/OpenKinect/libfreenect.git "$FN_SRC" \
    || git clone --depth 1 https://github.com/OpenKinect/libfreenect.git "$FN_SRC"
  cmake -S "$FN_SRC" -B "$FN_SRC/build" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="$FN_PREFIX" \
    -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
    -DBUILD_EXAMPLES=OFF -DBUILD_FAKENECT=OFF -DBUILD_C_SYNC=OFF \
    -DBUILD_CPP=OFF -DBUILD_PYTHON=OFF -DBUILD_OPENNI2_DRIVER=OFF \
    -DBUILD_REDIST_PACKAGE=ON
  cmake --build "$FN_SRC/build" -j"$(nproc)"
  cmake --install "$FN_SRC/build"
fi
FN_LIBDIR="$FN_PREFIX/lib"
[[ -d "$FN_PREFIX/lib64" ]] && FN_LIBDIR="$FN_PREFIX/lib64"

# ---------------------------------------------------------------- app en Rust
say "Compilando KinectScan 3D (release)"
# x86-64-v2 funciona en cualquier PC de 2010 en adelante.
export RUSTFLAGS="${RUSTFLAGS:-} -C target-cpu=x86-64-v2"
(cd "$ROOT" && cargo build --release -p kinectscan3d)
BIN="$ROOT/target/release/kinectscan3d"
[[ -x "$BIN" ]] || die "No se generó el binario"

# ---------------------------------------------------------------- AppDir
say "Armando AppDir"
rm -rf "$APPDIR"
mkdir -p "$APPDIR/usr/bin" "$APPDIR/usr/lib" "$APPDIR/usr/share/applications" \
         "$APPDIR/usr/share/icons/hicolor/scalable/apps" "$APPDIR/usr/share/kinectscan3d"
install -m755 "$BIN" "$APPDIR/usr/bin/kinectscan3d"
cp -a "$FN_LIBDIR"/libfreenect.so* "$APPDIR/usr/lib/"
install -m644 "$ROOT/packaging/kinectscan3d.desktop" "$APPDIR/usr/share/applications/"
install -m644 "$ROOT/packaging/kinectscan3d.desktop" "$APPDIR/"
install -m644 "$ROOT/packaging/kinectscan3d.svg" "$APPDIR/usr/share/icons/hicolor/scalable/apps/"
install -m644 "$ROOT/packaging/kinectscan3d.png" "$APPDIR/kinectscan3d.png"
install -m644 "$ROOT/packaging/51-kinect.rules" "$APPDIR/usr/share/kinectscan3d/"
cat > "$APPDIR/AppRun" <<'EOF'
#!/bin/sh
HERE="$(dirname "$(readlink -f "$0")")"
export APPDIR="${APPDIR:-$HERE}"
export LD_LIBRARY_PATH="$HERE/usr/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec "$HERE/usr/bin/kinectscan3d" "$@"
EOF
chmod +x "$APPDIR/AppRun"

# ---------------------------------------------------------------- appimagetool
TOOL="$BUILD/appimagetool-x86_64.AppImage"
if [[ ! -x "$TOOL" ]]; then
  say "Descargando appimagetool"
  curl -fL -o "$TOOL" \
    https://github.com/AppImage/appimagetool/releases/download/continuous/appimagetool-x86_64.AppImage
  chmod +x "$TOOL"
fi

# appimagetool rechaza carpetas que otros usuarios no puedan leer.
chmod -R a+rX "$APPDIR"

say "Empaquetando AppImage"
rm -f "$OUT"
ARCH=x86_64 APPIMAGE_EXTRACT_AND_RUN=1 "$TOOL" --no-appstream "$APPDIR" "$OUT"
chmod +x "$OUT"

# ---------------------------------------------------------------- udev
if ((INSTALL_UDEV)); then
  say "Instalando regla udev para el Kinect"
  sudo install -m644 "$ROOT/packaging/51-kinect.rules" /etc/udev/rules.d/51-kinect.rules
  sudo udevadm control --reload-rules
  sudo udevadm trigger
  echo "Listo. Desconecta y vuelve a conectar el Kinect."
fi

say "Listo: $OUT"
echo "Ejecuta:  $OUT"
if [[ ! -f /etc/udev/rules.d/51-kinect.rules ]]; then
  echo "Para usar el Kinect sin sudo, instala la regla USB una vez:"
  echo "  sudo install -m644 packaging/51-kinect.rules /etc/udev/rules.d/ && sudo udevadm control --reload-rules && sudo udevadm trigger"
fi
