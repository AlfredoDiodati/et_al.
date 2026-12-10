#!/bin/bash

# Builds the reference HDF4 library from The HDF Group into _temp/hdf4, for the
# suites that compare the et_al. HDF4 reader against it. It is never linked into
# et_al. itself.
#
# Usage: bash scripts/install-hdf4-reference.sh [hdf4-source-directory]
#
# Without an argument the source of release hdf4.4.0 is cloned from GitHub
# into _temp/hdf4-src. Nothing is done when _temp/hdf4 already holds the
# libraries. When cmake is not on the PATH it is installed with pip into a
# virtual environment in _temp/venv. The library needs zlib and libjpeg
# (packages zlib and libjpeg-turbo on Arch, zlib1g-dev and libjpeg-dev on
# Debian).

set -e
cd "$(dirname "$0")/.."

PREFIX="$PWD/_temp/hdf4"
HDF4_TAG="hdf4.4.0"
HDF4_URL="https://github.com/HDFGroup/hdf4.git"

if [ -f "$PREFIX/lib/libmfhdf.a" ] && [ -f "$PREFIX/lib/libhdf.a" ]; then
    printf "reference HDF4 already installed in %s\n" "$PREFIX"
    exit 0
fi

mkdir -p _temp

if [ -n "$1" ]; then
    SOURCE="$(cd "$1" && pwd)"
else
    SOURCE="$PWD/_temp/hdf4-src"
    if [ ! -d "$SOURCE" ]; then
        git clone --depth 1 --branch "$HDF4_TAG" "$HDF4_URL" "$SOURCE"
    fi
fi

CMAKE=$(command -v cmake || true)
if [ -z "$CMAKE" ]; then
    if [ ! -x _temp/venv/bin/cmake ]; then
        python3 -m venv _temp/venv
        _temp/venv/bin/pip install --quiet cmake
    fi
    CMAKE="$PWD/_temp/venv/bin/cmake"
fi

BUILD="$PWD/_temp/hdf4-build"
rm -rf "$BUILD"
"$CMAKE" -S "$SOURCE" -B "$BUILD" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="$PREFIX" \
    -DBUILD_SHARED_LIBS=OFF \
    -DBUILD_STATIC_LIBS=ON \
    -DBUILD_TESTING=OFF \
    -DHDF4_BUILD_TOOLS=OFF \
    -DHDF4_BUILD_EXAMPLES=OFF \
    -DHDF4_BUILD_FORTRAN=OFF \
    -DHDF4_BUILD_JAVA=OFF \
    -DHDF4_ENABLE_SZIP_SUPPORT=OFF \
    -DHDF4_NO_PACKAGES=ON
"$CMAKE" --build "$BUILD" -j "$(nproc)"
"$CMAKE" --install "$BUILD"
printf "reference HDF4 installed in %s\n" "$PREFIX"
