#!/usr/bin/env bash
# Run from a fresh checkout. Only touch dedicated build trees in this repository.
set -euo pipefail
cd "$(dirname "$0")"
root="$PWD"
sa=third_party/cada0005
abc="$sa/SA/engine/abc"
jobs=${JOBS:-4}
if [[ -L "$sa" || -L "$abc" || -L "$sa/SA" ]]; then
    echo 'Refusing to patch an external symlink. Use a fresh checkout.' >&2
    exit 1
fi
checkout() {
    local url=$1 path=$2 rev=$3
    if [[ ! -e "$path" ]]; then
        git clone --no-checkout "$url" "$path"
        git -C "$path" checkout --detach "$rev"
    fi
    [[ $(git -C "$path" rev-parse HEAD) == "$rev" ]] || {
        echo "Expected $rev in $path" >&2
        exit 1
    }
}
checkout https://github.com/jerry34567/CAD_contest2024.git "$sa" 2bc5b5360f61c7d8db337b7bc93fe16286148233
checkout https://github.com/jerry34567/abc.git "$abc" b65378ac373bd598bdd72543c19b9ca8ce61a425
if ! git -C "$sa" apply --reverse --check "$root/patches/sa.patch" 2>/dev/null; then
    git -C "$sa" apply --whitespace=nowarn "$root/patches/sa.patch"
fi
cp patches/search_experiments.{cpp,h} "$sa/SA/src/main/"
make -C "$abc" -j"$jobs" ABC_USE_NO_READLINE=1 abc libabc.a
mkdir -p "$abc/our_src" "$sa/SA/"{lib,include,bin}
(
    cd "$abc/our_src"
    ln -sfn ../libabc.a libabcc.a
    for dir in ../src/*/; do ln -sfn "${dir%/}" "$(basename "$dir")"; done
)
header="$sa/SA/include/nlohmann/json.hpp"
if [[ ! -f "$header" ]]; then
    mkdir -p "$(dirname "$header")"
    curl -fsSL --retry 2 https://raw.githubusercontent.com/nlohmann/json/v3.11.3/single_include/nlohmann/json.hpp -o "$header.tmp"
    echo "9bea4c8066ef4a1c206b2be5a36302f8926f7fdc6087af5d20b417d0cf103ea6  $header.tmp" | sha256sum -c -
    mv "$header.tmp" "$header"
fi
echo "9bea4c8066ef4a1c206b2be5a36302f8926f7fdc6087af5d20b417d0cf103ea6  $header" | sha256sum -c -
make -C "$sa/SA" srcLib
python3 tools/multistart/build.py --adaptive
