# BaldavengerOFX for DaVinci Resolve · macOS Apple Silicon

**[Download 14 OpenFX plugins for macOS ARM64](https://github.com/wendersonrodrigues/BaldavengerOFX-macOS-Apple-Silicon/releases/latest)** · [Instalação em português](#instalação-em-português) · [Original project](https://github.com/baldavenger/BaldavengerOFX)

Community fork of Baldavenger’s color grading tools for DaVinci Resolve. The native ARM64 build targets Apple Silicon Macs (M1, M2, M3, M4 and M5 families). The test machine was an M3 Pro. Intel Macs are unsupported by this download.

## Installation

1. Quit DaVinci Resolve. Download the **macOS-Apple-Silicon-arm64** binary ZIP from Releases and unzip it. GitHub’s green Code button downloads source files.
2. In Finder press **Shift+Command+G** and enter `/Library/OFX/Plugins`. Create the folders if needed. Move older copies of the same effects outside the OFX folder for backup. They share the same plugin IDs.
3. Copy the desired **.ofx.bundle** packages from the extracted **Plugins** folder into that directory. Keep each bundle intact. Finder may request administrator access.
4. Start Resolve. On the **Color** page open **Effects** and search for **FilmGrade** or the **BaldavengerOFX** group. Drag an effect onto a node.

To uninstall, quit Resolve and remove only the bundles you added. The builds are ad hoc signed and have no Apple notarization. macOS may block downloaded plugins. If that happens, build from the tagged source below. Keep system protections enabled.

## Instalação em português

1. Feche o DaVinci Resolve. Em [Releases](https://github.com/wendersonrodrigues/BaldavengerOFX-macOS-Apple-Silicon/releases/latest), baixe o ZIP com **macOS-Apple-Silicon-arm64** no nome e descompacte.
2. No Finder, pressione **Shift+Command+G** e digite `/Library/OFX/Plugins`. Crie as pastas se necessário. Guarde as versões antigas desses efeitos fora da pasta OFX para evitar duplicatas.
3. Copie da pasta **Plugins** os pacotes **.ofx.bundle** que deseja usar. Mantenha cada pacote inteiro. O Finder pode pedir autorização de administrador.
4. Abra o Resolve, entre em **Cor → Efeitos** e procure **FilmGrade** ou **BaldavengerOFX**. Arraste para um nó.

Para desinstalar, feche o Resolve e retire apenas os pacotes adicionados. A assinatura é local, sem notarização da Apple. Se o macOS bloquear o download, compile a partir do código-fonte da versão. Mantenha as proteções do sistema ativadas.

## Included effects

| Processing | Plugins |
| --- | --- |
| Metal GPU | ChannelBox, Convolution, FilmGrade, Frequency Separation (FreqSep), HueConverge, Matrix, Qualifier, Replace, Scan, SoftClip, VideoGrade |
| CPU | ACES 1.3, ResolveMath, ResolveMathxtra |

## Compatibility and testing

The deployment target is macOS 13.0. Tests used macOS 27.3 on an Apple M3 Pro. Other chips and macOS versions remain unverified. The initial local port registered all 14 effects in DaVinci Resolve Studio 21.2.1. The public build changes the deployment target and ExprTk dependency. It passed standalone checks for 14 OFX interfaces, 74 Metal pipelines, RGB output on synthetic gradients for FilmGrade and VideoGrade, and expression tests for clamp and lerp. Full in-app renders of every effect remain unverified. Test on a copy before using in production.

## Build from source

Use native Apple Silicon Python 3.9+ and Xcode with the macOS SDK. From the extracted source directory run

```sh
python3 build.py
python3 verify.py
```

Copy the bundles inside `ARM64/<effect>/` as described above. The build does not install anything. Optional developer tests on the test SDK and hardware

```sh
bash metal.sh
bash render.sh
clang++ -std=c++14 expressions.cpp -o build/expressions && build/expressions
```

## Changes and licensing

Modified 2026-12-24 by [wendersonrodrigues](https://github.com/wendersonrodrigues) from [BaldavengerOFX 3360e98](https://github.com/baldavenger/BaldavengerOFX/tree/3360e980f29772a8644cb28538af81e95d01034f). Independent community fork. Original plugin names, icons and identifiers are retained.

The port adds an ARM64 build, local signing, Objective-C automatic reference counting, fixes for Matrix and VideoGrade, and shared MIT ExprTk with the original clamp argument order. ACES uses the original CPU renderer because the M3 Pro compiler failed on its inverse output transform. ACES may run more slowly.

Distributed under the [GNU GPL v3](https://github.com/wendersonrodrigues/BaldavengerOFX-macOS-Apple-Silicon/blob/master/LICENSE), without warranty. See LICENSE and NOTICE.txt for credits and third-party terms. Each release includes corresponding source with build scripts.
