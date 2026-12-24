from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from subprocess import run
import os
os.chdir(Path(__file__).resolve().parent)
src = Path(".")
sdk = src/"openfx"
obj = Path("build")
obj.mkdir(exist_ok=True)
names = "ACESPlugin ChannelBox Convolution FilmGrade FreqSep HueConverge Matrix Qualifier Replace ResolveMath ResolveMathxtra Scan SoftClip VideoGrade".split()
common = sorted(p for p in (sdk/"Support/Library").glob("*.cpp") if "HWND" not in p.name)
common.extend(src/"SupportExt"/f for f in ["ofxsLut.cpp","ofxsRectangleInteract.cpp"])
def compile_source(p):
    out = obj/(p.stem+".o")
    run(["clang++","-mmacosx-version-min=13.0","-arch","arm64","-std=c++14","-O2",*(["-fobjc-arc"] if p.suffix==".mm" else []),"-DNDEBUG","-fvisibility=hidden","-Wno-deprecated-declarations","-I",sdk/"include","-I",sdk/"Support/include","-I",src/"SupportExt","-c",p,"-o",out],check=True)
    return out
def build(folder):
    name = folder.removesuffix("Plugin")
    base = src/folder
    files = [base/(name+"PluginCPU.cpp")] if name.startswith("ResolveMath") else [base/(name+"PluginMETAL.cpp"),base/(name+"MetalKernel.mm")]
    if name == "ACES": files = files[:1]
    exe = name+".arm64.ofx"
    dest = Path("ARM64")/folder/(exe+".bundle")/"Contents"
    for d in ["MacOS","Resources"]:
        (dest/d).mkdir(parents=True,exist_ok=True)
    binary = dest/"MacOS"/exe
    run(["clang++","-mmacosx-version-min=13.0","-arch","arm64","-bundle",*map(compile_source,files),*support,"-exported_symbols_list",sdk/"Support/include/osxSymbols","-framework","Metal","-framework","OpenGL","-framework","AppKit","-o",binary],check=True)
    run(["cp",base/("BaldavengerOFX."+name+".png"),dest/"Resources"],check=True)
    run(["codesign","--force","-s","-",binary],check=True)
    run(["codesign","--verify","--strict",binary],check=True)
with ThreadPoolExecutor(6) as pool:
    support = list(pool.map(compile_source, common))
    list(pool.map(build,names))
