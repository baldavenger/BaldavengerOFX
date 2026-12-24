from pathlib import Path
import ctypes as c
import subprocess, sys
root = Path(sys.argv[1] if len(sys.argv)>1 else 'ARM64')
class Plugin(c.Structure):
    _fields_=[('api',c.c_char_p),('version',c.c_int),('id',c.c_char_p),('major',c.c_uint),('minor',c.c_uint),('host',c.c_void_p),('entry',c.c_void_p)]
ids=set()
for file in sorted(root.glob('*/*.arm64.ofx.bundle/Contents/MacOS/*.ofx')):
    subprocess.run(['codesign','--verify','--strict',file],check=True)
    lib=c.CDLL(str(file.resolve()))
    assert lib.OfxGetNumberOfPlugins()==1
    lib.OfxGetPlugin.restype=c.POINTER(Plugin)
    p=lib.OfxGetPlugin(0).contents
    assert p.host and p.entry and p.api==b'OfxImageEffectPluginAPI' and p.version==1
    assert p.id.decode()=='BaldavengerOFX.'+file.name.split('.')[0]
    ids.add(p.id)
    print(p.id.decode(),p.major,p.minor)
assert len(ids)==14
