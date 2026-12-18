"""E17: compare the S8 re-implementation with the authors' reference code, bit for bit.
Usage: python experiments/check_s8_reference.py /path/to/DNA_Chaos_Cipher
The archive (Zenodo, version 6) is not redistributed here. Its lscm.c is compiled with gcc -O3 into a temporary
folder; dnachaos.py is imported from a copy, so nothing is written into the archive."""
import os, sys, json, shutil, subprocess, tempfile, hashlib
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from hdat import ciphers as C
from hdat.data import load_images

arch = sys.argv[1]; tmp = tempfile.mkdtemp()
for f in ("dnachaos.py", "lscm.c"):
    shutil.copy(os.path.join(arch, f), tmp)
subprocess.run(["gcc", "-O3", "-shared", "-fPIC", "-o", os.path.join(tmp, "lscm.so"), os.path.join(tmp, "lscm.c"), "-lm"], check=True)
sys.path.insert(0, tmp); import dnachaos as D
key = hashlib.sha512(b"HDAT-key-0").digest(); out = []
for nm, P in load_images(128, True)[:4] + [("camera_grey_64", load_images(64, False)[1][1])]:
    ref, hdr = D.encrypt(P, key[:32], nonce=C.S8_NONCE); C.clear_cache(); mine = np.asarray(C.run(C.SCHEMES["S8"](), "full", P, key)[0])
    out.append({"image": nm, "accelerator": D._LIB is not None, "identical": bool(np.array_equal(ref, mine)),
                "reference_roundtrip": bool(np.array_equal(D.decrypt(ref, key[:32], hdr), P))})
json.dump(out, open(os.path.join(ROOT, "results", "E17_s8_reference.json"), "w"), indent=1); print(out)
