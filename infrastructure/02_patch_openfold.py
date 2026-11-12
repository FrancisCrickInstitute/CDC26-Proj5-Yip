#!/usr/bin/env python
# Make the vendored OpenFold's compiled CUDA kernel import lazy.
#
# Problem: openfold/utils/kernel/attention_core.py and openfold/model/structure_module.py
# both do a MODULE-LEVEL importlib.import_module("attn_core_inplace_cuda"). That extension
# is a compiled C++/CUDA op built by OpenFold's setup.py and is absent from this
# source-only vendored copy. Because openfold/model/primitives.py imports attention_core
# at module level, importing the model package fails before anything runs.
#
# The kernel is only CALLED behind in-place / memory-efficient attention flags that the
# shipped AtomFlow config does not enable (use_deepspeed_evo_attention: False). So we
# degrade the import to a soft failure and let the pure-PyTorch paths run.
#
# Idempotent; keeps a .orig backup of each file.
import os, shutil, sys

NEEDLE = 'attn_core_inplace_cuda = importlib.import_module("attn_core_inplace_cuda")'
REPLACEMENT = (
    'try:\n'
    '    attn_core_inplace_cuda = importlib.import_module("attn_core_inplace_cuda")\n'
    'except ImportError:  # PATCHED: compiled kernel absent in this vendored copy.\n'
    '    attn_core_inplace_cuda = None  # only used behind inplace/LMA flags, which are off.'
)
TARGETS = [
    'atomflow/openfold/utils/kernel/attention_core.py',
    'atomflow/openfold/model/structure_module.py',
]

def main(af_root):
    changed = []
    for rel in TARGETS:
        path = os.path.join(af_root, rel)
        src = open(path).read()
        if 'PATCHED: compiled kernel absent' in src:
            print('already patched: ' + rel)
            continue
        if NEEDLE not in src:
            print('NEEDLE NOT FOUND in ' + rel + ' -- refusing to guess', file=sys.stderr)
            return 2
        if not os.path.exists(path + '.orig'):
            shutil.copy2(path, path + '.orig')
        open(path, 'w').write(src.replace(NEEDLE, REPLACEMENT))
        changed.append(rel)
        print('patched: ' + rel)
    for root, dirs, files in os.walk(os.path.join(af_root, 'atomflow')):
        if os.path.basename(root) == '__pycache__':
            shutil.rmtree(root, ignore_errors=True)
    print('done; ' + str(len(changed)) + ' file(s) changed')
    return 0

if __name__ == '__main__':
    sys.exit(main(sys.argv[1]))
