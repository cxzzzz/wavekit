import os
import shutil
import sys
from pathlib import Path

import numpy as np
from Cython.Build import cythonize
from setuptools import Extension, setup

for artifact in Path('src/wavekit').glob('**/*.so'):
    artifact.unlink()

docs_src = Path('docs/en')
docs_dst = Path('src/wavekit/docs')
if docs_dst.exists():
    shutil.rmtree(docs_dst)
for md in sorted(docs_src.rglob('*.md')):
    target = docs_dst / md.relative_to(docs_src)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(md, target)

if os.environ.get('PYODIDE'):
    compile_args = ['-fpic', '-O3']
    link_args = ['-O3']
    fsdb_libraries = []
elif sys.platform == 'linux':
    compile_args = ['-fpic', '-O3']
    link_args = ['-O3']
    fsdb_libraries = ['dl']
elif sys.platform == 'darwin':
    compile_args = ['-fpic', '-O3']
    link_args = ['-O3']
    fsdb_libraries = []
else:
    raise RuntimeError(f'Unsupported platform: {sys.platform}')

extensions = [
    Extension(
        'wavekit.readers.value_change',
        sources=['src/wavekit/readers/value_change.pyx'],
        include_dirs=[np.get_include()],
        extra_compile_args=compile_args,
        extra_link_args=link_args,
        language='c++',
    ),
    Extension(
        'wavekit.readers.fsdb.npi_fsdb_reader',
        sources=['src/wavekit/readers/fsdb/npi_fsdb_reader.pyx'],
        include_dirs=[np.get_include()],
        libraries=fsdb_libraries,
        extra_compile_args=compile_args,
        extra_link_args=link_args,
        language='c++',
    ),
]

setup(
    package_dir={'': 'src'},
    ext_modules=cythonize(
        extensions,
        include_path=['src'],
        compiler_directives={
            'language_level': 3,
            'embedsignature': True,
            'boundscheck': False,
            'wraparound': False,
            'cdivision': True,
            'nonecheck': False,
        },
    ),
    script_args=['build_ext', '--inplace'],
)
