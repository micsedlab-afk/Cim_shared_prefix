"""Specialize the existing integer partition classifier at zero and half-code offsets."""
from pathlib import Path
import subprocess
s=Path('balance/scripts/envelope.cc').read_text()
assert s.count('u*(15./f)+0.5')==s.count('31*f/15+0.001')==1
for d,name in [(-.5,'low'),(0,'mid'),(.5,'high')]:
 # Rejection compares the smallest possible sum of two responses with
 # twice the shifted threshold. Keep the rounding margin in the source.
 v=s.replace('u*(15./f)+0.5',f'u*(15./f)+{.5+d}').replace('31*f/15+0.001',f'{31-2*d}*f/15+0.001')
 subprocess.run(['g++','-x','c++','-std=c++17','-O3','-ffp-contract=off','-shared','-fPIC','-o',f'joint/build/{name}.so','-'],input=v.encode(),check=True)
