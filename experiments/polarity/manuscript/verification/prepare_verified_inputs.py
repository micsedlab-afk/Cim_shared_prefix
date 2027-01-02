"""Recreate the pinned study inputs in a CLEAN copy of experiments/polarity.

The repository manifests are the acceptance criterion. No existing file
is overwritten. The four documented Gutenberg editions differ only in the
wrapper. No text is bundled. Run with --books-only to skip weight downloads.
"""
from pathlib import Path
import tempfile,hashlib,subprocess,re,os,argparse

MANIFESTS={
 'inputs.sha256':'e5578d48fb5f15ba52db1e62274e4f0503c102daca8a1c9225e4232172304459',
 'books.sha256':'532cfe368b7bf69960d9d5c8d3d09d034389d1eb6c12746aca0bdcae37fe5fb6',
 'joint/observed.sha256':'777e3ec1b4140fb76a43ba6a54e4e8428a53d79d6bbee19924ed61f67e0698ea',
 'balance/small.sha256':'05327d81365b7c2294e68b32bdf6de872d4aefdfe4e62fe2cf95f90db479da79'}
UPDATES={
 '1228':'e315c3db0386921187d7dd1ec827950b34a5d8c0374ed26a2661e75bb8e7c8e6',
 '1661':'8417d4bcf8c291e91523e0c54b1e968a997070e3259673a86e7563b2faff8070',
 '2701':'bc24e178a67f29307b68370d6a6f1bae64b3fa2ecdbcdc380c8488aece12ade2',
 '2852':'baf3b5d716e54a51cc86ef6289d0dd99f04195c3f062ecdc40cb93b70ade23c6'}
MODELS={
 'inputs.sha256':('data','Qwen/Qwen2.5-0.5B','060db6499f32faf8b98477b0a26969ef7d8b9987'),
 'balance/small.sha256':('balance/build/smodel','HuggingFaceTB/SmolLM2-135M','93efa2f097d58c2a74874c7e644dbc9b0cee75a2')}
def digest(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for data in iter(lambda:f.read(1<<20),b''):h.update(data)
 return h.hexdigest()
def validate(path,expected):
 got=digest(path)
 if got!=expected:raise ValueError(f'Checksum failed for {path} (got {got}, expected {expected})')
def restore_wrapper(raw):
 hdr,body=raw.split(b'*** START OF',1)
 book,ftr=body.split(b'*** END OF',1)
 hdr=re.sub(rb'Isbn \(html\): [^\r]+\r\n\r\n',b'',hdr,count=1)
 ftr=ftr.replace(b'If you enjoyed this eBook, please consider making a donation to Project Gutenberg.\r\nFor details, please visit www.gutenberg.org/donate/', 'Updated editions will replace the previous one—the old editions will\r\nbe renamed.'.encode())
 ftr=ftr.replace(b'visit www.gutenberg.org/donate/.',b'visit www.gutenberg.org/donate.')
 ftr=ftr.replace(b'Project Gutenberg eBooks have often been created from several printed',b'Project Gutenberg eBooks are often created from several printed')
 return hdr+b'*** START OF'+book+b'*** END OF'+ftr
def ensure(path,expected,url,local,book):
 if not path.resolve().is_relative_to(Path.cwd().resolve()):raise ValueError('Use a clean checkout without external symlinks')
 if path.exists():
  validate(path,expected); print('Existing file verified',path);return
 path.parent.mkdir(parents=True,exist_ok=True)
 with tempfile.TemporaryDirectory(dir=path.parent) as temp:
  p=Path(temp)/path.name
  if local is not None:p.write_bytes((local/path.name).read_bytes())
  else:subprocess.run(['curl','-fsSL','--retry','3','--proto','=https',url,'-o',str(p)],check=True)
  sha=digest(p)
  if book and sha==UPDATES.get(book):
   p.write_bytes(restore_wrapper(p.read_bytes()))
   print('Restored the original Gutenberg header and footer for',book)
  validate(p,expected)
  os.link(p,path)
  print('Verified',path)
def run():
 ap=argparse.ArgumentParser(description=__doc__)
 ap.add_argument('--books-only',action='store_true')
 ap.add_argument('--local-books',type=Path,help='Directory containing the 12 source files by numeric ID, with .txt extension')
 opts=ap.parse_args()
 for loc,sha in MANIFESTS.items():validate(Path(loc),sha)
 queue=[]
 for loc in MANIFESTS:
  for line in Path(loc).read_text().splitlines():
   sha,filename=line.split()
   p=Path(filename)
   if p.suffix=='.txt':
    if loc=='inputs.sha256':p=Path('data')/p
    b=p.stem
    ensure(p,sha,f'https://www.gutenberg.org/cache/epub/{b}/pg{b}.txt',opts.local_books,b)
   elif not opts.books_only:
    folder,repo,rev=MODELS[loc]
    queue.append((Path(folder)/p,sha,f'https://huggingface.co/{repo}/resolve/{rev}/{filename}',None,None))
 for args in queue:ensure(*args)
 print('All requested inputs match the published manifests.')
if __name__=='__main__':run()
