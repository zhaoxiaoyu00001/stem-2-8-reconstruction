from pathlib import Path
import hashlib,json,sys
D=Path(__file__).resolve().parent
def verify():
 m=json.loads((D/'model_manifest.json').read_text())
 for name,h in m['sha256'].items():
  if hashlib.sha256((D/name).read_bytes()).hexdigest()!=h:raise ValueError('Runtime checksum mismatch '+name)
 print('Checked',len(m['sha256']),'runtime assets')
if __name__=='__main__':verify()
