"""Restore PNGs from the HF parquet (verified against the starter manifest) and parse answers into reference structures.
Writes data/images/<sample_id>.png and data/structures.jsonl. Internal split structures are written to a separate sealed file."""
import sys,csv,json,hashlib,re
from pathlib import Path
import numpy as np, pyarrow.parquet as pq
ROOT=Path(__file__).resolve().parents[1]
man=list(csv.DictReader(open(ROOT/'starter/02_Data_and_Splits/data_manifest.csv')))
t=pq.read_table(ROOT/'data/hf/train-00000-of-00001.parquet').to_pylist()
assert len(t)==len(man)==3155
img=ROOT/'data/images';img.mkdir(parents=True,exist_ok=True)
def parse(ans):
 lines=[l.strip() for l in ans.strip().split('\n') if l.strip()]
 abc=list(map(float,lines[0].split()));ang=list(map(float,lines[1].split()))
 sites=[]
 for l in lines[2:]:
  l=re.sub(r'\. The miller index.*','',l)
  p=l.split()
  if len(p)>=4:sites.append((p[0],*map(float,p[1:4])))
 m=re.search(r'miller index is \((\d+) (\d+) (\d+)\)',ans)
 return dict(abc=abc,angles=ang,elements=[s[0] for s in sites],frac=[s[1:] for s in sites],miller=[int(x) for x in m.groups()] if m else None)
out={'open':open(ROOT/'data/structures.jsonl','w'),'internal':open(ROOT/'data/structures_internal_SEALED.jsonl','w')}
for r,row in zip(man,t):
 b=row['image']['bytes'];assert hashlib.sha256(b).hexdigest()==r['sha256'],r['sample_id']
 p=img/f"{r['sample_id']}.png"
 if not p.exists():p.write_bytes(b)
 s=parse(row['answer']);s.update(sample_id=int(r['sample_id']),split=r['split'],formula=r['formula'],hf_id=row['id'])
 out['internal' if r['split']=='internal' else 'open'].write(json.dumps(s)+'\n')
print('verified',len(man))
