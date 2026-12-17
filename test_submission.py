import tempfile,zipfile,io,csv,copy,json
from pathlib import Path
from predict import package,HERE,check
from submission_format_validator import validate
original=json.loads((HERE/'validation/BH3_predictions.json').read_text())[0]
ids=['control_'+str(i) for i in range(352)]
with tempfile.TemporaryDirectory() as path:
 p=Path(path)/'SYNTHETIC.csv.zip'
 rows={i:dict(lattice=[[3.,0,0],[0,3.,0],[0,0,16.]],elements=['C'],frac=[[0.,0.,.5]]) for i in ids}
 package(rows,ids,p)
 assert validate(p,ids)==352
 print('352 artificial rows, POSCAR round trip OK')
 for key,order in [('duplicate',ids+[ids[0]]),('missing',ids[:-1])]:
  try:package(rows,order,p)
  except ValueError:print(key,'rejected')
  else:raise AssertionError(key)
 for field,v in [('frac',[[float('nan'),0,.1]]),('frac',[[.2,2,.3]]),('lattice',[[0,0,0]]*3),('elements',['C','H'])]:
  try:check(dict(rows[ids[0]],**{field:v}))
  except ValueError:print(field,'rejected')
  else:raise AssertionError(field)
