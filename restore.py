"""Only extract checksum-pinned runtime assets from the historical release."""
import zipfile,json,sys,hashlib
from pathlib import Path
p=Path(sys.argv[1]);root=Path(__file__).resolve().parent
with p.open('rb') as f:
 if hashlib.file_digest(f,'sha256').hexdigest()!='2cf479f2ed4054920143f33c45d59dd667ec4563c756db2586c7d40579ea1040':raise ValueError('Wrong archive')
with zipfile.ZipFile(p) as z:
 for file,h in json.loads((root/'assets.json').read_text()).items():
  dst=root/file
  data=z.read(str(Path(file).relative_to('runtime')))
  if hashlib.sha256(data).hexdigest()!=h:raise ValueError(file)
  if dst.exists() and dst.read_bytes()!=data:raise FileExistsError(file)
  dst.parent.mkdir(parents=True,exist_ok=True)
  if not dst.exists():dst.write_bytes(data)
print('Model assets verified')
