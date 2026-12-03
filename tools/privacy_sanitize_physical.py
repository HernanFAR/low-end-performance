#!/usr/bin/env python3
import hashlib,io,json,pathlib,re,zipfile
ROOT=pathlib.Path(__file__).resolve().parents[1]
INBOX=ROOT/'results/physical/al-low-end-01/incoming'
SOURCES={
'r001.zip':('r001-public.zip','752ce8864867eedeee25bd60004f6577c51117414826f9c8cadd86e1556f1be4'),
'20261202T235229Z-97c41024e8ab4be8abc5526a8108b8fb.zip':('20261202T235229Z-97c41024e8ab4be8abc5526a8108b8fb-public.zip','91335f7ab26e25ebd1579874be51d6d4a362fe5533c2373e6675e1c4fec5bed3'),
'20261202T235328Z-2308f18080404e2e8ef3ed03b2ce08b1.zip':('20261202T235328Z-2308f18080404e2e8ef3ed03b2ce08b1-public.zip','fb6d50e78b3ccce67c17d009676e6630b17f345ad8432ae177b91af65f55cbbe'),
'results-local.zip':('results-local-public.zip','34087889b94a02b9206241f87501c7183ca6f80a28b76302bdbd80efb970ce4e')}
def sha(x):return hashlib.sha256(x).hexdigest()
def edit(raw,events,level=0):
 with zipfile.ZipFile(io.BytesIO(raw)) as z:
  out=io.BytesIO()
  with zipfile.ZipFile(out,'w') as dst:
   for info in z.infolist():
    data=z.read(info)
    if info.filename.endswith('.zip'):
     if level>1:raise ValueError('unsupported ZIP nesting')
     data=edit(data,events,level+1)
    elif info.filename.endswith('cpu.stdout.txt'):
     text=data.decode('utf-8-sig')
     text,n=re.subn(r'(?i)[A-Z]:\\\\Users\\\\[^\\\"\s]+\\\\\.ollama','[LOCAL_MODEL_CACHE]',text)
     if n!=12:raise ValueError('unexpected path count')
     events.append({'entry':info.filename,'depth':level,'kind':'profile-path','count':n})
     data=text.encode('utf-8')
    elif info.filename=='vulkan.txt' and data:
     text=data.decode('utf8')
     text,n=re.subn(r'(?im)^(\s*(?:deviceUUID|driverUUID|deviceLUID)\s*=\s*).*$',lambda m:m.group(1)+'[REDACTED]',text)
     if n!=6:raise ValueError('unexpected UUID/LUID count')
     events.append({'entry':info.filename,'depth':level,'kind':'UUID-LUID','count':n})
     data=text.encode('utf-8')
    dst.writestr(info,data)
  return out.getvalue()
def verify(before,after):
 with zipfile.ZipFile(io.BytesIO(before)) as a,zipfile.ZipFile(io.BytesIO(after)) as b:
  if a.namelist()!=b.namelist():raise ValueError('member names differ')
  for name in a.namelist():
   x,y=a.read(name),b.read(name)
   if name.endswith('.zip'):verify(x,y)
   elif name!='vulkan.txt' and not name.endswith('cpu.stdout.txt') and x!=y:raise ValueError('measurement changed')
   if name.endswith(('.txt','.json','.jsonl','.log')):
    if re.search(rb'(?i)[a-z]:\\\\Users\\\\|[a-z]:\\Users\\',y):raise ValueError('personal path remains')
    if re.search(rb'(?im)^\s*(?:deviceUUID|driverUUID|deviceLUID)\s*=\s*(?!\[REDACTED\])\S',y):raise ValueError('device identifier remains')
def main():
 planned=[]
 for src,(dst,expected) in SOURCES.items():
  original=INBOX/src;data=original.read_bytes()
  if sha(data)!=expected:raise ValueError('source SHA mismatch: '+src)
  events=[];public=edit(data,events);verify(data,public)
  planned.append((original,INBOX/dst,public,{'original':src,'original_sha256':expected,'public':dst,'public_sha256':sha(public),'redactions':events}))
 for old,new,contents,_ in planned:
  if new.exists():raise ValueError('refusing to overwrite public derivative')
  new.write_bytes(contents)
 for old,_,_,_ in planned:old.unlink()
 (INBOX/'sanitization-manifest.json').write_text(json.dumps({'schema':'lep.physical-privacy.v1','records':[r for *_,r in planned]},indent=2)+'\n')
 (INBOX/'README.md').write_text('# Public redacted ZIPs\n\nThe four files ending in -public.zip are derived, not originals. SHA-256 of originals and derived files and redaction counts are in sanitization-manifest.json. Measurement samples and manifests were compared byte-for-byte. Original packages should be retained privately. Previously exposed Git objects may remain in external clones and caches.\n')
 (INBOX.parent/'README.md').write_text('# AL-LOW-END-01 physical evidence\n\n[Public redacted evidence and provenance](incoming/)\n\nFour original evidence ZIPs were replaced by redacted derivatives. Only Windows profile paths and Vulkan UUID/LUID were changed; numerical measurements and manifests were preserved. The original files are not in the latest public tree. Git history is being rewritten for privacy but outside copies may remain.\n\n[Privacy audit](privacy-audit-r001.md)\n')
 print('Verified four ZIP derivations and all preserved measurement data.')
if __name__=='__main__':main()
