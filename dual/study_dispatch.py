import datetime, json, sys, subprocess
from pathlib import Path

import fcntl
lock=open('discretization-dispatch.lock','a')
fcntl.flock(lock.fileno(),fcntl.LOCK_EX)
journal=Path('discretization-jobs.json')
log=json.loads(journal.read_text()) if journal.exists() else {}
queue=subprocess.check_output(['qstat','-u','yongjunxu'],text=True)
load=sum(int(f[6]) for s in queue.splitlines() if ('fa-ext-' in s or 'fa-num-matrix' in s) and len(f:=s.split())>=10 and f[9]!='C')
free=1000-load
def job(key,cpu,spec,script):
    global free
    if key in log or free<cpu:return False
    jid=subprocess.check_output(['qsub','-v',','.join(k+'='+str(v) for k,v in spec.items()),script],text=True).strip()
    log[key]=jid
    journal.write_text(json.dumps(log,indent=2))
    print(key,jid,flush=True)
    free-=cpu
    return True
def file(x): return Path(x).is_file()
def complete(bank): 
    return file(bank+'/batch-0.json') and len(list(Path(bank).glob('batch-*.json')))==json.loads(Path(bank+'/batch-0.json').read_text())['shards']
def hull(tag,n,side,inner,outer,cut=None):
    vals=dict(tag=tag,degree=n,side=side,inner=inner,outer=outer,list=f'cat2/{n}-{side}.lst',slope=.35,reserve=.00003)
    if cut is not None:vals['cut']=cut
    job(f'{tag}-{n}-{side}',16,vals,'extension_hull.pbs')
def costs(tag,lst,bank,shards,limits):
    if not complete(bank):return
    for i in range(shards):
        job(f'{tag}-{bank}-{i}',32,dict(tag=tag,witnesses=lst,bank=bank,shards=shards,shard=i,limits=limits),'extension_axis.pbs')
def signs(tag,lst,bank):
    if complete(bank):
        job(tag+'-spin',24,dict(tag=tag,witnesses=lst,bank=bank,level=json.loads(Path(bank+'/batch-0.json').read_text())['level']),'extension_spin.pbs')
def listing(path,names):
    files=[s+'/result.json' for s in names]
    if not all(map(file,files)):return False
    if file(path): assert Path(path).read_text().splitlines()==files
    else:Path(path).write_text(''.join(f+'\n' for f in files))
    return True
if file('degree7-only'):
    if file('through7.py'):exec(Path('through7.py').read_text())
    sys.exit(0)
if all(file(f'tight-{n}-{side}/result.json') for n in (7,8,9,10) for side in ['lower','upper']) and all('tailblind'+str(n)+'-1' in log for n in (7,8,9,10)):
    exec(Path('final_phase.py').read_text())
    print('running and queued cores',1000-free,flush=True)
    sys.exit(0)
exec(Path('tight_phase.py').read_text())
for i in (0,1):
    job('new-review7-'+str(i),48,dict(level=7,kind='spin',bank='review7',shards=2,shard=i,shift='.283',order=164,spin=1024),'extension_bank.pbs')
for side in ['lower','upper']:hull('best',10,side,'fit','outer')
group=sys.argv[1] if len(sys.argv)>1 else 'best'
ns=list(map(int,sys.argv[2:])) if len(sys.argv)>2 else [7,8,9,10]
for n in ns:
    name=f'{group}-degree{n}'
    if listing(name+'.lst',[f'{group}-{n}-{side}' for side in ['lower','upper']]):
        signs(name,name+'.lst',f'review{n}')
across=group+'-all'+str(ns[-1])
lst=across+'.lst'
if listing(lst,[f'{group}-{n}-{side}' for n in ns for side in ['lower','upper']]):
    for bank,shards,limits in [('energy512',1,'4 8 12 16 24 32 48 64 96 128 192'),('outer',2,'4 8 12 16 24 32 48 64 80 96 128 192'),('energy2048',3,'4 8 12 16 24 32 48 64 96 128 192 224 320'),('hold',4,'32 96'),('holdouter',2,'32 96 192 224'),('fit',3,'32 80')]:
        # Main three-axis replay is performed for the final fixed-margin cohort.
        # Earlier hulls supply a separate independent disk-integral challenger.
        if bank in ('hold','holdouter') or (across=='best-all10' and bank in ('fit','outer','energy512','energy2048')):
            costs(across,lst,bank,shards,limits)
if not Path('tight-catalog/all9.lst').exists() and file('energy2048/packed/portfolio2/manifest.json'):
    for L in [192,16,32,64,320]:
        for side in ['lower','upper']:
            hull(f'E2048L{L}',9,side,'energy2048','energy2048',L)
print('queued+running cores at intake', load,'after dispatch',1000-free)
