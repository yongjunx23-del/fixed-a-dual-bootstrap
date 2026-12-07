for role,level,order in [('edgefit',11,176),('edgeblind',7,208)]:
    for shard in range(2):
        job(f'd7-{role}-{shard}',32,dict(bank=role,role=role,level=level,order=order,shard=shard,shards=2),'extension_tail_bank.pbs')
for order in (176,224):
    for shard in range(3):job(f'd7-probe-{order}-{shard}',4,dict(order=order,shard=shard),'degree7_probe_cache.pbs')
from extension_zero_mass import build as zero_rays
catalog=Path('degrees3to7');catalog.mkdir(exist_ok=True)
sides=('lower','upper')
def seed(n,s):
    return (f'tight-7-{s}' if n==7 else f'previous/far-{n}-{s}')+'/result.json'
def terminal(stem):
    if file(stem+'/result.json'):return True
    p=Path(stem+'.log')
    return p.is_file() and 'Traceback' in p.read_text() and 'RuntimeError:' in p.read_text()
for n in (5,6,7,3,4):
    for side in sides:
        mark=f'low-rays/{n}.lst' if side=='lower' else f'low-rays/{n}-upper.lst'
        if not file(mark):
            opposite='upper' if side=='lower' else 'lower'
            zero_rays(Path(seed(n,side)),Path(seed(n,opposite)),Path('low-rays'))
        stages=[('mend','.035','.012','energy512','1'),('widefix','.16','.03','quick','1.5')] if side=='lower' else [('mend','.02','.015','quick','1')]
        if n==3 and side=='upper':stages.append(('widefix','.10','.03','quick','1.5'))
        for tag,margin,budget,grid,yw in stages:
            if complete('tailfit'):
                job(f'{tag}-{n}-{side}',12,dict(tag=tag,degree=n,side=side,mode='local',margin=margin,yweight=yw,costgrid=grid,costbudget=budget,lower=seed(n,'lower'),upper=seed(n,'upper'),tailset='tailfit'),'extension_repair.pbs')
        if not complete('cornerfit'):continue
        # The densest threshold checks enter the production program for all five degrees.
        job(f'cornerfix-{n}-{side}',12,dict(tag='cornerfix',degree=n,side=side,mode='local',margin=.06,yweight=1.1,costgrid='energy512',costbudget=.015,lower=seed(n,'lower'),upper=seed(n,'upper'),tailset='tailfit cornerfit'),'extension_repair.pbs')
for n in range(3,8):
 for side in sides:
    fn=catalog/f'{n}-{side}.lst'
    if fn.is_file():continue
    if n>3 and not (catalog/f'{n-1}-{side}.lst').is_file():continue
    if not complete('cornerfit') or not file(f'guardedlocal-{n}-{side}/result.json') or not file(f'anchorfree-{n}-{side}/result.json'):continue
    names=(catalog/f'{n-1}-{side}.lst').read_text().splitlines() if n>3 else []
    new=[seed(n,side)]+[f'previous/{t}-{n}-{side}/result.json' for t in ('far','s512','margin','last7','wide')]+[f'{t}-{n}-{side}/result.json' for t in ('newgrid','pointfix','cfLocal','anchorfree','guardedlocal','mend','widefix','cornerfix','repairA','repairB','repairC','density')]
    new += [s for s in (Path('low-rays')/(f'{n}.lst' if side=='lower' else f'{n}-upper.lst')).read_text().splitlines() if any(k in s for k in ('joint2-','locdiff2-'))]
    for p in new:
        if not file(p):continue
        data=json.loads(Path(p).read_text())
        if not data.get('proposal') and data.get('solver',{}).get('status') not in ('Solved','AlmostSolved'):continue
        names.append(p)
    fn.write_text(''.join(p+'\n' for p in dict.fromkeys(names)))
def options(n,s,tag,i,o):
    return dict(degree=n,side=s,tag=tag,inner=i,outer=o,list=str(catalog/f'{n}-{s}.lst'),reference='previous/far-3-'+s+'/result.json',banks='signs tailfit cornerfit',tailbanks='tailfit cornerfit',tailmargin=.04,slope=.35,reserve=.00003,gap='0.0000001')
for n in range(3,8):
 for s in sides:
    if (catalog/f'{n}-{s}.lst').exists():
        if n >= 5:
            job(f'd7-legacy-{n}-{s}',8,dict(bank='legacy',witnesses=str(catalog/f'{n}-{s}.lst'),legacy_degree=n,side=s),'extension_projection.pbs')
        job(f'd7fit-{n}-{s}',16,options(n,s,'d7fit','fit','outer'),'extension_hull.pbs')
if all((catalog/f'7-{s}.lst').is_file() for s in sides):
 both=catalog/'all.lst'
 if not both.exists():
    both.write_text(''.join(n+'\n' for n in dict.fromkeys(k for s in sides for k in (catalog/f'7-{s}.lst').read_text().splitlines())))
 job('d7-signproj',24,dict(witnesses=str(both),tag='candidate-d7'),'extension_sign_projection.pbs')
 for bank in ['outer','energy512','energy2048','fit']:
    job('d7-project-'+bank,8,dict(bank=bank,witnesses=str(both),tag='portfolio-d7'),'extension_projection.pbs')
 for n in [5,6,7]:
  for e,l,bank in [(2048,192,'energy2048'),(512,192,'energy512'),(1024,192,'outer'),(2048,16,'energy2048'),(2048,64,'energy2048'),(2048,320,'energy2048')]:
   if not file(bank+'/packed/portfolio-d7/manifest.json') or not file('signs/candidate-d7/manifest.json'):continue
   tag=f'd7E{e}L{l}'
   for s in sides:
    opts=options(n,s,tag,bank,bank);opts['cut']=l
    job(f'{tag}-{n}-{s}',16,opts,'extension_hull.pbs')
# Each case uses the original and the new blind high-spin banks. The additional
# banks are independent of the two high-spin training banks in every solve.
for n,bank,hi in [(5,'review8','tailblind8'),(6,'review9','tailblind9'),(7,'review7','tailblind7'),(3,'review8','tailblind8'),(4,'review9','tailblind9')]:
 name=f'd7-degree{n}';lst=name+'.lst'
 if not file('d7_addedphase.py') and listing(lst,[f'd7fit-{n}-{s}' for s in sides]) and all(complete(b) for b in [bank,hi,'tailfar','cornerblind']):
    job(name+'-spin',24,dict(tag=name,witnesses=lst,bank=bank,probes='d7-probes',level=json.loads(Path(bank+'/batch-0.json').read_text())['level'],extra=hi+' tailfar cornerblind'),'extension_spin.pbs')
for ns,tag in [([5,6,7],'d7-final'),([3,4],'d7-base')]:
 lst=tag+'.lst'
 if listing(lst,[f'd7fit-{n}-{s}' for n in ns for s in sides]):
    for bank,shards,limits in [('hold',4,'32 96'),('holdouter',2,'32 96 192 224'),('fit',2,'32 80'),('outer',2,'4 8 12 16 24 32 48 64 80 96 128 192'),('energy512',1,'4 8 12 16 24 32 48 64 96 128 192'),('energy2048',2,'4 8 12 16 24 32 48 64 96 128 192 224 320')]:
        if ns==[3,4] and bank in ('energy512','energy2048'):continue
        costs(tag,lst,bank,shards,limits)
for n in [5,6,7]:
 tag=f'd7-ref{n}';lst=tag+'.lst'
 pairs=[(512,192),(1024,192),(2048,16),(2048,64),(2048,192),(2048,320)]
 if listing(lst,[f'd7E{e}L{l}-{n}-{s}' for e,l in pairs for s in sides]):
    for bank,k,limits in [('hold',3,'32 96'),('holdouter',2,'32 96 224')]:costs(tag,lst,bank,k,limits)
    bank={5:'review8',6:'review9',7:'review7'}[n];hi={5:'tailblind8',6:'tailblind9',7:'tailblind7'}[n]
    if not file('d7_addedphase.py') and all(complete(b) for b in [bank,hi,'tailfar','cornerblind']):job(tag+'-high',8,dict(tag=tag+'-high',witnesses=lst,banks=f'{bank} {hi} tailfar cornerblind'),'extension_refit_signs.pbs')
# Re-evaluate the previously reported witnesses on matched grids as a control.
if listing('old567.lst',[('previous/'+{5:'s512',6:'far',7:'last7'}[n]+f'-{n}-{s}') for n in (5,6,7) for s in sides]):
    for bank,k in [('energy512',1),('outer',1),('energy2048',2)]:
        limits='4 8 12 16 24 32 48 64 96 128 192' + (' 224 320' if bank=='energy2048' else '')
        costs('d7-prior','old567.lst',bank,k,limits)

if file('d7_addedphase.py'):exec(Path('d7_addedphase.py').read_text())
