for bank,order in [('cornerfit',116),('cornerblind',156)]:
    for shard in (0,1):
        job(bank+'-'+str(shard),32,dict(bank=bank,role=bank,order=order,shards=2,shard=shard),'extension_tail_bank.pbs')
# Freeze a nested set of effective functional directions at each degree.
catalog=Path('stable-catalog');catalog.mkdir(exist_ok=True)
for n in [7,8,9,10]:
    lo=f'tight-{n}-lower/result.json';up=f'tight-{n}-upper/result.json'
    if not(file(lo) and file(up)):continue
    if not file(f'corrections/{n}.lst'):
        subprocess.run([sys.executable,'extension_zero_mass.py',lo,up,'corrections'],check=True)
    if not complete('tailfit'):continue
    designs=[('repairA','.06','1.25','energy512','.003'),('repairB','.18','2','quick','.008'),('repairC','.02','0','quick','.001')]
    for tag,margin,y,grid,budget in designs:
        job(f'{tag}-{n}-lower',12,dict(tag=tag,degree=n,mode='local',margin=margin,yweight=y,costgrid=grid,costbudget=budget),'extension_repair.pbs')
    if not complete('cornerfit'):continue
    for name,margin,y,g,b in [('repairD','.09','1.4','energy512','.003'),('repairE','.25','1.0','quick','.006')]:
        job(f'{name}-{n}-lower',12,dict(tag=name,degree=n,mode='local',margin=margin,yweight=y,costgrid=g,costbudget=b,tailset='tailfit cornerfit'),'extension_repair.pbs')
    designs += [('repairD',0,0,0,0),('repairE',0,0,0,0)]
    for side in ['upper','lower']:
        fn=catalog/f'{n}-{side}.lst'
        if not fn.exists():
            prior=catalog/f'{n-1}-{side}.lst'
            if n>7 and not prior.is_file():continue
            paths=(prior.read_text().splitlines() if n>7 else [])+Path(f'tight-catalog/{n}-{side}.lst').read_text().splitlines()
            paths.append(f'tight-{n}-{side}/result.json')
            if side=='lower':
                for tag, *_ in designs:
                    p=f'{tag}-{n}-lower/result.json';fl=Path(f'{tag}-{n}-lower.log')
                    if not file(p) and not (fl.is_file() and ('RuntimeError' in fl.read_text() or 'Traceback' in fl.read_text())):break
                else:
                    for typ in ('pointfix','light','newgrid','pointall','challenge','repairA','repairB','repairC','repairD','repairE'):
                        p=f'{typ}-{n}-lower/result.json'
                        if file(p):paths.append(p)
                    paths += [p for p in Path(f'corrections/{n}.lst').read_text().splitlines() if any(i in p for i in ('joint2-','locup2-','locdiff2-','external2-'))]
                    fn.write_text(''.join(p+'\n' for p in dict.fromkeys(paths)))
            else:fn.write_text(''.join(p+'\n' for p in dict.fromkeys(paths)))
        if fn.is_file():
            job(f'stable-{n}-{side}',16,dict(tag='stable',degree=n,side=side,inner='fit',outer='outer',banks='signs tailfit cornerfit',tailbanks='tailfit cornerfit',tailmargin=.04,list=str(fn),reference=f'previous/last7-7-{side}/result.json',slope=.35,reserve=.00003,gap='0.0000001'),'extension_hull.pbs')
for n in [7,8,9,10]:
    name=f'stable-degree{n}';bank=f'review{n}';extra=f'tailblind{n}'
    if listing(name+'.lst',[f'stable-{n}-{s}' for s in ['lower','upper']]) and all(complete(b) for b in (bank,extra,'tailfar','cornerblind')):
        job(name+'-spin',24,dict(tag=name,bank=bank,extra=extra+' tailfar cornerblind',witnesses=name+'.lst',level=json.loads(Path(bank+'/batch-0.json').read_text())['level']),'extension_spin.pbs')
for ns,tag in [([7,8,9],'stable-789'),([10],'stable-10')]:
    lst=tag+'.lst'
    if not listing(lst,[f'stable-{n}-{s}' for n in ns for s in ['lower','upper']]):continue
    for bank,k,c in [('energy512',1,'4 8 12 16 24 32 48 64 96 128 192'),('outer',2,'4 8 12 16 24 32 48 64 80 96 128 192'),('energy2048',3,'4 8 12 16 24 32 48 64 96 128 192 224 320'),('hold',4,'32 96'),('holdouter',2,'32 96 192 224'),('fit',3,'32 80')]:costs(tag,lst,bank,k,c)
for n in [9]:
    both=catalog/f'all{n}.lst'
    if not all((catalog/f'{n}-{s}.lst').exists() for s in ['lower','upper']):continue
    if not both.exists():
        paths=list(dict.fromkeys(p for s in ['lower','upper'] for p in (catalog/f'{n}-{s}.lst').read_text().splitlines()))
        both.write_text(''.join(p+'\n' for p in paths))
    job('stable9-sign-projection',24,dict(witnesses=str(both),tag='candidate-stable9'),'extension_sign_projection.pbs')
    for bank in ['outer','energy512','energy2048','fit']:
        if file(bank+'/packed/manifest.json'):
            job('stable9-project-'+bank,8,dict(bank=bank,witnesses=str(both),tag='portfolio-stable9'),'extension_projection.pbs')
    for e,bank,l in [(512,'energy512',192),(1024,'outer',192),(2048,'energy2048',192),(2048,'energy2048',16),(2048,'energy2048',32),(2048,'energy2048',64),(2048,'energy2048',320)]:
        if not file(bank+'/packed/portfolio-stable9/manifest.json') or not file('signs/candidate-stable9/manifest.json'):continue
        tag=f'S{e}L{l}'
        for side in ['lower','upper']:
            job(f'{tag}-{n}-{side}',16,dict(tag=tag,degree=n,side=side,inner=bank,outer=bank,cut=l,list=str(catalog/f'{n}-{side}.lst'),reference=f'previous/last7-7-{side}/result.json',gap='0.0000001',reserve=.00003,slope=.35,banks='signs tailfit cornerfit',tailbanks='tailfit cornerfit',tailmargin=.04),'extension_hull.pbs')
refs=[f'S{e}L{l}-9-{s}' for e,l in [(512,192),(1024,192),(2048,16),(2048,32),(2048,64),(2048,192),(2048,320)] for s in ['lower','upper']]
if listing('stable-refit9.lst',refs):
    for bank,k,limits in [('hold',4,'32 96'),('holdouter',2,'32 96 224')]:costs('stable-refit9','stable-refit9.lst',bank,k,limits)
if file('stable-refit9.lst') and all(complete(b) for b in ['review9','tailblind9','tailfar','cornerblind']):
    job('stable-refit9-high',8,dict(tag='stable-refit9-high',witnesses='stable-refit9.lst',banks='review9 tailblind9 tailfar cornerblind'),'extension_refit_signs.pbs')
