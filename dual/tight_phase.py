for bank,role,order,shards in [('tailfit','fit',128,2),('tailfar','far',160,1),('tailblind9','9',168,2),('tailblind8','8',160,2),('tailblind7','7',152,2),('tailblind10','10',176,2)]:
    for shard in range(shards):
        job(bank+'-'+str(shard),32,dict(bank=bank,role=role,order=order,shards=shards,shard=shard),'extension_tail_bank.pbs')
# Run while holding the same audience-wide resource-budget lock.
exec(Path('final_phase.py').read_text())
bounds=Path('tight-catalog')
bounds.mkdir(exist_ok=True)
for n in [7,8,9,10]:
 for side in ['lower','upper']:
    fn=bounds/f'{n}-{side}.lst'
    if not fn.exists():
        prior=bounds/f'{n-1}-{side}.lst'
        if n>7 and not prior.exists():continue
        required={7:['density'] if side=='lower' else ['matched'],8:['density'] if side=='lower' else ['matched','guarded'],9:['polished'],10:['dense']}[n]
        if not all(file(f'{f}-{n}-{side}/result.json') for f in required):continue
        base=(prior.read_text().splitlines() if n>7 else [])+Path(f'cat2/{n}-{side}.lst').read_text().splitlines()
        new=[f'{f}-{n}-{side}/result.json' for f in ['density','guarded','matched','polished','dense'] if file(f'{f}-{n}-{side}/result.json')]
        inputs=list(dict.fromkeys(base+new))
        for p in inputs:
            data=json.loads(Path(p).read_text()); assert data['N']<=n and data['solver']['status'] in ['Solved','AlmostSolved']
        fn.write_text(''.join(p+'\n' for p in inputs))
    opts=dict(tag='tight',degree=n,side=side,inner='fit',outer='outer',list=str(fn),reference=f'previous/last7-7-{side}/result.json',slope=.35,reserve=.00003,gap=.0000001)
    job(f'tight-{n}-{side}',16,opts,'extension_hull.pbs')
for n in [7,8,9,10]:
    tag=f'tight-degree{n}'
    if listing(tag+'.lst',[f'tight-{n}-{side}' for side in ['lower','upper']]):signs(tag,tag+'.lst',f'review{n}')
for ns,tag in [([7,8,9],'tight-789'),([10],'tight-10')]:
    lst=tag+'.lst'
    if not listing(lst,[f'tight-{n}-{s}' for n in ns for s in ['lower','upper']]):continue
    for bank,k,c in [('energy512',1,'4 8 12 16 24 32 48 64 96 128 192'),('outer',2,'4 8 12 16 24 32 48 64 80 96 128 192'),('energy2048',3,'4 8 12 16 24 32 48 64 96 128 192 224 320'),('hold',4,'32 96'),('holdouter',2,'32 96 192 224'),('fit',3,'32 80')]:costs(tag,lst,bank,k,c)
if all((bounds/f'9-{side}.lst').is_file() for side in ['lower','upper']):
    both=bounds/'all9.lst'
    if not both.exists():
        paths=list(dict.fromkeys(p for s in ['lower','upper'] for p in (bounds/f'9-{s}.lst').read_text().splitlines()))
        both.write_text(''.join(p+'\n' for p in paths))
    job('tight9-sign-projection',24,dict(witnesses=str(both),tag='candidate-final9'),'extension_sign_projection.pbs')
    for bank in ['outer','energy512','energy2048','fit']:
        if file(bank+'/packed/manifest.json'):
            job('tight9-project-'+bank,8,dict(bank=bank,witnesses=str(both),tag='portfolio-final9'),'extension_projection.pbs')
    for e,bank,l in []:
        if not file(bank+'/packed/portfolio-final9/manifest.json') or not file('signs/candidate-final9/manifest.json'):continue
        tag=f'R{e}L{l}'
        for side in ['lower','upper']:
            job(f'{tag}-9-{side}',16,dict(tag=tag,degree=9,side=side,inner=bank,outer=bank,cut=l,list=str(bounds/f'9-{side}.lst'),reference=f'previous/last7-7-{side}/result.json',gap='0.0000001',reserve=.00003,slope=.35),'extension_hull.pbs')
for n in [8,9,10]:
    warm=f'tight-{n-1}-lower/result.json'
    if file(warm):
        job(f'challenge-{n}-lower',16,dict(tag='challenge',degree=n,side='lower',inner='fit',outer='outer',signs='signs',warm=warm,steps=24,extent=.2,mode='full',coordinate_steps=24,curvature=1),'extension_search.pbs')
refits=[f'R{e}L{l}-9-{s}' for e,l in [(512,192),(1024,192),(2048,16),(2048,32),(2048,64),(2048,192),(2048,320)] for s in ['lower','upper']]
if listing('refit9-all.lst',refits):
    for bank,k,limits in [('hold',4,'32 96'),('holdouter',2,'32 96 224')]:
        costs('refit9-all','refit9-all.lst',bank,k,limits)
