cases=[(512,192,'energy512'),(1024,192,'outer'),(2048,16,'energy2048'),(2048,64,'energy2048'),(2048,192,'energy2048'),(2048,320,'energy2048')]
sets={}
for s in sides:
    for group,ns in [('high',[5,6,7]),('base',[3,4])]:
        sets[f'{group}-{s}']=[(f'd7fit-{n}-{s}',n,s,'d7fit',None,'fit','outer') for n in ns]
    for n in [5,6,7]:
        sets[f'ref{n}-{s}']=[(f'd7E{e}L{l}-{n}-{s}',n,s,f'd7E{e}L{l}',l,bank,bank) for e,l,bank in cases]
choices={}
for group, specs in sets.items():
    if not complete('edgefit'):continue
    key='d7-addedguard-'+group
    if not listing(key+'.lst',[spec[0] for spec in specs]):continue
    job(key,4,dict(reference=f'previous/far-3-{specs[0][2]}/result.json',witnesses=key+'.lst',tag=key),'degree7_guard_check.pbs')
    if not file(key+'.json'):continue
    scores=json.loads(Path(key+'.json').read_text())
    for name,n,s,tag,cut,ib,ob in specs:
        if scores[name]['failed']==0:
            choices[name]=name
        else:
            ct=tag.replace('d7','d7c',1);out=f'{ct}-{n}-{s}'
            opt=options(n,s,ct,ib,ob);opt.update(banks='signs tailfit cornerfit edgefit',tailbanks='tailfit cornerfit edgefit')
            if cut is not None:opt['cut']=cut
            job(out,16,opt,'extension_hull.pbs')
            if file(out+'/result.json'):choices[name]=out
epochfile=Path('d7-selection.json')
if choices:
    tmp=epochfile.with_suffix('.tmp')
    tmp.write_text(json.dumps(choices,indent=2));tmp.replace(epochfile)
def chosen_path(tag,n,s):
    return choices.get(f'{tag}-{n}-{s}')
for n,bank in [(3,'review8'),(4,'review9'),(5,'review8'),(6,'review9'),(7,'review7')]:
    picked=[chosen_path('d7fit',n,s) for s in sides]
    if not all(picked):continue
    if not all(complete(k) for k in (bank,'tailblind10','tailfar','cornerblind','edgeblind')):continue
    key=f'd7-approved{n}'
    if listing(key+'.lst',picked):job(key+'-spin',24,dict(tag=key,bank=bank,level=json.loads(Path(bank+'/batch-0.json').read_text())['level'],witnesses=key+'.lst',probes='d7-probes',extra='tailblind10 tailfar cornerblind edgeblind'),'extension_spin.pbs')
for n,bank in [(5,'review8'),(6,'review9'),(7,'review7')]:
    picked=[chosen_path(f'd7E{e}L{l}',n,s) for e,l,b in cases for s in sides]
    if not all(picked):continue
    key=f'd7-verified-ref{n}'
    if listing(key+'.lst',picked) and all(complete(k) for k in (bank,'tailblind10','tailfar','cornerblind','edgeblind')):
        job(key+'-high',8,dict(tag=key+'-high',witnesses=key+'.lst',banks=f'{bank} tailblind10 tailfar cornerblind edgeblind'),'extension_refit_signs.pbs')
for tag,subset in [('d7-corr-main',[z[0] for g,sp in sets.items() if not g.startswith('ref') for z in sp]),
                   ('d7-corr-ref',[z[0] for g,sp in sets.items() if g.startswith('ref') for z in sp])]:
    if not all(n in choices for n in subset):continue
    changed=[choices[n] for n in subset if choices[n]!=n]
    if not changed or not listing(tag+'.lst',changed):continue
    bs=[('hold',4,'32 96'),('holdouter',2,'32 96 192 224')]
    if tag=='d7-corr-main':
        bs.extend([('fit',2,'32 80'),('outer',2,'4 8 12 16 24 32 48 64 80 96 128 192'),('energy512',1,'4 8 12 16 24 32 48 64 96 128 192'),('energy2048',2,'4 8 12 16 24 32 48 64 96 128 192 224 320')])
    for bank,k,limits in bs:costs(tag,tag+'.lst',bank,k,limits)
