"""Draws the README figures. Diagrams are SVG text; the chart reads the memory test results."""
import json,os,sys,numpy as np
H=os.path.dirname(os.path.abspath(__file__));BG,CARD,INK,SOFT,LINE='#15171c','#20242c','#f1efe9','#a9adb6','#3a404c';BLUE,ORANGE,AQUA='#338ced','#e76624','#00a888';AMB,RED='#ffb21f','#ff4a3a'
F="font-family=\"-apple-system,'Segoe UI',Helvetica,Arial,sans-serif\""
esc=lambda s:s.replace('&','&amp;')
def T(x,y,s,z=16,c=INK,w=400,a='start'):return f'<text x="{x}" y="{y}" font-size="{z}" fill="{c}" font-weight="{w}" text-anchor="{a}">{esc(s)}</text>'
def B(x,y,w,h,f=CARD,s=LINE,r=10,d=''):return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{f}" stroke="{s}" stroke-width="1.5" {d}/>'
def save(n,w,h,b,title):open(f'{H}/{n}.svg','w').write(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" {F}><title>{esc(title)}</title><defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L10 5L0 10z" fill="{SOFT}"/></marker></defs><rect width="{w}" height="{h}" rx="16" fill="{BG}"/>{b}</svg>')
ar=lambda p:f'<path d="{p}" fill="none" stroke="{SOFT}" stroke-width="1.8" marker-end="url(#a)"/>'
ST={'w':('Works offline','#0aac23'),'s':('Simulated','#fbb315'),'p':('Planned','#9c9c9c')}
def dot(x,y,k):return (f'<circle cx="{x}" cy="{y}" r="6" fill="{ST[k][1]}"/>' if k=='w' else f'<path d="M{x-6} {y+5}L{x} {y-6}L{x+6} {y+5}z" fill="{ST[k][1]}"/>' if k=='s' else f'<circle cx="{x}" cy="{y}" r="5" fill="none" stroke="{ST[k][1]}" stroke-width="2"/>')
# 1 architecture
b=T(36,50,'System architecture',24,w=600)
for i,k in enumerate('wsp'):x=690+i*150;b+=dot(x,43,k)+T(x+14,49,ST[k][0],15,SOFT)
for x,s in((36,'Inputs'),(376,'Processing'),(896,'Driver display')):b+=T(x,94,s,15,SOFT,600)
ins=[('Front camera, tonight','w'),('Earlier pictures of the road','w'),('Vehicle position','w'),('Thermal camera','w'),('Radar','w'),('Eye tracker','s')]
for i,(s,k) in enumerate(ins):y=112+i*70;b+=B(36,y,250,54)+dot(58,y+27,k)+T(76,y+33,s,16)
pr=[('Clear night view','The dark road made visible for the driver',112,'w'),('Perception','Thermal, camera and radar find people and cars',212,'w'),('Hazard memory','Keeps people the camera has lost',312,'w'),('Attention model','Has the driver looked at this hazard?',440,'s')]
for s,d,y,k in pr:b+=B(376,y,400,76)+dot(398,y+28,k)+T(416,y+34,s,18,w=600)+T(416,y+58,d,14.5,SOFT)
b+=B(896,112,268,404,CARD)+T(918,150,'Rendering',18,w=600)
for i,(s,d) in enumerate((('Clear view','dimmed for night eyes'),('Risk colours','time to conflict'),('Ghost outline','from memory, not live'),('Gaze cue','only for what was missed'))):y=192+i*70;b+=T(918,y,s,16,w=600)+T(918,y+22,d,14.5,SOFT)
b+=T(918,488,'Glasses, windscreen or screen',14.5,SOFT)
b+=ar('M286 139H318V232H376')+ar('M286 209H352V142H376')+ar('M286 279H362V162H376')+ar('M286 349H330V250H376')+ar('M286 419H346V268H376')+ar('M286 489H376')
b+=ar('M576 288V312')+ar('M576 388V440')+T(588,420,'risk',14.5,SOFT)+ar('M776 150H896')+ar('M776 250H896')+ar('M776 350H896')+ar('M776 478H896')
save('architecture',1200,560,b,'System architecture: tonight\'s camera, thermal camera, radar, earlier pictures, position and gaze feed a clear night view, perception, hazard memory and an attention model, which drive the display')
# 2 storyboard
def scene(x,y,t1,t2,cyc,eye,cue=None,fov=True):
    w,h=264,190;s=f'<g transform="translate({x} {y})"><clipPath id="c{x}"><rect width="{w}" height="{h}" rx="10"/></clipPath><g clip-path="url(#c{x})"><rect width="{w}" height="{h}" fill="#2b3442"/><rect y="86" width="{w}" height="110" fill="#4a4b50"/><path d="M0 0V136L112 88V44z" fill="#6d6458"/><path d="M276 0V136L164 88V44z" fill="#655c51"/><path d="M0 136L112 88H118L26 190H0zM276 136L164 88H158L250 190H276z" fill="#5b5a58"/><path d="M138 100V108M138 122V136M138 154V178" stroke="#d8d5cb" stroke-width="4"/>'
    cx,cy,z,col,ghost=cyc if cyc else (0,0,0,'',0)
    if cyc:
        f='none' if ghost else '#1b1e24';da='stroke-dasharray="5 4"' if ghost else '';k=2.6/z
        s+=f'<g transform="translate({cx} {cy}) scale({z})" stroke="{col}" stroke-width="{k}" {da} fill="{f}" fill-opacity=".9"><circle cx="0" cy="-34" r="6"/><path d="M-8 -26Q0 -31 8 -26L7 -6H-7z"/><ellipse cx="0" cy="5" rx="4" ry="12"/></g>'
    s+='</g>'
    ex,ey=eye;s+=f'<circle cx="{ex}" cy="{ey}" r="9" fill="none" stroke="#fff" stroke-width="2.5"/>'
    if cue:
        c=cue;s+=f'<path d="M{ex-15} {ey-13}A20 20 0 0 0 {ex-15} {ey+13}" fill="none" stroke="{c}" stroke-width="6" stroke-linecap="round"/>'
        for i in(38,54,70):
            if ex-i>(cx+12 if cyc else 10):s+=f'<path d="M{ex-i+5} {ey-6}L{ex-i-1} {ey}L{ex-i+5} {ey+6}" fill="none" stroke="{c}" stroke-width="3" stroke-linecap="round"/>'
    return s+f'<rect width="{w}" height="{h}" rx="10" fill="none" stroke="{LINE}" stroke-width="1.5"/></g>'+T(x,y+h+30,t1,17,w=600)+T(x,y+h+53,t2[0],14.5,SOFT)+T(x,y+h+73,t2[1],14.5,SOFT)
b=T(36,50,'What the driver sees',24,w=600)+T(1164,49,'White ring: where the driver looks',15,SOFT,a='end')
b+=scene(36,76,'1. Missed',('Alert grows and guides','the eyes to the cyclist'),(82,118,1.0,AMB,0),(186,96),AMB)+scene(324,76,'2. Seen',('Alert goes quiet if the','danger has not grown'),(82,118,1.0,'#c9a25a',0),(82,96))+scene(612,76,'3. Lost by the camera',('He stays as a ghost and','the cue comes back'),(30,140,1.5,AMB,1),(150,96),AMB)+scene(900,76,'4. No conflict possible',('He can no longer reach the','car: the memory is deleted'),None,(138,94))
save('driver_view',1200,360,b,'Four steps: hazard missed and cue shown, hazard seen and cue quiet, hazard lost by the camera and kept as a ghost, memory deleted')
# 3 progress
b=T(36,50,'Progress',24,w=600);ms=[('Nov 2026','Concept and','first prototype','d'),('9 to 12 Dec','Perception: night,','thermal, animals','d'),('13 to 22 Dec','Simulation and','road-sight study','d'),('22 to 25 Dec','Night films, rain,','all sensors joined','d'),('Now','More tests','on new nights','n'),('Next','Real time and','driver study','p')]
b+=f'<path d="M100 118H{100+4*200}" stroke="{BLUE}" stroke-width="4"/><path d="M{100+4*200} 118H1100" stroke="{LINE}" stroke-width="4" stroke-dasharray="8 7"/>'
for i,(d,p,q,k) in enumerate(ms):
    x=100+i*200;b+=(f'<circle cx="{x}" cy="118" r="13" fill="{BLUE}"/><path d="M{x-6} 118L{x-1.5} 123L{x+6} 113" fill="none" stroke="#fff" stroke-width="2.6"/>' if k=='d' else f'<circle cx="{x}" cy="118" r="13" fill="{BG}" stroke="{BLUE if k=="n" else SOFT}" stroke-width="4"/>'+(f'<circle cx="{x}" cy="118" r="5" fill="{BLUE}"/>' if k=='n' else ''))
    b+=T(x,164,d,16,w=600,a='middle')+T(x,190,p,15,SOFT,a='middle')+T(x,211,q,15,SOFT,a='middle')
save('progress',1200,240,b,'Progress: concept, perception, simulation and road study, all done; night films, rain and all sensors joined are done; more tests on new night drives are in work; real time and a driver study come next')
# 3b camera shield
b=T(36,50,'Camera shield: the glass stays clear in rain and snow',24,w=600)+T(1164,49,'Design idea, not built yet',15,SOFT,a='end')
b+=T(36,92,'From the front',15,SOFT,600)+B(36,108,520,250,CARD,LINE,26)
for cx,n,f,m in((176,'Normal camera','#33475c','clear glass'),(416,'Thermal camera','#5b5148','germanium')):
    b+=f'<circle cx="{cx}" cy="222" r="78" fill="{f}" stroke="{SOFT}" stroke-width="2"/><circle cx="{cx}" cy="222" r="34" fill="#0d0f13" stroke="{LINE}" stroke-width="2"/><circle cx="{cx-11}" cy="211" r="8" fill="#fff" fill-opacity=".25"/>'
    b+=f'<circle cx="{cx}" cy="222" r="70" fill="none" stroke="{ORANGE}" stroke-width="2.5" stroke-dasharray="3 6"/>'+T(cx,328,n,16,w=600,a='middle')+T(cx,348,m,14.5,SOFT,a='middle')
    b+=f'<path d="M{cx-62} 262L{cx+44} 160" stroke="{INK}" stroke-width="7" stroke-linecap="round"/><circle cx="{cx-62}" cy="262" r="8" fill="{SOFT}"/><path d="M{cx+58} 176A76 76 0 0 1 {cx+72} 246" fill="none" stroke="{SOFT}" stroke-width="2" marker-end="url(#a)"/>'
b+=T(616,92,'What keeps it clear',15,SOFT,600)
for i,(c,h,d) in enumerate(((BLUE,'1. Water-repellent surface','Drops roll off, the air of the drive helps. It wears off with time.'),(INK,'2. Small wiper','Takes what still sticks: wet snow, dirt, insects.'),(ORANGE,'3. Heating wire','Melts snow and ice before the wiper starts.'),(AQUA,'4. Hard outer layer','Diamond-like carbon, so the wiper does not scratch the window.'))):
    y=108+i*64;b+=B(616,y,548,54)+f'<rect x="632" y="{y+15}" width="6" height="24" rx="3" fill="{c}"/>'+T(654,y+23,h,16,w=600)+T(654,y+43,d,14.5,SOFT)
b+=T(36,396,'The thermal camera needs its own window: normal glass blocks heat. The radar sits behind a plastic cover, without a wiper.',15.5,INK)
save('camera_shield',1200,424,b,'Camera shield, design idea: two windows, clear glass for the normal camera and germanium for the thermal camera, each with a water-repellent surface, a small wiper, a heating wire and a hard outer layer')
# 4 chart
if len(sys.argv)>1:
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    o,n=[json.load(open(f'{sys.argv[1]}/memtest_{k}_test.json')) for k in('old','new')];hz=['0.5','1.0','2.0','3.0'];g=lambda e,h,i:np.array([x['h'][h][i] for x in e if h in x['h']],float)
    def ci(e,h,i,f):
        s=np.array([x['seq'] for x in e if h in x['h']]);v=g(e,h,i);u=np.unique(s);r=np.random.default_rng(1);q=[f(v[np.concatenate([np.flatnonzero(s==z) for z in r.choice(u,len(u))])]) for _ in range(1000)];return np.percentile(q,[2.5,97.5])
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'text.color':INK,'axes.labelcolor':SOFT,'xtick.color':SOFT,'ytick.color':SOFT});fig,ax=plt.subplots(1,2,figsize=(12,4.9),facecolor=BG);X=[.5,1,2,3]
    S=[('First version',o,0,ORANGE,-.05),('Improved version',n,0,BLUE,.05),('Baseline: last seen place',n,1,AQUA,0)]
    for nm,e,i,c,dx in S:
        y=[np.median(g(e,h,i)) for h in hz];q=np.array([ci(e,h,i,np.median) for h in hz]);ax[0].errorbar(np.array(X)+dx,y,[np.maximum(0,np.array(y)-q[:,0]),np.maximum(0,q[:,1]-np.array(y))],color=c,lw=2,marker='o',ms=8,elinewidth=1.2,label=nm)
    for nm,e,i,c,dx in S[:2]:
        y=[100*g(e,h,2).mean() for h in hz];q=np.array([100*ci(e,h,2,np.mean) for h in hz]);ax[1].errorbar(np.array(X)+dx,y,[np.maximum(0,np.array(y)-q[:,0]),np.maximum(0,q[:,1]-np.array(y))],color=c,lw=2,marker='o',ms=8,elinewidth=1.2)
        ax[1].annotate(f'{y[2]:.0f}%',(2+dx,y[2]),xytext=(8,-20 if c==BLUE else 10),textcoords='offset points',color=INK,fontsize=13,fontweight='bold')
    for a,t,yl in((ax[0],'Position error (median, m)',(0,9.5)),(ax[1],'Person inside the marked area (%)',(0,105))):
        a.set_facecolor(BG);a.set_title(t,loc='left',color=INK,fontsize=14,pad=12);a.set_ylim(*yl);a.set_xlim(.2,3.35);a.set_xticks(X,['0.5','1','2','3']);a.set_xlabel('Seconds since the front camera lost the person');a.grid(axis='y',color=LINE,lw=.8);a.set_axisbelow(True);[s.set_visible(False) for s in a.spines.values()];a.tick_params(length=0)
    fig.legend(*ax[0].get_legend_handles_labels(),loc='lower left',bbox_to_anchor=(.045,-.005),ncol=3,frameon=False,labelcolor=INK,fontsize=12.5)
    fig.text(.985,.03,f'n = {len(g(n,"0.5",0))}, {len(g(n,"1.0",0))}, {len(g(n,"2.0",0))}, {len(g(n,"3.0",0))} people; bars: 95% intervals',ha='right',color=SOFT,fontsize=11);fig.tight_layout(rect=(0,.075,1,1));fig.savefig(f'{H}/memory_test.png',dpi=130,facecolor=BG)
