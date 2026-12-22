import json,os,numpy as np,matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
H=os.path.dirname(os.path.abspath(__file__));o=json.load(open(H+'/results/memlive1/exam.json'))['final memory'];m=o['main: left the picture'];X=[.5,1,1.5,2,3];hz=['0.5','1.0','1.5','2.0','3.0']
BG,INK,SOFT,LINE='#15171c','#f1efe9','#a9adb6','#3a404c';plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'text.color':INK,'axes.labelcolor':SOFT,'xtick.color':SOFT,'ytick.color':SOFT})
f,ax=plt.subplots(1,2,figsize=(12,4.9),facecolor=BG,gridspec_kw=dict(width_ratios=[1.75,1]))
for k,n,c,dx,ls in(('last','Last seen place','#00a888',0,'-'),('straight','"Keeps walking straight on"','#e76624',.03,(0,(4,3))),('mem','Night Confidence memory','#338ced',-.03,'-')):
    v=np.array([m[h][k] for h in hz]);ax[0].errorbar(np.array(X)+dx,v[:,0],[v[:,0]-v[:,1],v[:,2]-v[:,0]],color=c,lw=2,ls=ls,marker='o',ms=8,elinewidth=1.2,label=n)
ax[0].annotate('0.22 m',(1,m['1.0']['mem'][0]),xytext=(-10,9),textcoords='offset points',ha='right',fontweight='bold');ax[0].annotate('1.07 m',(1,m['1.0']['last'][0]),xytext=(-12,12),textcoords='offset points',ha='right',fontweight='bold')
ax[0].set_title('How far off is the guess? (median, m)',loc='left',color=INK,fontsize=14,pad=12);ax[0].set_xlabel('Seconds since the front camera lost the person');ax[0].set_xticks(X,['0.5','1','1.5','2','3']);ax[0].set_ylim(0,None);ax[0].legend(frameon=False,labelcolor=INK,loc='upper left',fontsize=11.5)
D=[('By day',83,112),('In the dark',6,24)];v=[100*a/b for _,a,b in D];ax[1].bar([0,1],v,width=.5,color='#338ced')
for i,(n,a,b) in enumerate(D):ax[1].text(i,v[i]+2.5,f'{v[i]:.0f}%',ha='center',fontweight='bold',fontsize=14);ax[1].text(i,-17,f'{a} of {b} people',ha='center',color=SOFT,fontsize=11)
ax[1].set_xticks([0,1],[d[0] for d in D]);ax[1].set_ylim(0,105);ax[1].set_title('Remembered at all (%)',loc='left',color=INK,fontsize=14,pad=12)
for a in ax:a.set_facecolor(BG);a.grid(axis='y',color=LINE,lw=.8);a.set_axisbelow(True);a.tick_params(length=0);[s.set_visible(False) for s in a.spines.values()]
f.text(.985,.015,f"50 exam drives; {m['1.0']['n']} people after 1 s, only 3 of them in the dark; bars: 95% intervals",ha='right',color=SOFT,fontsize=10.5);f.tight_layout(rect=(0,.045,1,1));f.savefig(H+'/../../docs/figures/memory_exam.png',dpi=130,facecolor=BG)
