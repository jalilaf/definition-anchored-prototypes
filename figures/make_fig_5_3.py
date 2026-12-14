import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, pandas as pd
from scipy.stats import spearmanr
plt.rcParams.update({'font.family':'Inter','font.size':12})
INK='#1F2937'; MUTED='#6B7280'; GRID='#E5E7EB'; BLUE='#2F6FDB'; ORANGE='#E0663A'; GREEN='#1E9E74'
d={'Experiences':(0.786,0.676,0.725,'Case study'),'Concerns':(0.730,0.581,0.721,'Case study'),
'ANES terror':(0.807,0.705,0.815,'ANES 2008'),'ANES party':(0.777,0.706,0.760,'ANES 2008'),
'ANES candidate':(0.740,0.680,0.778,'ANES 2008'),'ANES primary':(0.763,0.712,0.775,'ANES 2008'),
'Physics BM':(0.954,0.942,0.607,'Physics'),'Physics SG':(0.868,0.842,0.597,'Physics'),
'Physics SS':(0.891,0.882,0.577,'Physics'),'Physics PM':(0.968,0.962,0.631,'Physics')}
col={'Case study':BLUE,'ANES 2008':ORANGE,'Physics':GREEN}
fig,(a,b)=plt.subplots(1,2,figsize=(14,5.8),dpi=220,gridspec_kw={'wspace':0.28})
def style(ax):
    ax.axvline(0,color='#9CA3AF',lw=1,ls=(0,(4,3)),zorder=1); ax.axhline(0,color='#9CA3AF',lw=0.8,zorder=1)
    ax.grid(axis='y',color=GRID,lw=0.8); ax.set_axisbelow(True)
    for sp in ['top','right']: ax.spines[sp].set_visible(False)
    for sp in ['left','bottom']: ax.spines[sp].set_color('#9CA3AF')
    ax.tick_params(colors=INK)
    ax.set_xlabel('Informativeness of the definition\n(definition-only AUC minus standard prototype AUC, n = 1)',color=INK)
style(a)
for name,(m,s,df,g) in d.items(): a.scatter(df-s,m-s,s=90,color=col[g],edgecolor='white',linewidth=2,zorder=3)
off={'Experiences':(-9,0,'right'),'Concerns':(-9,0,'right'),'ANES terror':(9,0,'left'),'ANES party':(-9,0,'right'),'ANES candidate':(9,0,'left'),'ANES primary':(-9,-4,'right'),'Physics BM':(6,12,'left'),'Physics SG':(9,0,'left'),'Physics SS':(9,6,'left'),'Physics PM':(9,-8,'left')}
for name,(m,s,df,g) in d.items():
    ox,oy,ha=off[name]; a.annotate(name,(df-s,m-s),xytext=(ox,oy),textcoords='offset points',fontsize=10,color=INK,va='center',ha=ha)
for g,c in col.items(): a.scatter([],[],s=90,color=c,edgecolor='white',linewidth=2,label=g)
a.legend(frameon=False,loc='lower right',fontsize=10.5)
a.set_xlim(-0.38,0.23); a.set_ylim(-0.005,0.175)
a.set_ylabel('Gain of the proposed method\n(AUC minus standard prototype AUC, n = 1)',color=INK)
a.set_title('A  Ten datasets',loc='left',fontsize=13.5,color=INK,fontweight='bold')
a.text(-0.37,0.165,'Spearman ρ = 0.81, p = .005',fontsize=10.5,color=MUTED)
pc=pd.read_csv('percode.csv'); pc['gain']=pc.m-pc.s; pc['inf']=pc.d-pc.s
style(b)
for th,c in [('Experiences',BLUE),('Concerns',ORANGE)]:
    for rare,mk in [(False,'o'),(True,'D')]:
        q=pc[(pc.theme==th)&((pc.n<10)==rare)]
        b.scatter(q.inf,q.gain,s=70 if mk=='o' else 60,marker=mk,color=c,edgecolor='white',linewidth=1.6,zorder=3,label=f'{th}, {"rare" if rare else "common"}')
b.legend(frameon=False,loc='upper left',fontsize=10.5)
r=spearmanr(pc.inf,pc.gain)
b.text(0.98,0.03,f'Spearman ρ = {r.statistic:.2f}, 24 codes (not independent)',transform=b.transAxes,ha='right',fontsize=10.5,color=MUTED)
b.set_xlim(-0.22,0.47); b.set_ylim(-0.005,0.36)
b.set_title('B  Case study, one point per code',loc='left',fontsize=13.5,color=INK,fontweight='bold')
fig.suptitle('The method gains most where the definitions are informative (exploratory)',x=0.06,ha='left',fontsize=14.5,color=INK,y=1.0)
fig.savefig('Fig_5.3_Definition_Informativeness.png',bbox_inches='tight',pad_inches=0.15); plt.close(fig)
print(r)
