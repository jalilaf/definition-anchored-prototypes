import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({'font.family':'Inter','font.size':12})
INK='#1F2937'; MUTED='#6B7280'; GRID='#E5E7EB'
BLUE='#2F6FDB'; ORANGE='#E0663A'; GREEN='#1E9E74'
# ---------- Scatter ----------
d={'Experiences':(0.786,0.676,0.725,'Case study'),'Concerns':(0.730,0.581,0.721,'Case study'),
'ANES terror':(0.807,0.705,0.815,'ANES 2008'),'ANES party':(0.777,0.706,0.760,'ANES 2008'),
'ANES candidate':(0.740,0.680,0.778,'ANES 2008'),'ANES primary':(0.763,0.712,0.775,'ANES 2008'),
'Physics BM':(0.954,0.942,0.607,'Physics'),'Physics SG':(0.868,0.842,0.597,'Physics'),
'Physics SS':(0.891,0.882,0.577,'Physics'),'Physics PM':(0.968,0.962,0.631,'Physics')}
col={'Case study':BLUE,'ANES 2008':ORANGE,'Physics':GREEN}
fig,ax=plt.subplots(figsize=(9,5.6),dpi=220)
ax.axvline(0,color='#9CA3AF',lw=1,ls=(0,(4,3)),zorder=1)
for name,(m,s,df,g) in d.items():
    ax.scatter(df-s,m-s,s=90,color=col[g],edgecolor='white',linewidth=2,zorder=3)
off={'Experiences':(-9,0,'right'),'Concerns':(-9,0,'right'),'ANES terror':(9,0,'left'),'ANES party':(-9,0,'right'),'ANES candidate':(9,0,'left'),'ANES primary':(-9,-4,'right'),
'Physics BM':(-4,12,'center'),'Physics SG':(9,0,'left'),'Physics SS':(9,6,'left'),'Physics PM':(9,-8,'left')}
for name,(m,s,df,g) in d.items():
    ox,oy,ha=off[name]
    ax.annotate(name,(df-s,m-s),xytext=(ox,oy),textcoords='offset points',fontsize=10.5,color=INK,va='center',ha=ha)
for g,c in col.items(): ax.scatter([],[],s=90,color=c,edgecolor='white',linewidth=2,label=g)
ax.legend(frameon=False,loc='lower right',fontsize=11)
ax.set_xlabel('Informativeness of the definitions\n(AUC of definition-only scoring minus AUC of the standard prototype, n = 1)',color=INK)
ax.set_ylabel('Gain of the proposed method\n(AUC minus standard prototype, n = 1)',color=INK)
ax.set_xlim(-0.38,0.23); ax.set_ylim(-0.005,0.165)
ax.grid(axis='y',color=GRID,lw=0.8); ax.set_axisbelow(True)
for sp in ['top','right']: ax.spines[sp].set_visible(False)
for sp in ['left','bottom']: ax.spines[sp].set_color('#9CA3AF')
ax.tick_params(colors=INK)
ax.text(-0.37,0.155,'Spearman ρ = 0.81, p = .005 (10 datasets, exploratory)',fontsize=11,color=MUTED)
ax.set_title('The method gains most where the definitions are informative',loc='left',fontsize=14,color=INK,pad=12)
fig.tight_layout(); fig.savefig('Fig_5.3_Definition_Informativeness.png'); plt.close(fig)
# ---------- Flow ----------
fig,ax=plt.subplots(figsize=(13.5,6.4),dpi=220); ax.set_xlim(0,120); ax.set_ylim(0,62); ax.axis('off')
def box(x,y,w,h,title,lines,fc='#F3F6FB',ec='#C9D3E3',tc=INK):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.4,rounding_size=1.6',fc=fc,ec=ec,lw=1.2))
    ax.text(x+1.6,y+h-2.6,title,fontsize=12.5,fontweight='bold',color=tc,va='top')
    ax.text(x+1.6,y+h-7.0,'\n'.join(lines),fontsize=10,color=tc if tc!=INK else '#374151',va='top',linespacing=1.45)
def arr(x1,y1,x2,y2):
    ax.annotate('',xy=(x2,y2),xytext=(x1,y1),arrowprops=dict(arrowstyle='-|>',color='#6B7280',lw=1.4,mutation_scale=14))
ax.text(0.5,60.5,'Development: ten datasets (Chapters 4 and 5)',fontsize=11,color=MUTED,fontweight='bold')
y=34; h=24
box(0.5,y,26,h,'1  Data',['Case study: Experiences','and Concerns (134 each)','ANES 2008: 4 questions','Physics survey: 4 sets','Code definitions fixed first'])
box(31,y,27,h,'2  Splits per code',['Random train / test halves','150 splits (50-60 for the','largest sets), seed 7','n = 1, 2, 4, 8, all','τ from training part only'])
box(62.5,y,27,h,'3  Methods',['Definition-anchored prototype','Baselines: standard prototype,','definition only, log. regression','Ablations, τ curve, spaCy','Small LLM (case study only)'])
box(94,y,25.5,h,'4  Evaluation',['AUC per code (ranking)','Corrected t-test','per dataset','Friedman, Nemenyi and','Wilcoxon-Holm across sets'])
for x1,x2 in [(27.3,30.6),(58.8,62.1),(90.3,93.6)]: arr(x1,y+h/2,x2,y+h/2)
ax.text(0.5,28.5,'Validation and application',fontsize=11,color=MUTED,fontweight='bold')
box(94,2,25.5,23.5,'5  Rule fixed',['Bühlmann τ chosen after','comparing τ rules','Settings frozen on','25 Nov 2026'],fc='#FFF4EC',ec='#F2C3A6')
box(62.5,2,27,23.5,'6  Tests on new data',['Run once, fixed settings','ANES “most important problem”','(official definitions)','AI hallucination survey','(own definitions)'],fc='#FFF4EC',ec='#F2C3A6')
box(0.5,2,57.5,23.5,'7  Case study application (Chapter 6)',['5-fold cross-validation × 10: automatic codes for all 134 participants',"Agreement with manual codes (Cohen's κ)",'RQ2: logistic regression on low detection confidence','RQ3: Tableau dashboard for monitoring and education'],fc='#EEF7F3',ec='#B9DECF')
arr(106.75,33.6,106.75,26.2); arr(93.6,13.7,90.3,13.7); arr(62.1,13.7,58.8,13.7)
fig.savefig('Fig_4.1_Experiment_Flow.png',bbox_inches='tight',pad_inches=0.15); plt.close(fig)
