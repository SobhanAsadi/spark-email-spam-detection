"""Run from the project root using matplotlib 3.11 and numpy."""
import json, os, statistics
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import StrMethodFormatter

out=Path('figures')
out.mkdir(exist_ok=True)
def read(f): return json.loads(Path(f+'.json').read_text())
audit=read('audit')
r=read('results/benchmark_summary')
m=read('metrics')
info=read('results/system_info')
raw,clean=audit['raw'],audit['retained']
n=sum(raw[k] for k in ('Ham','Spam'))
N=info['emails']
assert n==193852 and N==192112 and info['features']==32768
assert sum(k.endswith('.parquet') for k in read('results/integrity')['after']) == 16
assert [sum(t['count'] for t in read('split') if t['test']==test) for test in (False,True)]==[153694,38418]
for a in m.values(): a['accuracy']=(a['tp']+a['tn'])/38418
assert [round(a['f1']*100,2) for a in m.values()]==[94.36,96.18]
assert [round(a['median_s'],3) for a in r]==[30.245,15.759,9.684,6.865]
assert round(r[-1]['speedup'],3)==4.405 and round(100-100/r[-1]['speedup'],2)==77.30
P=[a['threads'] for a in r]
for a in r:
    ts=[t['seconds'] for t in read('bench'+str(a['threads']))['runs']]
    a['cv']=100*statistics.stdev(ts)/statistics.mean(ts)
    assert a['tokens']==49234400 and a['partitions']==17
navy,blue,teal,light='#102C48','#2261AA','#007D76','#E6EFF6'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':13,'svg.fonttype':'none','text.color':navy,
'axes.labelcolor':navy,'xtick.color':navy,'ytick.color':navy,'axes.edgecolor':'#A6BACA',
'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.axisbelow':True})
def start(title,sub='',h=5.1):
    global f,a
    f,a=plt.subplots(figsize=(11,h))
    f.subplots_adjust(left=.115,right=.955,bottom=.18,top=.76)
    f.text(.045,.91,title,fontsize=20,weight='bold')
    f.text(.045,.825,sub,fontsize=12,color='#435E78')
    a.grid(axis='y',color=light)
    a.tick_params(length=0,pad=7)
    a.yaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
def save(name):
    for ext in ['png','svg']: f.savefig(out/(name+'.'+ext),dpi=300,facecolor='white')
    plt.close(f)
for i,(ds,num,label) in enumerate([(raw,n,'Raw'),(clean,N,'Cleaned')],1):
    start(label+' email distribution',f'{num:,} messages in the '+('original CSV' if i==1 else 'deduplicated Parquet dataset'))
    vals=[ds['Ham'],ds['Spam']]
    b=a.bar(['Legitimate (ham)','Spam'],vals,width=.52,color=[blue,teal])
    a.bar_label(b,labels=[f'{v:,}  ({100*v/num:.2f}%)' for v in vals],padding=6,weight='bold')
    a.set_ylim(0,125000);a.set_ylabel('Emails')
    save('0'+str(i)+'_'+label.lower())
start('Cleaning the email corpus','Each row starts from the preceding total. Conflicts count distinct texts after grouping.')
a.axis('off')
rows=[['Processing step','Removed','Remaining'],['Read CSV','—',f'{n:,}'],['Exclude empty text',str(raw['blank']),f"{n-raw['blank']:,}"],['Collapse repeated text',f"{n-raw['blank']-audit['unique_nonempty']:,}",f"{audit['unique_nonempty']:,}"],['Exclude conflicting labels',str(clean['conflict']),f'{N:,}']]
tb=a.table(cellText=rows,bbox=[-.07,-.12,1.05,1.12],colWidths=[.55,.20,.25])
for (i,j),cell in tb.get_celld().items():
    cell.set(edgecolor='white',facecolor=navy if not i else light if i%2 else '#F6FAFC')
    cell.set_text_props(color='white' if not i else teal if i==4 else navy,ha='left' if not j else 'right',weight='bold' if i in (0,4) else 'normal')
save('03_cleaning')
def diagram(full):
    start('Spark data flow and benchmark scope' if full else 'Two pipelines share the same holdout',
          'The timing includes the Parquet scan, tokenization, hashing and vector sum.' if full else 'Fit both classifiers on 153,694 emails. Score the same 38,418 unseen emails.',6 if full else 5)
    a.set_position([.01,.01,.98,.78]);a.axis('off');a.set(xlim=(0,12),ylim=(0,8))
    def node(x,y,t,c=navy):
        a.text(x,y,t,ha='center',va='center',weight='bold',color=c,fontsize=12,bbox=dict(facecolor='white',edgecolor='none',pad=4))
    def link(x,y,X,Y):
        a.annotate('',(X,Y),(x,y),arrowprops=dict(arrowstyle='-|>',lw=1.6,color='#6786A4',shrinkA=0,shrinkB=0),zorder=0)
    if full:
        for i,t in enumerate(['Kaggle CSV','Spark DataFrame','Data cleaning','Parquet storage']):
            node(1.5+3*i,7.15,t)
            if i<3: link(2.6+3*i,7.15,3.37+3*i,7.15)
        link(10.5,6.7,10.5,5.25);node(10.5,4.8,'Tokenization',blue)
        link(9.5,4.8,7.98,4.8);node(7,4.8,'HashingTF',blue)
        link(6.1,4.8,4.55,4.8);node(3,4.8,'Parallel benchmarking'+chr(10)+'Vector sum and count',teal)
        link(6.6,4.35,4.4,2.95);link(7.5,4.35,8.7,3)
        node(4,2.5,'Naive Bayes',blue);node(9,2.5,'TF-IDF',teal)
        link(9,2.1,9,1.15);node(9,.75,'Logistic regression',teal)
        link(4,2.1,4,1.15);link(7.6,.75,4.9,.75);node(4,.75,'Evaluation')
    else:
        node(1.4,4,'RegexTokenizer');node(4,4,'HashingTF\n32,768 bins')
        link(2.55,4,3.12,4)
        for y,t,c in [(6.4,'Term counts\nMultinomial Naive Bayes',blue),(1.6,'TF-IDF fitted on training data\nRegularized logistic regression',teal)]:
            link(4.5,4+(y-4)*.26,6.25,y-(y-4)*.28);node(7.35,y,t,c)
            link(8.65,y-(y-4)*.28,10.2,4+(y-4)*.26)
        node(10.65,4,'Test set\nSpam F1 and FPR')
    save('13_architecture' if full else '04_pipelines')
diagram(False);diagram(True)
start('Holdout classification performance','Spam is the positive class. Accuracy covers all 38,418 test messages.')
x=np.arange(4);keys=['accuracy','precision','recall','f1']
for i,(name,col) in enumerate([('Counts + NB',blue),('TF-IDF + LR',teal)]):
    vals=[100*list(m.values())[i][k] for k in keys]
    b=a.bar(x+(i-.5)*.4,vals,.38,color=col,label=name)
    a.bar_label(b,fmt='%.2f',fontsize=11,padding=3)
a.set_xticks(x,['Accuracy','Precision','Recall','F1']);a.set_ylim(0,108);a.set_ylabel('Score (%)')
a.legend(loc='lower center',ncols=2,framealpha=1)
save('05_scores')
start('Confusion matrices for the same test set','Rows show actual classes. Columns show predicted classes. Each cell counts emails.')
a.axis('off')
for i,(k,d) in enumerate(m.items()):
    ax=f.add_axes([.11+.49*i,.11,.34,.52]);ax.axis('off')
    ax.set_title(['Counts + Naive Bayes','TF-IDF + logistic regression'][i],pad=14,weight='bold',fontsize=14)
    tb=ax.table(cellText=[['Actual','Ham','Spam'],['Ham',f"{d['tn']:,}",f"{d['fp']:,}"],['Spam',f"{d['fn']:,}",f"{d['tp']:,}"]],bbox=[0,0,1,1],cellLoc='center')
    for (j,h),c in tb.get_celld().items():
        c.set(facecolor=navy if not j or not h else teal if j==h else light,edgecolor='white')
        c.set_text_props(color='white' if not j or not h or j==h else navy,weight='bold')
save('06_confusion')
start('Errors on held-out email','False positives hide legitimate mail. False negatives let spam through.')
for i,(k,d) in enumerate(m.items()):
    b=a.bar(np.arange(2)+(i-.5)*.34,[d['fp'],d['fn']],.32,color=[blue,teal][i],label=['Counts + NB','TF-IDF + LR'][i])
    a.bar_label(b,fmt='{:,.0f}',padding=5)
a.set_xticks([0,1],['False positives','False negatives']);a.set_ylim(0,1600);a.set_ylabel('Emails');a.legend(frameon=False,loc='upper left')
save('07_errors')
for i,(key,title,ylabel,fmt,limit) in enumerate([
('median_s','Median runtime and individual observations','Time (seconds)', '.3f',36),
('emails_per_s','Throughput on the fixed corpus','Emails per second',',.0f',33000),
('speedup','Observed and ideal speedup','Speedup (×)', '.3f',9),
('efficiency_pct','Parallel efficiency relative to one thread','Efficiency (%)','.2f',118),
('cv','Variability across three timed repetitions','Sample CV (%)','.2f',2)],8):
    start(title,'192,112 emails per run. Work includes Parquet reading, tokenization, HashingTF and aggregation.')
    y=[a1[key] for a1 in r]
    if i==10:a.plot(P,P,'--',lw=2,color=blue,label='Ideal linear speedup')
    if i==8:
        for j in range(3):a.scatter(np.array(P)+.12*(j-1),[v[f'run{j+1}_s'] for v in r],s=44,marker=['s','o','^'][j],color=[navy,blue,teal][j],label=f'Run {j+1}',zorder=5)
    if i==12:
        a.bar(range(4),y,width=.55,color=blue);xx=list(range(4));a.yaxis.set_major_formatter(StrMethodFormatter('{x:.1f}'))
    else:
        xx=P;a.plot(P,y,'-o',lw=2.8,color=teal,ms=7,label='Median' if i==8 else 'Observed')
        a.set_xlim(.4,8.6)
    for u,v in zip(xx,y):a.annotate(format(v,fmt),(u,v),xytext=((22,12) if i==8 and u==2 else (0,-19) if i==10 and u>1 else (0,10)),textcoords='offset points',ha='center',weight='bold',fontsize=12)
    if i in (8,10):a.legend(loc='upper right' if i==8 else 'upper left',ncols=2,frameon=False,fontsize=11)
    a.set_xticks(xx,P);a.set_xlabel('Local Spark worker threads',labelpad=7);a.set_ylabel(ylabel);a.set_ylim(0,limit)
    save(f'{i:02d}_'+key)
print('Verified and plotted', [round(a['cv'],3) for a in r])
