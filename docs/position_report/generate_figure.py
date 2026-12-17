from pathlib import Path
import json,csv,hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import Rectangle
BASE=Path(__file__).resolve().parent.parent
D=BASE/'K1_water_pouring_96_dataset';O=BASE/'K1_water_pouring_96_position_report';O.mkdir(exist_ok=True)
rows=json.load(open(D/'manifest.json'))['files'];assert len(rows)==96
geo=json.load(open(BASE/'dataset_export_work/table_geometry.json'))
font=fm.FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc');fm.fontManager.addfont(font.get_file());plt.rcParams.update({'font.family':font.get_name(),'axes.unicode_minus':False,'font.size':10,'pdf.fonttype':42,'svg.fonttype':'none'})
C=-.61784863
world=np.array([r['world_xy_m'] for r in rows]);points=np.stack([(world[:,:,1]-C)*100,(.6-world[:,:,0])*100],axis=-1)
gap=np.linalg.norm(world[:,0]-world[:,1],axis=1)*100
colors=['#087e8b','#d56830'];ink='#17364a';gray='#b0bcc6'
fig=plt.figure(figsize=(16,10),facecolor='white');gs=fig.add_gridspec(2,3,left=.065,right=.965,bottom=.17,top=.80,wspace=.27,hspace=.54,height_ratios=[1.6,1])
fig.text(.055,.945,'물 따르기 데이터 · 식탁 위 시작 배치',fontsize=25,weight='bold',color=ink)
fig.text(.055,.907,'K1 / HX4   |   MuJoCo   |   96개 에피소드 · 좌우 대칭 배치 48쌍',fontsize=13,color=ink)
fig.text(.055,.865,f'왼손 48개     오른손 48개     병–컵 간격 {gap.min():.1f}–{gap.max():.1f} cm     중앙값 {np.median(gap):.1f} cm',fontsize=14,color='#087e8b')
ax=fig.add_subplot(gs[0,0]);center=np.array(geo['center']);size=np.array(geo['half_size']);lo=center-size;hi=center+size
rect=[(lo[1]-C)*100,(.6-hi[0])*100,(hi[1]-lo[1])*100,(hi[0]-lo[0])*100]
ax.add_patch(Rectangle(rect[:2],*rect[2:],facecolor='#f2e9de',edgecolor='#aa9480',lw=1.5))
ax.scatter(points[:,0,0],points[:,0,1],s=9,color=colors[0],label='물병',zorder=3)
ax.scatter(points[:,1,0],points[:,1,1],s=12,marker='s',color=colors[1],label='컵',zorder=3)
ax.scatter([0],[0],marker='^',s=130,color=ink,zorder=4);ax.text(0,-9,'로봇 베이스',ha='center',color=ink,fontsize=9)
ax.add_patch(Rectangle((-12,25),24,19,fill=False,edgecolor=ink,linestyle='--',lw=1));ax.annotate('오른쪽 두 그림에서 확대',(12,44),(29,74),fontsize=8,ha='center',arrowprops=dict(arrowstyle='-',color=ink),color=ink)
ax.set(xlim=(-44,44),ylim=(-15,170),title='01   식탁 전체에서 본 수집 영역',xlabel='가로 위치 (cm)',ylabel='로봇 베이스에서 식탁 쪽 거리 (cm)');ax.set_aspect('equal');ax.legend(loc='upper right',fontsize=9,frameon=False)
for h,j,title in [('left',1,'02   왼손으로 물병 잡기 · 48개'),('right',2,'03   오른손으로 물병 잡기 · 48개')]:
 a=fig.add_subplot(gs[0,j]);ids=[i for i,r in enumerate(rows) if r['hand']==h];p=points[ids]
 for q in p:a.plot(q[:,0],q[:,1],color=gray,lw=.65,alpha=.55,zorder=1)
 a.scatter(p[:,0,0],p[:,0,1],s=31,c=colors[0],edgecolors='white',linewidths=.5,label='물병',zorder=3)
 a.scatter(p[:,1,0],p[:,1,1],s=31,c=colors[1],marker='s',edgecolors='white',linewidths=.5,label='컵',zorder=3)
 a.axvline(0,color='#83949e',ls='--',lw=1);a.set(xlim=(-12,12),ylim=(25,44),title=title,xlabel='중심선 기준 가로 위치 (cm)',ylabel='로봇 베이스에서 식탁 쪽 거리 (cm)');a.set_aspect('equal');a.grid(alpha=.18);a.legend(frameon=False,loc='upper left',fontsize=9)
for a in fig.axes:
 a.spines[['top','right']].set_visible(False);a.title.set_color(ink);a.title.set_fontsize(12)
ax=fig.add_subplot(gs[1,0]);left=np.array([i for i,r in enumerate(rows) if r['hand']=='left']);ax.hist(gap[left],bins=np.arange(7.5,13.1,.5),color='#087e8b',edgecolor='white');ax.set(title='04   병–컵 간격 분포 · 48개 배치쌍',xlabel='물체 중심 간 수평거리 (cm)',ylabel='배치쌍 수',xlim=(7.4,13.1));ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.15);ax.yaxis.get_major_locator().set_params(integer=True)
ax=fig.add_subplot(gs[1,1:]);ax.axis('off');ax.set_title('05   물체별 배치 범위 · 월드 좌표 기준',loc='left',fontsize=12,color=ink,pad=12)
table=[];csvrows=[]
for h,label in [('left','왼손'),('right','오른손')]:
 for o,ob in [(0,'물병'),(1,'컵')]:
  ids=[i for i,r in enumerate(rows) if r['hand']==h];p=world[ids,o,:]*100;mi=p.min(0);ma=p.max(0);span=ma-mi
  table.append([label,ob,f'{mi[0]:.2f}–{ma[0]:.2f}',f'{mi[1]:.2f}–{ma[1]:.2f}',f'{span[0]:.2f} × {span[1]:.2f}'])
t=ax.table(cellText=table,colLabels=['물병을 든 손','물체','X 범위 (cm)','Y 범위 (cm)','X × Y 분포 폭 (cm)'],loc='upper center',cellLoc='center',colWidths=[.14,.1,.24,.25,.27]);t.auto_set_font_size(False);t.set_fontsize(10);t.scale(1,1.8)
for (i,j),cell in t.get_celld().items():cell.set_edgecolor('#dbe4e9');cell.set_facecolor('#eaf3f5' if i==0 else 'white');cell.set_text_props(color=ink)
fig.text(.065,.065,'● 물병    ■ 컵    회색 선은 같은 에피소드의 두 물체    점선은 로봇 중심선',fontsize=10,color=ink)
fig.text(.065,.038,'초기 좌표는 원본 manifest의 world_xy_m을 사용했습니다. 확대도는 동일 축척입니다. 가로 = (Y + 0.61784863) × 100, 거리 = (0.6 − X) × 100.',fontsize=9,color='#526b7a')
fig.text(.065,.016,'주의 · 좌표는 원본 수집 메타데이터에 보존된 초기 위치입니다. 이번 보고서에서 영상 기반 재측정이나 동작 중 이동 경로 복원은 수행하지 않았습니다.',fontsize=9,color='#526b7a')
for ext in ['png','pdf','svg']:fig.savefig(O/('positions_96.'+ext),dpi=220,facecolor='white')
plt.close(fig)
for i,r in enumerate(rows):
 a=world[i]*100;csvrows.append(dict(episode_id=r['id'],pair=r['pair'],bottle_hand=r['hand'],bottle_x_cm=a[0,0],bottle_y_cm=a[0,1],cup_x_cm=a[1,0],cup_y_cm=a[1,1],bottle_cup_distance_cm=gap[i],bottle_horizontal_cm=points[i,0,0],bottle_depth_cm=points[i,0,1],cup_horizontal_cm=points[i,1,0],cup_depth_cm=points[i,1,1]))
with (O/'positions_96.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.DictWriter(f,fieldnames=csvrows[0]);w.writeheader();w.writerows(csvrows)
assert len(csvrows)==96 and len({r['pair'] for r in rows})==48
summary=dict(episodes=96,pairs=48,hand_counts={'left':48,'right':48},distance_cm=dict(min=float(gap.min()),median=float(np.median(gap)),max=float(gap.max())),source=str(D/'manifest.json'),source_sha256=hashlib.sha256((D/'manifest.json').read_bytes()).hexdigest(),coordinates='world_xy_m from packaged source metadata',table_geometry=geo)
(O/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False))
(O/'README.txt').write_text('96개 에피소드 시작 배치 보고서\n\npositions_96.pdf — 보고용 벡터 PDF 1페이지\npositions_96.png — 발표 자료에 넣을 수 있는 고해상도 그림\npositions_96.svg — 편집 가능한 벡터 그림\npositions_96.csv — 96개 에피소드의 시작 좌표와 거리(cm)\nsummary.json — 통계, 출처 및 테이블 치수\n\n48쌍의 좌우 대칭 데이터입니다. 좌표는 데이터셋 메타데이터에서 읽었으며 재측정하지 않았습니다. 식탁 전체도에는 시뮬레이터 충돌 박스의 평면 크기를 사용했습니다. 도달 가능한 전체 작업공간을 측정한 그림은 아닙니다.\n')
print(json.dumps(summary,ensure_ascii=False,indent=2))
