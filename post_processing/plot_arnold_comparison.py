import json, sys, numpy as np, matplotlib.pyplot as plt
from os.path import abspath, dirname, join
from csv import DictReader
ROOT = join(dirname(abspath(__file__)), "..")
sys.path.insert(0, join(ROOT, "modeling_synchronization"))
from analyze_synchronization_stuart_landau_extended import ALPHA0, F_B
from analyze_synchronization_stuart_landau import draw_arnold_tongue, apply_style

EXT_DIR = join(ROOT, 'run/plots/synchronization_analysis_4_stuart_landau_extended/resonant_balance')
HERE=join(EXT_DIR, 'prominence_sensitivity')
sens=json.load(open(join(HERE,'prominence_sensitivity.json')))
dep_report=json.load(open(join(EXT_DIR, 'identification_report.json')))
r_star=np.sqrt(dep_report['unforced']['lam'])
beta=dep_report['unforced']['beta']

def slopes_from(F11,F12,F21):
    s11 = abs(F11)*np.sqrt(1.0+beta**2)/(2.0*np.pi*r_star)
    s12 = abs(F12)*np.sqrt(1.0+beta**2)/(8.0*np.pi*r_star)
    s21 = abs(F21)*np.sqrt(1.0+beta**2)/(np.pi*r_star)
    return {"1:1":s11,"2:1":s12,"1:2":s21}

def collect(rows):
    # rows are per-case for all amplitudes
    amps = sorted({float(r['amp_deg']) for r in rows})
    f_p_cases, sync_cases, amplitudes = [], [], []
    for a in amps:
        rr = [r for r in rows if abs(float(r['amp_deg'])-a)<1e-9]
        rr = sorted(rr, key=lambda x: float(x['f_p_Hz']))
        f_p_cases.append(np.array([float(r['f_p_Hz']) for r in rr]))
        sync_cases.append(np.array([str(r['locked'])=='True' for r in rr]))
        amplitudes.append(a)
    return f_p_cases, sync_cases, amplitudes

def draw_tongues(ax, slopes, color='k', ls='-', lw=1.2, alpha=0.9, fill_alpha=0.06, label_prefix=''):
    eps = np.linspace(0.0, 0.30*ALPHA0, 200)
    y = eps/ALPHA0
    tongues=[("1:1",F_B,slopes["1:1"],'tab:blue'),("2:1",F_B/2.0,slopes["2:1"],'tab:orange'),("1:2",2.0*F_B,slopes["1:2"],'tab:green')]
    for i,(name,center,slope,col) in enumerate(tongues):
        xlo=(center-slope*eps)/F_B
        xhi=(center+slope*eps)/F_B
        lab = f"{label_prefix}{name}" if (label_prefix and i==0) else None
        ax.fill_betweenx(y,xlo,xhi,color=color,alpha=fill_alpha,linewidth=0)
        ax.plot(xlo,y,color=color,ls=ls,lw=lw,alpha=alpha,label=lab)
        ax.plot(xhi,y,color=color,ls=ls,lw=lw,alpha=alpha)

settings=[]
for s in sens['settings']:
    pf,pr=s['peak_frac'],s['prom_frac']
    ident=s.get('identification')
    if isinstance(ident,dict):
        F11,F12,F21 = ident['F1_1'],ident['F1_2'],ident['F2_1']
    else:
        ddep=sens['deployed']; F11,F12,F21=ddep['F1_1'],ddep['F1_2'],ddep['F2_1']
    tag=f"peak{pf:g}_prom{pr:g}"
    rows=list(DictReader(open(join(HERE,f'cases_{tag}.csv'))))
    settings.append(dict(pf=pf,pr=pr,F11=F11,F12=F12,F21=F21,rows=rows,tag=tag,changed=s['n_changed'],locked=s['n_locked']))

# 1) small multiples: one panel per setting, analytic tongues + that setting's CFD markers
apply_style(False)
n=len(settings); ncols=3; nrows=int(np.ceil(n/ncols))
fig, axes = plt.subplots(nrows, ncols, figsize=(13.5, 3.2*nrows), sharex=True, sharey=True)
axes=np.atleast_1d(axes).ravel()
for ax, st in zip(axes, settings):
    f_p_cases,sync_cases,amplitudes = collect(st['rows'])
    draw_arnold_tongue(ax, f_p_cases, sync_cases, amplitudes, label=False, markersize=12.0, ylim=0.3)
    sl = slopes_from(st['F11'],st['F12'],st['F21'])
    draw_tongues(ax, sl, color='k', ls='-', lw=1.2, alpha=0.9, fill_alpha=0.07)
    dep = (st['pf']==0.05 and st['pr']==0.02)
    title = f"peak={st['pf']:g}, prom={st['pr']:g}" + (" (deployed)" if dep else "")
    title += f"\nlocked={st['locked']}, changed={st['changed']} | F11={st['F11']:.2f} F12={st['F12']:.2f} F21={st['F21']:.3f}"
    ax.set_title(title, fontsize=8)
    ax.set_xlim(0.2,2.0); ax.set_ylim(0,0.3)
    ax.set_xlabel(''); ax.set_ylabel('')
    ax.label_outer()
for ax in axes[len(settings):]:
    ax.axis('off')
handles=[
    plt.Line2D([],[],marker='o',color='C0',linestyle='none',label='CFD locked (this setting)'),
    plt.Line2D([],[],marker='x',color='red',linestyle='none',label='CFD not locked (this setting)'),
    plt.Line2D([],[],color='k',lw=1.2,label='analytic tongue (this setting)'),
]
fig.supxlabel(r'$f_p/f_b$ [-]')
fig.supylabel(r'$A_p/\alpha_0$ [-]')
fig.legend(handles=handles, loc='upper center', ncols=3, bbox_to_anchor=(0.5,0.995), fontsize=9)
fig.tight_layout(rect=[0.02,0.02,1,0.97])
for ext in ('png','pdf'):
    fig.savefig(join(HERE,f'prominence_sensitivity_arnold_multiples.{ext}'), dpi=220, bbox_inches='tight')
plt.close(fig)

# 2) overlay: all distinct tongue sets on one axis, deployed CFD markers
apply_style(False)
fig, ax = plt.subplots(figsize=(8.5,4.2))
# deployed CFD markers
dep_rows=list(DictReader(open(join(HERE,'cases_peak0.05_prom0.02.csv'))))
f_p_cases,sync_cases,amplitudes = collect(dep_rows)
draw_arnold_tongue(ax, f_p_cases, sync_cases, amplitudes, label=True, markersize=14.0, ylim=0.3)

# distinct coeff sets
seen=set(); entries=[]
def add(label,F11,F12,F21,ls,color,lw,alpha,fill_alpha,z):
    key=(round(F11,5),round(F12,5),round(F21,5))
    if key in seen: return
    seen.add(key); entries.append((label,F11,F12,F21,ls,color,lw,alpha,fill_alpha,z))
ddep=sens['deployed']
add('deployed (0.05/0.02)', ddep['F1_1'],ddep['F1_2'],ddep['F2_1'],'-','k',2.2,0.95,0.05,5)
stylemap={(0.05,0.05):(':','0.4',1.6,0.9,0.0,4),(0.05,0.1):('--','tab:blue',1.6,0.9,0.0,3),(0.05,0.2):('-.','tab:orange',1.8,0.9,0.0,3),(0.02,0.02):((0,(3,1,1,1)),'tab:red',1.6,0.9,0.0,3),(0.1,0.02):((0,(5,1)),'tab:purple',1.6,0.9,0.0,2),(0.1,0.1):((0,(1,1)),'tab:green',1.6,0.9,0.0,2)}
for st in settings:
    k=(st['pf'],st['pr'])
    if k==(0.05,0.02): continue
    ident=None
    for s in sens['settings']:
        if (s['peak_frac'],s['prom_frac'])==k: ident=s.get('identification')
    if not isinstance(ident,dict): continue
    ls,color,lw,alpha,fa,z = stylemap.get(k,('--','tab:brown',1.4,0.8,0.0,1))
    add(f"peak {k[0]:g} / prom {k[1]:g}", ident['F1_1'],ident['F1_2'],ident['F2_1'],ls,color,lw,alpha,fa,z)

for label,F11,F12,F21,ls,color,lw,alpha,fa,z in entries:
    sl=slopes_from(F11,F12,F21)
    eps=np.linspace(0.0,0.30*ALPHA0,200); y=eps/ALPHA0
    tongues=[("1:1",F_B,sl["1:1"]),("2:1",F_B/2.0,sl["2:1"]),("1:2",2.0*F_B,sl["1:2"])]
    first=True
    for name,center,slope in tongues:
        xlo=(center-slope*eps)/F_B; xhi=(center+slope*eps)/F_B
        ax.fill_betweenx(y,xlo,xhi,color=color,alpha=fa,linewidth=0,zorder=z)
        ax.plot(xlo,y,color=color,ls=ls,lw=lw,alpha=alpha,label=label if first else None,zorder=z)
        ax.plot(xhi,y,color=color,ls=ls,lw=lw,alpha=alpha,zorder=z)
        first=False
ax.set_xlim(0.2,2.0); ax.set_ylim(0,0.3)
ax.set_xlabel(r'$f_p/f_b$ [-]'); ax.set_ylabel(r'$A_p/\alpha_0$ [-]')
ax.set_title('Prominence/height sensitivity: analytic tongues (distinct coeff sets) over deployed CFD classification')
ax.legend(fontsize=7, ncol=2, loc='upper right')
fig.tight_layout()
for ext in ('png','pdf'):
    fig.savefig(join(HERE,f'prominence_sensitivity_arnold_overlay.{ext}'), dpi=220, bbox_inches='tight')
plt.close(fig)

print('wrote plots')
