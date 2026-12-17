# ============================================================================
# LiftAssist — Patient Transfer Trainer  (single-file Streamlit application)
# Humanoid robot co-manipulation of a dummy patient, bed -> chair.
# Physics-based force/posture scoring, NIOSH-inspired safety envelope with
# independent supervisor + E-STOP, live trainer overlay, clinician review
# queue, hash-chained audit trail. Synthetic data only. No API keys.
#
# Run:  pip install -r requirements.txt
#       streamlit run app.py
#
# Research preview — decision support only, not a diagnostic device.
# ============================================================================
import html as _html
import io
import json
import time
import hashlib
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib as mpl
mpl.use("Agg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.patches import Rectangle, FancyBboxPatch, Circle
import plotly.graph_objects as go
from PIL import Image

st.set_page_config(page_title="LiftAssist · Patient Transfer Trainer",
                   page_icon="🦾", layout="wide", initial_sidebar_state="expanded")

# ---------------------------------------------------------------- palette ---
BG="#0A1411"; BG2="#0C1814"; SURF="#101F1A"; SURF2="#132620"
LINE="#1E4D3C"; LINE2="#2A6B52"
GREEN="#2BE080"; CYAN="#22D3EE"; BLUE="#5B8CFF"; MAGENTA="#E879F9"
AMBER="#FFB020"; ORANGE="#FF7A45"; RED="#FF4D5E"; BONE="#E8DFC8"
TEXT="#DCEAE2"; MUT="#8FAEA0"; DIM="#5E7A6E"
TECH_C={"squat":GREEN,"stoop":RED,"twist":MAGENTA}
RISK_C={"Low":GREEN,"Moderate":AMBER,"High":ORANGE,"Critical":RED}
PHASE_NAMES=["PREPARE","LIFT","PIVOT","LOWER","SETTLE"]
PHASE_C=[MUT,GREEN,CYAN,AMBER,BONE]
G=9.81; DT=1.0/60.0
SPINE_WARN=3400.0; SPINE_HARD=6400.0; SHEAR_WARN=250.0; SHEAR_HARD=400.0
ROBOT_MAX=900.0; FLEX_WARN=45.0
ROLES=["Clinician","Nurse / Care Coordinator","Privacy Officer","Administrator"]
ACTOR={"Clinician":"Dr. A. Lawson","Nurse / Care Coordinator":"N. Okafor",
       "Privacy Officer":"J. Hale","Administrator":"R. Voss"}
TRAINEES=[("Amara Okafor","Nurse","Ward 3B"),("Jonas Weber","PT","Rehab Unit"),
          ("Priya Raman","Nurse","Ward 5A"),("Sofia Delgado","Care Coordinator","Home Care"),
          ("Marcus Chen","OTA","Rehab Unit"),("Elena Petrova","Nurse","Long-term Care"),
          ("Tomás Rivera","Nurse","Ward 3B"),("Hannah Cole","Student Nurse","Skills Lab")]

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500;600&display=swap');
:root{--bg:#0A1411;--surf:#101F1A;--surf2:#132620;--line:#1E4D3C;--line2:#2A6B52;
--green:#2BE080;--cyan:#22D3EE;--amber:#FFB020;--red:#FF4D5E;--bone:#E8DFC8;
--text:#DCEAE2;--mut:#8FAEA0;--dim:#5E7A6E;--mono:'IBM Plex Mono',ui-monospace,monospace;
--disp:'Space Grotesk','Segoe UI',system-ui,sans-serif;}
html,body,[class*="st-"]{font-family:var(--disp);}
[data-testid="stAppViewContainer"]{background:
 radial-gradient(1100px 520px at 8% -6%, rgba(43,224,128,.075), transparent 60%),
 radial-gradient(1000px 600px at 100% 110%, rgba(34,211,238,.06), transparent 55%),
 linear-gradient(180deg,#0B1613 0%,#0A1411 55%,#091210 100%);color:var(--text);}
[data-testid="stAppViewContainer"]::before{content:"";position:fixed;inset:0;pointer-events:none;opacity:.05;z-index:0;
 background-image:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='140' height='140'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.9' numOctaves='2'/%3E%3C/filter%3E%3Crect width='140' height='140' filter='url(%23n)' opacity='0.55'/%3E%3C/svg%3E");}
[data-testid="stHeader"]{background:transparent;}
#MainMenu,[data-testid="stToolbar"],footer{visibility:hidden;display:none;}
.block-container{padding-top:1.1rem;padding-bottom:2rem;max-width:1500px;}
::-webkit-scrollbar{width:10px;height:10px}
::-webkit-scrollbar-track{background:#0B1512;border-radius:8px}
::-webkit-scrollbar-thumb{background:#1E4D3C;border-radius:8px;border:2px solid #0B1512}
::-webkit-scrollbar-thumb:hover{background:#2BE080}
*{scrollbar-width:thin;scrollbar-color:#1E4D3C #0B1512;}
::selection{background:rgba(43,224,128,.30);}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#0C1714,#0A1310);border-right:1px solid var(--line);}
[data-testid="stSidebar"]>div:first-child{width:308px;}
[data-testid="stSidebar"] .block-container{padding-top:1rem;}
.sb-h{font-family:var(--mono);font-size:10px;letter-spacing:.22em;color:var(--green);
 margin:16px 0 6px;border-bottom:1px dashed var(--line);padding-bottom:5px;}
.topbar{display:flex;align-items:center;gap:16px;flex-wrap:wrap;margin-bottom:8px;}
.brand{display:flex;align-items:center;gap:12px;}
.brand .mark{width:44px;height:44px;border-radius:12px;background:linear-gradient(135deg,#123B2C,#0E2B33);
 border:1px solid var(--line2);display:flex;align-items:center;justify-content:center;
 box-shadow:0 0 22px rgba(43,224,128,.22), inset 0 0 14px rgba(34,211,238,.12);}
.brand h1{font-size:24px;margin:0;letter-spacing:.02em;color:var(--bone);font-weight:700;}
.brand h1 em{color:var(--green);font-style:normal;}
.brand small{display:block;font-family:var(--mono);font-size:10.5px;color:var(--mut);letter-spacing:.14em;margin-top:2px;}
.chip{display:inline-flex;align-items:center;gap:6px;font-family:var(--mono);font-size:10.5px;
 padding:4px 10px;border-radius:999px;border:1px solid var(--line2);color:var(--mut);background:rgba(16,31,26,.8);white-space:nowrap;}
.chip.g{color:var(--green);border-color:rgba(43,224,128,.5);}
.chip.a{color:var(--amber);border-color:rgba(255,176,32,.5);}
.chip.r{color:var(--red);border-color:rgba(255,77,94,.6);background:rgba(255,77,94,.08);}
.chip.c{color:var(--cyan);border-color:rgba(34,211,238,.5);}
.chip.b{color:var(--bone);}
.dot{width:8px;height:8px;border-radius:50%;background:currentColor;display:inline-block;}
.pulse{animation:pu 1.4s ease-in-out infinite;}
@keyframes pu{0%,100%{opacity:1;box-shadow:0 0 0 0 rgba(43,224,128,.5)}50%{opacity:.55;box-shadow:0 0 0 6px rgba(43,224,128,0)}}
@media (prefers-reduced-motion: reduce){.pulse{animation:none}}
.medbanner{font-family:var(--mono);font-size:11.5px;color:#FFD9A0;background:linear-gradient(90deg,rgba(255,176,32,.12),rgba(255,176,32,.04));
 border:1px solid rgba(255,176,32,.35);border-left:4px solid var(--amber);border-radius:10px;
 padding:8px 14px;margin:6px 0 14px;letter-spacing:.02em;}
.card{background:linear-gradient(180deg,var(--surf),#0E1B16);border:1px solid var(--line);
 border-radius:14px;padding:14px 16px;box-shadow:0 8px 26px rgba(0,0,0,.35), inset 0 1px 0 rgba(43,224,128,.05);}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:12px;margin:8px 0 14px;}
.kpi{background:linear-gradient(180deg,var(--surf),#0E1B16);border:1px solid var(--line);border-radius:14px;padding:12px 14px;}
.kpi .l{font-family:var(--mono);font-size:9.5px;letter-spacing:.18em;color:var(--dim);}
.kpi .v{font-family:var(--mono);font-size:26px;font-weight:600;color:var(--bone);text-shadow:0 0 14px rgba(43,224,128,.25);margin-top:2px;}
.kpi .s{font-size:11px;color:var(--mut);margin-top:2px;}
.kpi .s.up{color:var(--green);} .kpi .s.dn{color:var(--red);}
.mon{background:linear-gradient(180deg,#0D1B16,#0B1713);border:1px solid var(--line);border-radius:14px;padding:12px;}
.mon-head{font-family:var(--mono);font-size:10px;letter-spacing:.22em;color:var(--green);display:flex;justify-content:space-between;margin-bottom:8px;}
.mon-head span{color:var(--dim);letter-spacing:.05em;}
.phases{display:flex;gap:4px;margin-bottom:10px;}
.ph{flex:1;text-align:center;font-family:var(--mono);font-size:8.5px;letter-spacing:.08em;padding:4px 2px;
 border-radius:6px;border:1px solid var(--line);color:var(--dim);background:#0C1814;}
.ph.on{color:#08130F;font-weight:600;}
.p-card{border:1px solid var(--line);border-left-width:4px;border-radius:12px;padding:10px 12px;margin-bottom:10px;background:rgba(12,24,20,.7);}
.p-title{font-family:var(--mono);font-size:10.5px;letter-spacing:.1em;color:var(--mut);display:flex;justify-content:space-between;gap:8px;align-items:center;}
.p-score{font-family:var(--mono);font-size:34px;font-weight:600;line-height:1.05;margin:4px 0 6px;text-shadow:0 0 16px currentColor;}
.p-score small{font-size:11px;color:var(--mut);text-shadow:none;font-weight:400;margin-left:6px;}
.vts{display:grid;grid-template-columns:1fr 1fr;gap:6px;margin:6px 0;}
.vt{background:#0B1613;border:1px solid var(--line);border-radius:8px;padding:5px 8px;}
.vt .l{font-family:var(--mono);font-size:8px;letter-spacing:.16em;color:var(--dim);}
.vt b{font-family:var(--mono);font-size:14.5px;font-weight:600;display:block;}
.bars{display:grid;grid-template-columns:1fr 1fr;gap:3px 12px;margin-top:6px;}
.bar{display:flex;align-items:center;gap:6px;font-family:var(--mono);font-size:8.5px;color:var(--dim);}
.bar .tr{flex:1;height:5px;background:#0B1613;border-radius:4px;overflow:hidden;border:1px solid #143024;}
.bar .tr i{display:block;height:100%;border-radius:4px;}
.cue-line{font-size:11.5px;margin-top:7px;padding:6px 9px;border-radius:8px;border:1px dashed var(--line2);color:var(--text);}
.evbox{max-height:150px;overflow-y:auto;border:1px solid var(--line);border-radius:10px;background:#0B1613;padding:6px 8px;margin-top:8px;}
.ev{font-family:var(--mono);font-size:10px;color:var(--mut);padding:3px 2px;border-bottom:1px dotted #143024;display:flex;gap:8px;}
.ev:last-child{border-bottom:none;}
.ev .t{color:var(--dim);min-width:44px;}
.la-table{width:100%;border-collapse:collapse;font-size:12.5px;}
.la-table th{font-family:var(--mono);font-size:9.5px;letter-spacing:.16em;color:var(--dim);text-align:left;
 padding:7px 10px;border-bottom:1px solid var(--line2);position:sticky;top:0;background:#0E1B16;}
.la-table td{padding:7px 10px;border-bottom:1px solid #143024;color:var(--text);}
.la-table tr:hover td{background:rgba(43,224,128,.045);}
.scrollbox{max-height:380px;overflow-y:auto;border:1px solid var(--line);border-radius:12px;background:#0D1A15;}
.scorebar{width:90px;height:6px;background:#0B1613;border-radius:4px;display:inline-block;vertical-align:middle;border:1px solid #143024;}
.scorebar i{display:block;height:100%;border-radius:4px;}
.sumgrid{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:12px;margin-top:10px;}
.sum{border:1px solid var(--line);border-left-width:4px;border-radius:12px;padding:12px 14px;background:rgba(13,26,21,.85);}
.sum h4{margin:0 0 6px;font-family:var(--mono);font-size:11px;letter-spacing:.12em;color:var(--mut);}
.sum .big{font-family:var(--mono);font-size:22px;font-weight:600;}
.sum p{margin:6px 0 0;font-size:12px;color:var(--mut);}
.foot{font-family:var(--mono);font-size:10px;color:var(--dim);letter-spacing:.06em;margin-top:22px;
 border-top:1px dashed var(--line);padding-top:12px;line-height:1.8;}
.stButton>button,.stDownloadButton>button{background:linear-gradient(180deg,#132620,#0F2019);color:var(--text);
 border:1px solid var(--line2);border-radius:10px;font-family:var(--mono);font-size:12px;letter-spacing:.04em;
 transition:all .15s ease;width:100%;}
.stButton>button:hover,.stDownloadButton>button:hover{border-color:var(--green);color:var(--green);
 box-shadow:0 0 16px rgba(43,224,128,.18);transform:translateY(-1px);}
.stButton>button[kind="primary"],.stButton>button[data-testid="stBaseButton-primary"]{background:linear-gradient(180deg,#2BE080,#17B563);
 color:#07130D;border-color:#2BE080;font-weight:600;}
.stButton>button[kind="primary"]:hover{color:#07130D;box-shadow:0 0 22px rgba(43,224,128,.45);}
.st-key-estop .stButton>button{background:linear-gradient(180deg,#FF4D5E,#C22836)!important;color:#fff!important;
 border-color:#FF6B78!important;font-weight:700;letter-spacing:.12em;box-shadow:0 0 18px rgba(255,77,94,.35);}
.st-key-estop .stButton>button:hover{box-shadow:0 0 30px rgba(255,77,94,.6);transform:translateY(-1px);color:#fff!important;}
[data-baseweb="select"]>div{background:#0F211B;border-color:var(--line);color:var(--text);border-radius:10px;}
[data-baseweb="popover"] ul,[data-baseweb="menu"]{background:#0F211B;border:1px solid var(--line2);}
[role="option"]:hover{background:rgba(43,224,128,.12)!important;}
[data-baseweb="input"],[data-baseweb="base-input"]{background:#0F211B;border-color:var(--line);border-radius:10px;}
[data-baseweb="input"] input,[data-baseweb="base-input"] input,textarea{color:var(--text)!important;font-family:var(--mono);}
[data-testid="stSlider"] [role="slider"]{background:var(--green);border:2px solid #0A1411;box-shadow:0 0 10px rgba(43,224,128,.6);}
[data-baseweb="slider"]>div>div{background:#173A2E;}
[data-baseweb="slider"]>div>div>div{background:var(--green);}
[data-testid="stSliderTickBarMin"],[data-testid="stSliderTickBarMax"]{color:var(--dim);font-family:var(--mono);font-size:10px;}
[data-testid="stToggle"] [aria-checked="true"]{background:var(--green)!important;}
[data-testid="stToggle"] input:checked+div{background:var(--green)!important;}
[data-testid="stToggle"] label p{font-size:12.5px;}
[data-baseweb="tab-list"]{gap:4px;border-bottom:1px solid var(--line);background:transparent;}
button[data-baseweb="tab"]{font-family:var(--mono);font-size:11.5px;letter-spacing:.1em;text-transform:uppercase;color:var(--mut);background:transparent;}
button[data-baseweb="tab"][aria-selected="true"]{color:var(--green);}
[data-baseweb="tab-highlight"]{background:var(--green);}
[data-testid="stExpander"]{background:#0E1B16;border:1px solid var(--line);border-radius:12px;}
[data-testid="stExpander"] summary p{font-family:var(--mono);font-size:12px;color:var(--mut);letter-spacing:.06em;}
label p{font-size:12.5px;color:var(--mut);}
.stMultiSelect [data-baseweb="tag"]{background:#173A2E;}
[data-testid="stAlert"]{border-radius:12px;border:1px solid var(--line2);background:#0F211B;color:var(--text);}
hr{border-color:var(--line);}
.stCaption,small{color:var(--dim)!important;}
@media (max-width:1100px){
 [data-testid="stHorizontalBlock"]{flex-wrap:wrap;}
 [data-testid="column"],[data-testid="stColumn"]{min-width:300px;flex:1 1 300px;}
}
button:focus-visible,input:focus-visible,[role="slider"]:focus-visible{outline:2px solid var(--green)!important;outline-offset:2px;}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)
mpl.rcParams.update({"font.family":"DejaVu Sans","text.color":TEXT,"axes.labelcolor":MUT,
    "xtick.color":DIM,"ytick.color":DIM,"axes.edgecolor":LINE,"font.size":8,
    "savefig.facecolor":BG2,"figure.facecolor":BG2})

# ================================================================ ENGINE ====
def _ss(s): s=np.clip(s,0.0,1.0); return s*s*s*(s*(6*s-15)+10)
def _seg(u,a,b): return np.clip((u-a)/(b-a),0.0,1.0)
def _ease(s,safe):
    s=np.clip(s,0.0,1.0)
    return _ss(s) if safe else np.clip(s*1.30,0.0,1.0)**0.55
def _smooth(a):
    k=np.array([1.,2.,3.,2.,1.]); k/=k.sum()
    return np.convolve(np.pad(a,(2,2),mode="edge"),k,mode="valid")
def _grad2(y): return _smooth(np.gradient(np.gradient(y,DT),DT))
def _ik(ax,ay,bx,by,l1,l2,bend):
    dx=bx-ax; dy=by-ay; d=np.hypot(dx,dy); d=np.clip(d,1e-6,l1+l2-1e-4)
    a=np.arccos(np.clip((l1*l1+d*d-l2*l2)/(2*l1*d),-1,1))
    ang=np.arctan2(dy,dx)+bend*a
    return ax+l1*np.cos(ang), ay+l1*np.sin(ang)
def _clamp_reach(ax,ay,bx,by,L):
    dx=bx-ax; dy=by-ay; d=np.hypot(dx,dy)+1e-9; f=np.minimum(1.0,L/d)
    return ax+dx*f, ay+dy*f
def _edges(mask,min_gap=0.8):
    m=mask & ~np.concatenate(([False],mask[:-1]))
    idx=np.flatnonzero(m); out=[]; last=-1e9
    for i in idx:
        if (i-last)*DT>=min_gap: out.append(int(i)); last=i
    return out
def _J(x,y): return np.stack([x,y],axis=1)
def grade_of(s): return "A" if s>=85 else "B" if s>=70 else "C" if s>=55 else "D" if s>=40 else "E"
GRADE_L={"A":"Proficient","B":"Competent","C":"Developing","D":"At-risk","E":"Unsafe"}

def compute_scores(res,end):
    sl=slice(0,end+1)
    fs=res["F_spine"][sl]; sh=res["shear"][sl]
    flex=res["flex"][sl]; reach=res["reach"][sl]; tw=res["twist"][sl]
    jerk=res["jerk"][sl]; pm=res["pmult"]
    peak=float(fs.max()); mean=float(fs.mean())
    ev=[e for e in res["events"] if e["tick"]<=end]
    nw=sum(1 for e in ev if e["sev"]=="warn"); nh=sum(1 for e in ev if e["sev"]=="hard")
    stopped = res["estop"]>=0 and end>=res["estop"]
    subs={
      "Peak":   float(np.clip((6400-peak)/(6400-2200),0,1)*100),
      "Mean":   float(np.clip((4200-mean)/(4200-1600),0,1)*100),
      "Posture":float(np.clip((60-flex.max())/(60-18),0,1)*100),
      "Close":  float(np.clip((0.55-reach.max())/(0.55-0.16),0,1)*100),
      "Smooth": float(np.clip(1-np.sqrt(np.mean(jerk**2))/12.0,0,1)*100),
      "Twist":  float(np.clip((40-tw.max())/40.0,0,1)*100),
      "Comfort":float(np.clip((300-sh.max())/300.0,0,1)*100),
      "Viol.":  float(max(0.0,100-18*nw-35*nh)),
    }
    w={"Peak":.26,"Mean":.10,"Posture":.20,"Close":.12,"Smooth":.14,"Twist":.06,"Comfort":.06,"Viol.":.06}
    score=sum(subs[k]*w[k] for k in w)
    if stopped: score=min(score,24.0)
    if stopped or peak>6400: risk="Critical"
    elif peak>SPINE_WARN*pm or nh>0: risk="High"
    elif peak>2800 or nw>2: risk="Moderate"
    else: risk="Low"
    conf=float(np.clip(0.92-(0.10 if res["noise"] else 0)-(0.08 if res["fault"]>=0 else 0)-0.015*nw,0.55,0.95))
    return dict(score=round(score,1),grade=grade_of(score),risk=risk,subs=subs,peak=peak,
                mean=mean,nwarn=nw,nhard=nh,conf=conf,stopped=stopped,
                review=risk in ("High","Critical"))

@st.cache_data(max_entries=64,show_spinner=False)
def simulate(p):
    tech,mass,assist,tempo,height,grip,bed_h,gap,seed,noise,pmult,fault_at=p
    rng=np.random.default_rng(seed)
    safe = tech=="squat"
    D=12.0/tempo; N=int(round(D/DT)); t=np.arange(N)*DT; u=t/D
    phase=np.clip(np.searchsorted(np.array([.10,.40,.62,.88]),u,side="right"),0,4)
    be=1.72; cx=be+gap; seat_b=bed_h+0.045; seat_c=0.505; h_stand=0.94
    lift=_seg(u,.10,.40); piv=_seg(u,.40,.62); low=_seg(u,.62,.88)
    act=_ss(_seg(u,.08,.16))-_ss(_seg(u,.86,.94))
    pivw=_ss(_seg(u,.40,.46))-_ss(_seg(u,.58,.66))
    el=_ease(lift,safe); ep=_ease(piv,safe); eo=_ease(low,safe)
    hx=(be-0.10)+0.26*el+(cx-(be+0.16))*ep-0.02*eo
    hy=seat_b+(h_stand-seat_b)*el+(seat_c-h_stand)*eo+(0.03 if safe else 0.015)*np.sin(np.pi*piv)
    bump=np.zeros(N); grip_eff=np.full(N,grip)
    if fault_at>=0:
        bump=np.exp(-((t-fault_at)/0.35)**2)
        hy=hy-0.05*bump; grip_eff=grip*(1-0.8*bump)
    if not safe:
        hy=hy+0.012*np.sin(2*np.pi*3.3*u)*act
        hu,hw,ha=(0.30,0.018,0.035) if tech=="stoop" else (0.52,0.020,0.028)
        hy=hy+ha*np.exp(-((u-hu)/hw)**2)
    ay=_grad2(hy); ax=_grad2(hx); jerk=_smooth(np.gradient(ay,DT))
    dyn=np.clip(1+ay/G,0.5,1.7)
    seat=np.clip(1-_ss(_seg(u,.10,.20))+_ss(_seg(u,.80,.88)),0,1)
    nF=rng.normal(0,7,N) if noise else np.zeros(N)
    F_tot=np.maximum(0.0,mass*G*(1-seat)*dyn+nF)
    alpha=(assist/100.0)*(_ss(_seg(u,.09,.16))-_ss(_seg(u,.86,.93)))
    alpha=np.clip(alpha+0.45*bump,0,0.9)
    F_dem=F_tot*alpha
    F_robot=np.minimum(F_dem,ROBOT_MAX); F_hand=F_tot-F_robot
    if safe: fb,fa,rb,ra,tmax=6.,10.,0.14,0.02,4.
    elif tech=="stoop": fb,fa,rb,ra,tmax=12.,44.,0.40,0.08,18.
    else: fb,fa,rb,ra,tmax=10.,40.,0.36,0.07,38.
    flex=fb+fa*act; reach=rb+ra*act; twist=tmax*pivw
    fr=np.radians(flex); M_cg=58+(height-1.5)*70; M_u=0.46*M_cg
    d_t=0.24*np.sin(fr); d_l=reach+0.08
    F_spine=(M_u*G*d_t+F_hand*d_l)/0.07+(M_u*G+F_hand)*np.cos(fr)+0.5*nF
    shear=mass*np.abs(ax)*(seat>0.05)*0.9+0.15*F_hand*pivw+260*bump+0.3*np.abs(nF)
    hr=70+30*np.clip(F_spine/6400,0,1.2)+18*bump+2*np.sin(2*np.pi*0.23*t)
    hard=(F_spine>SPINE_HARD)|(shear>SHEAR_HARD)
    estop=int(np.flatnonzero(hard)[0]) if hard.any() else -1
    end=estop if estop>=0 else N-1
    events=[]
    def add(code,sev,mask,fmt):
        for i in _edges(mask):
            if i>end: continue
            events.append(dict(tick=i,t=round(i*DT,2),sev=sev,code=code,msg=fmt(i)))
    add("SPINE_ACTION","warn",F_spine>SPINE_WARN*pmult,lambda i:f"L5/S1 {F_spine[i]:.0f} N exceeds {SPINE_WARN*pmult:.0f} N action limit")
    add("SPINE_CEILING","hard",F_spine>SPINE_HARD,lambda i:f"L5/S1 {F_spine[i]:.0f} N breaches 6400 N ceiling")
    add("SHEAR","warn",shear>SHEAR_WARN*pmult,lambda i:f"Seat shear {shear[i]:.0f} N over {SHEAR_WARN*pmult:.0f} N")
    add("SHEAR_HARD","hard",shear>SHEAR_HARD,lambda i:f"Seat shear {shear[i]:.0f} N breaches 400 N")
    add("FLEXION","warn",flex>FLEX_WARN,lambda i:f"Spine flexion {flex[i]:.0f}° over 45° policy")
    add("GRIP","warn",F_hand>grip_eff*620,lambda i:f"Hand force {F_hand[i]:.0f} N exceeds grip capacity {grip_eff[i]*620:.0f} N")
    add("ROBOT_SAT","warn",F_dem>ROBOT_MAX,lambda i:f"Robot demand {F_dem[i]:.0f} N saturates 900 N actuator")
    if fault_at>=0: add("SLIP","warn",bump>0.5,lambda i:"Grip slip detected — robot stabilizing patient")
    events.sort(key=lambda e:e["tick"])
    cues=[dict(tick=0,sev="info",text="Align chair · lock brakes · explain the move")]
    li=int(0.10*N)
    cues.append(dict(tick=li,sev="good" if safe else "warn",
        text="Hinge at hips · knees bent · load close" if safe else "Stoop detected — spinal load rising"))
    if assist>0: cues.append(dict(tick=int(0.125*N),sev="good",text=f"Robot sharing {assist:.0f}% of load — guide, don't muscle"))
    fx=np.flatnonzero(flex>FLEX_WARN)
    if len(fx): cues.append(dict(tick=int(fx[0]),sev="warn",text=f"Bend your knees — spine flexion {flex[fx[0]]:.0f}°"))
    rx=np.flatnonzero(reach>0.42)
    if len(rx): cues.append(dict(tick=int(rx[0]),sev="warn",text="Step closer — the load is away from your spine"))
    if not safe: cues.append(dict(tick=int((0.30 if tech=="stoop" else 0.52)*N),sev="warn",text="Ease the lift — acceleration spike"))
    cues.append(dict(tick=int(0.41*N),sev="info",text="Pivot with your feet — don't twist the spine"))
    if tmax>20: cues.append(dict(tick=int(0.50*N),sev="warn",text=f"Trunk twist {twist.max():.0f}° — step around instead"))
    cues.append(dict(tick=int(0.63*N),sev="info",text="Control the descent — aim for seat centre"))
    if fault_at>=0: cues.append(dict(tick=int(fault_at/DT),sev="bad",text="Grip slip — robot catching the patient"))
    if estop>=0: cues.append(dict(tick=estop,sev="bad",text="E-STOP — force ceiling breached · technique unsafe"))
    cues.append(dict(tick=N-1,sev="good",text="Transfer complete — check seating depth & footrests"))
    cues.sort(key=lambda c:c["tick"])
    # ---- joints -------------------------------------------------------------
    stand=_ss(_seg(u,.12,.32))-_ss(_seg(u,.68,.86))
    ta=np.radians(4*stand-6*(1-stand)+9*act)
    p_hip=_J(hx,hy); p_sho=_J(hx+0.52*np.sin(ta),hy+0.52*np.cos(ta))
    p_head=_J(p_sho[:,0]+0.14*np.sin(ta),p_sho[:,1]+0.14*np.cos(ta))
    fx0=be+0.28; fx1=cx+0.26
    footx=fx0+(fx1-fx0)*_ss(piv)+0.05*np.sin(4*np.pi*piv)*pivw
    footy=0.04*np.abs(np.sin(4*np.pi*piv))*pivw
    kx,ky=_ik(hx,hy,footx,footy,0.46,0.46,1)
    k2x,k2y=_ik(hx,hy,footx-0.07,footy,0.46,0.46,1)
    hrx,hry=_clamp_reach(p_sho[:,0],p_sho[:,1],hx+0.12,hy-0.14,0.51)
    ex,ey=_ik(p_sho[:,0],p_sho[:,1],hrx,hry,0.26,0.26,-1)
    pat={"hip":p_hip,"sho":p_sho,"head":p_head,"kne":_J(kx,ky),"foot":_J(footx,footy),
         "kne2":_J(k2x,k2y),"foot2":_J(footx-0.07,footy),"elb":_J(ex,ey),"hand":_J(hrx,hry)}
    gx=hx-0.06; gy=hy+0.16
    crouch={"squat":0.22,"stoop":0.05,"twist":0.09}[tech]
    ch_y=0.53*height-crouch*act
    cs_x=gx-reach-0.05; cs_y=ch_y+0.55*np.cos(fr); ch_x=cs_x-0.55*np.sin(fr)
    ca_x=ch_x-0.03; ca_y=np.full(N,0.02)
    lseg=0.27*height
    ckx,cky=_ik(ch_x,ch_y,ca_x,ca_y,lseg,lseg,1)
    hcx,hcy=_clamp_reach(cs_x,cs_y,gx,gy,0.59)
    cex,cey=_ik(cs_x,cs_y,hcx,hcy,0.30,0.30,-1)
    cg={"ank":_J(ca_x,ca_y),"kne":_J(ckx,cky),"hip":_J(ch_x,ch_y),"sho":_J(cs_x,cs_y),
        "head":_J(cs_x+0.15*np.sin(fr),cs_y+0.15*np.cos(fr)),"elb":_J(cex,cey),"hand":_J(gx,gy)}
    ra_x=hx+0.42; rh_y=0.96+0.015*np.sin(2*np.pi*0.4*t); rh_x=ra_x+0.02
    rs_x=rh_x-0.048; rs_y=rh_y+0.548
    rkx,rky=_ik(rh_x,rh_y,ra_x,np.full(N,0.02),0.49,0.49,-1)
    g2x,g2y=hx+0.10,hy+0.14
    rrx,rry=_clamp_reach(rs_x,rs_y,g2x,g2y,0.59)
    rex,rey=_ik(rs_x,rs_y,rrx,rry,0.30,0.30,1)
    rb={"ank":_J(ra_x,np.full(N,0.02)),"kne":_J(rkx,rky),"hip":_J(rh_x,rh_y),"sho":_J(rs_x,rs_y),
        "head":_J(rs_x-0.013,rs_y+0.15),"elb":_J(rex,rey),"hand":_J(g2x,g2y)}
    res=dict(t=t,u=u,phase=phase,N=N,D=D,tech=tech,mass=mass,assist=assist,pmult=pmult,
        noise=bool(noise),fault=fault_at,estop=estop,end=end,events=events,cues=cues,
        F_spine=F_spine,F_hand=F_hand,F_robot=F_robot,shear=shear,flex=flex,reach=reach,
        twist=twist,jerk=jerk,hr=hr,pat=pat,cg=cg,rb=rb,hip=p_hip,params=p)
    res["full"]=compute_scores(res,end)
    return res

# ================================================================= AUDIT ====
AF=["seq","ts","actor","role","action","target","detail"]
def _canon(e): return json.dumps({k:e[k] for k in AF},sort_keys=True,separators=(",",":"))
def audit_append(action,target,detail):
    a=st.session_state.audit
    prev=a[-1]["hash"] if a else "0"*64
    role=st.session_state.get("role","Clinician")
    e=dict(seq=len(a)+1,ts=datetime.now().isoformat(timespec="seconds"),
           actor=ACTOR[role],role=role,action=action,target=target,detail=detail)
    e["prev"]=prev; e["hash"]=hashlib.sha256((prev+_canon(e)).encode()).hexdigest()
    a.append(e)
def audit_verify():
    prev="0"*64
    for e in st.session_state.audit:
        h=hashlib.sha256((prev+_canon(e)).encode()).hexdigest()
        if h!=e["hash"] or e["prev"]!=prev: return False,e["seq"]
        prev=e["hash"]
    return True,-1

# ============================================================ SEED DATA =====
@st.cache_data(show_spinner=False)
def seed_history():
    rng=np.random.default_rng(42)
    techs=["squat","squat","squat","stoop","twist","squat"]
    out=[]; now=datetime.now()
    for i in range(28):
        tr=TRAINEES[i%len(TRAINEES)]
        tech=techs[i%len(techs)]
        mass=float(rng.integers(52,108)); assist=float(rng.choice([0,20,35,50]))
        if i in (2,9,17): tech,mass,assist="stoop",float(rng.integers(92,112)),0.0
        tempo=float(rng.uniform(0.85,1.25)); height=float(rng.uniform(1.55,1.90))
        grip=float(rng.uniform(0.55,0.95)); bed=float(rng.uniform(0.50,0.70))
        gap=float(rng.uniform(0.55,1.00)); sd=int(100+i)
        p=(tech,mass,assist,tempo,height,grip,bed,gap,sd,True,1.0,-1.0)
        r=simulate(p); f=r["full"]
        ts=now-timedelta(hours=float(rng.uniform(2,14*24)))
        status="pending" if (f["review"] and i in (2,9,17)) else ("approved" if rng.random()<0.7 else "coaching")
        out.append(dict(id=f"RUN-{2400+i}",ts=ts,trainee=tr[0],role=tr[1],unit=tr[2],
            tech=tech,mass=mass,assist=assist,seed=sd,params=p,score=f["score"],grade=f["grade"],
            risk=f["risk"],peak=f["peak"],viol=f["nwarn"]+f["nhard"],
            dur=round((r["end"]+1)*DT,1),estop=r["estop"]>=0,status=status,source="seeded",note=""))
    out.sort(key=lambda e:e["ts"],reverse=True)
    return out

def init_state():
    ss=st.session_state
    if "history" in ss: return
    ss.history=[dict(e) for e in seed_history()]
    ss.audit=[]; ss.frame=0; ss.playing=True; ss.estop_user=False; ss.fault_at=-1.0
    ss.sim_hash=None; ss.results=None; ss.logged=set(); ss.completed=False
    ss.hold=0; ss.run_seq=1; ss.undo=None; ss.tamper_backup=None; ss.verify=None; ss.gif=None
    audit_append("SESSION_START","app","LiftAssist trainer opened · demo profile · CPU")
    audit_append("DATASET_SEEDED","synthetic-ward","28 synthetic transfer sessions generated · seed 42 · no PHI")
    audit_append("POLICY_LOADED","safety-envelope","NIOSH-inspired 3400/6400 N · shear 250/400 N · robot 900 N · flexion 45°")
    audit_append("MODEL_REGISTRY","wbc-baseline","Controller: scripted whole-body baseline · MuJoCo/PPO pipeline offline · hardware stub only")
    audit_append("REVIEW_PENDING","queue","3 high-risk seeded runs routed to clinician review")

# ============================================================ HTML HELPERS ==
def esc(s): return _html.escape(str(s))
def chip(txt,kind=""): return f'<span class="chip {kind}">{esc(txt)}</span>'
def risk_chip(r): return chip(r,{"Low":"g","Moderate":"a","High":"a","Critical":"r"}.get(r,""))
def status_chip(s):
    m={"pending":("a","PENDING REVIEW"),"approved":("g","APPROVED"),"coaching":("c","COACHING"),"rejected":("r","REJECTED")}
    k,t=m.get(s,("",""+str(s))); return chip(t,k)
def tech_chip(t):
    n={"squat":"Squat + robot","stoop":"Stoop lift","twist":"Twist lift"}[t]
    return f'<span class="chip" style="color:{TECH_C[t]};border-color:{TECH_C[t]}66">{n}</span>'
def kpi(l,v,s="",tone=""): return f'<div class="kpi"><div class="l">{esc(l)}</div><div class="v">{v}</div><div class="s {tone}">{s}</div></div>'
def sbar(label,val,color):
    return f'<div class="bar"><span style="min-width:44px">{label}</span><span class="tr"><i style="width:{val:.0f}%;background:{color}"></i></span><span>{val:.0f}</span></div>'
def disp_name(e):
    if st.session_state.get("pii",False):
        names=[t[0] for t in TRAINEES]
        idx=names.index(e["trainee"]) if e["trainee"] in names else 0
        return f"Trainee-{idx+1:02d}"
    return e["trainee"]

# ============================================================ PLOTLY ========
def lay(fig,h=300,title=None):
    fig.update_layout(height=h,margin=dict(l=44,r=16,t=34 if title else 14,b=36),
        paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(12,24,20,0.55)",
        font=dict(family="IBM Plex Mono, monospace",size=11,color=MUT),
        title=dict(text=title,font=dict(size=12,color=BONE)) if title else None,
        legend=dict(bgcolor="rgba(13,26,21,0.7)",bordercolor=LINE,borderwidth=1,font=dict(size=10)),
        hoverlabel=dict(bgcolor=SURF2,bordercolor=LINE2,font=dict(color=TEXT,size=11)))
    fig.update_xaxes(gridcolor="rgba(30,77,60,0.35)",zerolinecolor=LINE)
    fig.update_yaxes(gridcolor="rgba(30,77,60,0.35)",zerolinecolor=LINE)
    return fig
PCFG={"displayModeBar":False}

def fig_forces(panels,h=340):
    fig=go.Figure()
    for pn in panels:
        r=pn["res"]; e=r["end"]; t=r["t"][:e+1]; c=pn["color"]
        fig.add_trace(go.Scatter(x=t,y=r["F_spine"][:e+1],name=f"L5/S1 · {pn['label']}",line=dict(color=c,width=2.4)))
        fig.add_trace(go.Scatter(x=t,y=r["F_hand"][:e+1],name=f"Hand · {pn['label']}",line=dict(color=BLUE,width=1.2),opacity=.75))
        fig.add_trace(go.Scatter(x=t,y=r["F_robot"][:e+1],name=f"Robot · {pn['label']}",line=dict(color=CYAN,width=1.4,dash="dot"),opacity=.85))
        for ev in r["events"]:
            fig.add_trace(go.Scatter(x=[ev["t"]],y=[r["F_spine"][ev["tick"]]],mode="markers",
                marker=dict(symbol="x",size=9,color=RED if ev["sev"]=="hard" else AMBER),
                name=ev["code"],hovertext=f"{ev['t']}s · {ev['msg']}",showlegend=False))
    fig.add_hline(y=SPINE_WARN,line_dash="dash",line_color=AMBER,annotation_text="3400 N action limit",annotation_font_color=AMBER)
    fig.add_hline(y=SPINE_HARD,line_dash="dash",line_color=RED,annotation_text="6400 N ceiling",annotation_font_color=RED)
    fig.update_xaxes(title_text="transfer time (s)"); fig.update_yaxes(title_text="force (N)")
    return lay(fig,h)
def fig_posture(panels,h=300):
    fig=go.Figure()
    for pn in panels:
        r=pn["res"]; e=r["end"]; t=r["t"][:e+1]
        fig.add_trace(go.Scatter(x=t,y=r["flex"][:e+1],name=f"Spine flexion · {pn['label']}",line=dict(color=pn["color"],width=2.2)))
        fig.add_trace(go.Scatter(x=t,y=r["reach"][:e+1],name=f"Load reach · {pn['label']}",yaxis="y2",line=dict(color=pn["color"],width=1.4,dash="dot")))
    fig.add_hline(y=FLEX_WARN,line_dash="dash",line_color=AMBER,annotation_text="45° policy",annotation_font_color=AMBER)
    fig.update_layout(yaxis2=dict(overlaying="y",side="right",title="reach (m)",gridcolor="rgba(0,0,0,0)",
        tickfont=dict(color=DIM),title_font=dict(color=DIM)))
    fig.update_xaxes(title_text="transfer time (s)"); fig.update_yaxes(title_text="flexion (°)")
    return lay(fig,h)
def fig_subs(panels,h=300):
    cats=list(panels[0]["res"]["full"]["subs"].keys()); fig=go.Figure()
    for pn in panels:
        s=pn["res"]["full"]["subs"]
        fig.add_trace(go.Bar(x=cats,y=[s[k] for k in cats],name=pn["label"],marker_color=pn["color"],
            text=[f"{s[k]:.0f}" for k in cats],textposition="outside",textfont=dict(size=9,color=MUT)))
    fig.update_layout(barmode="group"); fig.update_yaxes(range=[0,112],title="sub-score")
    return lay(fig,h)
def fig_trend(hist):
    fig=go.Figure()
    for tech in ["squat","stoop","twist"]:
        rows=sorted([e for e in hist if e["tech"]==tech],key=lambda e:e["ts"])
        if not rows: continue
        fig.add_trace(go.Scatter(x=[e["ts"] for e in rows],y=[e["score"] for e in rows],
            mode="lines+markers",name={"squat":"Squat + robot","stoop":"Stoop","twist":"Twist"}[tech],
            line=dict(color=TECH_C[tech],width=1.6),marker=dict(size=7),
            hovertext=[f"{disp_name(e)} · {e['id']} · peak {e['peak']:.0f} N" for e in rows]))
    fig.add_hline(y=70,line_dash="dash",line_color=CYAN,annotation_text="competency threshold",annotation_font_color=CYAN)
    fig.update_yaxes(range=[0,105],title="technique score")
    return lay(fig,300)
def fig_riskscatter(hist):
    fig=go.Figure(); sym={"squat":"circle","stoop":"x","twist":"diamond"}
    for risk in ["Low","Moderate","High","Critical"]:
        rows=[e for e in hist if e["risk"]==risk]
        if not rows: continue
        fig.add_trace(go.Scatter(x=[e["mass"] for e in rows],y=[e["peak"] for e in rows],mode="markers",
            name=risk,marker=dict(size=10,color=RISK_C[risk],symbol=[sym[e["tech"]] for e in rows],
            line=dict(width=1,color=BG)),hovertext=[f"{e['id']} · {e['tech']} · {e['score']:.0f}/100" for e in rows]))
    fig.add_hline(y=SPINE_WARN,line_dash="dash",line_color=AMBER)
    fig.add_hline(y=SPINE_HARD,line_dash="dash",line_color=RED)
    fig.update_xaxes(title="patient mass (kg)"); fig.update_yaxes(title="peak L5/S1 (N)")
    return lay(fig,300)
def fig_detail(r):
    e=r["end"]; t=r["t"][:e+1]; fig=go.Figure()
    fig.add_trace(go.Scatter(x=t,y=r["F_spine"][:e+1],name="L5/S1",line=dict(color=TECH_C[r["tech"]],width=2.2)))
    fig.add_trace(go.Scatter(x=t,y=r["F_hand"][:e+1],name="hand",line=dict(color=BLUE,width=1.2)))
    fig.add_trace(go.Scatter(x=t,y=r["F_robot"][:e+1],name="robot",line=dict(color=CYAN,width=1.3,dash="dot")))
    fig.add_hline(y=SPINE_WARN,line_dash="dash",line_color=AMBER)
    fig.add_hline(y=SPINE_HARD,line_dash="dash",line_color=RED)
    return lay(fig,240)

# ======================================================= MATPLOTLIB VIEW ====
PAT_SEGS=[("hip","sho",7,1),("sho","head",4,1),("hip","kne",6,1),("kne","foot",6,1),
          ("hip","kne2",5,.45),("kne2","foot2",5,.45),("sho","elb",5,1),("elb","hand",5,1)]
CG_SEGS=[("hip","sho",7,1),("sho","head",4,1),("hip","kne",6,1),("kne","ank",6,1),
         ("sho","elb",5,1),("elb","hand",5,1)]

def _skel(ax,segs,color,jcolor,dyn_torso=False):
    lines=[]
    for a,b,lw,al in segs:
        ln,=ax.plot([],[],color=color,lw=lw,alpha=al,solid_capstyle="round",zorder=4)
        lines.append((ln,a,b,dyn_torso and a=="hip" and b=="sho"))
    hd,=ax.plot([],[],marker="o",ms=12,color=color,mec=BG2,mew=1.5,ls="",zorder=5)
    jd,=ax.plot([],[],marker="o",ms=3,color=jcolor,ls="",alpha=.9,zorder=5)
    return dict(lines=lines,head=hd,joints=jd)

def _upd_skel(sk,J,k,spine_color=None):
    for ln,a,b,dyn in sk["lines"]:
        A=J[a][k]; B=J[b][k]; ln.set_data([A[0],B[0]],[A[1],B[1]])
        if dyn and spine_color: ln.set_color(spine_color)
    H=J["head"][k]; sk["head"].set_data([H[0]],[H[1]])
    pts=[J[n][k] for n in J if n!="head"]
    sk["joints"].set_data([p[0] for p in pts],[p[1] for p in pts])

def _ecg(ph):
    g=lambda c,w,a: a*np.exp(-((ph-c)/w)**2)
    return g(.18,.030,.14)+g(.30,.012,-.12)+g(.335,.011,1.0)+g(.37,.014,-.24)+g(.56,.05,.30)
SEV_C={"info":CYAN,"good":GREEN,"warn":AMBER,"bad":RED}

def _scene_static(ax,bed_h,gap,grid,mass):
    ax.set_facecolor(BG2); ax.set_xlim(0,4.3); ax.set_ylim(0,2.35)
    ax.set_aspect("equal",adjustable="box")
    ax.tick_params(labelsize=6.5,length=2)
    ax.set_xticks([0,1,2,3,4]); ax.set_yticks([0,0.5,1,1.5,2])
    for s in ax.spines.values(): s.set_color(LINE)
    if grid:
        ax.grid(True,alpha=.08,color=GREEN,lw=.5)
        ax.add_patch(Rectangle((1.30,0.0),2.0,2.12,fill=False,ls=(0,(4,3)),ec=LINE2,lw=1,alpha=.7))
        ax.text(2.30,2.16,"SUPERVISED WORKSPACE",ha="center",fontsize=6,color=DIM,family="monospace")
    ax.axhline(0,color=LINE2,lw=1.6)
    be=1.72; cx=be+gap
    ax.add_patch(Rectangle((0.15,0.16),1.57,bed_h-0.16,fc="#122A22",ec=LINE2,lw=1.2))
    ax.add_patch(FancyBboxPatch((0.15,bed_h-0.06),1.57,0.10,boxstyle="round,pad=0.015",fc="#D9CFB6",ec="#B7AD96",lw=1))
    ax.add_patch(FancyBboxPatch((0.22,bed_h+0.03),0.34,0.09,boxstyle="round,pad=0.02",fc=BONE,ec="#B7AD96",lw=1))
    for lx in (0.22,1.62): ax.plot([lx,lx],[0,0.16],color=LINE2,lw=2.4)
    ax.text(0.93,0.055,"BED",ha="center",fontsize=6.5,color=DIM,family="monospace")
    ax.text(0.93,bed_h+0.17,f"DUMMY · {mass:.0f} kg",ha="center",fontsize=6.5,color=MUT,family="monospace")
    ax.add_patch(FancyBboxPatch((cx-0.26,0.42),0.52,0.085,boxstyle="round,pad=0.012",fc="#1C3A4A",ec="#2E5B74",lw=1.2))
    ax.add_patch(FancyBboxPatch((cx+0.19,0.46),0.09,0.62,boxstyle="round,pad=0.012",fc="#1C3A4A",ec="#2E5B74",lw=1.2))
    for lx in (cx-0.20,cx+0.20):
        ax.plot([lx,lx],[0.07,0.42],color="#2E5B74",lw=2.2)
        ax.add_patch(Circle((lx,0.055),0.045,fc="#0C1814",ec="#2E5B74",lw=1.2))
    ax.text(cx,0.14,"CHAIR",ha="center",fontsize=6.5,color=DIM,family="monospace")
    ax.plot([3.75,3.75],[0.05,1.32],color=LINE2,lw=2)
    ax.plot([3.60,3.90],[0.05,0.05],color=LINE2,lw=2)
    ax.add_patch(Rectangle((3.45,1.32),0.62,0.42,fc="#08120E",ec=GREEN,lw=1,alpha=.95))

def build_view(mode,panels,tog,ghosts,bed_h,gap,mass):
    cmp_=len(panels)>1
    fig=Figure(figsize=(11.6,6.4 if cmp_ else 7.0),dpi=100)
    FigureCanvasAgg(fig)
    gs=fig.add_gridspec(2,2 if cmp_ else 1,height_ratios=[2.05 if cmp_ else 2.3,1.0],
        left=.045,right=.99,top=.90,bottom=.09,hspace=.46,wspace=.10)
    ctx=dict(fig=fig,panels=[],tog=tog)
    for i,pn in enumerate(panels):
        ax=fig.add_subplot(gs[0,i])
        _scene_static(ax,bed_h,gap,tog["grid"],mass)
        A=dict(ax=ax,res=pn["res"],label=pn["label"],color=pn["color"])
        A["pat"]=dict(skel=_skel(ax,PAT_SEGS,BONE,"#C9BFA6"),J=pn["res"]["pat"])
        A["cg"]=dict(skel=_skel(ax,CG_SEGS,GREEN,GREEN,dyn_torso=True),J=pn["res"]["cg"])
        rbs=_skel(ax,CG_SEGS,CYAN,MAGENTA)
        rbs["head"].set_marker("s"); rbs["head"].set_markersize(10)
        A["rb"]=dict(skel=rbs,J=pn["res"]["rb"])
        A["beam"],=ax.plot([],[],color=CYAN,lw=2,alpha=.8,zorder=3)
        A["beamg"],=ax.plot([],[],color=CYAN,lw=7,alpha=.12,zorder=3)
        A["trail"],=ax.plot([],[],color=BONE,lw=1.4,alpha=.35,zorder=2)
        A["vec_h"],=ax.plot([],[],color=BLUE,lw=2.4,alpha=.9,zorder=6)
        A["vec_ht"],=ax.plot([],[],marker="^",ms=5,color=BLUE,ls="",zorder=6)
        A["vec_w"],=ax.plot([],[],color=BONE,lw=2,alpha=.7,zorder=6)
        A["vec_wt"],=ax.plot([],[],marker="v",ms=5,color=BONE,ls="",alpha=.7,zorder=6)
        A["vec_r"],=ax.plot([],[],color=CYAN,lw=2.4,alpha=.9,zorder=6)
        A["vec_rt"],=ax.plot([],[],marker="^",ms=5,color=CYAN,ls="",zorder=6)
        A["ecg_xs"]=np.linspace(3.49,4.03,64)
        A["ecg"],=ax.plot([],[],color=GREEN,lw=1.1,zorder=6)
        A["hr_t"]=ax.text(3.76,1.79,"",ha="center",fontsize=6.5,color=GREEN,family="monospace")
        A["phase_t"]=ax.text(.015,.975,"",transform=ax.transAxes,va="top",fontsize=8.5,family="monospace",
            fontweight="bold",bbox=dict(boxstyle="round,pad=0.35",fc="#0B1613",ec=LINE2,alpha=.92))
        A["cue_t"]=ax.text(.5,.03,"",transform=ax.transAxes,ha="center",fontsize=8,family="monospace",
            color=TEXT,zorder=8)
        A["vts"]=[ax.text(.985,.975-0.052*j,"",transform=ax.transAxes,ha="right",va="top",
            fontsize=8,family="monospace",fontweight="bold") for j in range(5)]
        A["estop_patch"]=ax.add_patch(Rectangle((0,0),4.3,2.35,fc=RED,alpha=.10,visible=False,zorder=7))
        A["estop_t"]=ax.text(.5,.56,"",ha="center",va="center",fontsize=15,family="monospace",fontweight="bold",
            color="#FFFFFF",visible=False,zorder=9,
            bbox=dict(boxstyle="round,pad=0.6",fc="#8E1622",ec=RED,lw=2,alpha=.96))
        A["ghost"]=None
        if ghosts.get(i) is not None:
            gsk=_skel(ax,CG_SEGS,GREEN,GREEN)
            for ln,_,_,_ in gsk["lines"]: ln.set_alpha(.16); ln.set_linewidth(3)
            gsk["head"].set_alpha(.16); gsk["joints"].set_alpha(.10)
            A["ghost"]=dict(skel=gsk,J=ghosts[i]["cg"])
        ctx["panels"].append(A)
    fax=fig.add_subplot(gs[1,:]); ctx["fax"]=fax
    fax.set_facecolor(BG2)
    D=panels[0]["res"]["D"]
    ymax=max(7600,max(p["res"]["F_spine"].max() for p in panels)*1.05)
    fax.set_xlim(0,D*1.24); fax.set_ylim(0,ymax)
    fax.tick_params(labelsize=7)
    fax.set_xlabel("transfer time (s)",fontsize=8); fax.set_ylabel("force (N)",fontsize=8)
    bounds=[0,.10,.40,.62,.88,1.0]
    for j in range(5):
        fax.axvspan(bounds[j]*D,bounds[j+1]*D,color=PHASE_C[j],alpha=.045)
        fax.text((bounds[j]+bounds[j+1])/2*D,ymax*.965,PHASE_NAMES[j],ha="center",fontsize=6.5,color=DIM,family="monospace")
    fax.axhline(SPINE_WARN,color=AMBER,ls=(0,(5,4)),lw=1,alpha=.8)
    fax.axhline(SPINE_HARD,color=RED,ls=(0,(5,4)),lw=1,alpha=.8)
    fax.text(D*1.005,SPINE_WARN,"3400 N action",fontsize=6.5,color=AMBER,va="center",family="monospace")
    fax.text(D*1.005,SPINE_HARD,"6400 N ceiling",fontsize=6.5,color=RED,va="center",family="monospace")
    for pn in panels:
        r=pn["res"]; e=r["end"]; t=r["t"][:e+1]
        fax.plot(t,r["F_spine"][:e+1],color=pn["color"],lw=1.2,alpha=.16)
        fax.fill_between(t,SPINE_WARN*r["pmult"],r["F_spine"][:e+1],
            where=r["F_spine"][:e+1]>SPINE_WARN*r["pmult"],color=RED,alpha=.10)
        for ev in r["events"]:
            fax.plot([ev["t"]],[r["F_spine"][ev["tick"]]],marker="x",ms=5,
                color=RED if ev["sev"]=="hard" else AMBER,zorder=5)
    ctx["flines"]=[]
    lbl_items=[]
    for pn in panels:
        r=pn["res"]; short="safe" if r["tech"]=="squat" else r["tech"]
        d={}
        d["spine"],=fax.plot([],[],color=pn["color"],lw=2.4,zorder=6)
        d["hand"],=fax.plot([],[],color=BLUE,lw=1.0,alpha=.8,zorder=5)
        d["robot"],=fax.plot([],[],color=CYAN,lw=1.2,ls=(0,(2,2)),alpha=.9,zorder=5)
        ctx["flines"].append(d)
        e=r["end"]
        lbl_items.append((float(r["F_spine"][e]),f"L5/S1 {short}",pn["color"]))
        if pn is panels[0]:
            lbl_items.append((float(r["F_hand"][e]),"hand",BLUE))
            lbl_items.append((float(r["F_robot"][e]),"robot",CYAN))
    lbl_items.sort(key=lambda x:x[0]); last=-1e9
    for v,txt,c in lbl_items:
        y=max(v,last+ymax*.06); last=y
        fax.text(D*1.005,y,txt,fontsize=6.8,color=c,va="center",family="monospace")
    ctx["cursor"],=fax.plot([0,0],[0,ymax],color=BONE,lw=1,alpha=.5,zorder=7)
    return ctx

def render_frame(ctx,k,estop_user=False):
    tog=ctx["tog"]
    for A in ctx["panels"]:
        r=A["res"]; stop=r["end"]; kp=min(k,stop)
        engaged=(r["estop"]>=0 and k>=r["estop"])
        sc=compute_scores(r,kp)
        inst=r["F_spine"][kp]
        ic=GREEN if inst<SPINE_WARN*r["pmult"] else (AMBER if inst<SPINE_HARD else RED)
        _upd_skel(A["pat"]["skel"],A["pat"]["J"],kp)
        _upd_skel(A["cg"]["skel"],A["cg"]["J"],kp,spine_color=ic)
        _upd_skel(A["rb"]["skel"],A["rb"]["J"],kp)
        if A["ghost"]: _upd_skel(A["ghost"]["skel"],A["ghost"]["J"],kp)
        rh=r["rb"]["hand"][kp]; ph=r["hip"][kp]
        for key in ("beam","beamg"):
            A[key].set_data([rh[0],ph[0]],[rh[1],ph[1]+0.14])
        w=1+4*r["F_robot"][kp]/ROBOT_MAX
        A["beam"].set_linewidth(w); A["beam"].set_alpha(.35+.5*r["F_robot"][kp]/ROBOT_MAX)
        A["beamg"].set_linewidth(w+5)
        vis=r["F_robot"][kp]>10 and not estop_user
        A["beam"].set_visible(vis); A["beamg"].set_visible(vis)
        lo=max(0,kp-45); tr=r["hip"][lo:kp+1]
        A["trail"].set_data(tr[:,0],tr[:,1]); A["trail"].set_visible(tog["trail"])
        vh=tog["vectors"]
        ch=r["cg"]["hand"][kp]; lh=min(.5,r["F_hand"][kp]/1600*.5)
        A["vec_h"].set_data([ch[0],ch[0]],[ch[1],ch[1]+lh]); A["vec_ht"].set_data([ch[0]],[ch[1]+lh])
        lw_=min(.45,r["mass"]/120*.45)
        A["vec_w"].set_data([ph[0],ph[0]],[ph[1],ph[1]-lw_]); A["vec_wt"].set_data([ph[0]],[ph[1]-lw_])
        lr=min(.45,r["F_robot"][kp]/ROBOT_MAX*.45)
        A["vec_r"].set_data([rh[0],rh[0]],[rh[1],rh[1]+lr]); A["vec_rt"].set_data([rh[0]],[rh[1]+lr])
        for key in ("vec_h","vec_ht","vec_w","vec_wt","vec_r","vec_rt"): A[key].set_visible(vh)
        hr=r["hr"][kp]; phz=(r["t"][kp]*hr/60+(A["ecg_xs"]-3.49)/0.54*1.2)%1.0
        A["ecg"].set_data(A["ecg_xs"],1.40+0.20*_ecg(phz))
        A["hr_t"].set_text(f"HR {hr:.0f}"); A["hr_t"].set_color(GREEN if hr<100 else AMBER)
        pi=int(r["phase"][kp])
        A["phase_t"].set_text(f" {PHASE_NAMES[pi]} · t {r['t'][kp]:4.1f}s ")
        A["phase_t"].set_color(PHASE_C[pi])
        active=[c for c in r["cues"] if c["tick"]<=kp]
        cue=active[-1] if active else r["cues"][0]
        if estop_user: cue=dict(sev="bad",text="MANUAL E-STOP — supervisor override · all motion halted")
        if tog["overlay"] or cue["sev"]=="bad":
            A["cue_t"].set_visible(True); A["cue_t"].set_text(cue["text"])
            A["cue_t"].set_bbox(dict(boxstyle="round,pad=0.4",fc="#0B1613",ec=SEV_C[cue["sev"]],alpha=.94))
        else:
            A["cue_t"].set_visible(False)
        shc=GREEN if r["shear"][kp]<SHEAR_WARN*r["pmult"] else (AMBER if r["shear"][kp]<SHEAR_HARD else RED)
        vals=[(f"L5/S1 {inst:5.0f} N",ic),(f"HAND  {r['F_hand'][kp]:5.0f} N",BLUE),
              (f"ROBOT {r['F_robot'][kp]:5.0f} N",CYAN),(f"SHEAR {r['shear'][kp]:5.0f} N",shc),
              (f"FLEX  {r['flex'][kp]:5.0f}°",GREEN if r["flex"][kp]<FLEX_WARN else AMBER)]
        for tx,(s,c) in zip(A["vts"],vals): tx.set_text(s); tx.set_color(c)
        suffix=" · HALTED" if engaged else (" · COMPLETE" if k>=r["N"]-1 and not engaged else "")
        A["ax"].set_title(f"{A['label']} — SCORE {sc['score']:.0f} ({sc['grade']}){suffix}",
            color=RISK_C[sc["risk"]],fontsize=9.5,family="monospace",pad=6)
        show=engaged or estop_user
        A["estop_patch"].set_visible(show); A["estop_t"].set_visible(show)
        if show:
            reason="MANUAL OVERRIDE" if estop_user else next((e["msg"] for e in r["events"] if e["sev"]=="hard"),"ENVELOPE BREACH")
            A["estop_t"].set_text(f"E-STOP\n{reason}")
            for s in A["ax"].spines.values(): s.set_color(RED); s.set_linewidth(1.8)
        else:
            for s in A["ax"].spines.values(): s.set_color(LINE); s.set_linewidth(1)
    for A,d in zip(ctx["panels"],ctx["flines"]):
        r=A["res"]; kp=min(k,r["end"]); t=r["t"][:kp+1]
        d["spine"].set_data(t,r["F_spine"][:kp+1])
        d["hand"].set_data(t,r["F_hand"][:kp+1])
        d["robot"].set_data(t,r["F_robot"][:kp+1])
    tg=min(k,ctx["panels"][0]["res"]["N"]-1)*DT
    ctx["cursor"].set_xdata([tg,tg])

def render_gif(mode,panels,bed_h,gap,mass):
    tog=dict(overlay=True,vectors=True,trail=True,grid=False)
    ctx=build_view(mode,panels,tog,{},bed_h,gap,mass)
    fig=ctx["fig"]; fig.set_size_inches(9.6,5.4 if len(panels)>1 else 6.0); fig.set_dpi(80)
    N=panels[0]["res"]["N"]; stride=max(1,int(np.ceil(N/50)))
    ks=list(range(0,N,stride))
    if ks[-1]!=N-1: ks.append(N-1)
    imgs=[]
    for k in ks:
        render_frame(ctx,k)
        fig.canvas.draw()
        buf=np.asarray(fig.canvas.buffer_rgba())
        imgs.append(Image.fromarray(buf[...,:3]).convert("P",palette=Image.ADAPTIVE))
    bio=io.BytesIO()
    imgs[0].save(bio,format="GIF",save_all=True,append_images=imgs[1:],duration=110,loop=0)
    fig.clear()
    return bio.getvalue()

# ============================================================= CALLBACKS ====
def cb_pause(): st.session_state.playing=not st.session_state.playing
def cb_restart():
    st.session_state.frame=0; st.session_state.playing=True; st.session_state.estop_user=False
    st.session_state.fault_at=-1.0; st.session_state.completed=False; st.session_state.hold=0
    st.session_state.run_seq+=1
    st.toast("Scenario reset — fault cleared, replaying from t=0","↺")
def cb_estop():
    st.session_state.estop_user=True; st.session_state.playing=False
    audit_append("ESTOP_USER",f"SIM-{st.session_state.get('seed',7):04d}",
        f"Manual E-STOP at t={st.session_state.frame*DT:.2f}s — supervisor overrides all controllers")
    st.toast("E-STOP engaged — all motion halted","🛑")
def cb_reset_estop():
    st.session_state.estop_user=False; st.session_state.frame=0; st.session_state.playing=True
    st.session_state.completed=False; st.session_state.hold=0; st.session_state.run_seq+=1
    audit_append("ESTOP_RESET",f"SIM-{st.session_state.get('seed',7):04d}","E-STOP cleared after operator check · run restarted")
    st.toast("E-STOP cleared — restarting run","✅")
def cb_fault(D):
    t0=st.session_state.frame*DT
    st.session_state.fault_at=float(np.clip(t0+1.2,1.5,D-2.5))
    st.session_state.estop_user=False; st.session_state.playing=True
    audit_append("FAULT_INJECTED",f"SIM-{st.session_state.get('seed',7):04d}",
        f"Grip-slip fault scheduled at t={st.session_state.fault_at:.1f}s (friction drop 80% for 0.7s)")
    st.toast(f"Grip slip scheduled at t={st.session_state.fault_at:.1f}s — replaying","⚠️")
def cb_randomize():
    st.session_state.seed=int(np.random.default_rng().integers(1,9999))
    st.session_state.fault_at=-1.0
    st.toast(f"New scenario seed: {st.session_state.seed}","🎲")
def cb_scrub(): st.session_state.frame=int(st.session_state.scrub)
def cb_step(d,N): st.session_state.frame=int(np.clip(st.session_state.frame+d,0,N-1))
def cb_phase_jump(N):
    starts=[0,.10,.40,.62,.88]
    st.session_state.frame=int(starts[st.session_state.phase_jump]*N)
def cb_save():
    r=st.session_state.results
    if not r: return
    tr=st.session_state.save_trainee; meta=next(t for t in TRAINEES if t[0]==tr)
    note=st.session_state.get("save_note","")
    p0=r["panels"][0]
    entry=dict(id=f"SIM-{r['seed']:04d}-{r['seq']:03d}",ts=datetime.now(),trainee=tr,role=meta[1],
        unit=meta[2],tech=p0["tech"],mass=r["mass"],assist=r["assist"],seed=r["seed"],
        params=p0["params"],score=p0["score"],grade=p0["grade"],risk=p0["risk"],peak=p0["peak"],
        viol=p0["viol"],dur=p0["dur"],estop=p0["estop"],
        status="pending" if any(p["review"] for p in r["panels"]) else "approved",
        source="live",note=note)
    st.session_state.history.insert(0,entry)
    audit_append("RUN_SAVED",entry["id"],f"Trainee {tr} · score {entry['score']:.0f} ({entry['grade']}) · risk {entry['risk']}"+(f" · note: {note}" if note else ""))
    st.toast(f"Run saved to session log · {entry['id']}","💾")
def cb_review(sid,action):
    e=next((x for x in st.session_state.history if x["id"]==sid),None)
    if not e: return
    if action=="reject":
        reason=st.session_state.get(f"reason_{sid}","").strip()
        if not reason:
            st.toast("A rejection reason is required (audit policy)","⚠️"); return
        e["note"]=reason
    st.session_state.undo=(sid,e["status"])
    prev=e["status"]; e["status"]={"approve":"approved","coaching":"coaching","reject":"rejected"}[action]
    audit_append(f"REVIEW_{action.upper()}",sid,f"{prev} → {e['status']} · four-eyes: reviewer ≠ trainee"+(f" · reason: {e.get('note','')}" if action=="reject" else ""))
    st.toast(f"{sid}: {e['status']}","🧾")
def cb_undo():
    u=st.session_state.undo
    if not u: return
    sid,prev=u; e=next((x for x in st.session_state.history if x["id"]==sid),None)
    if e:
        e["status"]=prev
        audit_append("REVIEW_UNDO",sid,f"Restored status to {prev}")
        st.toast(f"Undo: {sid} restored to {prev}","↩️")
    st.session_state.undo=None
def cb_verify():
    ok,bad=audit_verify(); st.session_state.verify=(ok,bad,len(st.session_state.audit))
    audit_append("CHAIN_VERIFIED","audit",f"Integrity {'OK' if ok else 'FAILED at seq '+str(bad)} · {len(st.session_state.audit)} events")
def cb_tamper():
    a=st.session_state.audit
    if len(a)<3 or st.session_state.tamper_backup is not None: return
    i=len(a)//2; st.session_state.tamper_backup=(i,a[i]["detail"])
    a[i]["detail"]=a[i]["detail"]+" [ALTERED — DEMO]"
    audit_append("TAMPER_DEMO",f"seq {a[i]['seq']}","Deliberate payload mutation for integrity drill (hash NOT recomputed)")
    st.toast("Demo tamper applied — run Verify to catch it","🧪")
def cb_restore():
    b=st.session_state.tamper_backup
    if b is None: return
    i,detail=b; st.session_state.audit[i]["detail"]=detail; st.session_state.tamper_backup=None
    audit_append("TAMPER_RESTORE",f"seq {i+1}","Original payload restored · chain valid again")
    st.toast("Audit payload restored","✅")
def cb_export(kind): audit_append(f"EXPORT_{kind}",f"SIM-{st.session_state.get('seed',7):04d}",f"{kind} export requested by operator")
def cb_policy():
    audit_append("POLICY_CHANGED","safety-envelope",f"Envelope strictness set to '{st.session_state.policy}' by Administrator")
def cb_pii():
    audit_append("PII_MASK_TOGGLED","dashboard",f"Display masking {'ON' if st.session_state.pii else 'OFF'} (display-only; audit retains identifiers)")

# ================================================================ PANELS ====
def monitor_html(panels,k,D,run_id):
    pi=int(panels[0]["res"]["phase"][min(k,panels[0]["res"]["N"]-1)])
    phs="".join(f'<div class="ph {"on" if j==pi else ""}" style="{"background:"+PHASE_C[j]+";border-color:"+PHASE_C[j] if j==pi else ""}">{PHASE_NAMES[j]}</div>' for j in range(5))
    cards=[]; allev=[]
    for pn in panels:
        r=pn["res"]; kp=min(k,r["end"]); sc=compute_scores(r,kp)
        engaged=r["estop"]>=0 and k>=r["estop"]
        rc=RISK_C[sc["risk"]]
        inst=r["F_spine"][kp]
        ic=GREEN if inst<SPINE_WARN*r["pmult"] else (AMBER if inst<SPINE_HARD else RED)
        shc=GREEN if r["shear"][kp]<SHEAR_WARN*r["pmult"] else AMBER
        vts=(f'<div class="vt"><div class="l">L5/S1 COMPRESSION</div><b style="color:{ic}">{inst:,.0f} N</b></div>'
             f'<div class="vt"><div class="l">CAREGIVER HAND</div><b style="color:{BLUE}">{r["F_hand"][kp]:,.0f} N</b></div>'
             f'<div class="vt"><div class="l">ROBOT ASSIST</div><b style="color:{CYAN}">{r["F_robot"][kp]:,.0f} N</b></div>'
             f'<div class="vt"><div class="l">PATIENT SHEAR</div><b style="color:{shc}">{r["shear"][kp]:,.0f} N</b></div>')
        bars="".join(sbar(n,v,rc) for n,v in sc["subs"].items())
        active=[c for c in r["cues"] if c["tick"]<=kp]
        cue=active[-1] if active else r["cues"][0]
        halt=' <span class="chip r">HALTED</span>' if engaged else ""
        cards.append(f'<div class="p-card" style="border-left-color:{pn["color"]}">'
            f'<div class="p-title"><span>{esc(pn["label"])}{halt}</span>{risk_chip(sc["risk"])}</div>'
            f'<div class="p-score" style="color:{rc}">{sc["score"]:.0f}<small>/100 · {sc["grade"]} {GRADE_L[sc["grade"]]} · conf {sc["conf"]*100:.0f}%</small></div>'
            f'<div class="vts">{vts}</div><div class="bars">{bars}</div>'
            f'<div class="cue-line" style="border-color:{SEV_C[cue["sev"]]}88"><span style="color:{SEV_C[cue["sev"]]}">▸</span> {esc(cue["text"])}</div></div>')
        allev+=[dict(e,panel=pn["label"]) for e in r["events"] if e["tick"]<=k]
    allev.sort(key=lambda e:e["tick"])
    evs="".join(f'<div class="ev"><span class="t">{e["t"]:4.1f}s</span><span style="color:{RED if e["sev"]=="hard" else AMBER}">{e["code"]}</span><span>{esc(e["msg"])}</span></div>'
        for e in allev[-6:]) or '<div class="ev"><span class="t">—</span><span>No envelope events yet · within limits</span></div>'
    return (f'<div class="mon"><div class="mon-head"><span>TRANSFER MONITOR</span><span>{run_id} · t {k*DT:.1f}s / {D:.1f}s</span></div>'
            f'<div class="phases">{phs}</div>{"".join(cards)}'
            f'<div class="mon-head" style="margin-top:4px"><span>ENVELOPE EVENTS</span><span>{len(allev)} logged</span></div>'
            f'<div class="evbox">{evs}</div></div>')

def summary_html(results):
    if not results: return ""
    cards=[]
    for p in results["panels"]:
        rc=RISK_C[p["risk"]]
        out=(f'<span style="color:{RED}">AUTO E-STOP at {p["estop_t"]:.1f}s</span>' if p["estop"]
             else f'<span style="color:{GREEN}">Completed in {p["dur"]:.1f}s</span>')
        cards.append(f'<div class="sum" style="border-left-color:{rc}"><h4>{esc(p["label"])}</h4>'
            f'<div class="big" style="color:{rc}">{p["score"]:.0f}/100 · {p["grade"]}</div>'
            f'<p>{out} · peak L5/S1 <b style="color:{BONE}">{p["peak"]:,.0f} N</b> · {p["viol"]} envelope events · heuristic confidence {p["conf"]*100:.0f}%</p></div>')
    review=any(p["review"] for p in results["panels"])
    note=('<div class="medbanner" style="margin-top:10px">⚕ High-risk outcome — auto-routed to the clinician review queue (Session Dashboard). The AI proposes; a qualified human decides.</div>'
          if review else "")
    return f'<div class="sumgrid">{"".join(cards)}</div>{note}'

def events_table(panels):
    rows=[]
    for pn in panels:
        for e in pn["res"]["events"]:
            sc=RED if e["sev"]=="hard" else AMBER
            rows.append(f'<tr><td style="font-family:var(--mono)">{e["t"]:.2f}s</td><td>{esc(pn["label"])}</td>'
                f'<td><span class="chip" style="color:{sc};border-color:{sc}66">{e["sev"].upper()}</span></td>'
                f'<td style="font-family:var(--mono)">{e["code"]}</td><td>{esc(e["msg"])}</td></tr>')
    body="".join(rows) or '<tr><td colspan="5" style="color:var(--dim)">No violations — every tick inside the envelope.</td></tr>'
    return (f'<div class="scrollbox" style="max-height:260px"><table class="la-table"><thead><tr>'
            f'<th>T</th><th>PANEL</th><th>SEVERITY</th><th>CODE</th><th>EVIDENCE</th></tr></thead><tbody>{body}</tbody></table></div>')

def sessions_table(rows):
    body=[]
    for e in rows:
        rc=RISK_C[e["risk"]]
        body.append(f'<tr><td style="font-family:var(--mono);color:var(--dim)">{e["ts"].strftime("%b %d %H:%M")}</td>'
            f'<td style="font-family:var(--mono)">{e["id"]}</td><td>{esc(disp_name(e))}<br><small>{esc(e["unit"])}</small></td>'
            f'<td>{tech_chip(e["tech"])}</td><td style="font-family:var(--mono)">{e["mass"]:.0f} kg</td>'
            f'<td><span class="scorebar"><i style="width:{e["score"]:.0f}%;background:{rc}"></i></span> <b style="font-family:var(--mono)">{e["score"]:.0f}</b></td>'
            f'<td style="font-family:var(--mono)">{e["peak"]:,.0f} N</td><td>{risk_chip(e["risk"])}</td>'
            f'<td>{status_chip(e["status"])}</td></tr>')
    return (f'<div class="scrollbox"><table class="la-table"><thead><tr><th>TIME</th><th>RUN</th><th>TRAINEE</th>'
            f'<th>TECHNIQUE</th><th>MASS</th><th>SCORE</th><th>PEAK L5/S1</th><th>RISK</th><th>STATUS</th></tr></thead>'
            f'<tbody>{"".join(body)}</tbody></table></div>')

def audit_table():
    rows=[]
    for e in st.session_state.audit[-60:]:
        rows.append(f'<tr><td style="font-family:var(--mono);color:var(--dim)">{e["seq"]}</td>'
            f'<td style="font-family:var(--mono);color:var(--dim)">{e["ts"][11:]}</td>'
            f'<td>{esc(e["actor"])}</td><td><span class="chip c">{e["action"]}</span></td>'
            f'<td style="font-family:var(--mono)">{esc(e["target"])}</td>'
            f'<td style="max-width:340px">{esc(e["detail"])}</td>'
            f'<td style="font-family:var(--mono);color:var(--dim)">{e["hash"][:8]}…</td></tr>')
    return (f'<div class="scrollbox" style="max-height:340px"><table class="la-table"><thead><tr>'
            f'<th>SEQ</th><th>TIME</th><th>ACTOR</th><th>ACTION</th><th>TARGET</th><th>DETAIL</th><th>HASH</th>'
            f'</tr></thead><tbody>{"".join(rows)}</tbody></table></div>')

# ================================================================= MAIN =====
init_state()
SS=st.session_state

# ---------------- sidebar ----------------
with st.sidebar:
    st.markdown('<div class="brand" style="margin-bottom:4px"><div class="mark">🦾</div>'
        '<div><h1 style="font-size:19px">Lift<em>Assist</em></h1><small>TRANSFER TRAINER · SIM LAB</small></div></div>',unsafe_allow_html=True)
    st.markdown('<div class="sb-h">SCENARIO</div>',unsafe_allow_html=True)
    mode=st.selectbox("Demo mode",["Hero · safe vs unsafe","Single trainee"],key="mode")
    if mode=="Single trainee":
        st.selectbox("Trainee technique",["Safe squat","Unsafe stoop","Twisting stoop"],key="tech")
    mass=st.slider("Patient (dummy) mass · kg",45,120,78,1,key="mass")
    assist=st.slider("Robot co-lift assist · %",0,60,35,1,key="assist")
    tempo=st.slider("Transfer tempo · ×",0.6,1.6,1.0,0.05,key="tempo")
    st.markdown('<div class="sb-h">ENVIRONMENT</div>',unsafe_allow_html=True)
    height=st.slider("Caregiver height · m",1.50,1.95,1.72,0.01,key="height")
    grip=st.slider("Grip friction coefficient",0.40,1.00,0.80,0.01,key="grip")
    bed=st.slider("Bed height · m",0.45,0.75,0.60,0.01,key="bed")
    gap=st.slider("Bed → chair gap · m",0.50,1.10,0.75,0.01,key="gap")
    st.markdown('<div class="sb-h">PLAYBACK & OVERLAYS</div>',unsafe_allow_html=True)
    st.selectbox("Playback speed",["Slow-mo","Clinical","Fast"],index=1,key="speed")
    st.toggle("Loop replay",True,key="loop")
    st.toggle("Trainer feedback overlay (F4)",True,key="ov_overlay")
    st.toggle("Force vectors",True,key="ov_vectors")
    st.toggle("Patient COM trail",True,key="ov_trail")
    st.toggle("Ghost reference posture",False,key="ov_ghost")
    st.toggle("Grid & workspace guides",True,key="ov_grid")
    st.markdown('<div class="sb-h">DETERMINISM</div>',unsafe_allow_html=True)
    st.number_input("Scenario seed",1,9999,7,1,key="seed")
    st.button("🎲 Randomize scenario",on_click=cb_randomize,use_container_width=True)
    st.toggle("Sensor noise model",True,key="noise")
    st.markdown('<div class="sb-h">SESSION & ROLE</div>',unsafe_allow_html=True)
    st.selectbox("Acting role",ROLES,key="role")
    st.selectbox("Capture run for trainee",[t[0] for t in TRAINEES],key="save_trainee")
    st.text_input("Session note (optional)",key="save_note",placeholder="e.g. week-2 competency check")
    st.button("💾 Save last completed run",on_click=cb_save,disabled=SS.results is None,use_container_width=True)
    st.toggle("Mask trainee identities (display)",False,key="pii",on_change=cb_pii)
    st.caption("Clinician: approve reviews · Administrator: envelope policy · Privacy Officer: audit drills. Every consequential action is logged.")

role=SS.role
tech_map={"Safe squat":"squat","Unsafe stoop":"stoop","Twisting stoop":"twist"}
tech=tech_map[SS.get("tech","Safe squat")]
POL={"Standard (NIOSH-aligned)":1.0,"Conservative −15%":0.85,"Training relaxed +10%":1.10}
pmult=POL[SS.get("policy","Standard (NIOSH-aligned)")] if role=="Administrator" else 1.0
seed=int(SS.seed); noise=bool(SS.noise)
D=12.0/float(SS.tempo); N=int(round(D/DT))
stride={"Slow-mo":4,"Clinical":8,"Fast":16}[SS.speed]
tog=dict(overlay=SS.ov_overlay,vectors=SS.ov_vectors,trail=SS.ov_trail,grid=SS.ov_grid)

if mode=="Hero · safe vs unsafe":
    panels_def=[("SAFE · SQUAT + ROBOT","squat",GREEN),("UNSAFE · STOOP LIFT","stoop",RED)]
else:
    lbl={"squat":"SQUAT + ROBOT","stoop":"STOOP LIFT","twist":"TWISTING STOOP"}[tech]
    panels_def=[(lbl,tech,TECH_C[tech])]
panels=[]
for lbl,tc,col in panels_def:
    p=(tc,float(SS.mass),float(SS.assist),float(SS.tempo),float(SS.height),float(SS.grip),
       float(SS.bed),float(SS.gap),seed,noise,pmult,float(SS.fault_at))
    panels.append(dict(label=lbl,res=simulate(p),color=col))
phash=tuple(p["res"]["params"] for p in panels)
if phash!=SS.sim_hash:
    if SS.sim_hash is not None: st.toast("Parameters applied — run restarted from t=0","⚙️")
    SS.sim_hash=phash; SS.frame=0; SS.completed=False; SS.hold=0
ghosts={}
if SS.ov_ghost:
    for i,pn in enumerate(panels):
        if pn["res"]["tech"]!="squat":
            gp=("squat",)+pn["res"]["params"][1:]
            ghosts[i]=simulate(gp)
run_id=f"SIM-{seed:04d}-{SS.run_seq:03d}"

# ---------------- header ----------------
any_engaged=any(p["res"]["estop"]>=0 and SS.frame>=p["res"]["estop"] for p in panels)
if SS.estop_user: st_chip=chip("E-STOP ENGAGED","r")
elif any_engaged: st_chip=chip("ENVELOPE BREACH · PANEL HALTED","r")
elif SS.completed: st_chip=chip("TRANSFER COMPLETE","g")
elif SS.playing: st_chip='<span class="chip g"><span class="dot pulse"></span>SIM RUNNING</span>'
else: st_chip=chip("PAUSED","a")
fault_chip=chip(f"SLIP FAULT @ {SS.fault_at:.1f}s","a") if SS.fault_at>=0 else ""
st.markdown(f'''<div class="topbar">
 <div class="brand"><div class="mark"><svg width="26" height="26" viewBox="0 0 24 24" fill="none">
  <path d="M2 13h4l2-6 3 11 3-8 1.5 3H22" stroke="#2BE080" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>
 </svg></div><div><h1>Lift<em>Assist</em></h1><small>PATIENT TRANSFER TRAINER · HUMANOID CO-MANIPULATION</small></div></div>
 <div style="flex:1"></div>{st_chip}{fault_chip}{chip(run_id,"c")}{chip("t "+format(min(SS.frame,N-1)*DT,".1f")+"s","b")}{chip(role)}
</div>''',unsafe_allow_html=True)
st.markdown('<div class="medbanner">⚕ DECISION SUPPORT — clinician review required · not a diagnostic device · synthetic data only · no output is sent to real hardware.</div>',unsafe_allow_html=True)

tab_sim,tab_ana,tab_dash,tab_safe=st.tabs(["🎥 Live Transfer Sim","📈 Force Analytics","🗂 Session Dashboard","🛡 Safety & Audit"])

# ---------------- SIM TAB ----------------
with tab_sim:
    c1,c2,c3,c4,c5=st.columns([1,1,1.15,1,1.15])
    with c1: st.button("⏸ Pause" if SS.playing else "▶ Resume",on_click=cb_pause,use_container_width=True,disabled=SS.estop_user)
    with c2: st.button("↺ Restart",on_click=cb_restart,use_container_width=True)
    with c3: st.button("⚠ Inject grip slip",on_click=cb_fault,args=(D,),use_container_width=True,disabled=SS.estop_user)
    with c4:
        with st.container(key="estop"):
            st.button("🛑 E-STOP",on_click=cb_estop,use_container_width=True,disabled=SS.estop_user)
    with c5:
        if SS.estop_user: st.button("✅ Reset E-STOP",on_click=cb_reset_estop,use_container_width=True,type="primary")
        else: st.caption("Controls apply within ~2 s (frame buffer). E-STOP overrides every controller.")
    if not SS.playing and not SS.estop_user:
        SS.scrub=int(np.clip(SS.frame,0,N-1))
        sc1,sc2,sc3,sc4=st.columns([3,0.7,0.7,1.3])
        with sc1: st.slider("Scrub timeline (tick)",0,N-1,int(SS.frame),key="scrub",on_change=cb_scrub,label_visibility="collapsed")
        with sc2: st.button("−1 s",on_click=cb_step,args=(-60,N),use_container_width=True)
        with sc3: st.button("+1 s",on_click=cb_step,args=(60,N),use_container_width=True)
        with sc4: st.selectbox("Jump to phase",list(range(5)),format_func=lambda i:PHASE_NAMES[i],
            key="phase_jump",on_change=cb_phase_jump,args=(N,),label_visibility="collapsed")
    left,right=st.columns([0.66,0.34],gap="medium")
    with left:
        fig_ph=st.empty()
        st.caption("Reduced-order sagittal physics · NIOSH-inspired envelope · scripted whole-body baseline (MuJoCo / PPO research pipeline offline). Caregiver spine glows with live L5/S1 load; cyan beam = robot assist force.")
        sum_ph=st.empty()
        sum_ph.markdown(summary_html(SS.results),unsafe_allow_html=True)
    with right:
        mon_ph=st.empty()
        mon_ph.markdown(monitor_html(panels,min(SS.frame,N-1),D,run_id),unsafe_allow_html=True)

# ---------------- ANALYTICS TAB ----------------
with tab_ana:
    st.markdown(f'<div class="card" style="margin-bottom:12px"><b style="color:var(--bone)">Full-run telemetry</b> '
        f'<span style="color:var(--mut);font-size:12.5px">— deterministic seed {seed} · every curve below is computed by the same engine that drives the live view. ✕ markers are envelope events.</span></div>',unsafe_allow_html=True)
    st.plotly_chart(fig_forces(panels),use_container_width=True,config=PCFG,key="an_forces")
    cc1,cc2=st.columns(2)
    with cc1: st.plotly_chart(fig_posture(panels),use_container_width=True,config=PCFG,key="an_posture")
    with cc2: st.plotly_chart(fig_subs(panels),use_container_width=True,config=PCFG,key="an_subs")
    st.markdown('<div class="sb-h">ENVELOPE EVENT LEDGER</div>',unsafe_allow_html=True)
    st.markdown(events_table(panels),unsafe_allow_html=True)
    st.markdown('<div class="sb-h">EXPORT CURRENT STATE</div>',unsafe_allow_html=True)
    e1,e2,e3=st.columns(3)
    run_json=json.dumps(dict(run_id=run_id,seed=seed,generated=datetime.now().isoformat(),
        panels=[dict(label=p["label"],tech=p["res"]["tech"],params=list(p["res"]["params"]),
            scores=p["res"]["full"],events=p["res"]["events"],
            estop_t=p["res"]["estop"]*DT if p["res"]["estop"]>=0 else None) for p in panels]),
        indent=2,default=lambda x:x.item() if hasattr(x,"item") else str(x))
    with e1: st.download_button("⬇ Run report · JSON",run_json,file_name=f"liftassist_{run_id}.json",
        mime="application/json",on_click=cb_export,args=("JSON",),use_container_width=True)
    frames=[]
    for p in panels:
        r=p["res"]; e=r["end"]
        frames.append(pd.DataFrame(dict(panel=p["label"],t=r["t"][:e+1],phase=[PHASE_NAMES[i] for i in r["phase"][:e+1]],
            F_spine_N=r["F_spine"][:e+1],F_hand_N=r["F_hand"][:e+1],F_robot_N=r["F_robot"][:e+1],
            shear_N=r["shear"][:e+1],spine_flex_deg=r["flex"][:e+1],reach_m=r["reach"][:e+1])))
    with e2: st.download_button("⬇ Telemetry · CSV",pd.concat(frames).to_csv(index=False),
        file_name=f"liftassist_telemetry_{run_id}.csv",mime="text/csv",on_click=cb_export,args=("CSV",),use_container_width=True)
    with e3:
        if st.button("🎞 Render shareable GIF",use_container_width=True):
            with st.spinner("Rendering ~50 frames of the current scenario…"):
                gif=render_gif(mode,panels,float(SS.bed),float(SS.gap),float(SS.mass))
                SS.gif=(phash,gif); audit_append("EXPORT_GIF",run_id,f"{len(gif)/1e6:.1f} MB animation rendered from live engine")
                st.toast("GIF ready — download below","🎞")
    if SS.gif and SS.gif[0]==phash:
        st.download_button("⬇ Download demo GIF (LinkedIn-ready)",SS.gif[1],file_name=f"liftassist_demo_{seed}.gif",
            mime="image/gif",use_container_width=True)
    else:
        st.caption("Render the GIF to enable download — it captures the exact current scenario, forces and E-STOP behaviour.")

# ---------------- DASHBOARD TAB ----------------
with tab_dash:
    hist=SS.history; now=datetime.now()
    last7=[e for e in hist if (now-e["ts"]).days<7]; prior7=[e for e in hist if 7<=(now-e["ts"]).days<14]
    m7=float(np.mean([e["score"] for e in last7])) if last7 else None
    mp=float(np.mean([e["score"] for e in prior7])) if prior7 else None
    delta=f"{m7-mp:+.1f} pts vs prior week" if (m7 is not None and mp is not None) else "baseline week"
    vf=100*sum(1 for e in hist if e["viol"]==0)/len(hist)
    pend=sum(1 for e in hist if e["status"]=="pending")
    stops=sum(1 for e in hist if e["estop"])
    st.markdown('<div class="kpis">'
        +kpi("SESSIONS LOGGED",len(hist),f"{len(last7)} in last 7 days")
        +kpi("MEAN SCORE · 7D",f"{m7:.0f}" if m7 is not None else "—",delta,"up" if (m7 and mp and m7>=mp) else "dn")
        +kpi("VIOLATION-FREE",f"{vf:.0f}%","of all logged transfers")
        +kpi("PENDING REVIEW",pend,"clinician gate required","dn" if pend else "up")
        +kpi("E-STOP TRIGGERS",stops,"supervisor interventions")
        +'</div>',unsafe_allow_html=True)
    f1,f2,f3,f4=st.columns([1.3,1.5,1.2,1])
    with f1: q=st.text_input("Search trainee / run",key="f_search",placeholder="name or RUN-…")
    with f2: ft=st.multiselect("Technique",["squat","stoop","twist"],default=["squat","stoop","twist"],key="f_tech")
    with f3: fr=st.multiselect("Risk",["Low","Moderate","High","Critical"],default=["Low","Moderate","High","Critical"],key="f_risk")
    with f4: fs=st.selectbox("Sort",["Newest","Score ↑","Peak force ↓"],key="f_sort")
    rows=[e for e in hist if e["tech"] in ft and e["risk"] in fr and
          (q.lower() in disp_name(e).lower() or q.lower() in e["id"].lower() or not q)]
    rows.sort(key={"Newest":lambda e:-e["ts"].timestamp(),"Score ↑":lambda e:e["score"],"Peak force ↓":lambda e:-e["peak"]}[fs])
    d1,d2=st.columns(2)
    with d1: st.plotly_chart(fig_trend(hist),use_container_width=True,config=PCFG,key="dash_trend")
    with d2: st.plotly_chart(fig_riskscatter(hist),use_container_width=True,config=PCFG,key="dash_risk")
    st.markdown(f'<div class="sb-h">SESSION LOG · {len(rows)} MATCHING</div>',unsafe_allow_html=True)
    if rows:
        st.markdown(sessions_table(rows),unsafe_allow_html=True)
        ids=[e["id"] for e in rows]
        sel=st.selectbox("Inspect session",ids,key="insp")
        e=next(x for x in rows if x["id"]==sel)
        r=simulate(e["params"]); f=r["full"]
        c_name=chip(disp_name(e)+" · "+e["unit"])
        c_seed=chip("seed "+str(e["seed"]))
        c_dur=chip(str(e["dur"])+"s")
        note_html=("<br><i>Reviewer note: "+esc(e["note"])+"</i>") if e["note"] else ""
        st.markdown(f'<div class="card" style="margin-top:8px"><div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center">'
            f'<b style="font-family:var(--mono);color:var(--bone)">{e["id"]}</b>{tech_chip(e["tech"])}{risk_chip(e["risk"])}{status_chip(e["status"])}'
            f'{c_name}{c_seed}{c_dur}</div>',unsafe_allow_html=True)
        pk_i=int(np.argmax(r["F_spine"][:r["end"]+1]))
        weakest=sorted(f["subs"].items(),key=lambda kv:kv[1])[:2]
        ev_html="".join(f'<li>{esc(ev["msg"])} <span style="color:var(--dim)">@ {ev["t"]}s</span></li>' for ev in r["events"][:5]) or "<li>No envelope violations recorded.</li>"
        stop_txt="AUTO E-STOP fired" if r["estop"]>=0 else "no E-STOP"
        st.markdown(f'''<div style="margin-top:8px;font-size:13px;color:var(--mut)">
        <b style="color:var(--text)">Evidence (recomputed from engine, not stored numbers):</b>
        <ul style="margin:6px 0 4px">
        <li>Peak L5/S1 compression <b style="color:{BONE}">{f["peak"]:,.0f} N</b> at t={r["t"][pk_i]:.1f}s ({PHASE_NAMES[int(r["phase"][pk_i])]}) vs 3,400 N action limit.</li>
        <li>Weakest sub-scores: {weakest[0][0]} {weakest[0][1]:.0f}/100 · {weakest[1][0]} {weakest[1][1]:.0f}/100.</li>
        {ev_html}</ul>
        Heuristic confidence {f["conf"]*100:.0f}% · scripted WBC baseline · {stop_txt}.{note_html}</div></div>''',unsafe_allow_html=True)
        st.plotly_chart(fig_detail(r),use_container_width=True,config=PCFG,key="dash_detail")
        if e["status"]=="pending":
            if role=="Clinician":
                a1,a2,a3=st.columns([1,1,1.6])
                with a1: st.button("✅ Approve technique",on_click=cb_review,args=(sel,"approve"),use_container_width=True,type="primary")
                with a2: st.button("🎓 Assign coaching",on_click=cb_review,args=(sel,"coaching"),use_container_width=True)
                with a3: st.text_input("Rejection reason (required)",key=f"reason_{sel}",placeholder="why is this unsafe?")
                st.button("⛔ Reject — requires reason",on_click=cb_review,args=(sel,"reject"),use_container_width=True)
            else:
                st.info("Human-review gate: only the Clinician role may approve, coach or reject this run. Switch role in the sidebar.")
        if SS.undo:
            st.button(f"↩ Undo last review action ({SS.undo[0]})",on_click=cb_undo)
    else:
        st.info("No sessions match the current filters.")

# ---------------- SAFETY TAB ----------------
with tab_safe:
    s1,s2=st.columns([0.9,1.1],gap="medium")
    with s1:
        st.markdown('<div class="sb-h">FORCE-LIMIT SAFETY ENVELOPE (F3)</div>',unsafe_allow_html=True)
        st.selectbox("Envelope strictness (Administrator only)",list(POL.keys()),key="policy",
            disabled=role!="Administrator",on_change=cb_policy)
        st.markdown(f'''<div class="card"><table class="la-table">
        <thead><tr><th>CHANNEL</th><th>WARN</th><th>HARD STOP</th><th>BASIS</th></tr></thead><tbody>
        <tr><td>L5/S1 compression</td><td style="font-family:var(--mono)">{SPINE_WARN*pmult:,.0f} N</td><td style="font-family:var(--mono)">6,400 N</td><td>NIOSH RNLE-inspired</td></tr>
        <tr><td>Patient seat shear</td><td style="font-family:var(--mono)">{SHEAR_WARN*pmult:,.0f} N</td><td style="font-family:var(--mono)">400 N</td><td>tissue-tolerance proxy</td></tr>
        <tr><td>Robot actuator force</td><td style="font-family:var(--mono)">900 N</td><td style="font-family:var(--mono)">saturates</td><td>ISO/TS 15066-inspired</td></tr>
        <tr><td>Spine flexion</td><td style="font-family:var(--mono)">45°</td><td style="font-family:var(--mono)">—</td><td>ergonomic policy</td></tr>
        <tr><td>Grip demand</td><td style="font-family:var(--mono)">μ·620 N</td><td style="font-family:var(--mono)">slip event</td><td>friction model</td></tr>
        <tr><td>Supervisor watchdog</td><td style="font-family:var(--mono)">60 Hz</td><td style="font-family:var(--mono)">&lt;50 ms sim</td><td>independent of planner</td></tr>
        </tbody></table><small>Thresholds are training heuristics inspired by published limits — not certified values.</small></div>''',unsafe_allow_html=True)
        st.markdown('<div class="sb-h">ROLE-BASED ACCESS</div>',unsafe_allow_html=True)
        st.markdown('''<div class="card"><table class="la-table">
        <thead><tr><th>ACTION</th><th>CLIN</th><th>NURSE</th><th>PRIV</th><th>ADMIN</th></tr></thead><tbody>
        <tr><td>Run / scrub simulation</td><td>✓</td><td>✓</td><td>✓</td><td>✓</td></tr>
        <tr><td>Save run · export</td><td>✓</td><td>✓</td><td>✓</td><td>✓</td></tr>
        <tr><td>Approve / reject review</td><td>✓</td><td>—</td><td>—</td><td>—</td></tr>
        <tr><td>Set envelope policy</td><td>—</td><td>—</td><td>—</td><td>✓</td></tr>
        <tr><td>Audit tamper drill</td><td>—</td><td>—</td><td>✓</td><td>✓</td></tr>
        </tbody></table></div>''',unsafe_allow_html=True)
        with st.expander("🔬 Validation status & limitations (read before use)"):
            st.markdown("""
- This demo runs a **reduced-order 2-D sagittal physics surrogate**, not the full MuJoCo whole-body model. It is deterministic and CPU-only.
- The controller is a **scripted whole-body baseline**. The PPO policy, AMASS/CMU reference motions and pose-estimation trainee tracking belong to the offline research pipeline and are **not executed here**.
- Force thresholds are **inspired by** NIOSH / ISO/TS 15066 — they are not certified limits, and confidence values are heuristic, not calibrated clinical probabilities.
- All trainees, sessions and patient data are **synthetic**. No PHI is processed.
- The hardware interface is a **stub**: nothing in this app can command a real robot.
- Real clinical use would require prospective validation, ethics/IRB review and regulatory clearance (FDA / CE-MDR as applicable). **Decision support only — a qualified clinician decides.**""")
        with st.expander("🗃 Model card · scripted WBC baseline"):
            f0=panels[0]["res"]["full"]
            st.markdown(f"""
**Intended use** — training and safety study of stand-pivot bed→chair transfers with robotic co-lift.
**Out of scope** — diagnosis, treatment orders, real-patient lift planning, hardware control.
**Inputs** — technique class, dummy mass, assist %, tempo, anthropometry, friction, geometry, seed.
**Outputs** — force/posture telemetry, 8 sub-scores, risk band, evidence events, heuristic confidence.
**Current run** — {panels[0]['label']}: {f0['score']:.0f}/100 ({f0['grade']}), peak {f0['peak']:,.0f} N, confidence {f0['conf']*100:.0f}%.
**Failure modes** — out-of-distribution geometry, adversarial friction, sensor dropout (fault-injectable).
**Update policy** — any change to limits or controller must pass the review gate and re-run the seeded evaluation.""")
    with s2:
        st.markdown('<div class="sb-h">HASH-CHAINED AUDIT TRAIL</div>',unsafe_allow_html=True)
        v=SS.verify
        if v:
            ok,bad,n=v
            if ok: st.success(f"Integrity OK — {n} events, chain unbroken (SHA-256, prev-hash linked).")
            else: st.error(f"TAMPER DETECTED at seq {bad} — payload hash no longer matches the chain.")
        b1,b2,b3,b4=st.columns(4)
        with b1: st.button("🔍 Verify chain",on_click=cb_verify,use_container_width=True)
        with b2: st.button("🧪 Tamper drill",on_click=cb_tamper,use_container_width=True,
            disabled=role not in ("Privacy Officer","Administrator") or SS.tamper_backup is not None)
        with b3: st.button("♻ Restore",on_click=cb_restore,use_container_width=True,disabled=SS.tamper_backup is None)
        with b4: st.download_button("⬇ Audit JSON",
            json.dumps(SS.audit,indent=2),file_name="liftassist_audit.json",mime="application/json",
            on_click=cb_export,args=("AUDIT",),use_container_width=True)
        st.caption("Each row stores hash(prev_hash + payload). The tamper drill edits one payload without re-hashing — Verify must catch it. This is the same integrity design used for consequential-action logging in the full system.")
        st.markdown(audit_table(),unsafe_allow_html=True)
        st.markdown('<div class="sb-h">CURRENT-RUN ENVELOPE EVENTS</div>',unsafe_allow_html=True)
        st.markdown(events_table(panels),unsafe_allow_html=True)

st.markdown(f'''<div class="foot">LIFTASSIST · RESEARCH PREVIEW — synthetic data only · reduced-order physics surrogate · scripted whole-body baseline ·
NIOSH/ISO-inspired envelope, not certified · decision support, clinician review required · hardware interface stubbed (no real-robot output) ·
deterministic seed {seed} · built with Streamlit, runs locally on CPU, no API keys.</div>''',unsafe_allow_html=True)

# ============================ LIVE PLAYBACK LOOP ============================
ctx=build_view(mode,panels,tog,ghosts,float(SS.bed),float(SS.gap),float(SS.mass))
if SS.estop_user:
    render_frame(ctx,min(SS.frame,N-1),estop_user=True)
    fig_ph.pyplot(ctx["fig"],use_container_width=True)
elif SS.playing:
    for _ in range(12):
        k=min(SS.frame,N-1)
        render_frame(ctx,k)
        fig_ph.pyplot(ctx["fig"],use_container_width=True)
        if k>=N-1:
            time.sleep(0.75)
            break
        SS.frame=min(k+stride,N-1)
        time.sleep(0.015)
else:
    render_frame(ctx,min(SS.frame,N-1))
    fig_ph.pyplot(ctx["fig"],use_container_width=True)

k_end=min(SS.frame,N-1)
mon_ph.markdown(monitor_html(panels,k_end,D,run_id),unsafe_allow_html=True)
if k_end>=N-1 and not SS.completed:
    SS.completed=True
    SS.results=dict(seed=seed,seq=SS.run_seq,mass=float(SS.mass),assist=float(SS.assist),
        panels=[dict(label=p["label"],tech=p["res"]["tech"],params=p["res"]["params"],
            score=p["res"]["full"]["score"],grade=p["res"]["full"]["grade"],risk=p["res"]["full"]["risk"],
            peak=p["res"]["full"]["peak"],viol=p["res"]["full"]["nwarn"]+p["res"]["full"]["nhard"],
            conf=p["res"]["full"]["conf"],review=p["res"]["full"]["review"],
            dur=round((p["res"]["end"]+1)*DT,1),estop=p["res"]["estop"]>=0,
            estop_t=p["res"]["estop"]*DT if p["res"]["estop"]>=0 else 0.0) for p in panels])
    if phash not in SS.logged:
        SS.logged.add(phash)
        tr=SS.save_trainee; meta=next(t for t in TRAINEES if t[0]==tr)
        p0=panels[0]["res"]; f0=p0["full"]
        auto_id=f"SIM-{seed:04d}-{SS.run_seq:03d}"
        SS.history.insert(0,dict(id=auto_id,ts=datetime.now(),trainee=tr,role=meta[1],unit=meta[2],
            tech=p0["tech"],mass=float(SS.mass),assist=float(SS.assist),seed=seed,params=p0["params"],
            score=f0["score"],grade=f0["grade"],risk=f0["risk"],peak=f0["peak"],
            viol=f0["nwarn"]+f0["nhard"],dur=round((p0["end"]+1)*DT,1),estop=p0["estop"]>=0,
            status="pending" if any(p["res"]["full"]["review"] for p in panels) else "approved",
            source="live-auto",note=""))
        audit_append("SIM_COMPLETED",auto_id,f"{panels[0]['label']} scored {f0['score']:.0f} ({f0['grade']}) · risk {f0['risk']}"+
            (" · AUTO E-STOP" if any(p["res"]["estop"]>=0 for p in panels) else ""))
        if any(p["res"]["full"]["review"] for p in panels):
            audit_append("REVIEW_PENDING",auto_id,"High-risk outcome routed to clinician review queue (human gate)")
    sum_ph.markdown(summary_html(SS.results),unsafe_allow_html=True)
if SS.completed:
    if SS.loop and SS.playing:
        SS.hold+=1
        if SS.hold>=2:
            SS.frame=0; SS.completed=False; SS.hold=0; SS.run_seq+=1
    else:
        SS.playing=False
ctx["fig"].clear()
if SS.playing and not SS.estop_user:
    st.rerun()