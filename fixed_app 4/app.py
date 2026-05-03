
import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import time

from src.simulator import TargetSimulator
from src.sensors import SensorSuite
from src.fusion import fuse_detections
from src.tracker import KalmanTracker
from src.custody import compute_custody
from src.reacquisition import make_heatmap
from src.bandit import ContextualThompsonBandit
from src.config import WORLD_SIZE, SENSOR_COLORS, ACTION_LABELS

st.set_page_config(page_title="Sensor Custody Decision UI", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Share+Tech+Mono&family=Rajdhani:wght@300;400;500;600;700&family=Orbitron:wght@400;700;900&display=swap');
:root{--bg:#030912;--panel:#060f1e;--border:#1a4a7a;--cyan:#00d4ff;--green:#00ff88;--amber:#ffaa00;--red:#ff3355;--text:#a0c4e0;--bright:#d0e8f8;--dim:#5c7f99}
html,body,[data-testid="stAppViewContainer"],.stApp{background:var(--bg)!important;color:var(--bright)!important;font-family:'Rajdhani',sans-serif!important}
[data-testid="stHeader"]{background:rgba(3,9,18,0)!important}.block-container{padding-top:.5rem!important;max-width:100%!important}[data-testid="stToolbar"]{display:none}
.command-header{border:1px solid var(--border);background:linear-gradient(90deg,#030912 0%,#04152a 50%,#030912 100%);box-shadow:0 0 25px rgba(0,212,255,.10);padding:10px 16px;margin-bottom:8px;display:flex;align-items:center;justify-content:space-between;gap:12px}
.logo{font-family:'Orbitron',monospace;font-size:18px;font-weight:900;letter-spacing:4px;color:var(--cyan);text-shadow:0 0 20px rgba(0,212,255,.55)}.logo span{color:var(--dim);font-weight:400}
.header-pills{display:flex;gap:10px;align-items:center;flex-wrap:wrap;justify-content:flex-end}.stat-pill{font-family:'Share Tech Mono',monospace;font-size:12px;padding:5px 10px;border:1px solid var(--border);background:rgba(0,50,100,.28);color:var(--bright);letter-spacing:1px}.stat-pill .val{color:var(--cyan);margin-left:6px}.sys-status{color:var(--green);text-shadow:0 0 8px var(--green)}
.card{border:1px solid var(--border);background:linear-gradient(180deg,rgba(6,15,30,.96),rgba(5,12,24,.96));box-shadow:0 0 18px rgba(0,150,255,.06);padding:0;margin-bottom:8px}.card-header{font-family:'Orbitron',monospace;font-size:10px;letter-spacing:3px;color:#0099bb;background:rgba(0,20,40,.82);border-bottom:1px solid rgba(26,74,122,.75);padding:7px 10px;display:flex;justify-content:space-between;align-items:center}.card-body{padding:12px}
.big-status{font-family:'Orbitron',monospace;font-size:34px;font-weight:900;text-align:center;letter-spacing:5px;margin:4px 0 0}.reason{font-family:'Share Tech Mono',monospace;color:var(--dim);text-align:center;font-size:13px;margin-bottom:12px}
.simple-row{display:grid;grid-template-columns:120px 1fr;gap:12px;align-items:center;margin:8px 0;font-family:'Share Tech Mono',monospace;font-size:13px}.simple-label{color:var(--dim)}.simple-value{color:var(--bright);font-weight:700}.good{color:var(--green)!important}.warn{color:var(--amber)!important}.bad{color:var(--red)!important}.cyan{color:var(--cyan)!important}
.gauge-bg{height:13px;border:1px solid rgba(26,74,122,.8);background:rgba(0,30,60,.55);overflow:hidden}.gauge-fill{height:100%;transition:width .35s ease}
.sensor-grid{display:grid;grid-template-columns:1fr 1fr;gap:7px}.sensor-item{border:1px solid rgba(26,74,122,.7);background:rgba(0,20,40,.45);padding:8px}.sensor-name{font-family:'Orbitron',monospace;font-size:10px;letter-spacing:2px;margin-bottom:5px}.sensor-meta{font-family:'Share Tech Mono',monospace;color:var(--dim);display:flex;justify-content:space-between;font-size:11px}
.decision-action{font-family:'Orbitron',monospace;font-size:15px;letter-spacing:2px;color:var(--amber);margin-bottom:8px}.decision-reason,.event-box{font-family:'Share Tech Mono',monospace;color:var(--text);font-size:12px;line-height:1.5}
.metric-grid{display:grid;grid-template-columns:1fr 1fr;gap:7px}.metric-box{border:1px solid rgba(26,74,122,.7);background:rgba(0,15,30,.48);padding:8px}.metric-label{font-family:'Share Tech Mono',monospace;font-size:10px;color:var(--dim);letter-spacing:1px}.metric-value{font-family:'Orbitron',monospace;font-size:20px;font-weight:900;color:var(--cyan)}
.alert-red,.alert-amber,.alert-green{font-family:'Orbitron',monospace;letter-spacing:2px;padding:8px 12px;text-align:center;margin-bottom:0}.alert-red{color:var(--red);border:1px solid var(--red);background:rgba(120,0,20,.18)}.alert-amber{color:var(--amber);border:1px solid var(--amber);background:rgba(120,70,0,.16)}.alert-green{color:var(--green);border:1px solid rgba(0,255,136,.6);background:rgba(0,100,50,.12)}
.alert-zone{display:flex;flex-direction:column;justify-content:flex-start;gap:4px;margin-bottom:8px}
div[data-testid="stPlotlyChart"]{border:1px solid var(--border);background:var(--panel);box-shadow:0 0 18px rgba(0,150,255,.07)}.stButton>button{font-family:'Orbitron',monospace!important;letter-spacing:2px!important;border:1px solid var(--border)!important;background:rgba(0,40,80,.65)!important;color:var(--cyan)!important;border-radius:0!important}
div[data-testid="stSlider"]{padding-top:0!important;padding-bottom:0!important}
div[data-testid="stSlider"] label{font-family:'Share Tech Mono',monospace!important;font-size:11px!important;color:var(--dim)!important;white-space:nowrap!important;min-height:unset!important}
div[data-testid="column"]{min-height:0!important}
</style>
""", unsafe_allow_html=True)

def reset_state():
    st.session_state.sim=TargetSimulator()
    st.session_state.sensors=SensorSuite()
    st.session_state.tracker=KalmanTracker()
    st.session_state.bandit=ContextualThompsonBandit()
    st.session_state.history=[]
    st.session_state.action=None
    st.session_state.prev_custody=.8
    st.session_state.custody_up_frames=0
    st.session_state.total_frames=0
    st.session_state.reacq_active=False
    st.session_state.reacq_start=None
    st.session_state.last_reacq_time=None
    st.session_state.id_switches=0
    st.session_state.false_tracks=0
    st.session_state.running=False
    st.session_state.manual_step=False
    st.session_state.speed_multiplier=1.0
    st.session_state.force_reposition=False
    st.session_state.reposition_count=0
    st.session_state.reposition_lost_frames=0
    st.session_state.dropout_prob=0.0
    st.session_state.false_det_rate=0.0
    st.session_state.recovery_times=[]
    st.session_state.loss_start_frame=None
    st.session_state.in_loss=False

def get_covariance_ellipse(mean,cov,n_points=120,scale=2.6):
    vals,vecs=np.linalg.eigh(cov)
    order=vals.argsort()[::-1]
    vals=np.maximum(vals[order],1e-6)
    vecs=vecs[:,order]
    theta=np.linspace(0,2*np.pi,n_points)
    circle=np.stack([np.cos(theta),np.sin(theta)])
    ellipse=vecs@np.diag(np.sqrt(vals)*scale)@circle
    return ellipse[0]+mean[0], ellipse[1]+mean[1]

def status_color(s): return {'maintained':'#00ff88','degraded':'#ffaa00','lost':'#ff3355'}.get(s,'#00d4ff')
def status_text(s): return {'maintained':'LOCKED','degraded':'DEGRADED','lost':'LOST'}.get(s,'UNKNOWN')
def uncertainty_label(cov_trace):
    if cov_trace < 5: return "LOW","good"
    if cov_trace < 25: return "MEDIUM","warn"
    return "HIGH","bad"
def action_icon(a): return '📡' if 'radar' in a else '📷' if 'eo' in a else '🌡️' if 'ir' in a else '📻' if 'rf' in a else '🔄' if 'multi' in a else '🎯'
def event_text(t,status):
    if 35 <= t <= 65: return "Target maneuver + sensor degradation detected → uncertainty expanding → reacquisition logic active."
    if status=='maintained': return "Stable tracking. The system is maintaining custody and monitoring for degradation."
    if status=='degraded': return "Custody degraded. The system is requesting multi-sensor confirmation."
    return "Custody lost. The system is prioritizing reacquisition over normal tracking."
def confidence_bar(value,color):
    value=float(np.clip(value,0,1))
    return f'<div class="gauge-bg"><div class="gauge-fill" style="width:{value*100:.0f}%;background:linear-gradient(90deg,{color}88,{color});"></div></div>'
def decision_lines(status,cov_label,n_sensors):
    if status=='maintained':
        return ["Custody is high enough to stay in tracking mode.",f"Uncertainty is {cov_label.lower()}; no broad search needed.","Decision: preserve lock and avoid expensive reacquisition."]
    if status=='degraded':
        return ["Custody dropped below the high-confidence threshold.",f"{n_sensors}/4 sensors support the track this frame.","Decision: confirm identity before declaring target lost."]
    return ["Custody is below the lost threshold.",f"Uncertainty is {cov_label.lower()}; search space is expanding.","Decision: switch to exploration and task the best reacquisition arm."]
def sensor_box(name,key,active,detections):
    color=SENSOR_COLORS[key]; opacity='1' if active else '.38'; border=color if active else '#ff3355'; sigma={'radar':'LOW','eo':'HIGH','ir':'MED','rf':'COARSE'}[key]; cls='good' if active else 'bad'
    return f'<div class="sensor-item" style="opacity:{opacity};border-color:{border}77;"><div class="sensor-name" style="color:{color};">{name}</div><div class="sensor-meta"><span>DET/s</span><span class="{cls}">{detections if active else 0}</span></div><div class="sensor-meta"><span>σ</span><span>{sigma}</span></div></div>'

if 'sim' not in st.session_state:
    reset_state()

with st.sidebar:
    st.markdown("### Demo Controls")
    steps=st.slider("Steps per refresh",1,5,1)

    st.markdown("### Stress Test Controls")
    st.session_state.speed_multiplier = st.slider(
        "Target speed multiplier",
        min_value=0.5, max_value=5.0,
        value=float(st.session_state.get("speed_multiplier", 1.0)),
        step=0.5,
        help="Increase this to test whether the tracker can keep up with fast motion."
    )
    st.session_state.dropout_prob = st.slider(
        "Sensor dropout probability",
        min_value=0.0, max_value=0.30,
        value=float(st.session_state.get("dropout_prob", 0.0)),
        step=0.02,
        help="Per-frame probability that any sensor blacks out for 3–8 frames."
    )
    st.session_state.false_det_rate = st.slider(
        "False detection rate (per frame)",
        min_value=0.0, max_value=4.0,
        value=float(st.session_state.get("false_det_rate", 0.0)),
        step=0.25,
        help="Mean number of spurious detections injected per frame across all sensors."
    )

    if st.button("⚡ Reposition target"):
        st.session_state.force_reposition = True
        st.session_state.reposition_count += 1
        st.session_state.reposition_lost_frames = 12
        st.rerun()

    if st.button("▶ START" if not st.session_state.running else "⏸ PAUSE"):
        st.session_state.running=not st.session_state.running
        st.rerun()
    if st.button("Step once"):
        st.session_state.manual_step=True
        st.rerun()
    if st.button("Reset simulation"):
        reset_state()
        st.rerun()
    st.caption("Use START with steps = 1 for smoothest motion. Use speed/reposition to stress-test resilience.")

def run_one_step():
    sim=st.session_state.sim; sensors=st.session_state.sensors; tracker=st.session_state.tracker; bandit=st.session_state.bandit

    # Stress test: punctually reposition the true target.
    # The tracker is NOT reset, so it must recover using uncertainty + reacquisition.
    if st.session_state.get("force_reposition", False):
        rng = np.random.default_rng(1000 + int(st.session_state.get("reposition_count", 0)))
        new_x = rng.uniform(15, 85)
        new_y = rng.uniform(15, 85)
        vx = sim.state[2]
        vy = sim.state[3]
        speed = max(0.4, np.sqrt(vx*vx + vy*vy))
        angle = rng.uniform(0, 2*np.pi)
        sim.state = np.array([new_x, new_y, speed*np.cos(angle), speed*np.sin(angle)])
        st.session_state.force_reposition = False

    true_state=sim.step()

    # Stress test: make target motion faster without changing tracker assumptions.
    speed_mult = float(st.session_state.get("speed_multiplier", 1.0))
    if speed_mult != 1.0:
        extra_dt = speed_mult - 1.0
        sim.state[0] = np.clip(sim.state[0] + sim.state[2] * extra_dt, 5, WORLD_SIZE - 5)
        sim.state[1] = np.clip(sim.state[1] + sim.state[3] * extra_dt, 5, WORLD_SIZE - 5)
        true_state = sim.state.copy()

    tracker.predict()
    detections=sensors.detect(true_state, sim.t, st.session_state.action,
                              dropout_prob=float(st.session_state.get("dropout_prob", 0.0)),
                              false_det_rate=float(st.session_state.get("false_det_rate", 0.0)),
                              world_size=WORLD_SIZE)

    # After a teleport/reposition, do NOT instantly give the sensors the new target location.
    # This simulates actual loss-of-custody: the target disappeared from predicted area,
    # then sensors need several frames to reacquire it.
    if st.session_state.get("reposition_lost_frames", 0) > 0:
        remaining = st.session_state.reposition_lost_frames

        if remaining > 7:
            # Complete detection blackout right after the jump.
            detections = []
        else:
            # Gradual reacquisition: keep only some detections with increasing probability.
            reacq_prob = (7 - remaining) / 7.0
            rng = np.random.default_rng(5000 + int(latest["t"]) if "latest" in globals() else 5000 + sim.t)
            detections = [d for d in detections if rng.random() < reacq_prob]

        st.session_state.reposition_lost_frames -= 1

    fused=fuse_detections(detections)
    tracker.update(fused)
    custody=compute_custody(tracker,fused)
    reward=custody['score']-st.session_state.prev_custody
    if st.session_state.action is not None:
        reward-=.02
        if custody['status']=='maintained': reward+=.10
        bandit.update(reward)
    if custody['status']=='maintained': action='radar_focused_track'
    elif custody['status']=='degraded': action='multi_sensor_confirm'
    else: action,_=bandit.choose(custody,tracker)
    if custody['status']!='maintained' and not st.session_state.reacq_active:
        st.session_state.reacq_active=True; st.session_state.reacq_start=sim.t
        st.session_state.in_loss=True; st.session_state.loss_start_frame=sim.t
    if custody['status']=='maintained' and st.session_state.reacq_active:
        ttr = sim.t - st.session_state.reacq_start
        st.session_state.last_reacq_time = ttr
        st.session_state.reacq_active=False; st.session_state.reacq_start=None
        if st.session_state.in_loss:
            st.session_state.recovery_times.append((sim.t, ttr))
            st.session_state.in_loss=False; st.session_state.loss_start_frame=None
    n_false = sum(1 for d in detections if d.get('is_false', False))
    dropped = list(sensors.dropped_sensors)
    st.session_state.action=action; st.session_state.prev_custody=custody['score']; st.session_state.total_frames+=1
    if custody['status']=='maintained': st.session_state.custody_up_frames+=1
    st.session_state.history.append({'t':sim.t,'true_x':true_state[0],'true_y':true_state[1],'track_x':tracker.x[0],'track_y':tracker.x[1],'custody':custody['score'],'status':custody['status'],'action':action,'n_detections':len(detections),'n_false_det':n_false,'dropped_sensors':dropped,'detections':detections,'fused':fused,'cov_trace':float(np.trace(tracker.P[:2,:2])),'reward':reward,'agreement':custody['agreement']})

if st.session_state.running or st.session_state.pop('manual_step',False):
    for _ in range(steps): run_one_step()
if len(st.session_state.history)==0:
    run_one_step()

latest=st.session_state.history[-1]; tracker=st.session_state.tracker; hist=pd.DataFrame(st.session_state.history)
uptime=int(100*st.session_state.custody_up_frames/max(1,st.session_state.total_frames))
header_status=status_text(latest['status']); current_color=status_color(latest['status'])
detected=[d['sensor'] for d in latest['detections']]
counts={s:detected.count(s) for s in ['radar','eo','ir','rf']}
active_sensors=len(set(detected))
uncert_label,uncert_class=uncertainty_label(latest['cov_trace'])

st.markdown(f'<div class="command-header"><div class="logo">IMM<span>·</span>MHT <span>// SENSOR CUSTODY SYSTEM</span></div><div class="header-pills"><div class="stat-pill">TARGETS<span class="val">1</span></div><div class="stat-pill">CUSTODY<span class="val">{header_status}</span></div><div class="stat-pill">ACTIVE SENSORS<span class="val">{active_sensors}/4</span></div><div class="stat-pill">UPTIME<span class="val">{uptime}%</span></div><div class="stat-pill">SPEED<span class="val">{st.session_state.get("speed_multiplier",1.0):.1f}x</span></div><div class="stat-pill">REPOS<span class="val">{st.session_state.get("reposition_count",0)}</span></div><div class="stat-pill">SEARCH DELAY<span class="val">{st.session_state.get("reposition_lost_frames",0)}</span></div><div class="stat-pill"><span class="sys-status">● PY SIM MODE</span></div><div class="stat-pill">RUN<span class="val">{"ON" if st.session_state.running else "PAUSED"}</span></div><div class="stat-pill">FRAME<span class="val">{latest["t"]:04d}</span></div></div></div>', unsafe_allow_html=True)

# --- Alert zone: fixed-height container so controls below never shift ---
_alert_lines = []
if 35 <= latest['t'] <= 65:
    _alert_lines.append('<div class="alert-red">🚨 TARGET MANEUVER + SENSOR DEGRADATION // REACQUISITION LOGIC ACTIVE</div>')
elif latest['status'] == 'lost':
    _alert_lines.append('<div class="alert-red">● LOST // SWITCHING FROM TRACKING TO SEARCH</div>')
elif latest['status'] == 'degraded':
    _alert_lines.append('<div class="alert-amber">◑ DEGRADED // REQUESTING MULTI-SENSOR CONFIRMATION</div>')
else:
    _alert_lines.append('<div class="alert-green">● NORMAL TRACKING // CUSTODY MAINTAINED</div>')
if st.session_state.get("speed_multiplier", 1.0) > 1.0:
    _alert_lines.append(f'<div class="alert-amber">⚡ STRESS TEST ACTIVE // TARGET SPEED = {st.session_state.get("speed_multiplier",1.0):.1f}x</div>')
if st.session_state.get("reposition_lost_frames", 0) > 0:
    _alert_lines.append(f'<div class="alert-red">⚡ TARGET REPOSITIONED // SENSOR SEARCH DELAY ACTIVE: {st.session_state.get("reposition_lost_frames",0)} FRAMES REMAINING</div>')
st.markdown(f'<div class="alert-zone">{"".join(_alert_lines)}</div>', unsafe_allow_html=True)


ctrl1,ctrl2,ctrl3,ctrl4,ctrl5,ctrl6,ctrl7=st.columns([1,1,1,1.5,1.5,1,1])
with ctrl1:
    if st.button('▶ START / PAUSE',key='main_start_pause'):
        st.session_state.running=not st.session_state.running; st.rerun()
with ctrl2:
    if st.button('STEP',key='main_step'):
        st.session_state.manual_step=True; st.rerun()
with ctrl3:
    if st.button('⚡ REPOSITION',key='main_reposition'):
        st.session_state.force_reposition=True
        st.session_state.reposition_count += 1
        st.session_state.reposition_lost_frames = 12
        st.rerun()
with ctrl4:
    st.session_state.speed_multiplier = st.slider(
        "Target speed",
        min_value=0.5, max_value=5.0,
        value=float(st.session_state.get("speed_multiplier", 1.0)),
        step=0.5, key="main_speed_slider"
    )
with ctrl5:
    st.session_state.dropout_prob = st.slider(
        "Sensor dropout",
        min_value=0.0, max_value=0.30,
        value=float(st.session_state.get("dropout_prob", 0.0)),
        step=0.02, key="main_dropout_slider"
    )
with ctrl6:
    st.session_state.false_det_rate = st.slider(
        "False dets/frame",
        min_value=0.0, max_value=4.0,
        value=float(st.session_state.get("false_det_rate", 0.0)),
        step=0.25, key="main_false_det_slider"
    )
with ctrl7:
    st.markdown(f"<div class='stat-pill' style='margin-bottom:4px'>MODE<span class='val'>{'REACQ' if latest['status']!='maintained' else 'TRACK'}</span></div>", unsafe_allow_html=True)
    if st.button('RESET',key='main_reset'):
        reset_state(); st.rerun()

left,right=st.columns([2.45,1.15],gap='small')
with left:
    fig=go.Figure(); grid_color='rgba(0,180,255,0.08)'
    for val in range(0,101,10):
        fig.add_shape(type='line',x0=val,x1=val,y0=0,y1=100,line=dict(color=grid_color,width=1),layer='below')
        fig.add_shape(type='line',y0=val,y1=val,x0=0,x1=100,line=dict(color=grid_color,width=1),layer='below')
    for r in [18,32,46]:
        fig.add_shape(type='circle',x0=50-r,y0=50-r,x1=50+r,y1=50+r,line=dict(color='rgba(0,180,255,0.10)',width=1),layer='below')
    if latest['status']!='maintained':
        X,Y,Z=make_heatmap(tracker)
        fig.add_trace(go.Heatmap(x=X[0],y=Y[:,0],z=Z,colorscale=[[0,'rgba(0,0,0,0)'],[.25,'rgba(0,212,255,.20)'],[.55,'rgba(255,170,0,.40)'],[1,'rgba(255,51,85,.70)']],opacity=.68,showscale=False,name='SEARCH HEATMAP',hoverinfo='skip'))
    fig.add_trace(go.Scatter(x=hist['true_x'],y=hist['true_y'],mode='lines',name='TRUE TARGET PATH',line=dict(width=4,color='#ff3355')))
    fig.add_trace(go.Scatter(x=hist['track_x'],y=hist['track_y'],mode='lines',name='TRACK ESTIMATE',line=dict(width=3,color='#00d4ff',dash='dash')))
    fig.add_trace(go.Scatter(x=[hist['true_x'].iloc[-1]],y=[hist['true_y'].iloc[-1]],mode='markers',name='TRUE TARGET',marker=dict(size=13,symbol='diamond',color='#ff3355',line=dict(color='white',width=1))))
    for d in latest['detections']:
        fig.add_trace(go.Scatter(x=[d['z'][0]],y=[d['z'][1]],mode='markers',name=f"{d['sensor'].upper()} DET",marker=dict(size=8 if d['sensor']!='rf' else 10,color=SENSOR_COLORS.get(d['sensor'],'#999'),opacity=.42,line=dict(color='rgba(255,255,255,.2)',width=1)),showlegend=False))
    if latest['fused'] is not None:
        z=latest['fused']['z']; fig.add_trace(go.Scatter(x=[z[0]],y=[z[1]],mode='markers',name='FUSED DETECTION',marker=dict(size=12,symbol='square',color='white',line=dict(color='#00d4ff',width=2))))
    fig.add_trace(go.Scatter(x=[tracker.x[0]],y=[tracker.x[1]],mode='markers+text',text=['T001'],textposition='top right',name='CURRENT TRACK',marker=dict(size=20,symbol='triangle-up',color=current_color,line=dict(color='white',width=1.5)),textfont=dict(color=current_color,family='Orbitron',size=12)))
    ex,ey=get_covariance_ellipse(tracker.x[:2],tracker.P[:2,:2])
    fill='rgba(255,51,85,.10)' if latest['status']=='lost' else 'rgba(255,170,0,.10)' if latest['status']=='degraded' else 'rgba(0,255,136,.06)'
    fig.add_trace(go.Scatter(x=ex,y=ey,mode='lines',fill='toself',name='UNCERTAINTY REGION',line=dict(color=current_color,width=2.4,dash='dot'),fillcolor=fill))
    fig.update_layout(title=dict(text='TRACKING DISPLAY // DECISION VIEW',font=dict(family='Orbitron',color='#0099bb',size=13),x=.01,y=.98),height=665,paper_bgcolor='#060f1e',plot_bgcolor='#030912',xaxis=dict(range=[0,WORLD_SIZE],title='X',color='#a0c4e0',gridcolor='rgba(0,0,0,0)',zeroline=False),yaxis=dict(range=[0,WORLD_SIZE],title='Y',color='#a0c4e0',gridcolor='rgba(0,0,0,0)',zeroline=False,scaleanchor='x'),legend=dict(orientation='h',yanchor='bottom',y=-.14,xanchor='left',x=0,font=dict(color='#a0c4e0',family='Share Tech Mono',size=10),bgcolor='rgba(0,0,0,0)'),margin=dict(l=25,r=25,t=42,b=70),font=dict(family='Rajdhani',color='#d0e8f8'))
    st.plotly_chart(fig,width='stretch')

with right:
    cs=latest['custody']; conf_class='good' if latest['status']=='maintained' else 'warn' if latest['status']=='degraded' else 'bad'; action=latest['action']; reward=latest['reward']
    decision_html=''.join([f'• {line}<br>' for line in decision_lines(latest['status'],uncert_label,active_sensors)])
    st.markdown(f'<div class="card"><div class="card-header"><span>CUSTODY STATUS</span><span style="color:{current_color};">● {header_status}</span></div><div class="card-body"><div class="big-status" style="color:{current_color};text-shadow:0 0 12px {current_color}66;">{header_status}</div><div class="reason">{event_text(latest["t"],latest["status"])}</div><div class="simple-row"><div class="simple-label">Confidence</div><div>{confidence_bar(cs,current_color)}</div></div><div class="simple-row"><div class="simple-label">Score</div><div class="simple-value {conf_class}">{cs:.2f}</div></div><div class="simple-row"><div class="simple-label">Uncertainty</div><div class="simple-value {uncert_class}">{uncert_label}</div></div><div class="simple-row"><div class="simple-label">Sensors Active</div><div class="simple-value">{active_sensors}/4</div></div></div></div>', unsafe_allow_html=True)
    st.markdown(f'<div class="card"><div class="card-header"><span>SYSTEM DECISION</span><span style="color:#ffaa00;">BANDIT</span></div><div class="card-body"><div class="decision-action">{action_icon(action)} {ACTION_LABELS.get(action,action).upper()}</div><div class="decision-reason"><b>WHY:</b><br>{decision_html}<br><b>Reward signal:</b> <span class="cyan">R={reward:+.2f}</span></div></div></div>', unsafe_allow_html=True)
    mode='TRACKING' if latest['status']=='maintained' else 'REACQUISITION'
    st.markdown(f'<div class="card"><div class="card-header"><span>EVENT NARRATION</span><span class="{conf_class}">{mode}</span></div><div class="card-body"><div class="event-box">{event_text(latest["t"],latest["status"])}</div></div></div>', unsafe_allow_html=True)
    sensor_html=sensor_box('RADAR','radar',counts['radar']>0,counts['radar'])+sensor_box('EO','eo',counts['eo']>0,counts['eo'])+sensor_box('IR','ir',counts['ir']>0,counts['ir'])+sensor_box('RF','rf',counts['rf']>0,counts['rf'])
    st.markdown(f'<div class="card"><div class="card-header"><span>SENSOR SUPPORT</span></div><div class="card-body"><div class="sensor-grid">{sensor_html}</div></div></div>', unsafe_allow_html=True)

    dropout_pct = int(st.session_state.get("dropout_prob", 0.0) * 100)
    false_rate  = float(st.session_state.get("false_det_rate", 0.0))
    st.markdown(f'<div class="card"><div class="card-header"><span>RESILIENCE TEST</span><span class="cyan">LIVE</span></div><div class="card-body"><div class="simple-row"><div class="simple-label">Speed</div><div class="simple-value">{st.session_state.get("speed_multiplier",1.0):.1f}x</div></div><div class="simple-row"><div class="simple-label">Repositions</div><div class="simple-value">{st.session_state.get("reposition_count",0)}</div></div><div class="simple-row"><div class="simple-label">Dropout</div><div class="simple-value {"warn" if dropout_pct>0 else ""}">{dropout_pct}%</div></div><div class="simple-row"><div class="simple-label">False Dets</div><div class="simple-value {"warn" if false_rate>0 else ""}">{false_rate:.2f}/f</div></div><div class="decision-reason" style="margin-top:6px">Speed tests motion robustness. Dropout blacks out sensors for 3–8 frames. False detections inject ghost returns. Reposition simulates disappearance/reappearance.</div></div></div>', unsafe_allow_html=True)

    rtimes = st.session_state.get("recovery_times", [])
    reacq=f"{latest['t']-st.session_state.reacq_start}f" if st.session_state.reacq_active and st.session_state.reacq_start is not None else (f"{st.session_state.last_reacq_time}f" if st.session_state.last_reacq_time is not None else '---')
    avg_ttr = f"{np.mean([r[1] for r in rtimes]):.1f}f" if rtimes else '---'
    n_recoveries = len(rtimes)
    st.markdown(f'<div class="card"><div class="card-header"><span>MISSION METRICS</span></div><div class="card-body"><div class="metric-grid"><div class="metric-box"><div class="metric-label">LAST TTR</div><div class="metric-value">{reacq}</div></div><div class="metric-box"><div class="metric-label">CUST UPTIME</div><div class="metric-value {"good" if uptime>80 else "warn" if uptime>50 else "bad"}">{uptime}%</div></div><div class="metric-box"><div class="metric-label">AVG TTR</div><div class="metric-value {"good" if rtimes and np.mean([r[1] for r in rtimes])<8 else "warn" if rtimes else ""}">{avg_ttr}</div></div><div class="metric-box"><div class="metric-label">RECOVERIES</div><div class="metric-value cyan">{n_recoveries}</div></div></div></div></div>', unsafe_allow_html=True)

c1,c2,c3,c4=st.columns([1,1,1,1],gap='small')
with c1:
    f=go.Figure(); f.add_trace(go.Scatter(x=hist['t'],y=hist['custody'],mode='lines',line=dict(color='#00ff88',width=3),fill='tozeroy',fillcolor='rgba(0,255,136,.08)')); f.add_hline(y=.75,line=dict(color='rgba(0,255,136,.35)',dash='dot')); f.add_hline(y=.40,line=dict(color='rgba(255,51,85,.35)',dash='dot')); f.update_layout(title='CUSTODY SCORE HISTORY',height=190,paper_bgcolor='#060f1e',plot_bgcolor='#030912',margin=dict(l=20,r=10,t=35,b=20),font=dict(color='#a0c4e0',family='Share Tech Mono'),xaxis=dict(showgrid=False),yaxis=dict(range=[0,1],gridcolor='rgba(0,180,255,.08)')); st.plotly_chart(f,width='stretch')
with c2:
    f=go.Figure()
    f.add_trace(go.Scatter(x=hist['t'],y=hist['cov_trace'],mode='lines',line=dict(color='#ffaa00',width=3),fill='tozeroy',fillcolor='rgba(255,170,0,.08)'))
    if 'n_false_det' in hist.columns:
        f.add_trace(go.Scatter(x=hist['t'],y=hist['n_false_det'],mode='lines',name='FALSE DETS',line=dict(color='#ff3355',width=1.5,dash='dot'),yaxis='y2'))
    f.update_layout(title='UNCERTAINTY / COVARIANCE',height=190,paper_bgcolor='#060f1e',plot_bgcolor='#030912',margin=dict(l=20,r=10,t=35,b=20),font=dict(color='#a0c4e0',family='Share Tech Mono'),xaxis=dict(showgrid=False),yaxis=dict(gridcolor='rgba(0,180,255,.08)'),yaxis2=dict(overlaying='y',side='right',showgrid=False,title='',color='rgba(255,51,85,0.55)')); st.plotly_chart(f,width='stretch')
with c3:
    # Time-to-recovery moving average chart
    rtimes = st.session_state.get("recovery_times", [])
    f = go.Figure()
    if len(rtimes) >= 1:
        frames_at = [r[0] for r in rtimes]
        ttrs      = [r[1] for r in rtimes]
        f.add_trace(go.Bar(x=frames_at, y=ttrs, name='TTR', marker_color='rgba(0,212,255,0.45)', marker_line_color='#00d4ff', marker_line_width=1))
        win = min(5, len(ttrs))
        ma = [float(np.mean(ttrs[max(0,i-win+1):i+1])) for i in range(len(ttrs))]
        f.add_trace(go.Scatter(x=frames_at, y=ma, mode='lines+markers', name=f'MA({win})', line=dict(color='#ffaa00', width=2.5), marker=dict(size=6, color='#ffaa00')))
    f.update_layout(title='TIME TO RECOVERY (frames)',height=190,paper_bgcolor='#060f1e',plot_bgcolor='#030912',margin=dict(l=20,r=10,t=35,b=20),font=dict(color='#a0c4e0',family='Share Tech Mono'),xaxis=dict(showgrid=False,title='frame recovered'),yaxis=dict(gridcolor='rgba(0,180,255,.08)',title='frames',rangemode='tozero'),legend=dict(font=dict(size=9),bgcolor='rgba(0,0,0,0)',x=0.01,y=0.98),showlegend=len(rtimes)>=1)
    st.plotly_chart(f,width='stretch')
with c4:
    recent=hist.tail(7)[['t','status','action','n_detections','reward']].copy(); recent['reward']=recent['reward'].map(lambda x:f'{x:+.2f}')
    st.markdown('<div class="card"><div class="card-header"><span>DECISION LOG</span></div><div class="card-body">',unsafe_allow_html=True); st.dataframe(recent,width='stretch',hide_index=True); st.markdown('</div></div>',unsafe_allow_html=True)

if st.session_state.running:
    time.sleep(.35)
    st.rerun()
