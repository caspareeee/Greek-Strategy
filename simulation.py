"""Reproducible, synthetic single-Greek hedging experiment. Run: python simulation.py."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.special import ndtr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT=Path(__file__).resolve().parent/'output'; OUT.mkdir(exist_ok=True)
R=.04; M=100; K=100; DAYS=30; SEED=20261205
STRATEGIES=['Delta','Gamma','Vega']

def bs(s,t,v):
    s=np.asarray(s,dtype=float)
    if t<=0:
        return np.maximum(s-K,0), np.where(s>K,1.,np.where(s<K,0.,.5)),np.zeros_like(s),np.zeros_like(s)
    d1=(np.log(s/K)+(R+.5*v*v)*t)/(v*np.sqrt(t)); d2=d1-v*np.sqrt(t)
    phi=np.exp(-d1*d1/2)/np.sqrt(2*np.pi)
    return s*ndtr(d1)-K*np.exp(-R*t)*ndtr(d2),ndtr(d1),phi/(s*v*np.sqrt(t)),s*phi*np.sqrt(t)

def paths(n=10000,seed=SEED):
    rng=np.random.default_rng(seed)
    z=rng.standard_normal((DAYS,n)); e=rng.standard_normal((DAYS,n))
    signs=np.tile([-1.,1.],(n+1)//2)[:n]; rng.shuffle(signs)
    result={}
    for label,ps,vs in [('Stable',False,False),('Price shock',True,False),('Volatility shock',False,True),('Combined shock',True,True)]:
        s=np.full((DAYS+1,n),100.); v=np.full_like(s,.2)
        for t in range(1,DAYS+1):
            s[t]=s[t-1]*np.exp((R-.5*.2**2)/252+.2/np.sqrt(252)*z[t-1])
            vv=v[t-1]+3*(.2-v[t-1])/252+.02/np.sqrt(252)*e[t-1]
            if t==15:
                if ps: s[t]*=1+.1*signs
                if vs: vv+=.1
            v[t]=np.clip(vv,.05,.8)
        result[label]=(s,v)
    return result,signs

def hedge(s,v,strategy,cs=.0001,co=.005):
    """Trade at t=0..29; settle/liquidate at 30. Costs include opening and closing.
    Initial wealth is zero BEFORE opening fees. No commission on the fixed A leg.
    Gross and net ledgers have identical positions and their own financing.
    """
    npaths=s.shape[1]; h=np.zeros(npaths); n=np.zeros(npaths)
    a0=bs(s[0],30/252,v[0])[0]
    gross=M*a0; net=gross.copy(); costs=np.zeros(npaths); fvfees=np.zeros(npaths)
    values=[]; residual=0.; ratios=[]
    for t in range(DAYS+1):
        if t: gross*=np.exp(R/252); net*=np.exp(R/252); fvfees*=np.exp(R/252)
        a,da,ga,va=bs(s[t],(30-t)/252,v[t]); b,db,gb,vb=bs(s[t],(60-t)/252,v[t])
        if t==DAYS: ht=np.zeros(npaths); nt=np.zeros(npaths)
        elif strategy=='Delta': ht=M*da; nt=np.zeros(npaths)
        elif strategy=='Gamma': ht=np.zeros(npaths); nt=ga/gb
        else: ht=np.zeros(npaths); nt=va/vb
        fee=cs*s[t]*np.abs(ht-h)+co*M*b*np.abs(nt-n)
        trade=s[t]*(ht-h)+M*b*(nt-n)
        gross-=trade; net-=trade+fee; costs+=fee; fvfees+=fee
        h,n=ht,nt
        if t<DAYS:
            res={'Delta':-M*da+M*n*db+h,'Gamma':M*(-ga+n*gb),'Vega':M*(-va+n*vb)}[strategy]
            residual=max(residual,float(np.max(np.abs(res))))
            ratios.append(float(np.max(np.abs(n))))
        values.append(net+h*s[t]+M*n*b-M*a)
    gross-=M*a; net-=M*a
    assert np.allclose(gross-net,fvfees,atol=1e-8)
    assert residual<1e-9
    assert np.isfinite(net).all()
    return dict(net=net,gross=gross,costs=costs,values=np.array(values),residual=residual,max_contracts=max(ratios))

def validate():
    s=103.; t=.2; v=.23; eps=.001
    c,d,g,ve=bs(s,t,v)
    assert abs((bs(s+eps,t,v)[0]-bs(s-eps,t,v)[0])/(2*eps)-d)<1e-7
    assert abs((bs(s+eps,t,v)[0]-2*c+bs(s-eps,t,v)[0])/eps**2-g)<1e-6
    assert abs((bs(s,t,v+1e-5)[0]-bs(s,t,v-1e-5)[0])/2e-5-ve)<1e-5
    assert np.allclose(ve,s*s*v*t*g)
    # Pathwise accounting and target neutrality, with and without fees.
    p,_=paths(100)
    for ss,vv in p.values():
        for st in STRATEGIES:
            q=hedge(ss,vv,st,0,0); assert np.allclose(q['net'],q['gross'])
            hedge(ss,vv,st)
    # In a constant-volatility diffusion, finer delta hedging reduces RMS error.
    rng=np.random.default_rng(19); count=12000; fine=120
    increments=(R-.5*.2**2)*(30/252/fine)+.2*np.sqrt(30/252/fine)*rng.standard_normal((fine,count))
    s=np.vstack([np.full(count,100.),100*np.exp(np.cumsum(increments,axis=0))])
    rms={}
    for steps in [30,120]:
        stride=fine//steps; dt=30/252/steps; cash=np.full(count,float(bs(100,30/252,.2)[0])); h=np.zeros(count)
        for j in range(steps):
            if j: cash*=np.exp(R*dt)
            spot=s[j*stride]; hh=bs(spot,(steps-j)*dt,.2)[1]; cash-=spot*(hh-h); h=hh
        pnl=cash*np.exp(R*dt)+h*s[-1]-np.maximum(s[-1]-100,0)
        rms[steps]=float(np.sqrt(np.mean(pnl*pnl)))
    assert rms[120]<rms[30]
    return {'status':'passed','delta_RMSE_per_share':rms,'checks':['finite-difference Greeks','Gamma-Vega identity','post-trade neutrality','gross/net financing identity','zero-fee ledgers','finer delta rebalancing']}

def run():
    # Reproduce the fixed-time risk check quoted in the Chinese report.
    a=bs(100,30/252,.2); b=bs(100,60/252,.2)
    local_rows=[]
    for st,h,n in [('Delta',100*a[1],0),('Gamma',0,a[2]/b[2]),('Vega',0,a[3]/b[3])]:
        for shock,spot,iv in [('Stock +1',101,.2),('Stock -1',99,.2),('IV +1pp',100,.21)]:
            change=h*(spot-100)+M*(n*(bs(spot,60/252,iv)[0]-b[0])-(bs(spot,30/252,iv)[0]-a[0]))
            local_rows.append(dict(strategy=st,shock=shock,value_change=float(change)))
    pd.DataFrame(local_rows).to_csv(OUT/'local_risk_check.csv',index=False)
    checks=validate(); market,signs=paths(); rows=[]; direction=[]; results={}
    for label,(s,v) in market.items():
        results[label]={}
        for st in STRATEGIES:
            q=hedge(s,v,st); results[label][st]=q
            def summary(mask):
                x=q['net'][mask]
                return dict(mean_net=x.mean(),sd_net=x.std(ddof=1),MAE_gross=np.abs(q['gross'][mask]).mean(),mean_cost=q['costs'][mask].mean(),mean_SE=x.std(ddof=1)/np.sqrt(len(x)))
            rows.append(dict(scenario=label,strategy=st,**summary(np.ones(len(signs),dtype=bool))))
            if label in ['Price shock','Combined shock']:
                for sign in [-1,1]: direction.append(dict(scenario=label,direction='Down 10%' if sign<0 else 'Up 10%',strategy=st,**summary(signs==sign)))
    frame=pd.DataFrame(rows); frame.to_csv(OUT/'summary.csv',index=False)
    pd.DataFrame(direction).to_csv(OUT/'direction_summary.csv',index=False)
    checks['max_neutrality_residual']=max(q['residual'] for rr in results.values() for q in rr.values())
    (OUT/'validation.json').write_text(json.dumps(checks,indent=2))
    colors=['#2266a1','#da8540','#389477']; plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axs=plt.subplots(2,2,figsize=(10,6))
    for ax,(label,rr) in zip(axs.flat,results.items()):
        for st,col in zip(STRATEGIES,colors): ax.hist(rr[st]['net'],bins=65,histtype='step',density=True,label=st,color=col)
        ax.set(title=label,xlabel='Terminal net P&L ($ per short contract)',ylabel='Density'); ax.axvline(0,color='gray',lw=.6)
    axs[0,0].legend(); fig.tight_layout(); fig.savefig(OUT/'distributions.png',dpi=180); plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(10,3.6))
    for ax,metric,title in zip(axs,['sd_net','mean_cost'],['P&L standard deviation','Mean transaction cost']):
        for j,(st,col) in enumerate(zip(STRATEGIES,colors)):
            ax.bar(np.arange(4)+(j-1)*.24,frame[frame.strategy==st][metric],width=.24,label=st,color=col)
        ax.set_xticks(np.arange(4),['Stable','Price','Volatility','Combined']); ax.set(title=title,ylabel='$ per short contract')
    axs[0].legend(); fig.tight_layout(); fig.savefig(OUT/'comparison.png',dpi=180); plt.close(fig)
    label='Combined shock'; s,v=market[label]; idx=int(np.flatnonzero(signs<0)[0]); fig,axs=plt.subplots(3,1,figsize=(9,6),sharex=True)
    axs[0].plot(s[:,idx]); axs[0].set_ylabel('Stock ($)'); axs[1].plot(v[:,idx]*100); axs[1].set_ylabel('IV (%)')
    for st,col in zip(STRATEGIES,colors): axs[2].plot(results[label][st]['values'][:,idx],label=st,color=col)
    axs[2].legend(ncol=3); axs[2].set(ylabel='Net value ($)',xlabel='Trading day')
    for ax in axs: ax.axvline(15,color='gray',ls='--',lw=.8)
    fig.tight_layout(); fig.savefig(OUT/'example.png',dpi=180); plt.close(fig)
    print(frame.round(3).to_string(index=False)); print(json.dumps(checks,indent=2))
    return frame,checks

if __name__=='__main__': run()
