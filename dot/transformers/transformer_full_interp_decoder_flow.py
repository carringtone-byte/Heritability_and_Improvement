"""Biological-generation analogy made measurable: packet, internal carriers, intervention, child."""
import json,hashlib,math
from pathlib import Path
import torch
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from transformer_p31_sentence_decoder import BASE,FRESH,G,ARMS,TRAIN,NEW,Decoder,P,basis,split,packetids,prompts,psource
from transformer_full_interp_decoder import OUT,folder_iter,get_qkv,routes,mapped,decomp,val_input,tail
D=OUT.parent
CS={'transport':'#076D80','guided':'#D87535','codec':'#6951A2','shuffled':'#737981'}
def coeff(z,y,k):
    zf=torch.fft.rfft(z.contiguous(),dim=-1)[:,k]*(2/P)
    a=zf*torch.exp(2j*torch.pi*k*y/P)
    return a
def pack(z,y,k):
    a=coeff(z,y,k); f=torch.fft.rfft(z.contiguous(),dim=-1)[:,1:]*(2/P)
    allraw=f*torch.exp(2j*torch.pi*(torch.arange(1,f.shape[1]+1)[None,:]*y[:,None])/P)
    ag=allraw.mean(0)
    co=a.mean()
    return {'real':float(co.real),'imag':float(co.imag),'amp':float(co.abs()),'phase':float(co.angle()),
        'coherence':float(co.abs()/a.abs().mean().clamp_min(1e-9)),
        'mode':int(ag.abs().argmax())+1,'mode_share':float(co.abs()**2/ag.abs().square().sum().clamp_min(1e-9))}
@torch.inference_mode()
def extract():
    torch.set_num_threads(2)
    audits=json.loads((BASE/'audit.json').read_text())['hashes']
    records=[]
    for root,sp,k,g,arm,pt in folder_iter():
        assert hashlib.sha256(pt.read_bytes()).hexdigest()==audits[pt.relative_to(BASE).as_posix()]
        ck=torch.load(pt,weights_only=True,map_location='cpu')
        _,va,_=split(P,sp,.85);tr,_,_=split(P,sp,.85)
        m=Decoder(64);m.load_state_dict(ck['model']);m.eval()
        X,ay=prompts(packetids(tr,2*P),TRAIN,False)
        zend=m(X)[:,2:P+2];assert torch.allclose(zend,ck['sender'],atol=.001,rtol=.0001)
        sig=pack(zend,ay,k)
        b=basis(k,m.emb.weight)
        emb=m.emb.weight[2:P+2];ce=emb-emb.mean(0)
        lex=float((b.T@emb).square().sum()/ce.square().sum().clamp_min(1e-9))
        gsig={'root':root,'k':k,'g':g,'arm':arm,'lex_power':lex,'source_mode':ck['source_mode'],
           **{'packet_'+s:v for s,v in sig.items()}}
        h=ck['history'][-1][1]['new']
        for key in ('acc','only','delete','shift','lex_shift','lex_delete','strong','dominant'):
            gsig['val_'+key]=h[key]
        r=ck['target']
        if r is not None and r.ndim==1:
            assert arm=='transport'
            zt=torch.fft.rfft(r)*(2/P);gsig.update(target_phase=float(zt[k].angle()),target_amp=float(zt[k].abs()))
        for tmp in NEW:
            x,aa,bb,pa,pb=val_input(va,tmp);y=(aa+bb)%P
            e=m.emb(x);q,kk,v=get_qkv(m,e);w=routes(q,kk)
            ds=decomp(m,e,w,v,pa,pb)
            L=lambda t:Flinear(t,m.out.weight[2:P+2])
            z=m(x)[:,2:P+2];bias=m.out.bias[2:P+2].expand_as(z)
            residual=ds['r'];rel=ds['r+relu']-residual;sq=ds['r+sq']-residual;bil=ds['bilin']
            pieces={'embedding':L(e[:,-1]),'attention':L(residual-e[:,-1]),'relu':L(rel),'square_cross':L(bil),
                    'square_other':L(sq-bil),'bias':bias}
            assert torch.allclose(z,sum(pieces.values()),atol=.001,rtol=.00012)
            src={}
            a0=pack(z,y,k)
            for name,v in pieces.items():
                rs=pack(v,y,k)
                src.update({name+'_'+s:u for s,u in rs.items() if s in ('real','imag','amp')})
            src.update({'out_'+s:u for s,u in a0.items()})
            records.append(dict(gsig,template=tmp,**src))
    al=pd.DataFrame(records)
    al.to_csv(OUT/'decoder_lineage_flow.csv',index=False)
    return al

def Flinear(z,w):return z@w.T
def summarize(a):
    assert len(a)==820
    rms=lambda p: (p.square().mean())**.5
    r=a.groupby(['root','k','g','arm'],as_index=False)[list(a.select_dtypes('number').columns.difference(['root','k','g']))].mean()
    cols=['lex_power','packet_mode_share','packet_coherence','out_mode_share','val_only','val_lex_shift','val_lex_delete','val_acc']
    frame=r[r.g>0].groupby(['arm','g'],as_index=False)[cols+['attention_real','relu_real','square_cross_real','square_other_real','out_real','packet_real']].mean()
    frame.to_csv(OUT/'decoder_lineage_flow_summary.csv',index=False)
    fig,axes=plt.subplots(2,2,figsize=(13,8.5),layout='constrained')
    for arm,c in CS.items():
        u=frame[frame.arm==arm]
        for ax,k,tt in zip(axes.flat,['packet_mode_share','val_only','val_lex_shift','val_acc'],
                ['What gets sent: target share in outgoing packet','What the network reads: target-only answer accuracy',
                 'What the network uses: upstream phase redirection','What the network gets right: unedited answers']):
            ax.plot(u.g,100*u[k],'-o',color=c,label=arm,ms=4)
            ax.set_title(tt,loc='left',weight='bold');ax.set_ylim(-2,104);ax.grid(alpha=.2);ax.set_xticks(range(1,11));ax.set_xlabel('Generation');ax.set_ylabel('%')
            ax.spines[['right','top']].set_visible(False)
    axes[0,0].legend(frameon=False,ncol=2)
    fig.savefig(D/'06_Fourier_signal_flow.png',dpi=150);plt.close(fig)
    fig,asx=plt.subplots(1,3,figsize=(14.2,4.3),layout='constrained')
    for ax,arm in zip(asx,('transport','guided','codec')):
        u=frame[frame.arm==arm]
        for key,c in [('attention_real','#7192AD'),('relu_real','#A357A2'),('square_cross_real','#0E8A7C'),('square_other_real','#DD7F31'),('out_real','#202F37')]:
            ax.plot(u.g,u[key],label=key.removesuffix('_real').replace('_',' '),color=c,linestyle='--' if key=='out_real' else '-',marker='o',ms=3)
        ax.set_title(arm,loc='left',weight='bold');ax.axhline(0,color='k',lw=.5);ax.grid(alpha=.2)
        ax.set_xlabel('Generation');ax.set_ylabel('Signed target coefficient (logit units)');ax.spines[['right','top']].set_visible(False)
    asx[0].legend(frameon=False,fontsize=8)
    fig.savefig(D/'07_Internal_carriers_by_generation.png',dpi=150);plt.close(fig)
    h=['Arm','Gen.','Packet share','Lexical power','Target only','Lexical shift','Unedited','Attention','ReLU','Square A×B','Other sq.']
    lines=['# Flow of the Fourier signal over generations','',
        'The packet, learned numeral embeddings, circuit output and causal effect are different observables. The packet index uses the raw parent logits on the actual 62 training pairs / three phrasings. Its coherent power is measured after realigning each row to its correct sum. For the receiver, validation scores come from saved checkpoints. This does not link exemplars across generations by weight transfer.',
        '',
        'Layer carrier values are exact signed contributions to the target-aligned real Fourier coefficient of validation logits. They are additive in logit units within each model; negative values oppose the correct phase. They are not shares of conserved information, nor are raw magnitudes comparable across objectives without noting scale. The final-token lexical residual and output bias have effectively zero coherent sum term on the full balanced packet, but can be nonzero on sampled validation rows; the raw table retains them. Single-mode lexical projection in transport/guided is imposed in training, so lexical power itself is not evidence of causal use.',
        '',
        '| '+' | '.join(h)+' |','|'+'|'.join(['---']*len(h))+'|']
    for ar in CS:
        for g in (1,3,5,7,10):
            u=frame[(frame.arm==ar)&(frame.g==g)].iloc[0]
            keys=['packet_mode_share','lex_power','val_only','val_lex_shift','val_acc']
            xs=[ar,str(g),*[f'{100*u[x]:.1f}%' for x in keys],*[f'{u[x]:+.3f}' for x in ('attention_real','relu_real','square_cross_real','square_other_real')]]
            lines.append('| '+' | '.join(xs)+' |')
    lines+=['','## Distinguishing persistence from inheritance','',
        'The transport channel reads a frequency and phase from the live parent, then encodes them using an explicit Fourier basis, amplitude normalization and training-label transport. A strong archived correlation cannot tell how much information the parent supplied. The analytic substitute, opposite-parent mode swap and deliberately shifted one-time packet are the interventions that address this. By contrast, the packet-loss experiment in the numeric branch reveals loss of an outgoing signal even with useful internal arithmetic. Those are complementary, not equivalent mechanisms.',
        '', '![Packet, readout and causal effects across generations](06_Fourier_signal_flow.png)','',
        '![Signed contributions of internal carriers](07_Internal_carriers_by_generation.png)']
    (D/'Decoder_Lineage_Signal_Flow.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(frame[frame.g.isin([1,5,10])].round(3).to_string(index=False))
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--from-csv',action='store_true');aa=p.parse_args()
    summarize(pd.read_csv(OUT/'decoder_lineage_flow.csv') if aa.from_csv else extract())

