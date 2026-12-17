"""Cache numeric path from EXP09, with HumanEval chat inputs and raw outputs."""
L=28
CAP=1024
POLICIES={"BF16":[], "TH_A":[], "CH_A":list(range(L))}
def quant(x,step):
    import torch
    f=x.float()
    if step is None:step=f.abs().amax(dim=-1,keepdim=True).clamp_min(1.e-12)/127
    return (torch.round(f/step).clamp(-127,127).to(torch.int8).float()*step).to(x.dtype)

def cache_type(base,steps):
    class Probe(base):
        def __init__(self,policy):
            super().__init__()
            self.policy=policy
            self.calls=[0]*L
            self.static=[0]*L
        def update(self,key_states,value_states,layer_idx,cache_kwargs=None,**kwargs):
            i=layer_idx
            self.calls[i]+=1
            if self.policy!='BF16':
                ch=i in POLICIES[self.policy]
                self.static[i]+=int(ch)
                key_states=quant(key_states,steps['k'][i] if ch else None)
                value_states=quant(value_states,steps['v'][i] if ch else None)
            return super().update(key_states,value_states,i,cache_kwargs,**kwargs)
        def check(self,n):
            if self.calls!=[n]*L or self.static!=[n if i in POLICIES[self.policy] else 0 for i in range(L)]:
                raise RuntimeError('Unexpected cache update count or routing')
    return Probe

def scales(path,torch):
    # Layout and units verified by the uploaded EXP08 protocol.
    layers=torch.load(path,map_location='cpu',weights_only=True)['layers']
    steps={}
    for kv in 'kv':
        blocks=[]
        for i in range(L):
            rec=layers[str(i)] if isinstance(layers,dict) and str(i) in layers else layers[i]
            x=rec[kv+'_absmax'].float().squeeze()
            if tuple(x.shape)==(128,4):x=x.T
            if tuple(x.shape)!=(4,128) or not torch.isfinite(x).all() or (x<=0).any():
                raise ValueError(f'Invalid {kv} absmax at layer {i}')
            blocks.append(x)
        steps[kv]=(torch.stack(blocks).to('cuda')/127)[:,None,:,None,:]
    return steps

def decoder(model,tok,Probe,torch):
    eos=model.generation_config.eos_token_id
    eos=set(eos if isinstance(eos,list) else [eos])|{tok.eos_token_id}
    pad=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    @torch.inference_mode()
    def generate(batch,policy):
        seqs=[tok.apply_chat_template([{'role':'user','content':r['question']}],
             tokenize=True,add_generation_prompt=True) for r in batch]
        width=max(map(len,seqs))
        ids=torch.tensor([[pad]*(width-len(s))+s for s in seqs],device='cuda',dtype=torch.long)
        mask=torch.tensor([[0]*(width-len(s))+[1]*len(s) for s in seqs],device='cuda',dtype=torch.long)
        pos=(mask.cumsum(-1)-1).clamp_min(0)
        cache=Probe(policy)
        gen=[[] for _ in batch]
        done=[False]*len(batch)
        for step in range(CAP):
            logits=model(input_ids=ids,attention_mask=mask,position_ids=pos,past_key_values=cache,
                         use_cache=True,logits_to_keep=1,return_dict=True).logits[:,-1,:]
            val,idx=logits.max(-1)
            if not torch.isfinite(val).all():raise ValueError('Nonfinite logits')
            next_ids=idx.tolist()
            for b,t in enumerate(next_ids):
                if not done[b]:
                    gen[b].append(t)
                    done[b]=t in eos
                else:next_ids[b]=pad
            if all(done):break
            ids=ids.new_tensor(next_ids)[:,None]
            pos=pos[:,-1:]+1
            mask=torch.cat((mask,mask.new_ones((len(batch),1))),dim=-1)
        cache.check(step+1)
        return [dict(text=tok.decode(g,skip_special_tokens=True),tokens=g,eos=end,input_tokens=len(seq)) for seq,g,end in zip(seqs,gen,done)]
    return generate
