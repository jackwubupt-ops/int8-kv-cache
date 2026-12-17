"""EXP23: distinguish exact equality from eligibility for paired performance measurement."""
import math

LIMITS=dict(pair_limit=0.002,element_rtol=0.008,element_atol=0.00002)

def assess(a,plan):
    live='layer' in a
    reasons=[]
    for key in (['staged_oracle','fused_oracle'] if live else ['staged','fused']):
        v=a[key]['relative_l2']
        if not (0<=v<=plan['oracle_limit']):reasons.append(key+' outside FP32 limit')
    if live and not 0<=a['fused_sglang']['relative_l2']<=plan['hard_limit']:
        reasons.append('SGLang error exceeds hard limit')
    d=a['direct']
    if not 0<=d['relative_l2']<=plan['pair_limit']:reasons.append('pair relative L2 too high')
    if not 0<=d['max_abs']<math.inf or d['outside_element_limit']!=0:reasons.append('pair element bound exceeded')
    if d['numel']<=0 or not 0<=d['different']<=d['numel'] or a['identical']!=(d['different']==0):
        reasons.append('inconsistent comparison')
    if not a['repeat_staged'] or not a['repeat_fused']:reasons.append('same path changed on repeat')
    return reasons

def report_checks(checks,plan):
    for a in checks:
        errors=assess(a,plan)
        if errors:raise ValueError('Numerical guard failed: '+', '.join(errors))
    return dict(checks=len(checks),nonexact=sum(not t['identical'] for t in checks),
        different=sum(t['direct']['different'] for t in checks),
        elements=sum(t['direct']['numel'] for t in checks),
        max_pair_relative_l2=max(t['direct']['relative_l2'] for t in checks),
        max_pair_abs=max(t['direct']['max_abs'] for t in checks))
