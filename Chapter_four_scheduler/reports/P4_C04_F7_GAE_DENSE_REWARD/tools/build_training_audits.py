"""Readable tables and independent budget/hash audit from completed receipts."""
from pathlib import Path
import csv,hashlib,json
import torch

OUT=Path(__file__).resolve().parents[1]
ROOT=Path(__file__).resolve().parents[3]
def read(p):return json.loads(p.read_text(encoding='utf8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def tensor_hash(weights,prefix):
    h=hashlib.sha256()
    for key,value in sorted(weights.items()):
        if key.startswith(prefix):h.update(key.encode());h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
def table(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

def main():
    audits=[];costs=[]
    for seed in (20268411,20268413):
        for layer in ('lower','upper'):
            folder=OUT/layer/str(seed);data=read(folder/'complete.json')
            validation=data['validation']
            table(folder/'validation.csv',[dict(point=r['point'],mean_Cmax=r['mean'],seconds=r['seconds'],scores=json.dumps(r['scores'])) for r in validation])
            if layer=='lower':
                table(folder/'training_history.csv',[dict(episode=r['episode'],instance=r['instance'],physical_point=r['point'],Cmax=r['Cmax'],
                    physical=r['counts']['physical'],micro=r['counts']['micro'],START=r['counts']['START'],WAIT=r['counts']['WAIT'],PASS=r['counts']['PASS'],
                    reward_sum=r['reward_audit']['sum_rewards'],reward_error=r['reward_audit']['error']) for r in data['logs']])
            else:
                table(folder/'training_history.csv',[dict(episode=r['episode'],instance=r['instance'],Cmax=r['Cmax'],reward_sum=r['reward_audit']['sum_rewards'],reward_error=r['reward_audit']['error'],cache_hits=r['cache_hits'],trial_executions=r['trial_executions']) for r in data['logs']])
            table(folder/'ppo_updates.csv',[{k:r[k] for k in r if k!='gae'} for r in data['updates']])
            initial=torch.load(folder/'initial.pt',map_location='cpu',weights_only=True)['weights']
            source=ROOT/f'reports/P4_C04_F3_RP4_EXTENDED_TRAINING/training/{seed}/best.pt' if layer=='lower' else ROOT/f'reports/P4_C04_F4_THREE_COMPARISON/training/{seed}/best.pt'
            old=torch.load(source,map_location='cpu',weights_only=True)['weights']
            best=folder/('best.pt' if layer=='lower' else 'rl_best.pt')
            row=dict(seed=seed,layer=layer,actual_physical=data.get('actual_physical'),episodes=data.get('episode'),updates=len(data['updates']),coverage=len(data['coverage']),
                     visits=sorted(set(data['coverage'].values())),best_point=data['best_point'],best_validation=data['best_score'],final_validation=validation[-1]['mean'],
                     initial_actor_inherited_exactly=tensor_hash(initial,'actor.')==tensor_hash(old,'actor.'),critic_reinitialized=tensor_hash(initial,'critic.')!=tensor_hash(old,'critic.'),
                     source_sha256=sha(source),best_sha256=sha(best),reward_max_error=max(r['reward_audit']['error'] for r in data['logs']))
            assert row['initial_actor_inherited_exactly'] and row['critic_reinitialized']
            if layer=='lower':assert data['actual_physical']>=18000 and len(data['coverage'])==180 and data['best_sha']==sha(best)
            else:
                bc=read(folder/'pretrain_complete.json');assert data['episode']==600 and len(data['coverage'])==60 and set(data['coverage'].values())=={10} and bc['epochs']==10
                lower_path=OUT/'lower'/str(seed)/'best.pt'
                row['lower_frozen_file']=data['lower_sha']==sha(lower_path)==bc['lower_sha']
                row['lower_frozen_tensor']=data['lower_tensor_before']==data['lower_tensor_after']==bc['lower_tensor_before']==bc['lower_tensor_after']
                assert row['lower_frozen_file'] and row['lower_frozen_tensor'] and data['best_sha']==sha(best)
                table(folder/'bc_training_history.csv',bc['logs'])
                table(folder/'bc_validation.csv',[dict(epoch=r['point'],mean_Cmax=r['mean'],scores=json.dumps(r['scores']),seconds=r['seconds']) for r in bc['validation']])
                costs.append(dict(seed=seed,phase='upper_ECF_expert_and_10_BC_epochs',successful_phase_seconds=bc['seconds'],initial_validation_seconds=bc['validation'][0]['seconds'],notes='Includes teacher generation and epoch5/10 validation; excludes failed archive attempt'))
            audits.append(row)
            costs.append(dict(seed=seed,phase=layer+'_RL',successful_phase_seconds=data['seconds'],initial_validation_seconds=validation[0]['seconds'],notes='Includes periodic validation; initial validation listed separately'))
    (OUT/'training_budget_and_freeze_audit.json').write_text(json.dumps(audits,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    table(OUT/'training_phase_timing.csv',costs)
    print(json.dumps(audits,ensure_ascii=False))

if __name__=='__main__':main()
