"""Evaluate exactly the two adopted frozen models; never fit or select on test.

Run from this worktree with `python -m scripts.evaluate_frozen_final`.
The protocol and original model hashes must exist before execution.
"""
from pathlib import Path
import json, hashlib, time, datetime, csv, subprocess
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from sklearn.metrics import log_loss, brier_score_loss, roc_auc_score
from scripts.evaluation_scope import frozen_final_evaluation
from scripts.audit_draw_coverage import source_entries
from scripts.baseline import fetch_csv
from scripts.model_event_metadata import corrected_tour_row
from scripts.inventory_event_metadata import corrected_inventory_row
from scripts.expanded_training import _target_row, build_expanded_features
from scripts.advanced_features import HistoricalState
from scripts.paper_margin_features import build_paper_margin_features
from scripts.paper_graph_features import build_paper_graph_features
from scripts.paper_point_model import build_paper_point_features
from scripts.paper_profile_features import build_paper_profile_features
from scripts.multilevel_features import build_multilevel_features
from scripts.style_features import build_style_features
from scripts.serve_features import _annual_rows, development_entries
from scripts.market_data import build_market_features, MARKET_COLUMNS
from scripts.train_market_residual_round8 import build_inputs, raw_probability

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT.parent/'atp-match-prediction'
OUT=ROOT/'results/final_evaluation'
MODEL=ROOT.parent/'atp-current-setup/models/adopted_opening_history/model.joblib'
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def write_json(name,value):(OUT/name).write_text(json.dumps(value,indent=2,default=str)+'\n')
def log(message):print(datetime.datetime.now().isoformat(timespec='seconds'),message,flush=True)
def metrics(rows,prob):
    y=rows.a_won.to_numpy(dtype=int)
    return dict(matches=len(y),correct=int(((prob>=.5)==y).sum()),accuracy=float(((prob>=.5)==y).mean()),log_loss=float(log_loss(y,prob)),brier=float(brier_score_loss(y,prob)),auc=float(roc_auc_score(y,prob)))

def restore_test_outcomes(inventory):
    """Unmask only pinned inventory rows, joined by source ID; preserve cohort."""
    restored=inventory.copy()
    expected=restored.loc[restored.season.isin([2024,2025])].set_index('match_id')
    labels={};provenance=[]
    for source,entries in source_entries(2006).items():
        cache=ROOT/'data/raw' if source=='tour' else ROOT/'data/raw'/source
        cache.mkdir(exist_ok=True)
        for entry in entries:
            if entry['season'] not in (2024,2025):continue
            path=fetch_csv(cache,entry);provenance.append(dict(source=source,**entry))
            with path.open(encoding='utf-8-sig',newline='') as f:
                for raw in csv.DictReader(f):
                    key=f"{source}:{raw['tourney_id']}:{int(raw['match_num'])}"
                    if key not in expected.index:continue
                    assert key not in labels,key
                    row=corrected_tour_row(raw) if source=='tour' else corrected_inventory_row(raw,source,entry['season'])
                    target=expected.loc[key]
                    assert {str(row['winner_id']),str(row['loser_id'])}=={target.player_a_id,target.player_b_id},key
                    assert pd.Timestamp(str(row['tourney_date']))==pd.Timestamp(str(target.tourney_date)),key
                    assert row['surface']==target.surface,key
                    labels[key]=int(str(row['winner_id'])==target.player_a_id)
    assert set(labels)==set(expected.index)
    mask=restored.season.isin([2024,2025])
    restored.loc[mask,'a_won']=restored.loc[mask,'match_id'].map(labels).astype(str)
    assert restored.a_won.isin(['0','1']).all()
    write_json('unmasked_source_manifest.json',provenance)
    log(f'Restored {len(labels):,} pinned test-period history/target labels without changing inventory membership')
    return restored

def main():
    protocol=json.loads((OUT/'protocol.json').read_text())
    paths={'r5':SOURCE/'results/round5/frozen_models.joblib','market':MODEL,'inventory':ROOT/'data/processed/mens_singles_2006_2025.csv'}
    assert {k:sha(p) for k,p in paths.items()}==protocol['source_sha256']
    r5=joblib.load(paths['r5']);market_model=joblib.load(MODEL)
    assert r5['frozen']['pooled_selection']['components']==protocol['models']['r5']['components']
    assert market_model.spec['C']==.03 and market_model.training_rows_==4854
    source_manifest=[]
    manifest_path=OUT/"market_manifest.json"
    pinned_market={int(e["season"]):e for e in json.loads(manifest_path.read_text())["files"]} if manifest_path.exists() else {}
    market_rows=[]
    for year in (2023,2024,2025):
        path=SOURCE/'data/raw/market/2023.csv' if year==2023 else OUT/f'raw/{year}.csv'
        if not path.exists():
            assert year in pinned_market, "Missing market source must have a pinned manifest"
            path.parent.mkdir(parents=True,exist_ok=True)
            temporary=path.with_suffix('.download')
            try:
                subprocess.run(['curl','-sS','-L','--fail','--max-time','60','-A','Mozilla/5.0','-o',str(temporary),pinned_market[year]['url']],check=True)
                assert sha(temporary)==pinned_market[year]['sha256'], "Market download hash changed"
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
        if year in pinned_market:assert sha(path)==pinned_market[year]['sha256'], "Pinned market snapshot changed"
        df=pd.read_csv(path,sep=';',usecols=list(MARKET_COLUMNS)).assign(source_season=year)
        source_manifest.append(dict(season=year,url=f'https://www.valuebetennis.com/datasets/valuebetennis-matchs-{year}.csv',sha256=sha(path),bytes=path.stat().st_size,rows=len(df)))
        market_rows.append(df)
    market_rows=pd.concat(market_rows,ignore_index=True)
    write_json('market_manifest.json',dict(source='Valuebetennis, Pinnacle opening quotes',source_url='https://www.valuebetennis.com/en/donnees.htm',license='CC BY 4.0',quote_timestamps_present=False,files=source_manifest))
    inventory=restore_test_outcomes(pd.read_csv(paths['inventory'],dtype={'a_won':'string'}))
    with frozen_final_evaluation():
        log('Reconstructing canonical targets and cutoff-aware base history')
        state=HistoricalState(inventory)
        chosen=inventory.loc[inventory.source.eq('tour') & inventory.season.between(2023,2025)].sort_values(['season','tourney_date','match_id'])
        targets=pd.DataFrame([_target_row(r,state) for r in chosen.to_dict('records')])
        targets['split']=np.where(targets.season.eq(2023),'development_replay','final_evaluation')
        assert targets.match_id.is_unique
        assert int(targets.season.eq(2023).sum())==2588 and int(targets.season.isin([2024,2025]).sum())==5088
        targets.to_csv(OUT/'targets.csv',index=False)
        del state
        # Labels are not passed to any feature construction or odds linkage.
        inputs=targets.drop(columns=['a_won'])
        log(f'Targets fixed: {targets.groupby("season").size().to_dict()}')
        raw=list(_annual_rows(ROOT/'data/raw',development_entries()))
        write_json('tour_source_manifest.json',development_entries())
        log(f'Loaded {len(raw):,} pinned raw rows for technical history and pre-match attributes')
        blocks=[]
        def block(name,fn):
            file=OUT/f'features_{name}.csv.gz'
            if file.exists():
                x=pd.read_csv(file);assert len(x)==len(targets)
                log(f'Reusing {name}: {x.shape}')
            else:
                start=time.monotonic();log('Building '+name)
                x=fn();assert len(x)==len(targets) and np.isfinite(x.to_numpy()).all()
                x.to_csv(file,index=False);write_json(f'metadata_{name}.json',x.attrs)
                log(f'Finished {name}: {x.shape}, {time.monotonic()-start:.1f}s')
            blocks.append(x);return x
        base=block('base',lambda:build_expanded_features(inputs,inventory,raw_rows=raw))
        block('margin',lambda:build_paper_margin_features(inputs,inventory,raw_rows=raw))
        block('graph',lambda:build_paper_graph_features(inputs,inventory))
        block('point',lambda:build_paper_point_features(inputs,base))
        block('profile',lambda:build_paper_profile_features(inputs,inventory,raw_rows=raw))
        block('multilevel',lambda:build_multilevel_features(inputs,inventory))
        block('style',lambda:build_style_features(inputs,inventory,raw_rows=raw))
        x=pd.concat(blocks,axis=1)
        assert list(x)==r5['feature_names'] and x.shape[1]==326
        # Full development feature replay detects altered semantics, including future-history leakage.
        oldrows=pd.read_csv(SOURCE/'results/round3/development_targets.csv',usecols=['match_id','season'])
        oldx=pd.read_csv(SOURCE/'results/round5/development_features.csv')
        oldx=oldx.loc[oldrows.season.eq(2023)].copy();oldx.index=oldrows.loc[oldrows.season.eq(2023),'match_id']
        dev=targets.season.eq(2023)
        expected=oldx.loc[targets.loc[dev,'match_id']].to_numpy()
        diff=float(np.max(np.abs(x.loc[dev].to_numpy()-expected)))
        np.testing.assert_allclose(x.loc[dev].to_numpy(),expected,atol=1e-9,rtol=1e-12)
        log(f'All 326 development features replayed; maximum difference {diff:.3g}')
        # Compute only the selected three components and the already-frozen reference.
        probs={}
        for name in protocol['models']['r5']['components']:
            probs[name]=r5['models'][name].predict_proba(x)
        history=sum(w*probs[name] for name,w in zip(protocol['models']['r5']['components'],protocol['models']['r5']['weights']))
        reference=r5['previous_bundle']['models']['add_age_spline_C0.01'].predict_proba(x)
        mblocks=[];links=[]
        for year in (2023,2024,2025):
            mask=targets.season.eq(year)
            m,l=build_market_features(inputs.loc[mask],market_rows=market_rows.loc[market_rows.source_season.eq(year)])
            mblocks.append(m);links.append(l)
        m=pd.concat(mblocks).sort_index();linked=pd.concat(links).sort_index()
        linked.to_csv(OUT/'linked_odds.csv',index=False)
        market_x=build_inputs(x,m,reference,'opening')
        corrected=market_model.predict_proba(market_x,alpha=1.)
        opening=raw_probability(market_x)
        missing=m.market_open_available.eq(0).to_numpy()
        assert np.array_equal(corrected[missing],reference[missing])
        archived=pd.read_csv(SOURCE/'results/round5/validation_predictions.csv').set_index('match_id')
        archived_market=pd.read_csv(SOURCE/'results/round8/market_residual/opening/validation_predictions.csv').set_index('match_id')
        ids=targets.loc[dev,'match_id']
        np.testing.assert_allclose(history[dev],archived.loc[ids,'accuracy_grid_blend'],atol=1e-12,rtol=0)
        np.testing.assert_allclose(corrected[dev],archived_market.loc[ids,'history_linear_C0.03_alpha1'],atol=1e-12,rtol=0)
        np.testing.assert_allclose(opening[dev],archived_market.loc[ids,'raw_market'],atol=1e-12,rtol=0)
        predictions=targets[['match_id','season','tourney_date','tourney_id','surface','player_a_id','player_b_id','player_a_name','player_b_name','a_won']].copy()
        predictions['history_only']=history;predictions['opening_odds']=opening;predictions['odds_history']=corrected
        predictions['quote_available']=~missing;predictions['frozen_reference']=reference
        for name,p in probs.items():predictions[name]=p
        predictions.to_csv(OUT/'all_predictions.csv',index=False)
        predictions.loc[~dev].to_csv(OUT/'test_predictions.csv',index=False)
        write_json('replay_checks.json',dict(development_features_max_error=diff,development_r5_replayed=True,development_market_replayed=True,development_opening_replayed=True,exact_missing_fallback=True,frozen_model_hashes_unchanged={k:sha(p)==protocol['source_sha256'][k] for k,p in paths.items()},new_fits=0,feature_count=326,market_predictors=len(market_model.spec['columns'])))
        log('Development predictions match both selected models. Scoring fixed test predictions now.')
        scores=[]
        for label,mask in [('2023 replay',dev),('2024',targets.season.eq(2024)),('2025',targets.season.eq(2025)),('2024–2025',targets.season.isin([2024,2025]))]:
            for model in ['history_only','opening_odds','odds_history']:
                for scope,subset in [('all',mask),('odds-covered',mask & ~missing)]:
                    scores.append(dict(period=label,scope=scope,model=model,**metrics(targets.loc[subset],predictions.loc[subset,model].to_numpy())))
        score=pd.DataFrame(scores);score.to_csv(OUT/'scores.csv',index=False)
        coverage=predictions.groupby('season').quote_available.agg(['size','sum']);coverage['missing']=coverage['size']-coverage['sum'];coverage.to_csv(OUT/'coverage.csv')
        log('\n'+score.loc[score.scope.eq('all')].to_string(index=False))
        write_json('artifact_hashes.json',{p.name:sha(p) for p in OUT.iterdir() if p.is_file() and p.name!='artifact_hashes.json'})

if __name__=='__main__':
    with threadpool_limits(limits=4):main()
