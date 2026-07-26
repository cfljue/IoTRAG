from __future__ import annotations

from collections import Counter
import hashlib, json
from typing import Any
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from config import DEEPSEEK_MODEL, LLM_LOCATION, LLM_PROVIDER, PROJECT_ROOT
from lab.dataset_contract import attach_fingerprints, canonical_json, DatasetContractError, validate_dataset
from lab.benchmark_runner import create_benchmark_suite
from lab.store import now, store, uid
from lab.runner import submit
from lab.evaluation_runner import submit_comparison, submit_evaluation

router = APIRouter(prefix="/api/lab", tags=["agent-lab"])
EVALUABLE_PROMPT_KEYS={"intent_rewrite","qa_api","qa_guide","qa_faq","qa_concept"}

class PromptVersionIn(BaseModel):
    template: str = Field(min_length=1); change_note: str = ""; variables_schema: dict[str,Any] = Field(default_factory=dict); model_defaults: dict[str,Any] = Field(default_factory=dict)
class ConfigIn(BaseModel):
    name: str = "iotrag-default"; prompt_versions: dict[str,str]; model: dict[str,Any] = Field(default_factory=dict); retrieval: dict[str,Any] = Field(default_factory=dict); agent: dict[str,Any] = Field(default_factory=dict); change_note: str = ""
class DatasetIn(BaseModel):
    name: str; description: str = ""; cases: list[dict[str,Any]]; schema_version: str = "2.0"
    version: str = "1.0.0"; metrics_version: str | None = None
    review_status: str | None = None
    target_distribution: dict[str,int] = Field(default_factory=dict)
    governance: dict[str,Any] = Field(default_factory=dict)
class ExperimentIn(BaseModel):
    name: str; hypothesis: str = ""; dataset_version_id: str; config_a_id: str; config_b_id: str | None = None; mode: str = "contract"; metrics: list[str] = Field(default_factory=list); gates: dict[str,float] = Field(default_factory=dict)
class EvaluationRunIn(BaseModel):
    name: str; dataset_version_id: str; agent_config_version_id: str | None = None
    prompt_version_id: str | None = None; base_config_version_id: str | None = None
    model_profile: dict[str,Any] = Field(default_factory=dict)
    evaluator_config_version_id: str | None = None; mode: str = "agent_e2e"
    judge_enabled: bool = True; gates: dict[str,float] = Field(default_factory=dict)
class EvaluationComparisonIn(BaseModel):
    name: str; left_run_id: str; right_run_id: str
class RetrievalBenchmarkIn(BaseModel):
    name: str = "检索策略基准"; dataset_version_id: str
    suite_type: str = "retrieval"
    repeat_count: int = Field(default=3, ge=1, le=5)
    variants: list[dict[str,Any]] = Field(default_factory=list)

def decoded(row: dict[str,Any], *fields: str) -> dict[str,Any]:
    for f in fields:
        if f in row:
            try: row[f.removesuffix('_json')] = json.loads(row[f])
            except Exception: pass
    return row

@router.get("/overview")
def overview():
    alias=store.one("SELECT a.alias,a.config_version_id,c.name,c.version FROM config_aliases a JOIN agent_config_versions c ON c.id=a.config_version_id WHERE a.alias='production'")
    counts={t:store.one(f"SELECT COUNT(*) n FROM {t}")['n'] for t in ('prompts','prompt_versions','eval_datasets','evaluation_runs','evaluation_comparisons','benchmark_runs','trace_runs')}
    recent=store.query("SELECT r.*,c.name||' v'||c.version config_name FROM evaluation_runs r JOIN agent_config_versions c ON c.id=r.agent_config_version_id ORDER BY r.created_at DESC LIMIT 5")
    return {"production":alias,"counts":counts,"recent_runs":recent}

@router.get("/prompts")
def prompts():
    rows=store.query("""SELECT p.*,COUNT(v.id) version_count,MAX(v.version) latest_version FROM prompts p LEFT JOIN prompt_versions v ON v.prompt_id=p.id GROUP BY p.id ORDER BY p.prompt_key""")
    for row in rows: row['evaluable']=row['prompt_key'] in EVALUABLE_PROMPT_KEYS
    return {"items":rows}

@router.get("/prompts/{prompt_id}")
def prompt_detail(prompt_id: str):
    prompt=store.one("SELECT * FROM prompts WHERE id=? OR prompt_key=?",(prompt_id,prompt_id));
    if not prompt: raise HTTPException(404,"Prompt 不存在")
    prompt['versions']=store.query("SELECT * FROM prompt_versions WHERE prompt_id=? ORDER BY version DESC",(prompt['id'],)); prompt['draft']=store.one("SELECT * FROM prompt_drafts WHERE prompt_id=?",(prompt['id'],)); return prompt

@router.get("/prompts/{prompt_id}/versions")
def prompt_versions(prompt_id: str):
    prompt=store.one("SELECT id FROM prompts WHERE id=? OR prompt_key=?",(prompt_id,prompt_id))
    if not prompt: raise HTTPException(404,"Prompt 不存在")
    return {"items":store.query("SELECT * FROM prompt_versions WHERE prompt_id=? ORDER BY version DESC",(prompt['id'],))}

@router.get("/prompt-versions/{version_id}")
def prompt_version(version_id: str):
    row=store.one("SELECT pv.*,p.name,p.prompt_key FROM prompt_versions pv JOIN prompts p ON p.id=pv.prompt_id WHERE pv.id=?",(version_id,))
    if not row: raise HTTPException(404,"Prompt 版本不存在")
    for field in ('variables_schema_json','output_schema_json','model_defaults_json'): decoded(row,field)
    row['references']=store.query("SELECT c.id,c.name,c.version,c.status FROM config_prompt_bindings b JOIN agent_config_versions c ON c.id=b.config_version_id WHERE b.prompt_version_id=? ORDER BY c.created_at DESC",(version_id,))
    return row

@router.post("/prompts/{prompt_id}/versions")
def create_prompt_version(prompt_id: str, body: PromptVersionIn):
    prompt=store.one("SELECT * FROM prompts WHERE id=? OR prompt_key=?",(prompt_id,prompt_id));
    if not prompt: raise HTTPException(404,"Prompt 不存在")
    latest=store.one("SELECT id,version FROM prompt_versions WHERE prompt_id=? ORDER BY version DESC LIMIT 1",(prompt['id'],)); version=(latest['version'] if latest else 0)+1; vid=uid('pv'); template=body.template
    store.execute("INSERT INTO prompt_versions VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",(vid,prompt['id'],version,latest['id'] if latest else None,'candidate',template,json.dumps(body.variables_schema,ensure_ascii=False),'{}',json.dumps(body.model_defaults),hashlib.sha256(template.encode()).hexdigest(),body.change_note,'local',now()))
    store.execute("INSERT INTO prompt_drafts VALUES (?,?,?,?) ON CONFLICT(prompt_id) DO UPDATE SET template=excluded.template,model_defaults_json=excluded.model_defaults_json,updated_at=excluded.updated_at",(prompt['id'],template,json.dumps(body.model_defaults),now()))
    return {"id":vid,"version":version}

@router.post("/prompt-versions/{version_id}/release")
def release_prompt(version_id: str):
    if not store.one("SELECT id FROM prompt_versions WHERE id=?",(version_id,)): raise HTTPException(404,"版本不存在")
    store.execute("UPDATE prompt_versions SET status='released' WHERE id=?",(version_id,)); return {"ok":True}

@router.get("/configs")
def configs():
    rows=store.query("SELECT c.*,GROUP_CONCAT(a.alias) aliases FROM agent_config_versions c LEFT JOIN config_aliases a ON a.config_version_id=c.id GROUP BY c.id ORDER BY c.created_at DESC")
    for r in rows:
        decoded(r,'model_json','retrieval_json','agent_json')
        r['prompt_versions']={x['prompt_key']:x['prompt_version_id'] for x in store.query("SELECT prompt_key,prompt_version_id FROM config_prompt_bindings WHERE config_version_id=?",(r['id'],))}
    return {"items":rows}

@router.post("/configs")
def create_config(body: ConfigIn):
    for key,vid in body.prompt_versions.items():
        if not store.one("SELECT id FROM prompt_versions WHERE id=?",(vid,)): raise HTTPException(400,f"Prompt 版本不存在: {key}")
    latest=store.one("SELECT MAX(version) version FROM agent_config_versions WHERE name=?",(body.name,)); version=(latest['version'] or 0)+1; cid=uid('cfg')
    payload=body.model_dump(); digest=hashlib.sha256(json.dumps(payload,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
    with store.conn() as db:
        db.execute("INSERT INTO agent_config_versions VALUES (?,?,?,?,?,?,?,?,?,?)",(cid,body.name,version,'candidate',json.dumps(body.model),json.dumps(body.retrieval),json.dumps(body.agent),digest,body.change_note,now()))
        db.executemany("INSERT INTO config_prompt_bindings VALUES (?,?,?)",[(cid,k,v) for k,v in body.prompt_versions.items()])
    return {"id":cid,"version":version}

@router.post("/configs/from-prompt-version")
def config_from_prompt_version(body: dict[str,Any]):
    prompt_key,version_id=body.get('prompt_key'),body.get('prompt_version_id')
    base_id=body.get('base_config_id') or (store.one("SELECT config_version_id FROM config_aliases WHERE alias='production'") or {}).get('config_version_id')
    base=store.one("SELECT * FROM agent_config_versions WHERE id=?",(base_id,));
    if not base or not store.one("SELECT id FROM prompt_versions WHERE id=?",(version_id,)): raise HTTPException(400,"基线配置或 Prompt 版本不存在")
    bindings={x['prompt_key']:x['prompt_version_id'] for x in store.query("SELECT prompt_key,prompt_version_id FROM config_prompt_bindings WHERE config_version_id=?",(base_id,))}; bindings[prompt_key]=version_id
    return create_config(ConfigIn(name=base['name'],prompt_versions=bindings,model=json.loads(base['model_json']),retrieval=json.loads(base['retrieval_json']),agent=json.loads(base['agent_json']),change_note=body.get('change_note',f'{prompt_key} 候选版本')))

def _optimization_snapshot(config_id: str, target_version_id: str | None, model_profile: dict[str,Any] | None = None) -> dict[str,Any]:
    config=store.one("SELECT id,name,version,content_sha256,change_note FROM agent_config_versions WHERE id=?",(config_id,))
    bindings=store.query("""SELECT b.prompt_key,b.prompt_version_id,p.name prompt_name,pv.version,pv.content_sha256,pv.change_note,pv.template
        FROM config_prompt_bindings b JOIN prompt_versions pv ON pv.id=b.prompt_version_id JOIN prompts p ON p.id=pv.prompt_id
        WHERE b.config_version_id=? ORDER BY b.prompt_key""",(config_id,))
    target=next((row for row in bindings if row['prompt_version_id']==target_version_id),None)
    requested={"provider":"DeepSeek","model":"deepseek-v4-flash","location":"API","label":"当前运行模型"}
    requested.update(model_profile or {})
    return {
        "config":config or {"id":config_id}, "target_prompt":target, "prompt_bindings":bindings,
        "requested_llm":requested,
        "effective_llm":{"provider":LLM_PROVIDER,"model":DEEPSEEK_MODEL,"location":LLM_LOCATION},
        "llm_switch_effective":False,
        "llm_note":"LLM 方案仅用于评估设计展示；当前执行仍使用系统配置的实际模型。",
    }

def _evaluation_config(body: EvaluationRunIn) -> tuple[str,str | None,dict[str,Any]]:
    if not body.prompt_version_id:
        if not body.agent_config_version_id or not store.one("SELECT id FROM agent_config_versions WHERE id=?",(body.agent_config_version_id,)):
            raise HTTPException(400,"请选择要评估的 Prompt 版本")
        return body.agent_config_version_id,None,_optimization_snapshot(body.agent_config_version_id,None,body.model_profile)
    prompt=store.one("""SELECT pv.id,pv.version,p.prompt_key FROM prompt_versions pv JOIN prompts p ON p.id=pv.prompt_id WHERE pv.id=?""",(body.prompt_version_id,))
    base_id=body.base_config_version_id or body.agent_config_version_id or (store.one("SELECT config_version_id FROM config_aliases WHERE alias='production'") or {}).get('config_version_id')
    base=store.one("SELECT * FROM agent_config_versions WHERE id=?",(base_id,))
    if not prompt or not base: raise HTTPException(400,"Prompt 版本或基线配置不存在")
    if prompt['prompt_key'] not in EVALUABLE_PROMPT_KEYS: raise HTTPException(400,"该 Prompt 尚未接入可复现的全链路评估，请选择查询理解或知识回答 Prompt")
    bindings={row['prompt_key']:row['prompt_version_id'] for row in store.query("SELECT prompt_key,prompt_version_id FROM config_prompt_bindings WHERE config_version_id=?",(base_id,))}
    bindings[prompt['prompt_key']]=prompt['id']
    model=json.loads(base['model_json'] or '{}')
    model['evaluation_display_profile']=body.model_profile
    created=create_config(ConfigIn(name=f"eval-{prompt['prompt_key']}",prompt_versions=bindings,model=model,retrieval=json.loads(base['retrieval_json'] or '{}'),agent=json.loads(base['agent_json'] or '{}'),change_note=f"评估 {prompt['prompt_key']} v{prompt['version']}"))
    config_id=created['id']
    return config_id,prompt['id'],_optimization_snapshot(config_id,prompt['id'],body.model_profile)

@router.post("/config-aliases/{alias}/promote")
def promote(alias: str, body: dict[str,Any]):
    cid=body.get('config_version_id'); target=store.one("SELECT id FROM agent_config_versions WHERE id=?",(cid,));
    if not target: raise HTTPException(404,"配置版本不存在")
    previous=store.one("SELECT config_version_id FROM config_aliases WHERE alias=?",(alias,));
    with store.conn() as db:
        db.execute("INSERT INTO config_aliases VALUES (?,?,?) ON CONFLICT(alias) DO UPDATE SET config_version_id=excluded.config_version_id,updated_at=excluded.updated_at",(alias,cid,now()))
        db.execute("INSERT INTO release_events VALUES (?,?,?,?,?,?,?,?)",(uid('rel'),alias,previous['config_version_id'] if previous else None,cid,body.get('experiment_run_id'),'promote','local',now()))
    return {"ok":True,"alias":alias,"config_version_id":cid}

@router.get("/datasets")
def datasets(): return {"items":store.query("""SELECT d.*,v.id latest_version_id,v.content_sha256 FROM eval_datasets d LEFT JOIN eval_dataset_versions v ON v.dataset_id=d.id AND v.version=d.current_version ORDER BY d.updated_at DESC""")}

@router.post("/datasets")
def create_dataset(body: DatasetIn):
    raw={"schema_version":body.schema_version,"version":body.version,"name":body.name,"description":body.description,"cases":body.cases}
    if body.metrics_version: raw["metrics_version"]=body.metrics_version
    if body.review_status: raw["review_status"]=body.review_status
    if body.target_distribution: raw["target_distribution"]=body.target_distribution
    if body.governance: raw["governance"]=body.governance
    require_governance=body.schema_version.startswith("3")
    try:
        if require_governance: attach_fingerprints(raw)
        validation=validate_dataset(raw,require_governance=require_governance)
    except DatasetContractError as exc:
        raise HTTPException(400,str(exc)) from exc
    did,dvid,ts=uid('ds'),uid('dsv'),now(); snap=canonical_json(raw)
    with store.conn() as db:
        db.execute("INSERT INTO eval_datasets VALUES (?,?,?,?,?,?,?,?)",(did,body.name,body.description,'[]',1,len(body.cases),ts,ts))
        db.execute("INSERT INTO eval_dataset_versions VALUES (?,?,?,?,?,?,?,?)",(dvid,did,1,hashlib.sha256(snap.encode()).hexdigest(),body.schema_version,snap,'首次发布',ts))
    return {"id":did,"version_id":dvid,"validation":validation}

@router.get("/datasets/{dataset_id}")
def dataset(dataset_id: str):
    row=store.one("SELECT * FROM eval_datasets WHERE id=?",(dataset_id,));
    if not row: raise HTTPException(404,"评测集不存在")
    row['versions']=store.query("SELECT id,version,content_sha256,change_note,created_at FROM eval_dataset_versions WHERE dataset_id=? ORDER BY version DESC",(dataset_id,)); return row

@router.get("/dataset-versions/{version_id}")
def dataset_version(version_id: str):
    row=store.one("SELECT v.*,d.name,d.description,d.tags_json FROM eval_dataset_versions v JOIN eval_datasets d ON d.id=v.dataset_id WHERE v.id=?",(version_id,))
    if not row: raise HTTPException(404,"评测集版本不存在")
    snapshot=json.loads(row.pop('snapshot_json')); cases=snapshot.get('cases',[])
    multi=sum(bool(case.get('turns') and len(case.get('turns',[]))>1) for case in cases)
    stats={"case_count":len(cases),"turn_count":sum(max(1,len(case.get('turns',[]))) for case in cases),"multi_turn_count":multi,"single_turn_count":len(cases)-multi}
    if str(snapshot.get('schema_version','')).startswith('3'):
        stats.update(validate_dataset(snapshot))
    else:
        stats['category_counts']=dict(sorted(Counter(str(case.get('category') or '未分类') for case in cases).items()))
        stats['duplicate_count']=None
    row['snapshot']=snapshot; row['cases']=cases; row['stats']=stats
    return row

@router.get("/evaluator-configs")
def evaluator_configs():
    rows=store.query("SELECT * FROM evaluator_config_versions ORDER BY name,version DESC")
    for row in rows: decoded(row,'model_json','dimensions_json')
    return {"items":rows}

@router.post("/evaluation-runs")
def create_evaluation_run(body: EvaluationRunIn):
    if not store.one("SELECT id FROM eval_dataset_versions WHERE id=?",(body.dataset_version_id,)): raise HTTPException(400,f"评测集版本不存在: {body.dataset_version_id}")
    config_id,target_prompt_version_id,snapshot=_evaluation_config(body)
    evaluator_id=body.evaluator_config_version_id or (store.one("SELECT id FROM evaluator_config_versions WHERE status='released' ORDER BY version DESC,created_at DESC LIMIT 1") or {}).get('id')
    if body.judge_enabled and not evaluator_id: raise HTTPException(400,"没有可用的评估 Agent 配置")
    mode='agent_e2e' if target_prompt_version_id else body.mode
    rid=uid('eval'); store.execute("""INSERT INTO evaluation_runs(id,name,status,dataset_version_id,agent_config_version_id,evaluator_config_version_id,mode,judge_enabled,gates_json,target_prompt_version_id,model_profile_json,optimization_snapshot_json,created_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)""",(rid,body.name,'queued',body.dataset_version_id,config_id,evaluator_id,mode,int(body.judge_enabled),json.dumps(body.gates),target_prompt_version_id,json.dumps(body.model_profile,ensure_ascii=False),json.dumps(snapshot,ensure_ascii=False),now()))
    submit_evaluation(rid); return {"id":rid,"status":"queued"}

@router.get("/evaluation-runs")
def evaluation_runs():
    rows=store.query("""SELECT r.*,c.name||' v'||c.version config_name,d.name dataset_name,dv.version dataset_version FROM evaluation_runs r JOIN agent_config_versions c ON c.id=r.agent_config_version_id JOIN eval_dataset_versions dv ON dv.id=r.dataset_version_id JOIN eval_datasets d ON d.id=dv.dataset_id ORDER BY r.created_at DESC LIMIT 100""")
    for row in rows: decoded(row,'model_profile_json','optimization_snapshot_json','metrics_json')
    return {"items":rows}

@router.get("/evaluation-runs/{run_id}")
def evaluation_run(run_id: str):
    row=store.one("""SELECT r.*,c.name||' v'||c.version config_name,d.name dataset_name,dv.version dataset_version FROM evaluation_runs r JOIN agent_config_versions c ON c.id=r.agent_config_version_id JOIN eval_dataset_versions dv ON dv.id=r.dataset_version_id JOIN eval_datasets d ON d.id=dv.dataset_id WHERE r.id=?""",(run_id,))
    if not row: raise HTTPException(404,"评估运行不存在")
    for field in ('gates_json','metrics_json','judge_summary_json','model_profile_json','optimization_snapshot_json'): decoded(row,field)
    cases=store.query("SELECT * FROM evaluation_case_results WHERE evaluation_run_id=? ORDER BY case_id",(run_id,))
    for case in cases:
        for field in ('deterministic_metrics_json','judge_result_json','actual_json'): decoded(case,field)
        turns=store.query("SELECT * FROM evaluation_turn_results WHERE case_result_id=? ORDER BY turn_index",(case['id'],))
        for turn in turns:
            for field in ('expected_json','actual_json','deterministic_metrics_json','judge_result_json'): decoded(turn,field)
        case['turns']=turns
    row['cases']=cases; return row

@router.post("/evaluation-comparisons")
def create_evaluation_comparison(body: EvaluationComparisonIn):
    if body.left_run_id == body.right_run_id: raise HTTPException(400,"请选择两个不同的评估运行")
    for run_id in (body.left_run_id,body.right_run_id):
        if not store.one("SELECT id FROM evaluation_runs WHERE id=?",(run_id,)): raise HTTPException(400,f"评估运行不存在: {run_id}")
    cid=uid('cmp'); store.execute("INSERT INTO evaluation_comparisons(id,name,left_run_id,right_run_id,status,created_at) VALUES(?,?,?,?,?,?)",(cid,body.name,body.left_run_id,body.right_run_id,'queued',now())); submit_comparison(cid); return {"id":cid,"status":"queued"}

@router.get("/evaluation-comparisons")
def evaluation_comparisons():
    rows=store.query("""SELECT c.*,l.name left_run_name,r.name right_run_name,l.optimization_snapshot_json left_snapshot_json,r.optimization_snapshot_json right_snapshot_json FROM evaluation_comparisons c JOIN evaluation_runs l ON l.id=c.left_run_id JOIN evaluation_runs r ON r.id=c.right_run_id ORDER BY c.created_at DESC LIMIT 100""")
    for row in rows: decoded(row,'left_snapshot_json','right_snapshot_json')
    return {"items":rows}

@router.get("/evaluation-comparisons/{comparison_id}")
def evaluation_comparison(comparison_id: str):
    row=store.one("""SELECT c.*,l.name left_run_name,r.name right_run_name,l.optimization_snapshot_json left_snapshot_json,r.optimization_snapshot_json right_snapshot_json FROM evaluation_comparisons c JOIN evaluation_runs l ON l.id=c.left_run_id JOIN evaluation_runs r ON r.id=c.right_run_id WHERE c.id=?""",(comparison_id,))
    if not row: raise HTTPException(404,"版本对比不存在")
    for field in ('compatibility_json','metric_delta_json','case_summary_json','llm_analysis_json','left_snapshot_json','right_snapshot_json'): decoded(row,field)
    return row

@router.get("/benchmark-runs")
def benchmark_runs():
    rows=store.query("""SELECT r.*,s.name suite_name,s.suite_type,s.dataset_version_id,s.repeat_count,d.name dataset_name,dv.version dataset_version
        FROM benchmark_runs r JOIN benchmark_suites s ON s.id=r.suite_id
        JOIN eval_dataset_versions dv ON dv.id=s.dataset_version_id JOIN eval_datasets d ON d.id=dv.dataset_id
        ORDER BY r.created_at DESC LIMIT 100""")
    for row in rows: decoded(row,'runtime_snapshot_json','metrics_json')
    return {"items":rows}

@router.post("/benchmark-runs")
def create_benchmark_run(body: RetrievalBenchmarkIn):
    if not store.one("SELECT id FROM eval_dataset_versions WHERE id=?",(body.dataset_version_id,)):
        raise HTTPException(400,"评测集版本不存在")
    active=store.one("SELECT id FROM benchmark_runs WHERE status IN ('queued','running') LIMIT 1")
    if active: raise HTTPException(409,f"本机已有基准运行进行中: {active['id']}")
    try:
        suite_id,run_id=create_benchmark_suite(name=body.name,dataset_version_id=body.dataset_version_id,suite_type=body.suite_type,repeat_count=body.repeat_count,variants=body.variants or None)
    except ValueError as exc:
        raise HTTPException(400,str(exc)) from exc
    return {"suite_id":suite_id,"id":run_id,"status":"queued"}

@router.get("/benchmark-runs/{run_id}")
def benchmark_run(run_id: str):
    row=store.one("""SELECT r.*,s.name suite_name,s.suite_type,s.dataset_version_id,s.variant_specs_json,s.repeat_count,
        d.name dataset_name,dv.version dataset_version,dv.content_sha256 dataset_sha256
        FROM benchmark_runs r JOIN benchmark_suites s ON s.id=r.suite_id
        JOIN eval_dataset_versions dv ON dv.id=s.dataset_version_id JOIN eval_datasets d ON d.id=dv.dataset_id
        WHERE r.id=?""",(run_id,))
    if not row: raise HTTPException(404,"基准运行不存在")
    for field in ('variant_specs_json','runtime_snapshot_json','metrics_json'): decoded(row,field)
    cases=store.query("SELECT * FROM benchmark_case_results WHERE run_id=? ORDER BY case_id,turn_id,variant,repeat_index",(run_id,))
    for case in cases:
        decoded(case,'ranked_doc_ids_json','metrics_json')
        if row["suite_type"] != "retrieval": case["output"]=case.get("ranked_doc_ids")
    row['cases']=cases
    return row

@router.get("/benchmark-runs/{run_id}/report")
def benchmark_report(run_id: str):
    row=store.one("SELECT report_path FROM benchmark_runs WHERE id=?",(run_id,))
    if not row or not row["report_path"]: raise HTTPException(404,"基准报告尚未生成")
    base=(PROJECT_ROOT/"rag-agent"/"evals"/"reports"/"benchmarks").resolve()
    path=(PROJECT_ROOT/row["report_path"]).resolve()
    if base not in path.parents or not path.is_file(): raise HTTPException(404,"基准报告文件不存在")
    return FileResponse(path,media_type="application/json",filename=path.name)

@router.get("/experiments")
def experiments(): return {"items":store.query("""SELECT e.*,d.name dataset_name,ca.name||' v'||ca.version config_a,cb.name||' v'||cb.version config_b FROM experiments e JOIN eval_dataset_versions dv ON dv.id=e.dataset_version_id JOIN eval_datasets d ON d.id=dv.dataset_id JOIN agent_config_versions ca ON ca.id=e.config_a_id LEFT JOIN agent_config_versions cb ON cb.id=e.config_b_id ORDER BY e.created_at DESC""")}

@router.post("/experiments")
def create_experiment(body: ExperimentIn):
    for table,value in [('eval_dataset_versions',body.dataset_version_id),('agent_config_versions',body.config_a_id)]:
        if not store.one(f"SELECT id FROM {table} WHERE id=?",(value,)): raise HTTPException(400,f"引用不存在: {value}")
    eid=uid('exp'); store.execute("INSERT INTO experiments VALUES (?,?,?,?,?,?,?,?,?,?)",(eid,body.name,body.hypothesis,body.dataset_version_id,body.config_a_id,body.config_b_id,body.mode,json.dumps(body.metrics),json.dumps(body.gates),now())); return {"id":eid}

@router.post("/experiments/{experiment_id}/runs")
def start_run(experiment_id: str):
    if not store.one("SELECT id FROM experiments WHERE id=?",(experiment_id,)): raise HTTPException(404,"实验不存在")
    rid=uid('erun'); store.execute("INSERT INTO experiment_runs(id,experiment_id,status,created_at) VALUES(?,?,?,?)",(rid,experiment_id,'queued',now())); submit(rid); return {"id":rid,"status":"queued"}

@router.get("/experiment-runs")
def runs(): return {"items":store.query("SELECT r.*,e.name experiment_name FROM experiment_runs r JOIN experiments e ON e.id=r.experiment_id ORDER BY r.created_at DESC LIMIT 100")}

@router.get("/experiment-runs/{run_id}")
def run(run_id: str):
    row=store.one("SELECT r.*,e.name experiment_name,e.hypothesis,e.config_a_id,e.config_b_id FROM experiment_runs r JOIN experiments e ON e.id=r.experiment_id WHERE r.id=?",(run_id,));
    if not row: raise HTTPException(404,"运行不存在")
    for f in ('metrics_a_json','metrics_b_json','comparison_json'): decoded(row,f)
    row['cases']=store.query("SELECT * FROM experiment_case_results WHERE run_id=? ORDER BY case_id,variant",(run_id,)); return row

@router.get("/traces")
def traces(scope: str | None=None):
    sql="SELECT * FROM trace_runs"; params=()
    if scope: sql+=" WHERE scope=?"; params=(scope,)
    return {"items":store.query(sql+" ORDER BY started_at DESC LIMIT 100",params)}

@router.get("/traces/{trace_id}")
def trace(trace_id: str):
    row=store.one("SELECT * FROM trace_runs WHERE id=?",(trace_id,));
    if not row: raise HTTPException(404,"Trace 不存在")
    row['spans']=store.query("SELECT * FROM trace_spans WHERE trace_id=? ORDER BY sequence",(trace_id,)); row['prompts']=store.query("SELECT b.prompt_key,b.prompt_version_id,pv.version FROM trace_prompt_bindings b JOIN prompt_versions pv ON pv.id=b.prompt_version_id WHERE b.trace_id=?",(trace_id,)); return row
