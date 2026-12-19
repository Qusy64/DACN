"""Run one unchanged TFL seed2042 benchmark case."""
import argparse
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / 'tools'), str(ROOT / 'src')]
from manage import digest,read_json,run_path,utc,write_json
from check_environment import check


def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def export(records,dataset,destination,model):
    import openpyxl
    exporter=load(ROOT/'src/export_reports.py','canonical_case_exporter')
    clients=next(iter(records.values()))['num_clients']
    structured={'TFL':{clients:{model:records}}}
    book=openpyxl.Workbook()
    exporter.build_overall_sheet(book.active,dataset,structured)
    exporter.build_method_sheet(book.create_sheet(),'TFL',structured['TFL'],dataset)
    exporter.build_confusion_matrix_sheet(book.create_sheet(),dataset,structured)
    label='CIC-IoV2024' if dataset=='ciciov' else 'Trust-IoV'
    book.save(destination/f'{label}_Federated_Report.xlsx')
    book.close()
    book=openpyxl.load_workbook(destination/f'{label}_Federated_Report.xlsx',read_only=True)
    try:
        assert book.sheetnames==['Overall','TFL','Confusion Matrix']
        assert book['Overall'].max_row==5
        assert book['TFL'].max_row==4+len(next(iter(records.values()))['round_history'])
    finally: book.close()


def validate(records,config,output):
    import torch
    if set(records)!={config['mode']}: raise ValueError('Unexpected JSON split coverage')
    record=records[config['mode']]
    for k,v in dict(dataset=config['dataset'],method='TFL',model=config['model'],num_clients=config['clients'], seed=config['seed']).items():
        if record.get(k)!=v: raise ValueError('Result metadata mismatch: '+k)
    history=record['round_history']
    if [r['round'] for r in history]!=list(range(1,config['rounds']+1)) or record['final_metrics']!=history[-1]:
        raise ValueError('Incomplete final-round history')
    n=6 if config['dataset']=='ciciov' else 4
    keys=['accuracy','macro_precision','macro_recall','macro_f1','weighted_precision','weighted_recall',
          'weighted_f1','micro_precision','micro_recall','micro_f1','mcc','loss','train_loss','elapsed_s']
    for row in history:
        if not all(math.isfinite(row[k]) for k in keys): raise ValueError('Nonfinite/missing metric')
        matrix=row['confusion_matrix']
        if len(matrix)!=n or any(len(r)!=n or any(not math.isfinite(x) or x<0 for x in r) for r in matrix):
            raise ValueError('Invalid confusion matrix')
        if len(row['per_class'])!=n: raise ValueError('Missing class labels')
    directory = output / "checkpoints" / config["model"] / f"{config['mode']}_k{config['clients']}"
    identifiers = dict(method="TFL", model_name=config["model"], dataset=config["dataset"],
                       mode=config["mode"], num_clients=config["clients"], seed=config["seed"])
    method_config = read_json(directory / "method_config.json")
    archive = ROOT / "provenance" / f"TFL_CNN_context_k{config['clients']}.json"
    context_hash = digest(directory / "context_manifest.json")
    if (context_hash != digest(archive) or method_config["context_sha256"] != context_hash
            or method_config["selected_configuration_sha256"] != digest(
                ROOT / "provenance/TFL_CNN_selected_configuration.json")):
        raise ValueError("TFL context or reconstruction specification differs from the package")
    effective = method_config["effective_run"]
    expected_run = {"model": config["model"], "num_clients": config["clients"]}
    for key in ("dataset", "mode", "rounds", "local_epochs", "batch_size", "lr",
                "window_size", "train_stride", "test_stride", "seed"):
        expected_run[key] = config[key]
    if any(effective[k] != v for k, v in expected_run.items()):
        raise ValueError("Effective TFL settings differ from the case")
    diagnostics = read_json(directory / "aggregation_diagnostics.json")
    if (diagnostics["context_sha256"] != context_hash
            or [entry["round"] for entry in diagnostics["rounds"]] != list(range(1, config["rounds"] + 1))):
        raise ValueError("Incomplete TFL aggregation diagnostics")

    for r, metrics in enumerate(history, 1):
        state = torch.load(directory / f"round_{r:02d}.pt", map_location="cpu", weights_only=True)
        if (state["round"] != r or state["eval_metrics"] != metrics
                or any(state[k] != v for k, v in identifiers.items())
                or state["context_sha256"] != context_hash or state["method_config"] != method_config):
            raise ValueError("Checkpoint metadata or metrics differ from the case")
        if not state["model_state_dict"] or not all(
                torch.isfinite(t).all() for t in state["model_state_dict"].values()):
            raise ValueError("Invalid TFL global model")

    if config["model"] == "DAGSNet":
        packed = torch.load(directory / "final_dagsnet_int8.pt", map_location="cpu", weights_only=True)
        if (packed["round"] != config["rounds"] or any(packed[k] != v for k, v in identifiers.items())
                or packed["class_names"] != state["class_names"] or packed["eval_metrics"] != history[-1]
                or packed["method_config"] != method_config or packed["context_sha256"] != context_hash
                or not packed["packed_model_state"]["model_state_dict"]):
            raise ValueError("Final INT8 checkpoint differs from the run")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=['ciciov','trustiov'],required=True)
    scenarios = read_json(ROOT/'scenarios.json')
    p.add_argument('--model',choices=scenarios['wall_hours'],required=True)
    p.add_argument('--clients',type=int,choices=[10,100],required=True)
    p.add_argument('--alpha',choices=['0.5','0.1','0.01'],required=True)
    p.add_argument('--run-id',required=True)
    p.add_argument('--runs-root',type=Path,default=ROOT)
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    p.add_argument('--smoke',action='store_true',help='Local synthetic test only; excluded from benchmark coverage')
    p.add_argument('--smoke-rounds',type=int,choices=[1,2],default=2)
    p.add_argument('--data-root',type=Path,default=ROOT/'data')
    a=p.parse_args()
    scenario, = (case for case in scenarios['scenarios']
                 if (case['model'], case['dataset'], case['clients'], case['alpha']) ==
                    (a.model, a.dataset, a.clients, a.alpha))
    if a.device=='cpu' and not a.smoke: p.error('CPU execution requires the explicitly labeled --smoke option')
    if not a.smoke and a.data_root.resolve()!=(ROOT/'data').resolve(): p.error('Production must use the packaged canonical data')
    directory=run_path(a.runs_root,a.run_id)
    directory.mkdir(parents=True,exist_ok=True)
    if (directory/'status.json').exists(): p.error('Attempt exists; refusing to overwrite')
    rounds=a.smoke_rounds if a.smoke else (10 if a.dataset=='ciciov' else 30)
    config=dict(method='TFL',model=a.model,dataset=a.dataset,clients=a.clients,
        mode='dirichlet_alpha_'+a.alpha,rounds=rounds,batch_size=scenario['batch_size'],seed=scenario['seed'],device=a.device,
        local_epochs=1, lr=0.005,
        window_size=16,train_stride=4 if a.dataset=='ciciov' else 2,test_stride=1,
        pilot=a.smoke,benchmark_eligible=not a.smoke,run_id=a.run_id)
    start=time.time()
    write_json(directory/'status.json',dict(state='RUNNING',started_utc=utc(),**config))
    try:
        if shutil.disk_usage(directory).free<10*1024**3: raise ValueError('Less than 10 GiB free')
        subprocess.run([sys.executable,str(ROOT/'tools/manage.py'),'verify-package','--root',str(ROOT)],check=True)
        environment=check(gpu=a.device=='cuda')
        import torch
        torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK','1' if a.smoke else '4')))
        write_json(directory/'environment.json',environment)
        prefix='ciciov2024' if a.dataset=='ciciov' else 'trust_iov'
        data=a.data_root.resolve()
        train,test=[data/'processed'/f'{prefix}_{split}.csv' for split in ['train','test']]
        partitions=data/'federated_partitions'/a.dataset/f'k{a.clients}'
        inputs=[train,test,partitions/f"client_indices_{config['mode']}.json"]
        if not all(f.is_file() for f in inputs): raise FileNotFoundError('Missing scenario inputs')
        write_json(directory/'configuration.json',dict(**config,source_sha256=digest(ROOT/'src/tfl_cnn.py'),
            inputs={f.name:dict(bytes=f.stat().st_size,sha256=digest(f)) for f in inputs},
            evaluation_scope='shared_global_model',
            checkpoint_scope=('global_model_each_round_and_final_int8_model'
                              if a.model == 'DAGSNet' else 'global_model_each_round')))
        source=directory/'source'; source.mkdir()
        for name in ['src/tfl_cnn.py','src/export_reports.py','run_case.py','check_environment.py','PACKAGE_MANIFEST.json']:
            shutil.copyfile(ROOT/name,source/Path(name).name)
        if a.device=='cuda':
            with (directory/'nvidia-smi.txt').open('w') as log:
                subprocess.run(['nvidia-smi'],stdout=log,stderr=subprocess.STDOUT,check=True)
            torch.cuda.reset_peak_memory_stats()
        output=directory/'results'
        arguments=['tfl_cnn.py','--dataset',a.dataset,'--model',a.model,'--clients',str(a.clients),
            '--rounds',str(rounds),'--batch_size',str(config['batch_size']),'--local_epochs','1','--lr',str(config['lr']),
            '--window_size','16','--test_stride','1',
            '--seed',str(config['seed']),'--modes',config['mode'],'--device',a.device,'--train_csv',str(train),
            '--test_csv',str(test),'--partition_dir',str(partitions),'--output_dir',str(output)]
        write_json(directory/'command.json',dict(argv=arguments))
        module=load(ROOT/'src/tfl_cnn.py','selected_tfl_cnn')
        old=sys.argv
        try:
            sys.argv=arguments
            module.main()
        finally: sys.argv=old
        if a.model == 'DAGSNet':
            output = output / 'dagsnet_compact_v2'
        records=read_json(output/f'tfl_cnn_benchmark_results_{a.model.lower()}_k{a.clients}.json')
        validate(records,config,output)
        reports=directory/'reports'; reports.mkdir()
        export(records,a.dataset,reports,a.model)
        if a.device=='cuda':
            write_json(directory/'gpu_memory.json',dict(peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                       peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                       total_bytes=torch.cuda.get_device_properties(0).total_memory))
        write_json(directory/'status.json',dict(state='COMPLETE',completed_utc=utc(),elapsed_s=time.time()-start,**config))
    except BaseException as error:
        (directory/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8')
        write_json(directory/'status.json',dict(state='FAILED',error=f'{type(error).__name__}: {error}',
                   completed_utc=utc(),elapsed_s=time.time()-start,**config))
        raise


if __name__=='__main__': main()
