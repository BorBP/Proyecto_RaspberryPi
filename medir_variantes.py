"""Ensayo reproducible local. Python 3 estándar; no requiere pip."""
import argparse, csv, datetime, hashlib, json, statistics, time, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
API = 'http://localhost:11434/api/'

def post(endpoint, payload):
    req = urllib.request.Request(API + endpoint, data=json.dumps(payload).encode('utf8'), headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=600) as response:
        return json.load(response)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--grupo', choices=['calidad', 'temperatura', 'contexto', 'salida', 'lote', 'todos'], default='calidad')
    parser.add_argument('--repeticiones', type=int, default=3)
    args = parser.parse_args()
    if not 1 <= args.repeticiones <= 10:
        parser.error('Usa entre 1 y 10 repeticiones.')
    prompts = json.loads((ROOT/'pruebas.json').read_text(encoding='utf8'))
    groups = {
        'calidad': [('asistente-raspberrypi', k) for k in ['instalacion','ssh','gpio']] + [('qwen3.5:9b', k) for k in ['instalacion','ssh','gpio']],
        'temperatura': [('raspberrypi-a','creatividad'),('raspberrypi-b','creatividad')],
        'contexto': [('raspberrypi-a','contexto_corto'),('raspberrypi-c','contexto_corto'),('raspberrypi-a','contexto'),('raspberrypi-c','contexto')],
        'salida': [('raspberrypi-a','instalacion'),('raspberrypi-d','instalacion')],
        'lote': [('raspberrypi-a','contexto'),('raspberrypi-e','contexto')],
    }
    stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    folder = ROOT/'evidencia'/stamp
    folder.mkdir(parents=True)
    results = []
    selected = groups if args.grupo == 'todos' else {args.grupo: groups[args.grupo]}
    for group, cases in selected.items():
        for rep in range(args.repeticiones):
            for model, key in cases:
                installed = post('show', {'model':model})
                # No prompt + keep_alive=0 descarga el runner antes de la muestra.
                post('generate', {'model':model, 'keep_alive':0})
                seed = 42 + rep if group == 'temperatura' else 42
                options={'seed':seed}
                if group=='lote':options['num_predict']=32
                if model=='qwen3.5:9b':
                    options.update(json.loads((ROOT/'parametros.json').read_text(encoding='utf8'))['A'])
                    options['seed']=seed
                request = dict(model=model,prompt=prompts[key],stream=False,think=False,keep_alive=0,options=options)
                if key in ['contexto','contexto_corto']:
                    request['format']={'type':'object','properties':{'hostname':{'type':'string'},'usuario':{'type':'string'}},'required':['hostname','usuario'],'additionalProperties':False}
                start = time.perf_counter()
                response = post('generate', request)
                item = dict(group=group,repetition=rep+1,seed=seed,request=request,response=response,wall_seconds=time.perf_counter()-start,
                            installed_parameters=installed.get('parameters'),installed_details=installed.get('details'),
                            system_sha256=hashlib.sha256(installed.get('system','').encode()).hexdigest())
                results.append(item)
                (folder/'resultados.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf8')
                print(f'{group} | {model} | prueba {rep+1} | {item["wall_seconds"]:.2f} s | {response.get("done_reason")}',flush=True)
    columns=['group','model','repetition','seed','wall_seconds','load_seconds','input_seconds','generation_seconds','input_tokens','output_tokens','cached_tokens','done_reason']
    with (folder/'metricas.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=columns);writer.writeheader()
        for item in results:
            r=item['response']
            writer.writerow(dict(group=item['group'],model=item['request']['model'],repetition=item['repetition'],seed=item['seed'],wall_seconds=round(item['wall_seconds'],3),
                load_seconds=r.get('load_duration',0)/1e9,input_seconds=r.get('prompt_eval_duration',0)/1e9,generation_seconds=r.get('eval_duration',0)/1e9,
                input_tokens=r.get('prompt_eval_count'),output_tokens=r.get('eval_count'),cached_tokens=r.get('prompt_eval_cached_count',''),done_reason=r.get('done_reason')))
    print('Evidencia guardada en',folder)

if __name__ == '__main__':
    main()
