from pathlib import Path
import numpy as np,time,sys,csv,json,hashlib
from PIL import Image,ImageOps
home=Path(__file__).resolve().parent
sys.path.insert(0,str(home/'ort2'))
import onnxruntime as rt
so=rt.SessionOptions()
so.intra_op_num_threads=4
so.inter_op_num_threads=1
so.execution_mode=rt.ExecutionMode.ORT_SEQUENTIAL
data=Path(sys.argv[1])
rows=list(csv.DictReader(open((Path(sys.argv[2]) if len(sys.argv)>2 else data/'metadata.csv'),encoding='utf-8-sig')))
assert len(rows)==len(set(r['image_id'] for r in rows))==600
configs=[('yo',640),('rf',384),('rf',320),('rf',448)]
def infer(pic,s,n,cl):
 t=time.perf_counter_ns()
 x=(np.asarray(pic.resize((n,n),Image.Resampling.BILINEAR),dtype=np.float32)/255.).transpose(2,0,1)[None]
 l,b=s.run(['logits','pred_boxes'],{'pixel_values':x})
 ids=l[0].argmax(axis=1)
 scores=1/(1+np.exp(-l[0].max(axis=1)))
 keep=(scores>=.25)&(ids==cl)
 count=int(keep.sum())
 ms=(time.perf_counter_ns()-t)/1e6
 return count,ms,b[0][keep].tolist(),scores[keep].tolist()
for model,n in configs:
 weights=home/(model+'model.onnx')
 labels=json.load(open(home/(model+'config.json')))['label2id']
 s=rt.InferenceSession(str(weights),so,providers=['CPUExecutionProvider'])
 print(model,n,hashlib.sha256(weights.read_bytes()).hexdigest(),rt.__version__,flush=True)
 with open(home/f'{model}{n}.jsonl','w',encoding='utf-8') as f:
  for i,r in enumerate(rows):
   with Image.open(data/r['file_path']) as im:pic=ImageOps.exif_transpose(im).convert('RGB')
   cl=int(labels[r['target_label']])
   if i==0:
    for _ in range(10):infer(pic,s,n,cl)
   cnt,ms,boxes,probs=infer(pic,s,n,cl)
   f.write(json.dumps(dict(id=r['image_id'],pred=cnt,truth=int(r['count']),label=r['target_label'],ms=ms,boxes=boxes,scores=probs))+'\n')
   if (i+1)%50==0:f.flush();print(i+1,flush=True)
 rr=[json.loads(line) for line in open(f.name)]
 print(n,len(rr),sum(a['pred']==a['truth'] for a in rr),np.mean([a['ms'] for a in rr]),flush=True)

