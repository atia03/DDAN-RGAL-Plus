import time,torch,numpy as np,onnx,onnxruntime as ort,psutil
from onnxruntime.quantization import CalibrationDataReader,quantize_static,QuantType,QuantFormat
from src.models.research import counts
from training.streams import stream
from experiments.protocol import OUT,save,registry
from evaluation.assess import load_run
from thop import profile

class Calibration(CalibrationDataReader):
    def __init__(self,c):
        self.batches=iter(stream("source_validation",8,c,0));self.left=16
    def get_next(self):
        if not self.left:return None
        self.left-=1
        return {"images":next(self.batches)[0].numpy()}

def bench(fn,gpu=False):
    times=[]
    for i in range(60):
        if gpu:torch.cuda.synchronize()
        start=time.perf_counter()
        fn()
        if gpu:torch.cuda.synchronize()
        if i>=10:times.append(1000*(time.perf_counter()-start))
    return dict(mean_ms=np.mean(times),median_ms=np.median(times),sd_ms=np.std(times),p90=np.percentile(times,90),p95=np.percentile(times,95),p99=np.percentile(times,99),fps=1000/np.mean(times),samples=times)

def export(net,c,dest):
    dest.mkdir(parents=True,exist_ok=True)
    net.cpu().eval()
    x=next(iter(stream("source_validation",2,c,0)))[0]
    fp=dest/"model.onnx";q=dest/"int8.onnx"
    torch.onnx.export(net,x,str(fp),dynamo=False,input_names=["images"],output_names=["logits"],dynamic_axes={"images":{0:"batch"},"logits":{0:"batch"}},opset_version=18)
    onnx.checker.check_model(str(fp))
    quantize_static(str(fp),str(q),Calibration(c),quant_format=QuantFormat.QDQ,activation_type=QuantType.QUInt8,weight_type=QuantType.QInt8,per_channel=True,op_types_to_quantize=["Conv","Gemm","MatMul"])
    onnx.checker.check_model(str(q))
    assert any(n.op_type=="QuantizeLinear" for n in onnx.load(str(q)).graph.node)
    options=ort.SessionOptions();options.intra_op_num_threads=4
    sessions={p.stem:ort.InferenceSession(str(p),options,providers=["CPUExecutionProvider"]) for p in [fp,q]}
    ref=net(x).detach().numpy()
    errors={k:float(abs(v.run(None,{"images":x.numpy()})[0]-ref).max()) for k,v in sessions.items()}
    if errors["model"]>.001:raise RuntimeError(errors)
    return sessions,errors

@torch.no_grad()
def main():
    state=registry()
    from experiments.protocol import require_frozen
    require_frozen(state)
    torch.set_num_threads(4)
    dest=OUT/"deployment"
    net,c=load_run("full_42",state)
    sessions,errors=export(net,c,dest)
    x=next(iter(stream("source_validation",1,c,0)))[0]
    macs,_=profile(net,inputs=(x,),verbose=False)
    result=dict(checkpoint=state["runs"]["full_42"]["best_sha256"],parameters=counts(net),macs=macs,estimated_flops=2*macs,max_error=errors,bytes={p.name:p.stat().st_size for p in dest.glob("*.onnx")})
    result["cpu"]=bench(lambda:net(x))
    for k,s in sessions.items():result[k]=bench(lambda:s.run(None,{"images":x.numpy()}))
    net.cuda()
    g=x.cuda()
    torch.cuda.reset_peak_memory_stats()
    result["gpu"]=bench(lambda:net(g),True)
    result["peak"]=torch.cuda.max_memory_allocated()
    result["rss"]=psutil.Process().memory_info().rss
    for part in ("source_test","field_test","plantdoc_benchmark"):
        truth=np.load(OUT/"full_42"/(part+".npz"))
        result[part]={}
        for k,s in sessions.items():
            z=np.concatenate([s.run(None,{"images":a.numpy()})[0] for a,_ in stream(part,16,c,0)])
            np.save(dest/f"{part}_{k}.npy",z)
            result[part][k]=dict(accuracy=float((z.argmax(1)==truth["y"]).mean()),agreement=float((z.argmax(1)==truth["logits"].argmax(1)).mean()),mae=float(abs(z-truth["logits"]).mean()))
    save(dest/"results.json",result)
if __name__=="__main__":main()
